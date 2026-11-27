# okc: problem=muse_attention_decode
# SPDX-License-Identifier: Apache-2.0
# Copyright vjeux, from https://github.com/vjeux/okc-2026 (muse_attention_decode.py, commit f35a41e), licensed under
#   the Apache License 2.0: the fused attention kernel and its host code below (every shape except the ones routed to
#   the two cluster kernels), unchanged; and device helpers (cp.async / mbarrier / wgmma wrappers, e4m3 packing, the V
#   transpose, the q / k / v prologue math) adapted into the cluster kernels (K6_CUDA_SRC, K9_CUDA_SRC).
# Changes by this submission (2026-10-30): the cluster-local q_len-8 sliding-window kernels K6 (<= 3 requests) and K9
#   (7..33 requests) and the routing at the end of the file.
# Changes by this submission (2026-10-31): the q_len-1 batch-1 sliding-window kernel K31 (two 16-CTA clusters,
#   one per KV head; device helpers adapted from vjeux, see above), K6H2 (K6 with two clusters per KV head for one
#   request) and their routes in kernel_fn.
# Changes (2026-11-01, round 9): the cluster-local q_len-1 sliding-window kernel KE (6..16 requests; wgmma QK^T and P.V
#   with the keys as the M dimension, one cluster of 8..16 CTAs per request, 1..3 CTAs per SM) and its route. KE runs
#   P.V with P in E4M3 (each 64-key chunk's own row max, so P <= 1), as SGLang's FA3 FP8 path does; partials FP32.
# Changes (2026-11-01, round 9): K9's two-cluster hand-off (q_len-8 sliding, 7..16 requests) stores the earlier cluster's
#   FP32 row slice with one TMA bulk store (cp.async.bulk) + wait + release flag instead of per-thread stores + fences
#   (the bulk-op ending follows Madhavan113/ParadigmKernelChallenge's BULKRED merge, Apache-2.0).
# Changes (2026-11-01, round 10): K9 for 15..16 requests as one 3-CTA cluster per (request, KV head) (no hand-off).
# Changes (2026-11-01, round 11): BF16 merge partials on the flat q_len-8 kernel (v16f / v32f): BF16 workspace reds,
#   FP32 row sums and FP32 finalize sums (separate _bf16m file).
# Changes (2026-11-01, round 11): with BF16 partials, the flat q_len-8 finalize waits per request (each CTA adds its merged
#   keys to its requests' counters after the grid arrive; finalizers wait only for their own requests).
# Changes (2026-11-02, round 12): BF16 merge partials on the flat q_len-1 kernel (d16f / d32f: BF16 workspace reds,
#   FP32 row sums and FP32 finalize sums; separate _bf16m file) and the last-arriver's gate row loaded before its count.
# Changes (2026-11-03, round 18): the flat q_len-8 kernel's consumer tile loop finds its interior-tile range once per
#   segment (one compare per tile) and runs tile 0 of each segment outside the loop (first-tile tests compile away).
# Changes (2026-11-01, round 10): KE loads each gathering thread's page ids straight into registers (no page-id
#   copies or CTA barrier before the K / V gathers).
# Changes by this submission (2026-11-01): K6H2 (v1s): gate sigmoids before the merge wait, BF16 DSMEM merge partials; q_len-8 blocks whose page
#   table covers fewer than 64 cached keys go to the fused kernel.
# Changes (2026-11-03, round 18 lane D): flat q_len-8 cooperative finalize: its own grid counters / epoch (B1F no longer
#   flips its parity) and a high-water mark of B * pairs, so every per-request counter a launch can find is zero.
# Changes (2026-11-03, round 18 lane D): the flat q_len-8 cooperative finalize releases each request's keys with
#   one release (the row slice's own request by a returning atomic, so its last contributor skips the poll); the
#   grid arrive is relaxed and goes first; two redundant CTA barriers go.
# Changes (2026-11-03, round 18 lane I1; approximate math as the 2026-11-03 rules allow: "P in attention can be stored
#   in FP8 E4M3, at any power-of-two scale, and its exp2 can be approximated, for example with a polynomial or bit
#   manipulation", "attention can accumulate QK^T and P.V in FP16"): the flat q_len-8 kernel (full-layer verify, 2+
#   requests: v16f / v32f) accumulates QK^T in FP16 (wgmma .f16.e4m3.e4m3) and forms P's E4M3 codes by f16 bit
#   manipulation: t = max(8 c s + 1112 - 8 d, 1024) lies in [1024, 2048) where the f16 ulp is 1, so t's low byte is the
#   E4M3 code of 2^(c s - d + 4) (Schraudolph's piecewise-linear exp2: +0..6% mid-octave, inside E4M3's own rounding).
#   This code form (the bias constant, the clamp and the 0x6420 byte permute) follows ZhimaoL/sglang okc_patch
#   _cuda_src_wst.py as shipped by keell0renz/muse-open-kernel-challenge (Apache-2.0, NOTICE: "verify-attention kernels
#   (wst, vfg)"); the tile row max is taken first (f16), so the per-row offset d (1/8-octave grid) moves before any code
#   could pass 125 (no NaN byte), and P.V's ones column sums the P actually used. P.V and every merge stay as before.
# Changes (2026-11-04, round 18 lane D): v1f's per-request cooperative finalize sums its 8 BF16 workspace copies with a
#   compile-time count (all loads issued before the first use); v1f route MODE 225291 -> 225291 | (1 << 27).
# Changes (2026-11-04, round 18 route re-race; routing tables only, no kernel source changed): K9 plan 38 (one 3-CTA
#   cluster per request and KV head) serves q_len-8 sliding batches 5..18 (was 7..16; 17..18 ran plan 1, 5..6 the fused
#   kernel); KE serves q_len-1 sliding batches 4..21 (was 6..16) with code 116023 preferred at every batch.
# Compliance notes: every key in the window / context is attended with a softmax over all of them; queries are rounded
# to FP8 E4M3 for QK (the flat q_len-8 kernel accumulates QK^T in FP16 and approximates P's exp2 into E4M3 codes,
# see above); on q_len 8 the P.V product runs with P in E4M3 (as SGLang's FA3 FP8 path and vjeux's kernel do;
# K9 keeps each row's softmax offset until the row max passes it by 8 in log2 units, so its P values lie in E4M3's
# normal range up to 2^8 instead of 1: the same relative rounding, never an overflow); split partials are merged in
# FP32 (K6H2 in this file: DSMEM partials in BF16; row sums and every sum in FP32); the KV cache stays FP8 E4M3 and the step's new rows are written inside the timed call; no host syncs and no
# input-dependent allocation; the cluster kernels exchange partials through distributed shared memory inside one
# launch (K9 with two clusters per head also through a small FP32 scratch slice and a flag that its reader resets);
# vjeux's persistent FP32 workspace is zeroed by its kernel between calls; no outputs or input-derived values are
# cached.
"""Gated attention decode for Muse Spark Open: one fused CUDA kernel per call.

Algorithm
---------
For each request, the kernel computes gated attention over the request's cached
keys/values plus the block's own new tokens:

    O = rmsnorm(softmax(Q K^T * sm_scale) V) * sigmoid(gate)

with Q/K first RMS-normalized (Q additionally scaled by qk_scale_factor), RoPE
applied on sliding-window layers, and K/V quantized to FP8 (E4M3) in the
cache. QK^T runs on FP8 tensor-core MMAs (queries rounded to E4M3, as FA3
does) and PV on FP16 MMAs (P in FP16, V exact in FP16) -- except q_len 8 on
sm_90, where PV is an FP8 wgmma (P in E4M3, as SGLang's FA3 FP8 path) -- with
an online softmax, so no full score matrix is ever materialized.

Design
------
* One CTA per (request, pair of KV heads, split-KV split). A "pair" is two KV
  heads, i.e. 16 query heads: the kernel's unit of work.
* Each CTA builds the block's new K/V (normalized, RoPE, FP8) and writes them
  to the cache, then streams its range of the paged FP8 cache through shared
  memory in 64-key tiles (cp.async, multi-stage pipeline).
* Splits are merged with FP32 atomics after rescaling to a fixed reference
  (QK-norm bounds the logits); the last CTA of each (request, KV pair)
  normalizes, applies rmsnorm * sigmoid(gate), writes the output, then zeroes
  the workspace for the next call.
* Launch shapes: per-request split-KV, per-request clusters (DSMEM
  reduction), a flat kernel (one CTA pass over all requests' keys, for full
  layers), and a cooperative finalize (every CTA finalizes a slice) for grids
  known resident. The host picks one in _plan(); the kernel itself is built
  once per launch mode (the MODE template parameter), so each build carries
  only its own epilogue.
* Fixed build: sm_90a only. There are no tuning switches left in the
  CUDA source; the taken path is the only path.
* CUDA-graph capturable: no host syncs in the timed path. The module-level
  caches hold only device properties, derived constants (RoPE frequencies),
  and scratch buffers (the workspace is zeroed by the kernel itself between
  calls), never call inputs or results.

Entry point: kernel_fn(data) -> output tensor. Shapes the CUDA path does not
cover fall back to _fallback(), a plain PyTorch implementation of the same
math.

CUDA layout: Cfg/Params/Smem (launch config, kernel
arguments, shared-memory layout), small device helpers (cp.async, mbarrier,
wgmma, conversions, cluster/DSMEM), the per-segment main loop (segment()),
the finalizes (sum_copies, fin_nc1, flat_finalize), attn_kernel, then the
host launchers (launch, run) at the end.
"""

from typing import TypedDict

import torch


# ---- shapes the kernel supports (see _supported) ----
HEAD_DIM = 64            # head_dim of the supported layout
Q_HEADS_PER_PAIR = 16    # query heads per KV-head pair (the kernel's unit of work)
SUPPORTED_Q_LENS = (1, 8)
MAX_BATCH = 512
MAX_REQUEST_PAIRS = 4096  # batch * (num_kv_heads // 2)

# ---- indexing ----
TILE_KEYS = 64            # keys per pipeline tile
INDEX_LIMIT = 1 << 31    # 32-bit indexing bound checked by _fits

# ---- scratch buffers ----
WORKSPACE_MIN_ROWS = 1 << 15  # _workspace grows to at least this many rows

LOG2E = 1.4426950408889634  # log2(e), to full double precision

# ---- packed kernel-mode bitfield (the `tma` argument to run) ----
# bit 1: cooperative finalize; bit 16: PDL.
COOP_BIT = 1   # bit 1: cooperative finalize
PDL_BIT = 16   # bit 16: programmatic dependent launch

# ---- per-(request, KV pair) launch grid: the per-request grids run slightly
# below the CTA target, leaving headroom for the finalize tail ----
PLAN_HEADROOM_NUM = 21
PLAN_HEADROOM_DEN = 22


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    # scheduler_metadata, cache_seqlens and cu_seqlens_q are carried for the
    # harness interface; the CUDA path uses seq_lens / cache_loc / page_table
    # instead, and positions feeds only the fallback.
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


CUDA_SRC = r"""
#include <torch/extension.h>
#ifndef VF_PRQ_MAXB
#define VF_PRQ_MAXB 512   // flat q_len 8 grids with B <= this finalize on per-request readiness (MODE 1 << 18)
#endif
#ifndef VF_BFM_MAXB
#define VF_BFM_MAXB 512   // flat q_len 8 grids with B <= this run BF16 merge partials (MODE 1 << 17)
#endif
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

#define R12_VAR 3
namespace {

__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;   // producer threads
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = 2;   // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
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
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  unsigned ns_magic;    // ceil(2^32 / n_splits) (0: n_splits == 1)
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
// (r18 fx8) f16x2 helpers for the flat q_len-8 P codes
__device__ __forceinline__ uint32_t fx_f2h2(float lo, float hi) {   // lo -> low half
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t fx_hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t fx_hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ bool fx_hgt2(uint32_t a, uint32_t b) {   // either half of a above b's
  uint32_t r;
  asm("{\n.reg .pred p, q;\nsetp.gt.f16x2 p|q, %1, %2;\nor.pred p, p, q;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(r) : "r"(a), "r"(b));
  return r != 0u;
}
__device__ __forceinline__ void fx_h2f2(uint32_t x, float& lo, float& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.f32.f16 %0, l;\ncvt.f32.f16 %1, h;\n}" : "=f"(lo), "=f"(hi) : "r"(x));
}
// QK^T with FP16 accumulation: d[2 nt + hf] = (score (row g + 8 hf, key 8 nt + 2 tig), (.., key + 1)) as f16x2
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "%16, %17, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(da), "l"(db), "r"(scale_d));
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
// conformance sensitivity probe only : round the attention output, which SGLang keeps in
// BF16 before rmsnorm * gate, to e4m3 -- the precision check must reject that build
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

// the merge / barrier fences as fence.acq_rel.gpu (MEMBAR.ALL.GPU) instead of __threadfence's
// fence.sc.gpu (MEMBAR.SC.GPU + ERRBAR + CCTL.IVALL): the message-passing pattern needs release / acquire only
__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}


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
  // (no early trigger at the end of the tile loop -- the dependent kernel launches when this grid
  // exits; for decode_layer's chain A/B, no effect on standalone launches)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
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
__device__ __forceinline__ int cl_gid(const Params& p) {
  return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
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
  int pgc;            // page-index fills issued in this CTA's earlier segments
  int dbgn;           // debug builds: progress-mark count
  int vidx;           // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];    // V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];    // V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;     // consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];       // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];      // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  // L == 8 with FP8 PV and the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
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
  int sense;          // the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks : the producer's segment list of its current chunk, and a queue that hands the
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
  cl_sync(p, 1);
  
  const int row0 = rank * RPC;
  if constexpr (L == 1) {   // compact reduction (this code runs once per launch from a cold instruction cache, so it is kept short):
      // (row, slot) items -- 16 float4 slots of o and one for l -- times the CS peers; CS consecutive lanes load
      // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    int TOT = TOT0;
       // dry pass: same code, no work
    
    for (int k0 = 0; k0 < TOT; k0 += 2 * NT) {   // warp-uniform trip count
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
      } else
  {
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
  
  }
  
  cl_sync(p, 2);   // peers are done reading this CTA's partial

  bool fin = true;
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    // rmsnorm * sigmoid(gate) for the slice: 16 threads per row, 4 dims each
    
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
  if (p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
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
  if (p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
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
// reset the workspace. Not inlined: this runs once per launch and is otherwise fetched cold.
template <int L, int NT, bool BF = false, bool GPF = false>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry, const uint4 gpre = make_uint4(0u, 0u, 0u, 0u)) {
  static_assert(!GPF || L * 16 / (NT / 8) == 1, "preloaded gate: one pass");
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
      if constexpr (BF) {   // (BF16 copy, same row index: 8 values in one 16-byte load)
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ws_acc) + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8));
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        const float2 f0 = __bfloat1622float2(h2[0]), f1 = __bfloat1622float2(h2[1]);
        const float2 f2 = __bfloat1622float2(h2[2]), f3 = __bfloat1622float2(h2[3]);
        xa[u] = make_float4(f0.x, f0.y, f1.x, f1.y);
        xb[u] = make_float4(f2.x, f2.y, f3.x, f3.y);
      } else {
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      }
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      if constexpr (GPF) graw[u] = gpre; else
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        if constexpr (BF) {
          *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8) = make_uint4(0u, 0u, 0u, 0u);
        } else {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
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

// the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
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
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

// (r11 mid, from the r9 b1f lane) BF16 merge partials for the flat q_len 8 kernel: 8 bf16 values added at once
__device__ __forceinline__ uint32_t bf2u(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void red_bf8(__nv_bfloat16* a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" ::"l"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void bf8_add(float (&y)[8], const uint4 v) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); y[2 * e] += f.x; y[2 * e + 1] += f.y; }
}
// the workspace copies as BF16 (same row index as the FP32 layout, 2-byte elements: the first half of the buffer)
template <int L>
__device__ __forceinline__ void sum_copies_bf(const Params& p, const int bp, const int j, const int hh, const int part,
                                              const bool act, float (&y)[8], float& lsum) {
  if (!act) return;
  __nv_bfloat16* wb = reinterpret_cast<__nv_bfloat16*>(p.ws_acc);
#pragma unroll 1
  for (int c = 0; c < p.nc; ++c) {
    __nv_bfloat16* acc = wb + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
    bf8_add(y, __ldcg(reinterpret_cast<const uint4*>(acc)));
    lsum += __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
    *reinterpret_cast<uint4*>(acc) = make_uint4(0u, 0u, 0u, 0u);
    if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
  }
}
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
  // (returns false only in the builds, when the speculated length missed: nothing global was written yet and
  // the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts : provably warp-uniform, so ptxas keeps the address math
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
  // MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  // the in-loop copies and the first-tile tests fold at compile time (scout's once-path census, s1 / vs1)
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  constexpr bool BFM = FLAT && (L == 8 || L == 1) && WS && (MODE & (1 << 17)) != 0;   // BF16 merge partials (flat)
  constexpr bool GPF = FLAT && (L == 1) && WS && (MODE & (1 << 19)) != 0;   // gate row loaded before the last-arriver test
  // (r18) flat q_len 8 with producer warps: the interior range found once per segment and tile 0 peeled from the tile loop
  constexpr bool PR18 = FLAT && (L == 8) && WS;
  // (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;            // rows per producer pass
    constexpr int PK = TILE / PR;         // passes per tile
    if (!skip_init_) {   // (the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);   // F2: one warpgroup per head takes each tile
        }
        
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      // page indices by TMA (q_len 1 flat only: f16 -2.4%, f32 -1.7%; the q_len 8 flat kernel lost ~0.7%)
      constexpr bool TMAPG_ON = (L == 1);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;   // fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
          
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        
      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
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
      
      // tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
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
        
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      
      
      PROF_DUMP;
      
        cp_wait<0>();
        __syncthreads();   // matches the consumers' end-of-segment barrier
      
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
    // every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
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
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;   // (re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool QDIR = L == 8 && !WS;
  constexpr bool IDXF = !WS;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (!WS && (MODE & 8)) {   // (speculative builds only) a late copy of tid: the q / new-row / table math below cannot be hoisted above the page-index
    // copies (or out of the speculative retry loop to the kernel top: scout's v200 census, segment head 21 -> 62/97)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }

  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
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
  else if (!FLAT && M_COOP && tidL == 10)   // the coop barrier's flag / epoch, early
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
  // (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    // this CTA's ranges and page indices came from the speculated length (see the kernel); the real
    // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
    // written: drain the copies and let the caller redo the segment with the real length (today's path)
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
    bool one = false;
    // a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line (one
    // shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits the
    // pipeline's group count expects (scout's census: ~168 instr, 11 taken branches here on s1, cold)
    if (ONE && p.off32 && p.lp == 0) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        
          // branch-free (scout's v200 census: the per-row branches cost 16 instr + 4 taken branches per warp, cold):
          // cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's new
          // rows are skipped (written by the patch pass after the new-k/v pass)
          const int pr = start + r;
          const bool cached = pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
            // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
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

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (QDIR) {
    // (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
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
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      // straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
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
      } else {                          // exact for the power-of-two scales)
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
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
    for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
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

  
  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  // (lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);      // L==8: warpgroup = KV head
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = hk;          // named barrier of this warpgroup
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
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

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

  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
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
      for (int ks = 0; ks < 2; ++ks) {   // (timing probe only, wrong results)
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
      mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_TILE;
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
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
       // the A tile for the SS QK^T wgmma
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
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = sl2;   // raw score -> log2 units
  // the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
     // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  
  const int ckey = tid >> 2, cq = tid & 3;   // V conversion: key, two 16-byte chunks
  // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
  constexpr bool STSM_ON = !FLAT;
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  // per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  // per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
  constexpr bool LSYNCN = !WS && !FLAT;
  constexpr bool LSYNC = WS;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  // interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;
  if constexpr (PR18) {   // t0 >= lo_all && t0 + TILE - 1 <= hi_all  <=>  i in [a, bz] (lo_all >= start): one compare per tile
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi_all - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  

  // (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
  // exact mask test and the new-row patch run only on the rare tiles
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  // (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (scout: the exps segment
  // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)
  
  int i_cur = 0, cnt2 = 0;   // F2: this warpgroup's claimed tile, and how many it has taken
  
  const int nit = ntiles;
  constexpr int UNR8 = WS ? 2 : 1;   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
  if constexpr (PR18) {   // (r18) tile 0 peeled: first / chk / i == 0 are compile-time inside the loop
    // (r18 fx8) P-code state: per-row f16x2 biases (1112 - 8 d, both halves), the raw-score move thresholds
    // (row g, row g + 8) and 8 c as f16x2
    uint32_t fx_blo = 0x64006400u, fx_bhi = 0x64006400u, fx_thr = 0u;
    const uint32_t fx_c8 = fx_f2h2(8.f * ssc, 8.f * ssc);
    auto tile = [&](const int jj, auto fc) __attribute__((always_inline)) {
      constexpr bool FIRSTC = decltype(fc)::value;   // tile 0 of the segment
      const int i = jj;
    
        if constexpr (WS) {
        // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
        // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
        bool patched;
      
          mbar_wait_full(&S.full[st_c], ph_c);
          patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
        
       
        if (FIRSTC || patched) csync<WS, NT>();
        // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
        // buffer, so the tile needs no warpgroup barrier before its transpose)
      } else {
        cp_wait<STAGES - 2>();   // (timing probe only, wrong results)
        __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
      }
      
    

      const int st = st_c;
    
      float s[32];   // (fx8 pc16: unused; the dead fallback loop below names it)
      uint32_t sh[16];
      wgmma_fence();
    
        const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
        const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
        const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
        const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      
         wgmma_m64n64k32_e4m3_ss_h(sh, qdesc0, kd, 0);
        wgmma_m64n64k32_e4m3_ss_h(sh, qd2, kd2, 1);
     
      wgmma_commit();
      if constexpr (!WS) {   // the copies for tile i + STAGES - 1
        if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
        issue_idx(i + 2 * STAGES - 2);
        cp_commit();
      }
      if constexpr (FLAT) {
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
      uint8_t* V16t = V16 + 0;   // PV reads it asynchronously: double buffer
      // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
      uint8_t* vtb = S.kvq + (2 * (i & 1) + hk) * 4608;   // (== vtb_c: buffer 0 on the segment's even tiles; keeps st.shared)
    
        if constexpr (FIRSTC) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                       // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
          const int wt = tid & 127;
          *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
              make_uint2(0x38383838u, 0x38383838u);
        }
    
           // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
          // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
        const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);   // (scout: off1 == off0 ^ 32)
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
        if (!LSYNC && !LSYNCN) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
     
        if (LSYNC || LSYNCN) {   // (/ N: fence + barrier just before the PV)
      } else wgsync(wgi);   // this head's V16 / V^T ready
                                // V16 ready
      wgmma_wait<0>();
#pragma unroll
      for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(sh[e]));
    
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    
      if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
        mbar_arrive(&S.empty[st]);
      }
    

      const int t0 = start + i * TILE;
      const bool interior = (uint32_t)i - i_lo <= i_span;   // (the same test: the range is found once per segment)
      if (!interior) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int pj = seq + 2 * wsub + hf;
          const int vlo = p.window ? max(start, pj - p.window + 1) : start;
          const int vhi = min(end - 1, pj);
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {   // (f16 halves: -inf = 0xFC00)
            const int pos = t0 + 8 * nt + 2 * tig;
            if (pos < vlo || pos > vhi) sh[2 * nt + hf] = (sh[2 * nt + hf] & 0xFFFF0000u) | 0xFC00u;
            if (pos + 1 < vlo || pos + 1 > vhi) sh[2 * nt + hf] = (sh[2 * nt + hf] & 0x0000FFFFu) | 0xFC000000u;
          }
        }
      }
      // after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
      // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
      // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
      constexpr bool PCHK = WS;
      constexpr bool chk = PCHK && !FIRSTC;
      constexpr bool PK2 = PCHK;
      float dlo = cr[0], dhi = cr[1];   // (only the dead fallback loop below reads these)
      {
        // (r18 fx8; approximate exp2 into E4M3 allowed by the 2026-11-03 rules) P as E4M3 codes by f16 bit manipulation
        // (Schraudolph, ZhimaoL's form): t = 8 c s + (1112 - 8 d) lands in [1024, 2048) where the f16 ulp is 1, so t's
        // low byte is the E4M3 code of 2^(c s - d + 4) (exponent = floor + 7, mantissa = 8 frac: +0..6% mid-octave);
        // max(t, 1024) gives code 0 (masked scores too). The tile's f16 row maxima come first: a row whose score passes
        // its offset d + 4.625 moves d up (1/8-octave grid: 8 d is an exact f16 integer) and rescales o / lacc, so every
        // code stays <= 126 (no NaN 0x7F, no carry out of the byte). The PV's ones column sums the P actually used, and
        // the factor 2^4 cancels in o / l (and in the merge: m = d for every partial).
        uint32_t* h = sh;   // the f16 QK accumulators: (row g | row g + 8) score pairs as the wgmma wrote them
        const uint32_t ml = fx_hmax2(fx_hmax2(fx_hmax2(h[0], h[2]), fx_hmax2(h[4], h[6])),
                                     fx_hmax2(fx_hmax2(h[8], h[10]), fx_hmax2(h[12], h[14])));
        const uint32_t mh = fx_hmax2(fx_hmax2(fx_hmax2(h[1], h[3]), fx_hmax2(h[5], h[7])),
                                     fx_hmax2(fx_hmax2(h[9], h[11]), fx_hmax2(h[13], h[15])));
        const uint32_t mx = fx_hmax2(prmt(ml, mh, 0x5410u), prmt(ml, mh, 0x7632u));   // (row g max, row g + 8 max), raw
        bool mv = FIRSTC;
        if constexpr (!FIRSTC) mv = __any_sync(0xffffffffu, fx_hgt2(mx, fx_thr));
        if (mv) {   // (warp-uniform) tile 0 sets the offsets; later tiles move them up
          float mlo, mhi;
          fx_h2f2(mx, mlo, mhi);
          mlo = quad_max(mlo);
          mhi = quad_max(mhi);
          float nlo, nhi;
          if constexpr (FIRSTC) {
            nlo = (mlo == -INFINITY) ? 0.f : ceilf(mlo * ssc * 8.f) * 0.125f;
            nhi = (mhi == -INFINITY) ? 0.f : ceilf(mhi * ssc * 8.f) * 0.125f;
            first = false;
          } else {
            nlo = (mlo == -INFINITY) ? cr[0] : fmaxf(cr[0], ceilf(mlo * ssc * 8.f) * 0.125f);
            nhi = (mhi == -INFINITY) ? cr[1] : fmaxf(cr[1], ceilf(mhi * ssc * 8.f) * 0.125f);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
            // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
          }
          cr[0] = nlo; cr[1] = nhi;
          fx_blo = fx_f2h2(1112.f - 8.f * nlo, 1112.f - 8.f * nlo);
          fx_bhi = fx_f2h2(1112.f - 8.f * nhi, 1112.f - 8.f * nhi);
          const float rs = __fdividef(1.f, ssc);
          fx_thr = fx_f2h2((nlo + 4.625f) * rs, (nhi + 4.625f) * rs);
        }
#pragma unroll
        for (int w = 0; w < 16; ++w) h[w] = fx_hmax2(fx_hfma2(h[w], fx_c8, (w & 1) ? fx_bhi : fx_blo), 0x64006400u);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {   // the e4m3 A fragments: (key 2 tig, 2 tig + 1, 8 + 2 tig, 9 + 2 tig) per row
          pa[kk][0] = prmt(h[8 * kk], h[8 * kk + 2], 0x6420u);
          pa[kk][1] = prmt(h[8 * kk + 1], h[8 * kk + 3], 0x6420u);
          pa[kk][2] = prmt(h[8 * kk + 4], h[8 * kk + 6], 0x6420u);
          pa[kk][3] = prmt(h[8 * kk + 5], h[8 * kk + 7], 0x6420u);
        }
      }
      {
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
            wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
            wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
          wgmma_commit();
      }
#pragma unroll
        for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
          const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
          bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                             // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
          for (;;) {   // (repeated once after a rare offset move; otherwise a single pass)
          pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
          pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
          pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
          pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
          if constexpr (!PCHK) break;
          else {
            if (!rchk) break;
            {
              // (test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
              constexpr uint32_t PB = 0x07070707u;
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
                if ((kk == 1)) {   // (a PV wgmma may still accumulate into o)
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
             // each half of P goes to the tensor cores as soon as it is packed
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
            wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          
            wgmma_commit();
        
        }
      
      
        float* od = &o[0][0][0];
      
             // done before the next tile (no wgmma in flight across the loop edge)
            wgmma_wait<0>();
#pragma unroll
            for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
            for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        
            // (!PVSPLIT)
     
      PROF_TILE;
    
    
        if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
        vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
        vdesc_c ^= vdesc_x;
    
    };
    if (nit > 0) tile(0, std::true_type{});
#pragma unroll (UNR8)
    for (int jj = 1; jj < nit; ++jj) tile(jj, std::false_type{});
  } else {
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;   // S2: tiles 2jj and 2jj + 1; F2: claimed
    
      if constexpr (WS) {
      // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
      // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
      bool patched;
      
        mbar_wait_full(&S.full[st_c], ph_c);
        patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
        
       
      if (patched || i == 0) csync<WS, NT>();
      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
      // buffer, so the tile needs no warpgroup barrier before its transpose)
    } else {
      cp_wait<STAGES - 2>();   // (timing probe only, wrong results)
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
    }
      
    

    const int st = st_c;
    
    float s[32];
    wgmma_fence();
    
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
     
    wgmma_commit();
    if constexpr (!WS) {   // the copies for tile i + STAGES - 1
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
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
    uint8_t* V16t = V16 + 0;   // PV reads it asynchronously: double buffer
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = vtb_c;
    
      if (jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    
         // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);   // (scout: off1 == off0 ^ 32)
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
      if (!LSYNC && !LSYNCN) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
     
      if (LSYNC || LSYNCN) {   // (/ N: fence + barrier just before the PV)
    } else wgsync(wgi);   // this head's V16 / V^T ready
                              // V16 ready
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    
    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      mbar_arrive(&S.empty[st]);
    }
    

    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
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
    // after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
    constexpr bool PCHK = WS;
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
    if (!chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); mhi = quad_max(mhi); 
      
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
         mlo = quad_max(mlo); mhi = quad_max(mhi);    // (warp-uniform branch: full-mask shuffles)
        
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        
      }
    }
       // my turn for the exponentials
    
       // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      constexpr bool PK2 = PCHK;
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
          constexpr uint32_t PB = 0x07070707u;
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
        
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
         
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        for (;;) {   // (repeated once after a rare offset move; otherwise a single pass)
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            // (test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
            constexpr uint32_t PB = 0x07070707u;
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
              if ((kk == 1)) {   // (a PV wgmma may still accumulate into o)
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
           // each half of P goes to the tensor cores as soon as it is packed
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
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          
          wgmma_commit();
        
      }
      
      
      float* od = &o[0][0][0];
      
           // done before the next tile (no wgmma in flight across the loop edge)
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        
          // (!PVSPLIT)
     
    PROF_TILE;
    
    
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    
  }
  }
  PROF_DUMP;
  pdl_launch_dependents();
  
  wgmma_wait<0>();
  
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
  
  }

  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
     // stream 1's state was merged into stream 0
  if (L == 1) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    // (outside cluster mode both halves add their own rescaled state to the workspace instead)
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
    for (int ph = 0; ph < 1; ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = true;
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
    if constexpr (BFM) {   // slot 4r + tig holds dims 8(4r + k) + 2tig + {0, 1}, k = 0..3 (the finalize un-permutes)
      __nv_bfloat16* accb = reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
      if constexpr (L == 1) {   // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t: 8 consecutive dims per c
#pragma unroll
        for (int c = 0; c < 2; ++c)
          red_bf8(accb + 16 * tig + 8 * c, bf2u(o[mt][0][2 * hf + c] * f, o[mt][1][2 * hf + c] * f),
                  bf2u(o[mt][2][2 * hf + c] * f, o[mt][3][2 * hf + c] * f), bf2u(o[mt][4][2 * hf + c] * f, o[mt][5][2 * hf + c] * f),
                  bf2u(o[mt][6][2 * hf + c] * f, o[mt][7][2 * hf + c] * f));
      } else
#pragma unroll
      for (int r4 = 0; r4 < 2; ++r4)
        red_bf8(accb + 8 * (4 * r4 + tig), bf2u(o[mt][4 * r4][2 * hf] * f, o[mt][4 * r4][2 * hf + 1] * f),
                bf2u(o[mt][4 * r4 + 1][2 * hf] * f, o[mt][4 * r4 + 1][2 * hf + 1] * f),
                bf2u(o[mt][4 * r4 + 2][2 * hf] * f, o[mt][4 * r4 + 2][2 * hf + 1] * f),
                bf2u(o[mt][4 * r4 + 3][2 * hf] * f, o[mt][4 * r4 + 3][2 * hf + 1] * f));
    } else
    if constexpr (L == 1) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else {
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
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  // (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
  // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
  // others' for the last CTA's reads
  const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);
  // the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
  if (!(mode1 || !mode1)) gpu_fence();
  uint4 gpre = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (GPF)   // (the finalize thread's gate row: in flight across the barrier and the count atomic)
    gpre = __ldg(reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (tid >> 3)) * 64 + (tid & 7) * 8));
  // (r18: the flat cooperative q_len-8 path with per-request readiness closes with __syncthreads right below, which
  // orders every thread's reds before flat_finalize's release; no consumer barrier here)
  if (!((FLAT && (L == 8)) && M_COOP && (MODE & (1 << 18)) != 0)) csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    asm volatile("" : "+r"(nact), "+r"(R));
      if (tid == 0) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      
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
        
        __nanosleep(64);
      }
    }
    csync<WS, NT>();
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
    
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  if (S.flag) {
  

  // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
  if (p.nc == 1) {
    fin_nc1<L, NT, BFM && (L == 1), GPF>(p, b, pair, bp, vscale, 0, gpre);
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
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 6] = 1;
  }
  }
     // consumers' shared memory is reused by the next segment
   __syncthreads();                   // shared memory is reused by the next segment
  }
  return true;
}

// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.
template <int L, bool WS, int NT, int MODE = 0>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s, float* scr, const int* segl, int nsegl,
                                              const int* cum) {
  constexpr bool BFM = (L == 8) && WS && (MODE & (1 << 17)) != 0;
  constexpr bool PRQ = (L == 8) && (MODE & (1 << 18)) != 0;
  const int tid = threadIdx.x;
  pdl_wait();   // a CTA without segments has not waited yet (the gate rows are qkv)
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
  if constexpr (PRQ) {
    // (r18) per-request readiness first. The segment's closing __syncthreads ordered every consumer's merge reds
    // before this point (a CTA without segments has none), so thread 0 releases at once: this CTA's keys of each of
    // its requests, the row slice's own request with a returning acq_rel atomic (the request's last contributor
    // learns from the reply that it is complete and skips the poll). The grid arrive only serves the epoch and the
    // counter resets: relaxed and issued first (no second release fence, as the base's red.release after it had).
    // The readiness target comes from the prefix sums in shared memory: a release fence also waits for the thread's
    // outstanding loads. The resets of the grid's last arrival (counters of the other parity, unused by this launch)
    // go out before the polls, so their stores drain while the finalize runs.
    if (tid == 0) {
      const int pairs_ = p.Hkv >> 1, rows_ = p.B * pairs_ * L * 16, R_ = fdiv_i(rows_ + G - 1, G), lo_ = c * R_, hi_ = min(rows_, lo_ + R_);
      const int q0 = lo_ < hi_ ? lo_ / (L * 16) : -1;
      cp_wait<0>();
      const int ep = *reinterpret_cast<const volatile int*>(sense_s);
      int* qcnt = p.ws_cnt + 16384 + 4096 * (ep & 1);
      int fin_old;   // the grid arrive: relaxed (no fence), so its reply is back by the time the release below returns
      asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(fin_old) : "l"(p.ws_cnt + 30024 + (ep & 1)) : "memory");
      bool rdy0 = false;
      int cb = -1, cn = 0;
      for (int k = 0; k <= nsegl; ++k) {
        const int bk = k < nsegl ? segl[3 * k] : -2;
        if (bk != cb) {
          if (cb >= 0) {
            const int qi = cb * pairs_ + (int)blockIdx.z;
            if (qi == q0) {
              int o;
              asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(o) : "l"(qcnt + qi), "r"(cn) : "memory");
              rdy0 = o + cn >= cum[cb + 1] - cum[cb];   // (all of the request's keys: seq + L - window start)
            } else {
              asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(qcnt + qi), "r"(cn) : "memory");
            }
          }
          cb = bk; cn = 0;
        }
        if (k < nsegl) cn += segl[3 * k + 2] - segl[3 * k + 1];
      }
      if (fin_old + 1 == G) {   // the grid's last arrival: the other parity's counters (high-water mark), the epoch
        p.ws_cnt[30024 + ((ep & 1) ^ 1)] = 0;
        const int hw = max(p.B * (p.Hkv >> 1), sense_s[-1]);   // (S.flag: copied with S.sense, waited above)
#pragma unroll 8
        for (int q = 0; q < hw; ++q) p.ws_cnt[16384 + 4096 * ((ep & 1) ^ 1) + q] = 0;
        p.ws_cnt[30027] = hw;
        p.ws_cnt[30026] = ep + 1;
      }
      for (int q = q0; q0 >= 0 && q <= (hi_ - 1) / (L * 16); ++q) {   // wait for the requests of this CTA's row slice
        if (q == q0 && rdy0) continue;
        const int bq = pairs_ == 1 ? q : fdiv_i(q, pairs_);
        const int need = cum[bq + 1] - cum[bq];
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(qcnt + q) : "memory");
          if (v >= need) break;
          SPIN_CHECK;
          __nanosleep(32);
        }
      }
    }
  } else {
     // (thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  if (tid == 0) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30024 + (ep & 1);   // (r18) this family's own grid counters
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    if constexpr (PRQ) {   // this CTA's merged keys per request (its reds were released by the acq_rel arrive above)
      int cb = -1, cn = 0;
      for (int k = 0; k <= nsegl; ++k) {
        const int bk = k < nsegl ? segl[3 * k] : -2;
        if (bk != cb) {
          if (cb >= 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p.ws_cnt + 16384 + 4096 * (ep & 1) + cb * (p.Hkv >> 1) + (int)blockIdx.z), "r"(cn) : "memory");
          cb = bk; cn = 0;
        }
        if (k < nsegl) cn += segl[3 * k + 2] - segl[3 * k + 1];
      }
    }
    
    if (old + 1 == G) {
      p.ws_cnt[30024 + ((ep & 1) ^ 1)] = 0;
      if constexpr (PRQ) {   // (r18) every counter an earlier launch can have left at the other parity: q < the high-water mark
        const int hw = max(p.B * (p.Hkv >> 1), sense_s[-1]);   // (S.flag: copied with S.sense, waited above)
#pragma unroll 2
        for (int q = 0; q < hw; ++q) p.ws_cnt[16384 + 4096 * ((ep & 1) ^ 1) + q] = 0;
        p.ws_cnt[30027] = hw;
      }
      p.ws_cnt[30026] = ep + 1;
      
    }
    if constexpr (PRQ) {   // wait for the requests of this CTA's row slice only
      const int rows_ = p.B * (p.Hkv >> 1) * L * 16, R_ = fdiv_i(rows_ + G - 1, G), lo_ = c * R_, hi_ = min(rows_, lo_ + R_);
      for (int q = lo_ / (L * 16); lo_ < hi_ && q <= (hi_ - 1) / (L * 16); ++q) {
        const int sq = __ldg(p.seq_lens + (p.Hkv == 2 ? q : fdiv_i(q, p.Hkv >> 1)));
        const int need = sq + L - (p.window ? max(0, sq + 1 - p.window) : 0);
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 16384 + 4096 * (ep & 1) + q) : "memory");
          if (v >= need) break;
          SPIN_CHECK;
          __nanosleep(32);
        }
      }
    } else if (old + 1 != G) {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else   if (tid == 0) {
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
    if constexpr (BFM) {
      sum_copies_bf<L>(p, bp, j, hh, part, act, y, lsum);
      // slot `part` holds dims 32(part >> 2) + 8k + 2(part & 3) + {0, 1}: back to 8 consecutive (8 lanes of one warp)
      float* sc = scr + (tid >> 3) * 64;
      const int d0 = 32 * (part >> 2) + 2 * (part & 3);
      __syncwarp();
#pragma unroll
      for (int k = 0; k < 4; ++k) *reinterpret_cast<float2*>(sc + d0 + 8 * k) = make_float2(y[2 * k], y[2 * k + 1]);
      __syncwarp();
      const float4 ya = *reinterpret_cast<const float4*>(sc + 8 * part), yb = *reinterpret_cast<const float4*>(sc + 8 * part + 4);
      y[0] = ya.x; y[1] = ya.y; y[2] = ya.z; y[3] = ya.w; y[4] = yb.x; y[5] = yb.y; y[6] = yb.z; y[7] = yb.w;
      __syncwarp();
    } else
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
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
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
    chunk = (chunk + 15) & -16;
    // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    // Not for clusters (an empty cluster CTA still runs the cluster epilogue: measured slower)
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      // of the ~20-instruction fdiv_i on the once-path (scout's census)
      chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    // splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
    // at least one tile, so all splits have keys and the cooperative finalize counts all of them)
    
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (an empty split only on the real length)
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
    seq = seq_ld;   // (miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {   // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30026);   // (r18) this family's own epoch (B1F keeps 30022)
      cp_async4(smem_u32(&S.flag), p.ws_cnt + 30027);    // (r18) high-water mark of B * pairs (S.flag: unused here)
      cp_commit();
    }
  }
  // the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  // the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  
  
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = L == 1;   // (compile time: no run-time branch in the main flow)
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {   // the first segment's stage barriers (segment skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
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
        constexpr int SEGKF = (L == 8) ? 600 : 400;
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
      constexpr int SEGKF = (L == 8) ? 600 : 400;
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
      if (mi != 0u && csf < cef) {   // the first segment's first STAGES tiles of page indices toward L2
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
  const int64_t T0 = S.cum[p.B];
  // every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge: ~7 us at q_len 8), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? 600 : 400;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  // (experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = c;
  int cs, ce;
  if constexpr (fpart) {   // (computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }   // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)
  
  int vc = c;
  
  
  if (!fpart) {   // virtual -> real key positions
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
  if (cs >= ce) {
    if constexpr (L == 8) {
      if (p.coop) {   // still part of the grid-wide finalize
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT, MODE>(p, &S.sense, reinterpret_cast<float*>(S.q8s), &S.seg[0][0], (cs < ce) ? S.nseg : 0, &S.cum[0]);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX, MODE>(p, &S.sense, reinterpret_cast<float*>(S.q8s), &S.seg[0][0], (cs < ce) ? S.nseg : 0, &S.cum[0]);
        }
      }
    }
    return;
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
  if (!fpart) __syncthreads();   // (warp 0 wrote the list before the barrier above)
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
      
      if (s0 < s1) {
        segment<L, FLAT, R, MODE>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            0, 0,
                            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      
    }
       // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT, MODE>(p, &S.sense, reinterpret_cast<float*>(S.q8s), &S.seg[0][0], (cs < ce) ? S.nseg : 0, &S.cum[0]);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX, MODE>(p, &S.sense, reinterpret_cast<float*>(S.q8s), &S.seg[0][0], (cs < ce) ? S.nseg : 0, &S.cum[0]);
    }
  }
}

}  // namespace

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool pdl) {
  Params p = p0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;   // the coop ONE / SPEC / SPEC-ONE instances
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode (1 plain split-KV, 2 clusters, 3 cooperative)
  static const KernFn kn[4] = {attn_kernel<L, false, 2>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {0, attn_kernel<L, false, 9>, 0, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13>, 0, attn_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    if constexpr (L == 8) {
      cudaFuncSetAttribute(attn_kernel<L, true, (1 << 17)>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
      cudaFuncSetAttribute(attn_kernel<L, true, (1 << 18)>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
      cudaFuncSetAttribute(attn_kernel<L, true, (1 << 17) | (1 << 18)>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    }
    if constexpr (L == 1) {
      cudaFuncSetAttribute(attn_kernel<L, true, (1 << 17) | (1 << 19)>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    }
    cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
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
  const bool cl = cs > 1;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
  if constexpr (L == 8) {   // BF16 merge partials (1 << 17), per-request finalize readiness (1 << 18)
    if (p.flat) {
      const bool bf = p.B <= VF_BFM_MAXB, pq = bf && p.B <= VF_PRQ_MAXB && p.B * (p.Hkv >> 1) <= 4096;
      kern = bf ? (pq ? (KernFn)attn_kernel<L, true, (1 << 17) | (1 << 18)> : (KernFn)attn_kernel<L, true, (1 << 17)>)
                : (pq ? (KernFn)attn_kernel<L, true, (1 << 18)> : kern);
    }
  }
  if constexpr (L == 1) {   // (r12) flat q_len 1 with one workspace copy: BF16 merge partials / gate row early
    if (p.flat && p.nc == 1) {
      switch (R12_VAR & 3) {
      case 3: kern = (KernFn)attn_kernel<L, true, (1 << 17) | (1 << 19)>; break;
        default: break;
      }
    }
  }
  if (!p.flat && !cl) {
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  // one request, page size 1: the speculative-length builds (; the kernel verifies and falls back)
  if (!p.flat && !cl && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (q.coop && !p.flat && !cl) {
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
  if (cl || pdl) {
    // cluster dims and / or programmatic stream serialization (PDL: this grid may start while the preceding
    // kernel finishes; the kernel waits with griddepcontrol.wait before reading qkv)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = sm;   // (one cluster CTA per SM)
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

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma) {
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
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;   // larger caches: 64-bit offsets
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  p.coop = (int)((tma >> 1) & 1);
  const bool pdl = ((tma >> 16) & 1);   // programmatic dependent launch (off by default)
  if (L == 1) launch<1>(p, grid, stream, (int)cs, pdl);
  else launch<8>(p, grid, stream, (int)cs, pdl);
}
"""


CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma);
"""


_MOD = None
_INV_FREQ = {}
_WS = {}
_NUM_SMS = {}


def _cached(cache, key, make):
    """Memoized builder for device properties and small derived tensors."""
    value = cache.get(key)
    if value is None:
        value = make()
        cache[key] = value
    return value


# Per-shape launch overrides measured on the judge's H200:
# (batch, q_len, sliding, kv pairs) -> plan fields.
_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}



def _build(tag="", flags=()):
    # Fixed build: sm_90a only.
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name=f"okc_attn_v298{tag}_r18fx8b_90a",
        cpp_sources=CPP_SRC,
        cuda_sources=CUDA_SRC,
        functions=["run"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                           "--expt-relaxed-constexpr", *flags],
        verbose=False,
    )


def _module():
    global _MOD
    if _MOD is None:
        _MOD = _build()
    return _MOD


def _inv_freq(theta, device, n_pairs=HEAD_DIM // 2):
    """RoPE inverse frequencies, 1 / theta^(2i / head_dim), one per pair."""

    def make():
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs)))
        else:
            t = torch.zeros(n_pairs, device=device)
        return t.float().contiguous()

    return _cached(_INV_FREQ, (float(theta), str(device), n_pairs), make)


def _workspace(n_rows, device):
    """Persistent FP32 accumulators (zero between calls: the last CTA resets them)."""
    key = str(device)
    ws = _WS.get(key)
    if ws is None or ws[0].numel() < n_rows * HEAD_DIM:
        n = max(n_rows, WORKSPACE_MIN_ROWS)
        ws = (torch.zeros(n * HEAD_DIM, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.int32, device=device))
        _WS[key] = ws
    return ws


def _num_sms(device):
    return _cached(_NUM_SMS, str(device), lambda: torch.cuda.get_device_properties(device).multi_processor_count)


def _splits(tiles, quota):
    """Splits per (request, KV pair): at least 1, at most one per tile."""
    return max(1, min(tiles, quota))


def _copies(n, cap):
    """Workspace copies: at least 1, at most cap."""
    return max(1, min(n, cap))


def _headroom(target):
    """The per-request grids run slightly below the CTA target."""
    return (target * PLAN_HEADROOM_NUM) // PLAN_HEADROOM_DEN


def _plan(B, pairs, L, window, max_pages, P, device):
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    sms = _num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= MAX_BATCH:
        # Full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair.
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + TILE_KEYS - 1) // TILE_KEYS)
    reqs = B * pairs
    if not window:
        # One long request: plain split-KV over 2 CTAs per SM (clusters slower here).
        if L == 8:
            n = _splits(tiles, _headroom(target) // reqs)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 8))
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 4), coop=0)
    if L == 1 and reqs < 24:
        # Few requests, sliding: plain split-KV with one tile per CTA and a single workspace copy.
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16:
        # q_len 8, few requests: plain split-KV with one tile per CTA and the cooperative finalize
        # (every CTA normalizes a slice of the rows) beats clusters.
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if L == 8 and reqs >= 16:
        # q_len 8, many requests: plain split-KV with about one CTA per SM, plus the cooperative finalize.
        n = _splits(tiles, (target if reqs >= 24 else sms) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        # Many requests: clusters no longer fit one CTA per SM, so plain split-KV spreads evenly.
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    # Sliding window: one cluster per (request, KV pair); keep the grid small enough that all
    # clusters are resident at once.
    cs = 16
    limit = 2 * sms if L == 1 else sms
    if L == 8 and target == sms:
        limit = (sms * 15) // 16   # one CTA per SM: clusters of 8 fit 15 per 132 SMs, so stay below
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 4))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=_copies(ncl, 4))


def _launch(data, dbg=None, _mod=None, pdl=None, **override):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = _plan(B, pairs, L, window, page_table.shape[1], P, device)
    tuned = _TUNED.get((B, L, bool(window), pairs))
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
                plan["nc"] = _copies(plan["ncl"], 4)
        elif "n_splits" in override and "nc" not in override:
            plan["nc"] = 1 if plan["flat"] else _copies(plan["n_splits"], 4)
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    # Cooperative finalize (all CTAs resident): only for the long single-request grids, whose last-CTA
    # finalize reads and zeroes tens of KB from one SM; the short sliding grids finalize faster in one CTA.
    if flat:   # grid-wide finalize after all segments (the kernel re-checks residency)
        coop = int(plan.get("coop", int(L == 8 and
                                        n_splits * pairs <= 2 * _num_sms(device))))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
                            int(n_splits * B * pairs <= 2 * _num_sms(device))))
    use_pdl = bool(pdl)
    # tma packs the kernel-mode bitfield: bit 1 = cooperative finalize, bit 16 = PDL.
    tma = int(plan.get("tma", 0)) | (coop << COOP_BIT) | (int(use_pdl) << PDL_BIT)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = _workspace(B * pairs * nc * L * Q_HEADS_PER_PAIR, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    (_mod or _module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, tma)
    return out


def _supported(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == HEAD_DIM and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in SUPPORTED_Q_LENS and cfg["batch"] <= MAX_BATCH and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= MAX_REQUEST_PAIRS)


def _rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _rope(x, pos, theta):
    d = x.shape[-1]
    inv_freq = _inv_freq(theta, x.device, d // 2)
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _fallback(data):
    """Plain PyTorch path for shapes the CUDA kernel does not cover (other q_len / head layouts)."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    q = _rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = _rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = _rope(q, pos, cfg["rope_theta"]), _rope(k, pos, cfg["rope_theta"])
    q = q.to(torch.bfloat16)
    table = data["page_table"].long()
    slots = data["cache_loc"].view(batch, length)
    k_cache = data["k_cache"].view(-1, hkv, d)
    v_cache = data["v_cache"].view(-1, hkv, d)
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    # The new K/V land in the cache, exactly as the CUDA path writes them.
    k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
    v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
    t = torch.arange(table.shape[1] * page, device=q.device)
    out = torch.empty((batch, length, hq, d), dtype=torch.bfloat16, device=q.device)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = k_cache[rows].float() * k_scale
        vals = v_cache[rows].float() * v_scale
        visible = t[None, :] <= pos[b][:, None]
        if cfg["window"]:
            visible &= t[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(length, hkv, hq // hkv, d).float(), keys) * cfg["sm_scale"]
        att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
    out = _rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


def _fits(data):
    """Sizes the CUDA path's 32-bit indexing covers (caches of any size are fine: 64-bit offsets past 4 GB)."""
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (data["qkv"].numel() < INDEX_LIMIT and data["page_table"].numel() < INDEX_LIMIT
            and out_elems < INDEX_LIMIT)


def _vj_kernel_fn(data: Inputs) -> torch.Tensor:
    if not _supported(data["config"]) or not _fits(data):
        return _fallback(data)
    return _launch(data)


# ---------------------------------------------------------------------------------------------------------------------
# Cluster-local q_len-8 sliding-window kernel (this submission): one 16-CTA cluster per (request, KV head), two
# warpgroups per CTA each on its own <= 65-key tile of the window, FP8 QK^T and P.V wgmmas, FP32 partials pushed with
# st.async into the owning CTA's shared memory (each CTA owns 4 of the head's 64 query rows) and finalized there. No
# global atomics, no grid barrier, no workspace. Device helpers adapted from vjeux (see the header).
K6_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#ifndef K6_NTH
#define K6_NTH 512   // threads per CTA: 2 tile warpgroups + 2 prologue helper warpgroups
#endif

namespace {
typedef __nv_bfloat16 bf16;

// ---- helpers adapted from vjeux/okc-2026 (Apache-2.0) ----
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void wgsync(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory"); }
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
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// K-major operand with 128-byte rows, 128B swizzle (8-row atoms of 1024 bytes)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_rs72(float* d, float* e, const uint32_t* a, uint64_t desc) {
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
// D[64x72] (+)= A[64x32] (e4m3, shared memory) * B[72x32]^T (e4m3, shared memory)
__device__ __forceinline__ void wgmma_ss72(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "%36, %37, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(scale_d));
}

// ---- cluster / DSMEM ----
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t a, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

constexpr int L = 8;            // q_len (verify block)
constexpr int TR = 80;          // rows of a K / V tile (72 key slots + 8 zero rows for the 16-key V transpose blocks)
constexpr int ROWB = 128;       // tile row stride: this KV head's 64 bytes in 16-byte chunks c ^ (row & 7), c < 4
constexpr int TILEB = TR * ROWB;
constexpr int VTB = 4608;       // one V^T buffer: 72 rows (64 dims + 8 rows of ones) x 64 keys, 64B swizzle
constexpr int SLOTF = 260;      // one merge slice: 4 rows x 64 floats + 4 row sums (1040 bytes)
constexpr int SBR = 72;         // row stride (floats) of a warpgroup's partial in shared memory (bank spread)
constexpr int SBW = 64 * SBR + 64;   // one warpgroup's partial: 64 rows, then the 64 row sums

struct P6 {
  const bf16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  bf16* out;
  long long* dbg;
  int B, Hq, Hkv, P, max_pages, window, rope, ld_qkv, lp, lrb, off32, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
};

struct Sm6 {
  uint8_t k[2][TILEB];          // per warpgroup: its K tile (128B swizzle, the QK^T B operand)
  uint8_t v[2][TILEB];          // per warpgroup: its V tile
  uint8_t vt[2][2][VTB];        // per warpgroup: V^T of keys 0..63 and of keys 64..95 (the PV B operand)
  uint8_t q8s[4096];            // e4m3 queries of this KV head: 64 rows (token j * 8 + head) x 64 dims, 64B swizzle
  float sb[2 * SBW];            // both warpgroups' rescaled partials, [row][dim] (row stride SBR), then the row sums
  float rb[16 * SLOTF];         // received slices of this CTA's 4 rows, one per sender
  alignas(16) bf16 qst[64 * 64];     // raw q rows
  alignas(16) bf16 kvst[16 * 64];    // raw new k rows (8) then v rows (8) of this KV head
  alignas(16) bf16 gst[4 * 64];      // gate rows of this CTA's 4 output rows
  alignas(16) uint8_t kn[L * 64];    // the block's new keys / values, e4m3
  alignas(16) uint8_t vn[L * 64];
  float cs[L * 32];
  float sn[L * 32];
  alignas(16) float ifreq[32];
  float scl[4];
  long long cloc[L];
  int idx[2][TR];
  uint64_t mbar;
};

// NTH threads: warpgroups 0 and 1 run the two tiles; every warp issues a share of the cold copies (a warp keeps only a
// few gathers in flight, so more issuing warps land the tiles sooner) and of the prologue math and the merge pushes.
// DBG (development builds): clock64 stamps of thread 0.
template <int CS, int NTH, bool SPEC, bool DBG>
__global__ void __launch_bounds__(NTH, 1) k6v(const __grid_constant__ P6 p) {
  static_assert(CS == 16, "4 output rows per CTA");
  static_assert(NTH % 128 == 0 && NTH >= 256, "whole warpgroups, two tiles");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Sm6& S = *reinterpret_cast<Sm6*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wg = warp >> 2, w4 = warp & 3, tw = tid & 127;
  const int g = lane >> 2, tig = lane & 3;
  const int rank = blockIdx.x;   // cluster dims (CS, 1, 1) and gridDim.x == CS
  const int h = blockIdx.y, b = blockIdx.z;
  long long* dbg = DBG ? p.dbg + (long long)(blockIdx.x + CS * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 : nullptr;
  if (DBG && tid == 0) { dbg[0] = gtimer(); dbg[8] = clock64(); }

  if (tid == 0) {   // the merge barrier: one local arrival (now) + every slice's bytes
    mbar_init_n(&S.mbar, 1);
    mbar_fence_init();
    mbar_expect_tx(&S.mbar, CS * SLOTF * 4);
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");   // peers wait on it before pushing

  // ---- 1. page indices of both tiles (speculated length for one request with page size 1, whose page_table is
  // seq + L wide: checked against the real length before any K / V address is formed); raw q rows of this KV head,
  // its new k / v rows, the gate rows of this CTA's output rows, constants ----
  const int seq_ld = __ldg(p.seq_lens + b);
  const int* pt_row = p.page_table + (long long)b * p.max_pages;
  auto ranges = [&](int sq, int& lo_, int& C_) {
    lo_ = p.window ? max(0, sq + 1 - p.window) : 0;
    C_ = (sq + L - lo_ + 2 * CS - 1) / (2 * CS);   // keys per warpgroup (<= 65: the host checks)
  };
  int seq = SPEC ? p.max_pages - L : seq_ld;
  int lo, C;
  auto issue_idx = [&]() {
    ranges(seq, lo, C);
    if (tid < 2 * TR) {
      const int w = tid >= TR, r = tid - TR * w, pos = lo + (2 * rank + w) * C + r;
      if (r < C && pos < seq) cp_async4(smem_u32(&S.idx[w][r]), pt_row + (pos >> p.lp));
    }
    cp_commit();
  };
  issue_idx();
  {
    const long long tok0 = (long long)b * L;
    for (int e = tid; e < 690; e += NTH) {   // 512 q chunks, 128 new k / v chunks, 32 gate chunks, constants
      if (e < 512) {
        const int rr = e >> 3, ch = e & 7, j = rr >> 3, gg = rr & 7;
        cp_async16(smem_u32(&S.qst[rr * 64 + ch * 8]), p.qkv + (tok0 + j) * p.ld_qkv + (8 * h + gg) * 64 + ch * 8);
      } else if (e < 640) {
        const int f = e - 512, rr = f >> 3, ch = f & 7, kind = rr >> 3, jj = rr & 7;
        const int col = (kind ? p.Hq + p.Hkv : p.Hq) * 64 + h * 64 + ch * 8;
        cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (tok0 + jj) * p.ld_qkv + col);
      } else if (e < 672) {
        const int f = e - 640, i = f >> 3, ch = f & 7, row = 4 * rank + i, j = row >> 3, gg = row & 7;
        cp_async16(smem_u32(&S.gst[i * 64 + ch * 8]),
                   p.qkv + (tok0 + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (8 * h + gg) * 64 + ch * 8);
      } else if (e < 680) {
        cp_async16(smem_u32(&S.ifreq[(e - 672) * 4]), p.inv_freq + (e - 672) * 4);
      } else if (e == 680) {
        cp_async4(smem_u32(&S.scl[0]), p.k_scale);
      } else if (e == 681) {
        cp_async4(smem_u32(&S.scl[1]), p.v_scale);
      } else {
        cp_async8(smem_u32(&S.cloc[e - 682]), p.cache_loc + tok0 + (e - 682));
      }
    }
    cp_commit();
  }
  cp_wait<1>();
  __syncthreads();
  if (SPEC && seq != seq_ld) {   // speculation missed: the real length's page indices (nothing global written yet)
    seq = seq_ld;
    issue_idx();
    cp_wait<0>();
    __syncthreads();
  }
  if (DBG && tid == 0) dbg[9] = clock64();

  // ---- 2. both tiles' K / V rows: 2 x 80 rows x (4 K + 4 V) 16-byte chunks, zeros past each warpgroup's keys, the
  // block's new rows left for the patch below; every thread a share ----
  for (int e = tid; e < 2 * TR * 8; e += NTH) {
    const int w = e >= TR * 8, f = e - TR * 8 * w, r = f >> 3, c = f & 7, cc = c & 3;
    const int start = lo + (2 * rank + w) * C;
    const int endk = min(start + C, seq + L), cend = min(endk, seq);
    const int pos = start + r;
    const uint32_t dst = smem_u32((c < 4 ? S.k[w] : S.v[w]) + r * ROWB + ((cc ^ (r & 7)) << 4));
    const uint8_t* base = c < 4 ? p.k_cache : p.v_cache;
    if (r < C && pos < cend) {
      const int pg = S.idx[w][r];
      if (p.off32) {
        const uint32_t off = ((((uint32_t)pg << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(h * 64 + cc * 16);
        cp_async16(dst, base + off);
      } else {
        const long long row = ((long long)pg << p.lp) + (pos & (p.P - 1));
        cp_async16(dst, base + row * p.row_bytes + h * 64 + cc * 16);
      }
    } else if (r >= C || pos >= endk) {
      cp_async16_zero(dst, base);
    }
  }
  cp_commit();
  if (DBG && tid == 0) dbg[2] = clock64();
  cp_wait<1>();   // the q / new-row / constant group
  __syncthreads();
  if (DBG && tid == 0) dbg[3] = clock64();

  // ---- 3. RoPE table, V^T constant rows (ones for the row sums; keys 64..95 zero except the transposed 16) ----
  const float kscale = S.scl[0], vscale = S.scl[1];
  for (int e = tid; e < 256 + 640; e += NTH) {
    if (e < 256) {
      if (p.rope) {
        const int j = e >> 5, i = e & 31;
        const float ang = (float)(seq + j) * S.ifreq[i];   // fp32 angle, as the reference builds it
        const float kq = rintf(ang * 0.15915493667125702f);   // Cody-Waite reduction mod 2 pi (vjeux)
        float rr = fmaf(-kq, 6.25f, ang);
        rr = fmaf(-kq, 0.03318530693650246f, rr);
        rr = fmaf(-kq, 2.430837753308879e-10f, rr);
        float sv, cv;
        __sincosf(rr, &sv, &cv);
        S.cs[e] = cv;
        S.sn[e] = sv;
      }
    } else {
      const int f0 = e - 256, w = f0 >= 320, f = f0 - 320 * w;
      const uint4 ones = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
      if (f < 32) reinterpret_cast<uint4*>(S.vt[w][0] + 4096)[f] = ones;
      else if (f < 64) reinterpret_cast<uint4*>(S.vt[w][1] + 4096)[f - 32] = ones;
      else reinterpret_cast<uint4*>(S.vt[w][1])[f - 64] = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();
  if (DBG && tid == 0) dbg[4] = clock64();

  // ---- 4. queries -> e4m3 (threads 0..255); the block's new keys / values (threads 256..383, or 0..127 after the
  // queries with 256 threads) ----
  auto qrow = [&](int t) {   // 64 rows, four threads per row (16 dims each): unit RMS (the qk scale goes into the
                             // scores), RoPE, e4m3
    const int rr = t >> 2, q4 = t & 3, j = rr >> 3;
    const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst[rr * 64 + q4 * 16]);
    const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst[rr * 64 + q4 * 16 + 8]);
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
    *reinterpret_cast<uint4*>(S.q8s + rr * 64 + ((q4 ^ ((rr >> 1) & 3)) << 4)) =
        make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                   e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
  };
  auto kvrow = [&](int t) {   // new keys (rmsnorm, RoPE) / values of this KV head -> e4m3; this CTA's ones to the cache
    const int rr = t >> 3, part = t & 7, kind = rr >> 3, jj = rr & 7;
    const uint4 kvv = *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + part * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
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
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float sc;
    if (kind == 0) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = part * 4 + e;
          const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      sc = __fdividef(1.f, kscale);   // (exact for the power-of-two scales)
    } else {
      sc = __fdividef(1.f, vscale);
    }
    const uint32_t w0 = e4m3x4f(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
    const uint32_t w1 = e4m3x4f(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
    *reinterpret_cast<uint2*>((kind == 0 ? S.kn : S.vn) + jj * 64 + part * 8) = make_uint2(w0, w1);
    const int pos = seq + jj;
    const int c0 = lo + 2 * rank * C, c1 = min(c0 + 2 * C, seq + L);   // this CTA's keys
    if (pos >= c0 && pos < c1) {
      const long long row = S.cloc[jj];
      uint8_t* g8 = (kind == 0 ? p.k_cache : p.v_cache) + row * p.row_bytes + h * 64 + part * 8;
      *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
    }
  };
  if (tid < 256) qrow(tid);
  if constexpr (NTH >= 384) {
    if (tid >= 256 && tid < 384) kvrow(tid - 256);
  } else {
    if (tid < 128) kvrow(tid);
  }
  fence_proxy_async();   // q8s (st.shared) is read by the QK^T wgmma
  if (DBG && tid == 0) dbg[5] = clock64();
  cp_wait<0>();          // this thread's K / V copies
  fence_proxy_async();   // (cp.async writes are generic-proxy; the wgmmas read the tiles)
  __syncthreads();
  if (DBG && tid == 0) dbg[10] = clock64();
  seq = seq_ld;
  const int start = lo + (2 * rank + wg) * C;
  const int endk = min(start + C, seq + L);   // this warpgroup's keys [start, endk): cached below seq, new from seq on
  if (wg < 2) {   // the block's new rows of this warpgroup's keys into its tile
    const int nlo = max(start, seq), n = endk - nlo;
    for (int e = tw; e < n * 8; e += 128) {
      const int pos = nlo + (e >> 3), c = e & 7, cc = c & 3, r = pos - start, jn = pos - seq;
      *reinterpret_cast<uint4*>((c < 4 ? S.k[wg] : S.v[wg]) + r * ROWB + ((cc ^ (r & 7)) << 4)) =
          *reinterpret_cast<const uint4*>((c < 4 ? S.kn : S.vn) + jn * 64 + cc * 16);
    }
    if (n > 0) {
      fence_proxy_async();
      wgsync(wg);
    }
  }
  if (DBG && tid == 0) dbg[11] = clock64();

  // ---- 5. tile (warpgroups 0 and 1): QK^T, mask, softmax, P.V ----
  float o[32], lacc[4];
  float cr0 = 0.f, cr1 = 0.f;
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) lacc[e] = 0.f;
  const float ssc = p.scale_log2 * kscale;   // raw e4m3 score -> log2 units
  if (wg < 2) {
  {
    float s[36];
#pragma unroll
    for (int e = 0; e < 36; ++e) s[e] = 0.f;
    const uint64_t qd = desc_sw64(smem_u32(S.q8s)), kd = desc_sw128(smem_u32(S.k[wg]));
    wgmma_fence();
    wgmma_ss72(s, qd, kd, 0);
    wgmma_ss72(s, qd + 2, kd + 2, 1);
    wgmma_commit();
    {   // meanwhile: V -> V^T (e4m3, keys in P-register order: k = 4q + 2h + b for key = 8h + 2q + b in each 16-key
        // block), two ldmatrix.trans + byte permutes + stmatrix per 16-key block (vjeux's transpose, one KV head)
      const int vw = lane >> 2;
      const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
      const int vkey = 16 * w4 + 8 * ((lane >> 3) & 1) + (lane & 7);
      const uint32_t vld = vkey * ROWB + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4);
      const int stj = lane & 7, stm = lane >> 3;
      const uint32_t vst = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((w4 ^ (stj & 3)) << 4);
      const uint32_t vsrc = smem_u32(S.v[wg]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld ^ 32u) : vld), r0, r1, r2, r3);
        stsm_x4(smem_u32(S.vt[wg][0]) + vst + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                prmt(r2, r3, vsel1));
      }
      if (w4 < 2) {   // keys 64..79 (block 0 of the second buffer): dims half u = w4 by warps 0 and 1
        const int u = w4;
        const uint32_t vld0 = (8 * ((lane >> 3) & 1) + (lane & 7)) * ROWB + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4);
        const uint32_t vst0 = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((stj & 3) << 4);
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + 64 * ROWB + (u ? (vld0 ^ 32u) : vld0), r0, r1, r2, r3);
        stsm_x4(smem_u32(S.vt[wg][1]) + vst0 + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                prmt(r2, r3, vsel1));
      }
      fence_proxy_async();   // V^T (st.shared) is read by the PV wgmma
    }
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 36; ++e) reg_fence(s[e]);
    if (DBG && tid == 0) dbg[12] = clock64();
    // mask: token j sees keys (seq + j - window, seq + j], within this warpgroup's [start, endk). Interior tiles (every
    // key visible to every token: past the last token's window start, before the first token's position) mask only
    // the columns past the warpgroup's C keys
    const bool interior = (!p.window || start >= seq + (L - 1) - p.window + 1) && start + C - 1 <= seq && endk == start + C;
    if (interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (64 + 2 * tig + e >= C) s[32 + 2 * hf + e] = -INFINITY;
    } else
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int pj = seq + 2 * w4 + hf;
      const int vlo = (p.window ? max(start, pj - p.window + 1) : start) - start;
      const int vhi = min(endk - 1, pj) - start;
#pragma unroll
      for (int t = 0; t < 9; ++t)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int col = 8 * t + 2 * tig + e;
          if (col < vlo || col > vhi) s[4 * t + 2 * hf + e] = -INFINITY;
        }
    }
    float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
    for (int t = 0; t < 9; ++t) {
      mlo = fmaxf(mlo, fmaxf(s[4 * t], s[4 * t + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * t + 2], s[4 * t + 3]));
    }
    mlo = quad_max(mlo) * ssc;
    mhi = quad_max(mhi) * ssc;
    cr0 = (mlo == -INFINITY) ? 0.f : mlo;
    cr1 = (mhi == -INFINITY) ? 0.f : mhi;
    uint32_t pa[3][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const float* sv = s + 16 * kk;
      pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -cr0)), ex2(fmaf(sv[1], ssc, -cr0)), ex2(fmaf(sv[4], ssc, -cr0)), ex2(fmaf(sv[5], ssc, -cr0)));
      pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -cr1)), ex2(fmaf(sv[3], ssc, -cr1)), ex2(fmaf(sv[6], ssc, -cr1)), ex2(fmaf(sv[7], ssc, -cr1)));
      pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -cr0)), ex2(fmaf(sv[9], ssc, -cr0)), ex2(fmaf(sv[12], ssc, -cr0)), ex2(fmaf(sv[13], ssc, -cr0)));
      pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -cr1)), ex2(fmaf(sv[11], ssc, -cr1)), ex2(fmaf(sv[14], ssc, -cr1)), ex2(fmaf(sv[15], ssc, -cr1)));
    }
    // keys 64.. : C <= 65 keys per warpgroup (the host checks), so only column 64 (lane tig 0, element 0) can be live
    pa[2][0] = e4m3x4f(ex2(fmaf(s[32], ssc, -cr0)), 0.f, 0.f, 0.f);
    pa[2][1] = e4m3x4f(ex2(fmaf(s[34], ssc, -cr1)), 0.f, 0.f, 0.f);
    pa[2][2] = 0u;
    pa[2][3] = 0u;
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    if (DBG && tid == 0) dbg[6] = clock64();
    wgsync(wg);   // every warp's V^T written (and fenced)
    const uint64_t vda = desc_sw64(smem_u32(S.vt[wg][0])), vdb = desc_sw64(smem_u32(S.vt[wg][1]));
    wgmma_fence();
    wgmma_rs72(o, lacc, pa[0], vda);
    wgmma_rs72(o, lacc, pa[1], vda + 2);
    wgmma_rs72(o, lacc, pa[2], vdb);
    wgmma_commit();
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  }
  if (DBG && tid == 0) dbg[13] = clock64();

  // ---- 6. merge: rescale to 2^0; both warpgroups' partials to shared memory; every thread pushes 16-byte chunks of
  // their sum to the owning CTAs (st.async, one 1040-byte slice per sender and owner: each warp 512 contiguous bytes
  // to one owner); owners wait for all CS slices on their own mbarrier, then finalize their 4 rows ----
  if (wg < 2) {
    const float f0 = ex2(fminf(cr0, 126.f)), f1 = ex2(fminf(cr1, 126.f));
    const int r0 = 16 * w4 + g;   // rows r0 (token 2 w4) and r0 + 8 (token 2 w4 + 1), head g
    float* sw = &S.sb[wg * SBW];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float f = hf ? f1 : f0;
      float* row = sw + (r0 + 8 * hf) * SBR;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        *reinterpret_cast<float2*>(row + 8 * t + 2 * tig) = make_float2(o[4 * t + 2 * hf] * f, o[4 * t + 2 * hf + 1] * f);
    }
    if (tig == 0) { sw[64 * SBR + r0] = lacc[0] * f0; sw[64 * SBR + r0 + 8] = lacc[2] * f1; }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");   // every peer's merge barrier is initialized
  {
    const uint32_t bar_l = smem_u32(&S.mbar);
    for (int e = tid; e < 1024 + 16; e += NTH) {
      const bool isl = e >= 1024;
      const int q = isl ? e - 1024 : e >> 6, c = e & 63;
      const int at = isl ? 64 * SBR + 4 * q : (4 * q + (c >> 4)) * SBR + (c & 15) * 4;
      const int to = isl ? 256 : c * 4;   // offset in the owner's slice
      const float4 a = *reinterpret_cast<const float4*>(&S.sb[at]);
      const float4 a1 = *reinterpret_cast<const float4*>(&S.sb[SBW + at]);
      const float4 v = make_float4(a.x + a1.x, a.y + a1.y, a.z + a1.z, a.w + a1.w);
      st_async_v4(mapa(smem_u32(&S.rb[rank * SLOTF + to]), q), v, mapa(bar_l, q));
    }
  }
  if (DBG && tid == 0) dbg[14] = clock64();
  if (tid < 64) {   // this CTA's rows 4 rank + (tid >> 4): 16 threads per row, 4 dims each
    mbar_wait(&S.mbar, 0);
    if (DBG && tid == 0) dbg[15] = clock64();
    const int ri = tid >> 4, d4 = (tid & 15) * 4;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float l = 0.f;
#pragma unroll
    for (int s = 0; s < CS; ++s) {
      const float4 v = *reinterpret_cast<const float4*>(&S.rb[s * SLOTF + ri * 64 + d4]);
      a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
      l += S.rb[s * SLOTF + 256 + ri];
    }
    const float inv = l > 0.f ? __fdividef(vscale, l) : 0.f;
    float y[4] = {a.x * inv, a.y * inv, a.z * inv, a.w * inv};
    float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[ri * 64 + d4]);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    const float2 ga = __bfloat1622float2(g2[0]), gb = __bfloat1622float2(g2[1]);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(y[0] * rn * sigm(ga.x), y[1] * rn * sigm(ga.y));
    __nv_bfloat162 o1 = __floats2bfloat162_rn(y[2] * rn * sigm(gb.x), y[3] * rn * sigm(gb.y));
    const int row = 4 * rank + ri, j = row >> 3, gg = row & 7;
    uint2 ov;
    ov.x = *reinterpret_cast<uint32_t*>(&o0);
    ov.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + ((long long)b * L + j) * (p.Hq * 64) + (8 * h + gg) * 64 + d4) = ov;
  }
  if (DBG && tid == 0) { dbg[7] = clock64(); dbg[1] = gtimer(); }
}

template <int CS, int NTH, bool SPEC, bool DBG>
void launch_t(const P6& p, cudaStream_t stream) {
  auto kern = k6v<CS, NTH, SPEC, DBG>;
  const int sm = (int)sizeof(Sm6) + 1024;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CS, (unsigned)p.Hkv, (unsigned)p.B);
  cfg.blockDim = dim3(NTH, 1, 1);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, p);   // (a cluster that cannot be scheduled fails here, at once)
  TORCH_CHECK(err == cudaSuccess, "cluster kernel launch: ", cudaGetErrorString(err));
}

}  // namespace

template <bool SPEC, bool DBG>
static void dispatch(const P6& p, int64_t mode, cudaStream_t st) {
  launch_t<16, K6_NTH, SPEC, DBG>(p, st);
}

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, double scale_log2, int64_t mode, std::optional<torch::Tensor> dbg) {
  P6 p;
  p.qkv = reinterpret_cast<const bf16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  p.scale_log2 = (float)scale_log2;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const bool spec = B == 1 && P == 1 && p.max_pages >= 8;   // page_table is seq + q_len wide for one request
  const bool dbgon = p.dbg != nullptr;
#ifdef K6_DEV
  if (dbgon) {
    if (spec) dispatch<true, true>(p, mode, st); else dispatch<false, true>(p, mode, st);
    return;
  }
#endif
  if (spec) dispatch<true, false>(p, mode, st); else dispatch<false, false>(p, mode, st);
}
"""

K6_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, double scale_log2, int64_t mode, std::optional<torch::Tensor> dbg);
"""

K6_MAX_BATCH = 3   # measured faster than the fused kernel up to this many requests (more: several cluster waves)
K6_CLUSTER = 16
_K6 = []


def _k6_module():
    if not _K6:
        from torch.utils.cpp_extension import load_inline
        _K6.append(load_inline(name="okc_att6_cl16_r1", cpp_sources=K6_CPP_SRC, cuda_sources=K6_CUDA_SRC, functions=["run"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                               verbose=False))
    return _K6[0]


def _k6_covers(cfg):
    P = cfg["page_size"]
    return (cfg["q_len"] == 8 and cfg["window"] > 0 and cfg["rope_theta"] and cfg["window"] + 7 <= 2 * K6_CLUSTER * 65
            and cfg["head_dim"] == HEAD_DIM and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and P > 0
            and (P & (P - 1)) == 0 and 1 <= cfg["batch"] <= K6_MAX_BATCH
            and cfg["batch"] * cfg["num_kv_heads"] <= 6)   # (all 16-CTA clusters co-resident: one wave)


def _k6_forward(data):
    cfg = data["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    out = torch.empty((B, L, hq * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    _k6_module().run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
                     data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], qkv.device), out, B, hq, hkv,
                     cfg["page_size"], cfg["window"], 1, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, 0, None)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# K9 (this submission): batched q_len-8 sliding windows. One 2-CTA cluster per (request, KV head) (or two of them, plan
# 21, when they fit one wave); the head's 64-key tiles are dealt round robin over the clusters' consumer warpgroups
# (four per CTA), each with its own online softmax; one producer warpgroup per CTA issues every tile's page-indexed
# K / V gathers into per-tile buffers; FP8 QK^T and P.V wgmmas; FP32 partials summed over the warpgroups in shared
# memory and reduce-scattered over the cluster with st.async (each CTA owns 32 of the head's 64 query rows); with two
# clusters the first hands its row sums to the second through global memory (release / acquire flag). No atomics, no
# grid barrier. Device helpers adapted from vjeux (see the header).
K9_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>


namespace {
typedef __nv_bfloat16 bf16;

// ---- helpers adapted from vjeux/okc-2026 (Apache-2.0) ----
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" ::"r"(dst), "l"(src));
}
// (the same with the L2 prefetch-size hint: the miss fetches the whole 128-byte line, whose other half is the other KV
// head's row, read by the peer cluster of the same request)
__device__ __forceinline__ void cp_async16_l2(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// the mbarrier receives one arrival when all of this thread's earlier cp.async copies have landed (vjeux)
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void wgsync(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory"); }
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// 2^x on the FMA pipe (Cody-Waite split + degree-3 minimax on [-0.5, 0.5], rel. error 7.5e-5; the exponent goes in
// by an integer add), for a share of the softmax exponentials, whose results are rounded to e4m3 (P of the FP8 P.V):
// the MUFU unit is then not the only exp2 pipe. x >= -125 after the clamp (masked -inf scores -> ~2^-125 -> e4m3 0).
__device__ __forceinline__ float ex2p(float x) {
  x = fmaxf(x, -125.f);
  const float t = x + 12582912.f;             // 1.5 * 2^23: round to the nearest integer j in t's low mantissa bits
  const float f = x - (t - 12582912.f);       // [-0.5, 0.5]
  float p = fmaf(0.0551709538f, f, 0.242610527f);
  p = fmaf(p, f, 0.693261033f);
  p = fmaf(p, f, 0.999928113f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// K-major operand with 128-byte rows, 128B swizzle (8-row atoms of 1024 bytes)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_rs72(float* d, float* e, const uint32_t* a, uint64_t desc) {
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
// D[64x72] (+)= A[64x32] (e4m3, shared memory) * B[72x32]^T (e4m3, shared memory)
__device__ __forceinline__ void wgmma_ss72(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "%36, %37, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(scale_d));
}

// ---- cluster / DSMEM ----
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t a, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
// TMA bulk store global[dst ..] = shared[src ..], then wait until the writes are performed and order them before
// later generic-proxy accesses (the release flag)
__device__ __forceinline__ void bulk_store_wait(void* dst, const void* src, int bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
               "cp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;\nfence.proxy.async.global;\n"
               ::"l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
}
__device__ __forceinline__ long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}


__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void csync(int nthreads) { asm volatile("bar.sync 1, %0;\n" ::"r"(nthreads) : "memory"); }

constexpr int L = 8;            // q_len (verify block)
constexpr int TK = 64;          // keys per tile; the window's last tile takes up to 8 more (QK^T n = 72, a third P.V
constexpr int TMAX = 72;        // k32 step over keys 64..95 for that tile only)
constexpr int TR = 80;          // rows of a K / V tile buffer (72 key slots + 8 zero rows for the 16-key V^T blocks)
constexpr int TROWB = 64;       // tile row bytes: this KV head's 64 dims, 16-byte chunks at c ^ ((row >> 1) & 3)
constexpr int TILEB = TR * TROWB;
constexpr int VTB = 4608;       // one V^T buffer: 72 rows (64 dims + 8 rows of ones) x 64 keys, 64B swizzle
constexpr int SBR = 72;         // row stride (floats) of a warpgroup's partial in shared memory (bank spread)
constexpr int SBW = 64 * SBR + 64;   // one warpgroup's partial: 64 rows, then the 64 row sums

struct P9 {
  const bf16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  bf16* out;
  long long* dbg;
  float* xs;   // NQ > 1: the later clusters' FP32 row slices for the first cluster (B * Hkv * CS * (NQ - 1) * SLOT)
  int* xf;     // their ready flags (set by the writer with release, reset to 0 by the reader)
  int B, Hq, Hkv, P, max_pages, window, rope, ld_qkv, lp, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
};

// One cluster of CS CTAs per (request, KV head). The head's n keys are cut into 64-key tiles (the last one holds the
// remaining 9..72 keys), dealt round robin over the cluster's CS x NWG consumer warpgroups: tile i goes to warpgroup
// i % NWG of CTA (i / NWG) % CS, slot i / (CS NWG). Each consumer warpgroup runs its tiles with its own online softmax;
// NPW producer warpgroups issue the K / V gathers of every tile in slot order (each tile has its own buffer: no ring,
// no empty barriers). CTA r owns RPO = 64 / CS of the head's 64 query rows (CS 3: 24 / 24 / 16; RPO a multiple of 4
// so the row-sum quads of the push never straddle two owners); the peers push their slices of those rows
// into its shared memory (st.async).
template <int CS, int NWG, int T>
struct Sm9 {
  static constexpr int RPO = 64 % CS ? ((64 + CS - 1) / CS + 3) / 4 * 4 : 64 / CS;
  static constexpr int SLOT = RPO * 65;   // floats per slice: RPO rows x 64 dims, then RPO row sums
  uint8_t buf[NWG][2 * T][TILEB];   // per consumer warpgroup: K tiles 0..T-1, then V tiles; its partial after the loop
  uint8_t vt[NWG][2][VTB];          // per consumer warpgroup: V^T of keys 0..63 and 64..95 (the P.V B operand)
  uint8_t q8s[4096];                // e4m3 queries of this KV head: 64 rows x 64 dims, 64B swizzle
  float rb[(CS - 1) * SLOT];        // the peers' slices of this CTA's rows
  alignas(16) bf16 gst[RPO * 64];   // gate rows of this CTA's output rows
  alignas(16) uint8_t kn[L * 64];   // the block's new keys / values, e4m3
  alignas(16) uint8_t vn[L * 64];
  alignas(16) float ifreq[32];
  float scl[4];
  alignas(16) long long cloc[L];
  int idx[NWG][T * TMAX];           // page indices of each warpgroup's tiles
  uint64_t full[T][NWG];            // slot t of warpgroup w landed (one arrival per producer thread)
  uint64_t mbar;                    // every peer slice of this CTA's rows landed
};
// prologue staging (raw q rows, raw new k / v rows, RoPE table) aliased onto the last two warpgroups' V^T buffers,
// which are first written after the prologue
struct Stage9 {
  bf16 qst[64 * 64];
  bf16 kvst[16 * 64];
  float cs[L * 32];
  float sn[L * 32];
};

template <int NWG, int NPW>
struct Regs9 {   // setmaxnreg split of the CTA's registers (one CTA per SM)
  static constexpr int NTH = 128 * (NWG + NPW);
  static constexpr int BASE = (65536 / NTH) / 8 * 8 > 248 ? 248 : (65536 / NTH) / 8 * 8;
  static constexpr int PREGS = 32;
  static constexpr int C0 = ((BASE * NTH - PREGS * 128 * NPW) / (128 * NWG)) / 8 * 8;
  static constexpr int CREGS = C0 > 240 ? 240 : C0;
};

__device__ __noinline__ void k9_spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop)
__device__ __forceinline__ void st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// NM: timing probe only (no QK / softmax / P.V: the consumers wait for their tiles and write zero partials)
// OPT bit 8: tiles dealt CTA-minor (a partial last slot spreads over every CTA of the cluster)
// OPT bit 0: the L2::128B prefetch-size hint on the K / V gathers; bits 4..5: XF, how many of the four 4-element
// groups of each 16-column half of P take their exp2 on the FMA pipe
// NQ: clusters per (request, KV head). The head's tiles are dealt over all NQ x CS x NWG warpgroups; clusters
// qq < NQ - 1 hand their reduced row slices to the last one through global memory (release / acquire flag), which
// finalizes. The waiting cluster is the one with the highest block index, dispatched after the ones it waits for
// (and the host launches NQ > 1 only when the whole grid fits one wave, one CTA per SM)

// ==== r18 fxr: FP16 QK^T scores + e4m3 P codes (OPT & 4096) ==========================================================
// P codes after ZhimaoL's vp2 (keell0renz/muse-open-kernel-challenge kernels/muse_attention_decode.py, Apache-2.0):
// t = max(fma(s, 8c, 1080 - 8d), 1024) in f16 has ulp 1 on [1024, 2048), so its low byte is the e4m3 code of 2^(s c - d)
// with a linear mantissa (exponent = floor, mantissa = 8 frac)
__device__ __forceinline__ void wgmma_ss72h_w(uint32_t* d, uint64_t da, uint64_t db) {   // D = A B (scale-d 0)
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17}, %18, %19, p, 1, 1;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
        "=r"(d[16]), "=r"(d[17])
      : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_ss72h_a(uint32_t* d, uint64_t da, uint64_t db) {   // D += A B
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17}, %18, %19, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17])
      : "l"(da), "l"(db));
}
__device__ __forceinline__ uint32_t fx_hmax2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t fx_hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint32_t fx_code(uint32_t h, uint32_t c8, uint32_t kc) {
  return fx_hmax2(fx_hfma2(h, c8, kc), 0x64006400u);
}
// this thread's max of one row (registers h[2 tt + r], tt = 0..8) as a float (raw score units)
__device__ __forceinline__ float fx_rowmax9(const uint32_t* h, int r) {
  uint32_t a0 = fx_hmax2(h[r], h[2 + r]), a1 = fx_hmax2(h[4 + r], h[6 + r]);
  uint32_t a2 = fx_hmax2(h[8 + r], h[10 + r]), a3 = fx_hmax2(h[12 + r], h[14 + r]);
  a0 = fx_hmax2(fx_hmax2(a0, a1), fx_hmax2(fx_hmax2(a2, a3), h[16 + r]));
  return fmaxf(__half2float(__ushort_as_half((unsigned short)(a0 & 0xffffu))),
               __half2float(__ushort_as_half((unsigned short)(a0 >> 16))));
}
// the code bias 1080 - 8 d as f16x2; d becomes the reference the f16 bias really encodes
__device__ __forceinline__ uint32_t fx_ref(float& d) {
  const __half k = __float2half_rn(fminf(fmaxf(1080.f - 8.f * d, -60000.f), 60000.f));
  d = (1080.f - __half2float(k)) * 0.125f;
  return (uint32_t)__half_as_ushort(k) * 0x10001u;
}
// ==== end r18 fxr helpers ============================================================================================

template <int CS, int NWG, int T, int NPW, bool NM, bool DBG, int OPT, int NQ = 1>
__global__ void __launch_bounds__(128 * (NWG + NPW), 1) k9v(const __grid_constant__ P9 p) {
  using SM = Sm9<CS, NWG, T>;
  constexpr int NC = 128 * NWG, NTH = 128 * (NWG + NPW);
  constexpr int RPO = SM::RPO, SLOT = SM::SLOT;
  static_assert(CS >= 2 && NWG >= 2 && NPW >= 1 && T >= 2, "plan");
  constexpr int XF = (OPT >> 4) & 3;
  constexpr bool FXR = (OPT & 4096) != 0;   // (r18 fxr) FP16 scores + e4m3 P codes
  constexpr float FXSH = 1.f, FXTH = FXR ? 8.5f : 8.f;
  static_assert(NQ == 1 || (128 * NWG == RPO * 16 && (NQ & (NQ - 1)) == 0), "NQ > 1: one finalize pass per thread");
  static_assert(sizeof(Stage9) <= 2 * 2 * VTB, "staging fits two V^T buffer pairs");
  static_assert(2 * T * TILEB >= SBW * 4, "a warpgroup's partial fits in its own tiles");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  SM& S = *reinterpret_cast<SM*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  Stage9& G = *reinterpret_cast<Stage9*>(&S.vt[NWG - 2][0][0]);
  auto sbw = [&](int w) -> float* { return reinterpret_cast<float*>(S.buf[w][0]); };
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wg = warp >> 2, w4 = warp & 3, tw = tid & 127;
  const int g = lane >> 2, tig = lane & 3;
  const int rank = blockIdx.x;   // cluster dims (CS, 1, 1) and gridDim.x == CS
  const int h = blockIdx.y, b = blockIdx.z / NQ, qq = blockIdx.z % NQ;
  long long* dbg = DBG ? p.dbg + (long long)(blockIdx.x + CS * (blockIdx.y + gridDim.y * blockIdx.z)) * 32 : nullptr;
  if (DBG && tid == 0) { dbg[0] = gtimer(); dbg[8] = clock64(); }

  if (tid == 0) {   // the merge barrier (one local arrival now + the peers' bytes); the tile barriers
    mbar_init_n(&S.mbar, 1);
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int w = 0; w < NWG; ++w) mbar_init_n(&S.full[t][w], NTH - NC);
    mbar_fence_init();
    mbar_expect_tx(&S.mbar, (CS - 1) * min(RPO, 64 - RPO * (int)blockIdx.x) * 65 * 4);   // (owned rows x 65 per peer)
  }
  cl_arrive_relaxed();   // peers wait on it before pushing

  // ---- 1. page indices of every warpgroup's keys; raw q rows of this KV head, its new k / v rows, the gate rows of
  // this CTA's output rows, constants ----
  const int seq = __ldg(p.seq_lens + b);
  const int* pt_row = p.page_table + (long long)b * p.max_pages;
  const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
  const int kend = seq + L;   // keys [lo, kend): cached below seq, the block's new ones from seq on
  const int ntile = max(1, (kend - lo + 2 * TK - TMAX - 1) >> 6);   // (<= CS NWG T: the host checks)
  // tile of slot t of warpgroup w; its keys [ts, te)
  auto tile_of = [&](int t, int w) {
    return (OPT & 256) ? ((t * NQ + qq) * NWG + w) * CS + rank : ((t * NQ + qq) * CS + rank) * NWG + w;
  };
  for (int e = tid; e < NWG * T * TMAX; e += NTH) {
    const int w = e / (T * TMAX), f = e - w * (T * TMAX), t = f / TMAX, r = f - t * TMAX, i = tile_of(t, w);
    const int ts = lo + TK * i, te = i == ntile - 1 ? kend : ts + TK, pos = ts + r;
    if (i < ntile && pos < te && pos < seq) cp_async4(smem_u32(&S.idx[w][f]), pt_row + (pos >> p.lp));
  }
  cp_commit();
  if (tid < NC) {
    const long long tok0 = (long long)b * L;
    constexpr int NG = RPO * 8;   // gate chunks
    for (int e = tid; e < 640 + NG + 18; e += NC) {   // 512 q chunks, 128 new k / v chunks, gate chunks, constants
      if (e < 512) {
        const int rr = e >> 3, ch = e & 7, j = rr >> 3, gg = rr & 7;
        cp_async16(smem_u32(&G.qst[rr * 64 + ch * 8]), p.qkv + (tok0 + j) * p.ld_qkv + (8 * h + gg) * 64 + ch * 8);
      } else if (e < 640) {
        const int f = e - 512, rr = f >> 3, ch = f & 7, kind = rr >> 3, jj = rr & 7;
        cp_async16(smem_u32(&G.kvst[rr * 64 + ch * 8]), p.qkv + (tok0 + jj) * p.ld_qkv + (p.Hq + kind * p.Hkv + h) * 64 + ch * 8);
      } else if (e < 640 + NG) {
        const int f = e - 640, i = f >> 3, ch = f & 7, row = RPO * rank + i, j = row >> 3, gg = row & 7;
        if (row < 64) cp_async16(smem_u32(&S.gst[i * 64 + ch * 8]),
                   p.qkv + (tok0 + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv + 8 * h + gg) * 64 + ch * 8);
      } else if (e < 648 + NG) {
        cp_async16(smem_u32(&S.ifreq[(e - 640 - NG) * 4]), p.inv_freq + (e - 640 - NG) * 4);
      } else if (e == 648 + NG) {
        cp_async4(smem_u32(&S.scl[0]), p.k_scale);
      } else if (e == 649 + NG) {
        cp_async4(smem_u32(&S.scl[1]), p.v_scale);
      } else {
        cp_async8(smem_u32(&S.cloc[e - 650 - NG]), p.cache_loc + tok0 + (e - 650 - NG));
      }
    }
    cp_commit();
    cp_wait<1>();
  } else {
    cp_wait<0>();
  }
  __syncthreads();
  if (DBG && tid == 0) dbg[9] = clock64();

  // ---- 2. K / V gathers. Tile t of warpgroup w: 80 rows x 4 chunks of K and of V (thread slot e: row e >> 2, chunk
  // e & 3). Cached keys are copied; V rows past the tile's keys are zeroed (P is 0 there, but 0 x NaN is not); K rows
  // past them are left as they are (their scores are masked); the block's new rows are patched in by the consumers ----
  auto issue_row = [&](int t, int w, int e) {
    const int i = tile_of(t, w);
    if (i >= ntile) return;
    const int r = e >> 2, cc = e & 3;
    const int ts = lo + TK * i, nk = (i == ntile - 1 ? kend : ts + TK) - ts, pos = ts + r;
    const uint32_t sw = r * TROWB + ((cc ^ ((r >> 1) & 3)) << 4);
    if (r < nk) {
      if (pos < seq) {
        const int pg = S.idx[w][TMAX * t + r];
        const long long off = (((long long)pg << p.lp) + (pos & (p.P - 1))) * p.row_bytes + h * 64 + cc * 16;
        if (OPT & 1) {
          cp_async16_l2(smem_u32(S.buf[w][t]) + sw, p.k_cache + off);
          cp_async16_l2(smem_u32(S.buf[w][T + t]) + sw, p.v_cache + off);
        } else {
          cp_async16(smem_u32(S.buf[w][t]) + sw, p.k_cache + off);
          cp_async16(smem_u32(S.buf[w][T + t]) + sw, p.v_cache + off);
        }
      }
    } else if (r < TK || nk > TK) {   // (rows 64..79 are read only by the last tile's third P.V step)
      cp_async16_zero(smem_u32(S.buf[w][T + t]) + sw, p.v_cache);
    }
  };
  if (tid >= NC) {
    // ---- producers: the remaining tiles in tile order, then leave once their copies landed ----
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Regs9<NWG, NPW>::PREGS));
    const int pt = tid - NC;
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
#pragma unroll 1
      for (int w = 0; w < NWG; ++w) {
#pragma unroll
        for (int k = 0; k < (TR * 4 + 128 * NPW - 1) / (128 * NPW); ++k) {
          const int e = pt + 128 * NPW * k;
          if (e < TR * 4) issue_row(t, w, e);
        }
        cp_async_mbar_arrive(&S.full[t][w]);
      }
    }
    if (DBG && pt == 0) dbg[6] = clock64();
    cp_wait<0>();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Regs9<NWG, NPW>::CREGS));
  if (DBG && tid == 0) dbg[2] = clock64();
  cp_wait<0>();   // the q / new-row / constant group
  csync(NC);
  if (DBG && tid == 0) dbg[3] = clock64();
  // ---- 3. RoPE table ----
  for (int e = tid; e < 256; e += NC) {
    const int j = e >> 5, i = e & 31;
    const float ang = (float)(seq + j) * S.ifreq[i];       // fp32 angle, as the reference builds it
    const float kq = rintf(ang * 0.15915493667125702f);    // Cody-Waite reduction mod 2 pi (vjeux)
    float rr = fmaf(-kq, 6.25f, ang);
    rr = fmaf(-kq, 0.03318530693650246f, rr);
    rr = fmaf(-kq, 2.430837753308879e-10f, rr);
    float sv, cv;
    __sincosf(rr, &sv, &cv);
    G.cs[e] = cv;
    G.sn[e] = sv;
  }
  csync(NC);
  if (DBG && tid == 0) dbg[4] = clock64();
  if (tid < 256) {   // 64 q rows, four threads per row (16 dims each): unit RMS (the qk and k scales go into the
                     // scores), RoPE, e4m3
    const int rr = tid >> 2, q4 = tid & 3, j = rr >> 3;
    const uint4 qa = *reinterpret_cast<const uint4*>(&G.qst[rr * 64 + q4 * 16]);
    const uint4 qb = *reinterpret_cast<const uint4*>(&G.qst[rr * 64 + q4 * 16 + 8]);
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
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int i = q4 * 8 + e;
      const float c = G.cs[j * 32 + i], sn = G.sn[j * 32 + i];
      const float a0 = x[2 * e], a1 = x[2 * e + 1];
      x[2 * e] = a0 * c - a1 * sn;
      x[2 * e + 1] = a0 * sn + a1 * c;
    }
    *reinterpret_cast<uint4*>(S.q8s + rr * 64 + ((q4 ^ ((rr >> 1) & 3)) << 4)) =
        make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                   e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
  }
  {
    const int t = NWG >= 3 ? tid - 256 : tid;   // 128 threads: new keys (rmsnorm, RoPE) / values of this KV head ->
                                               // e4m3; the ones in this CTA's key range to the cache
    if (t >= 0 && t < 128) {
      const int rr = t >> 3, part = t & 7, kind = rr >> 3, jj = rr & 7;
      const uint4 kvv = *reinterpret_cast<const uint4*>(&G.kvst[rr * 64 + part * 8]);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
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
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      float sc;
      if (kind == 0) {
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = part * 4 + e;
          const float c = G.cs[jj * 32 + i], sn = G.sn[jj * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
        sc = __fdividef(1.f, S.scl[0]);   // (exact for the power-of-two scales)
      } else {
        sc = __fdividef(1.f, S.scl[1]);
      }
      const uint32_t w0 = e4m3x4f(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
      const uint32_t w1 = e4m3x4f(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
      *reinterpret_cast<uint2*>((kind == 0 ? S.kn : S.vn) + jj * 64 + part * 8) = make_uint2(w0, w1);
      if (rank == 0 && qq == NQ - 1) {   // (one CTA writes the head's new rows)
        const long long row = S.cloc[jj];
        uint8_t* g8 = (kind == 0 ? p.k_cache : p.v_cache) + row * p.row_bytes + h * 64 + part * 8;
        *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
      }
    }
  }
  fence_proxy_async();   // q8s (st.shared) is read by the QK^T wgmma
  csync(NC);             // (the staging is dead from here: the last two warpgroups' V^T buffers are free)
  if (DBG && tid == 0) dbg[10] = clock64();

  // ---- 4. tiles (each consumer warpgroup on its own keys): QK^T, mask, online softmax (exact running max per row),
  // P.V ----
  float o[32], lacc[4];
  float cr0 = 0.f, cr1 = 0.f;      // running offsets (log2 units) of rows g and g + 8
  bool has0 = false, has1 = false;  // a visible key seen yet
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) lacc[e] = 0.f;
  const float ssc = p.scale_log2 * S.scl[0];   // raw e4m3 score -> log2 units
  {   // V^T constant rows of this warpgroup (ones for the row sums; keys 64..95 zero except the transposed 16)
    const uint4 ones = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    for (int f = tw; f < 320; f += 128) {
      if (f < 32) reinterpret_cast<uint4*>(S.vt[wg][0] + 4096)[f] = ones;
      else if (f < 64) reinterpret_cast<uint4*>(S.vt[wg][1] + 4096)[f - 32] = ones;
      else reinterpret_cast<uint4*>(S.vt[wg][1])[f - 64] = make_uint4(0, 0, 0, 0);
    }
  }
  if (!NM) {
    // V^T transpose roles (vjeux's, one KV head, 64-byte rows): warp w4 takes keys 16 w4 .. + 15 of a tile
    const int vw = lane >> 2;
    const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
    const int vkey = 16 * w4 + 8 * ((lane >> 3) & 1) + (lane & 7);   // (key & 7 == lane & 7; key >> 1 & 3 likewise)
    const uint32_t vld = vkey * TROWB + ((((lane >> 3) >> 1) ^ ((vkey >> 1) & 3)) << 4);
    const int vkey4 = 8 * ((lane >> 3) & 1) + (lane & 7);              // keys 64 + vkey4 (block 0 of buffer 1)
    const uint32_t vld4 = (64 + vkey4) * TROWB + ((((lane >> 3) >> 1) ^ ((vkey4 >> 1) & 3)) << 4);
    const int stj = lane & 7, stm = lane >> 3;
    const uint32_t vst = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((w4 ^ (stj & 3)) << 4);
    const uint32_t vst4 = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((stj & 3) << 4);
    const uint64_t qd = desc_sw64(smem_u32(S.q8s));
    const uint64_t vda = desc_sw64(smem_u32(S.vt[wg][0])), vdb = desc_sw64(smem_u32(S.vt[wg][1]));
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
      const int i = tile_of(t, wg);
      if (i >= ntile) break;   // (warpgroup-uniform: this warpgroup's tiles ended)
      const int ts = lo + TK * i, te = i == ntile - 1 ? kend : ts + TK, nk = te - ts;   // tile keys [ts, te)
      const bool wide = nk > TK;   // (warpgroup-uniform: the window's last tile with 65..72 keys)
      mbar_wait(&S.full[t][wg], 0);
      if (DBG && tw == 0 && wg == NWG - 1 && t == T - 1) dbg[5] = clock64();
      {   // the block's new rows of this tile (at most 8 rows x 8 chunks)
        const int nlo = max(ts, seq), n = te - nlo;
        if (n > 0) {   // (warpgroup-uniform)
          if (tw < n * 8) {
            const int pos = nlo + (tw >> 3), c = tw & 7, cc = c & 3, r = pos - ts, jn = pos - seq;
            *reinterpret_cast<uint4*>(S.buf[wg][(c < 4 ? 0 : T) + t] + r * TROWB + ((cc ^ ((r >> 1) & 3)) << 4)) =
                *reinterpret_cast<const uint4*>((c < 4 ? S.kn : S.vn) + jn * 64 + cc * 16);
          }
          wgsync(wg);
        }
      }
      fence_proxy_async();   // (the tile's cp.async / st.shared writes are read by the wgmmas)
      if (DBG && tid == 0 && t == 0) dbg[11] = clock64();
      float s[36];
      uint32_t hs[18];   // (r18 fxr) f16x2 scores
      if constexpr (!FXR) {
#pragma unroll
      for (int e = 0; e < 36; ++e) s[e] = 0.f;
      }
      const uint64_t kd = desc_sw64(smem_u32(S.buf[wg][t]));
      wgmma_fence();
      if constexpr (FXR) { wgmma_ss72h_w(hs, qd, kd); wgmma_ss72h_a(hs, qd + 2, kd + 2); } else {
      wgmma_ss72(s, qd, kd, 0);
      wgmma_ss72(s, qd + 2, kd + 2, 1);
      }
      wgmma_commit();
      {   // meanwhile: V -> V^T (e4m3, keys in P-register order)
        const uint32_t vsrc = smem_u32(S.buf[wg][T + t]);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(vsrc + (u ? (vld ^ 32u) : vld), r0, r1, r2, r3);
          stsm_x4(smem_u32(S.vt[wg][0]) + vst + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        }
        if (wide && w4 < 2) {   // keys 64..79: dims half u = w4 by warps 0 and 1
          const int u = w4;
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(vsrc + (u ? (vld4 ^ 32u) : vld4), r0, r1, r2, r3);
          stsm_x4(smem_u32(S.vt[wg][1]) + vst4 + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        }
        fence_proxy_async();   // V^T (st.shared) is read by the PV wgmma
      }
      wgmma_wait<0>();
      if constexpr (FXR) {
#pragma unroll
        for (int e = 0; e < 18; ++e) asm volatile("" : "+r"(hs[e]));
      } else {
#pragma unroll
      for (int e = 0; e < 36; ++e) reg_fence(s[e]);
      }
      if (DBG && tid == 0 && t == 0) dbg[12] = clock64();
      // mask: token j sees keys (seq + j - window, seq + j], within the tile's [ts, te). Interior tiles (every key
      // visible to every token) mask only the columns past the tile's keys
      const bool interior = (!p.window || ts >= seq + (L - 1) - p.window + 1) && te - 1 <= seq && nk == TK;
      if (interior) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { if constexpr (FXR) hs[16 + (e >> 1)] = 0xFC00FC00u; else s[32 + e] = -INFINITY; }   // (columns 64..71)
      } else
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * w4 + hf;
        const int vlo = (p.window ? max(ts, pj - p.window + 1) : ts) - ts;
        const int vhi = min(te - 1, pj) - ts;
#pragma unroll
        for (int tt = 0; tt < 9; ++tt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int col = 8 * tt + 2 * tig + e;
            if (col < vlo || col > vhi) {
              if constexpr (FXR) hs[2 * tt + hf] = e ? ((hs[2 * tt + hf] & 0x0000FFFFu) | 0xFC000000u)
                                                     : ((hs[2 * tt + hf] & 0xFFFF0000u) | 0x0000FC00u);
              else s[4 * tt + 2 * hf + e] = -INFINITY;
            }
          }
      }
      float mlo = -INFINITY, mhi = -INFINITY;
      if constexpr (FXR) { mlo = fx_rowmax9(hs, 0); mhi = fx_rowmax9(hs, 1); } else {
#pragma unroll
      for (int tt = 0; tt < 9; ++tt) {
        mlo = fmaxf(mlo, fmaxf(s[4 * tt], s[4 * tt + 1]));
        mhi = fmaxf(mhi, fmaxf(s[4 * tt + 2], s[4 * tt + 3]));
      }
      }
      mlo = fmaxf(quad_max(mlo) * ssc, has0 ? cr0 : -INFINITY);
      mhi = fmaxf(quad_max(mhi) * ssc, has1 ? cr1 : -INFINITY);
      // lazy offsets (FA4's trick): a row keeps its running offset unless its max passed it by more than 8 (log2
      // units), so P = 2^(x - offset) <= 2^8 stays inside E4M3's range (448); its relative precision does not depend
      // on the scale. Most tiles then skip the rescale of the running state
      const float n0 = (!has0 || mlo > cr0 + FXTH) ? (FXR ? mlo - FXSH : mlo) : cr0;
      const float n1 = (!has1 || mhi > cr1 + FXTH) ? (FXR ? mhi - FXSH : mhi) : cr1;
      float d0 = (n0 == -INFINITY) ? 0.f : n0, d1 = (n1 == -INFINITY) ? 0.f : n1;
      uint32_t fx_k0 = 0u, fx_k1 = 0u;
      if constexpr (FXR) { fx_k0 = fx_ref(d0); fx_k1 = fx_ref(d1); }   // (exact round trip when d == cr: no move)
      if (__any_sync(0xffffffffu, d0 != cr0 || d1 != cr1)) {   // rescale the running state (previous P.V complete)
        const float a0 = ex2(cr0 - d0), a1 = ex2(cr1 - d1);
#pragma unroll
        for (int tt = 0; tt < 8; ++tt) { o[4 * tt] *= a0; o[4 * tt + 1] *= a0; o[4 * tt + 2] *= a1; o[4 * tt + 3] *= a1; }
        lacc[0] *= a0; lacc[1] *= a0; lacc[2] *= a1; lacc[3] *= a1;
      }
      cr0 = d0; cr1 = d1;
      has0 = has0 || mlo != -INFINITY;
      has1 = has1 || mhi != -INFINITY;
      uint32_t pa[3][4];
      if constexpr (FXR) {
        const uint32_t c8 = (uint32_t)__half_as_ushort(__float2half_rn(8.f * ssc)) * 0x10001u;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const uint32_t* h = hs + 8 * kk;
          pa[kk][0] = prmt(fx_code(h[0], c8, fx_k0), fx_code(h[2], c8, fx_k0), 0x6420u);
          pa[kk][1] = prmt(fx_code(h[1], c8, fx_k1), fx_code(h[3], c8, fx_k1), 0x6420u);
          pa[kk][2] = prmt(fx_code(h[4], c8, fx_k0), fx_code(h[6], c8, fx_k0), 0x6420u);
          pa[kk][3] = prmt(fx_code(h[5], c8, fx_k1), fx_code(h[7], c8, fx_k1), 0x6420u);
        }
        pa[2][0] = pa[2][1] = pa[2][2] = pa[2][3] = 0u;
        if (wide) {
          pa[2][0] = prmt(fx_code(hs[16], c8, fx_k0), 0u, 0x4420u);
          pa[2][1] = prmt(fx_code(hs[17], c8, fx_k1), 0u, 0x4420u);
        }
      } else {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const float* sv = s + 16 * kk;
        // groups q < XF on the FMA pipe, the rest on MUFU
        auto e2 = [&](int q, float x) { return q < XF ? ex2p(x) : ex2(x); };
        pa[kk][0] = e4m3x4f(e2(0, fmaf(sv[0], ssc, -d0)), e2(0, fmaf(sv[1], ssc, -d0)), e2(0, fmaf(sv[4], ssc, -d0)), e2(0, fmaf(sv[5], ssc, -d0)));
        pa[kk][1] = e4m3x4f(e2(1, fmaf(sv[2], ssc, -d1)), e2(1, fmaf(sv[3], ssc, -d1)), e2(1, fmaf(sv[6], ssc, -d1)), e2(1, fmaf(sv[7], ssc, -d1)));
        pa[kk][2] = e4m3x4f(e2(2, fmaf(sv[8], ssc, -d0)), e2(2, fmaf(sv[9], ssc, -d0)), e2(2, fmaf(sv[12], ssc, -d0)), e2(2, fmaf(sv[13], ssc, -d0)));
        pa[kk][3] = e4m3x4f(e2(3, fmaf(sv[10], ssc, -d1)), e2(3, fmaf(sv[11], ssc, -d1)), e2(3, fmaf(sv[14], ssc, -d1)), e2(3, fmaf(sv[15], ssc, -d1)));
      }
      pa[2][0] = pa[2][1] = pa[2][2] = pa[2][3] = 0u;
      if (wide) {   // keys 64..71 of the window's last tile (columns 64 + 2 tig + e)
        pa[2][0] = e4m3x4f(ex2(fmaf(s[32], ssc, -d0)), ex2(fmaf(s[33], ssc, -d0)), 0.f, 0.f);
        pa[2][1] = e4m3x4f(ex2(fmaf(s[34], ssc, -d1)), ex2(fmaf(s[35], ssc, -d1)), 0.f, 0.f);
      }
      }
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
      wgsync(wg);   // every warp's V^T written (and fenced)
      if (wide) {   // (two straight-line paths: a conditional wgmma between fence and commit makes ptxas inject
                    // warpgroup arrives, C7519)
        wgmma_fence();
        wgmma_rs72(o, lacc, pa[0], vda);
        wgmma_rs72(o, lacc, pa[1], vda + 2);
        wgmma_rs72(o, lacc, pa[2], vdb);
        wgmma_commit();
        wgmma_wait<0>();
      } else {
        wgmma_fence();
        wgmma_rs72(o, lacc, pa[0], vda);
        wgmma_rs72(o, lacc, pa[1], vda + 2);
        wgmma_commit();
        wgmma_wait<0>();
      }
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
      wgsync(wg);   // (the next tile's transpose overwrites V^T: every warp past this P.V)
    }
  } else {
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
      if (tile_of(t, wg) >= ntile) break;
      mbar_wait(&S.full[t][wg], 0);
      if (DBG && tw == 0 && wg == NWG - 1 && t == T - 1) dbg[5] = clock64();
    }
  }
  // (a warpgroup whose keys ended early: the producers' zero rows for its later tiles land before its partial does)
  mbar_wait(&S.full[T - 1][wg], 0);
  if (DBG && tw == 0) dbg[16 + wg] = clock64();
  if (DBG && tid == 0) dbg[13] = clock64();

  // ---- 5. merge: each warpgroup's partial rescaled to 2^0 into its own tile buffers; the sums of the rows other CTAs
  // own are pushed there in 16-byte chunks (st.async); the owners add the peers' slices to their own sums, finalize ----
  {
    const float f0 = has0 ? ex2(fminf(cr0, 126.f)) : 0.f, f1 = has1 ? ex2(fminf(cr1, 126.f)) : 0.f;
    const int r0 = 16 * w4 + g;   // rows r0 (token 2 w4) and r0 + 8 (token 2 w4 + 1), head g
    float* sw = sbw(wg);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float f = hf ? f1 : f0;
      float* row = sw + (r0 + 8 * hf) * SBR;
#pragma unroll
      for (int tt = 0; tt < 8; ++tt)
        *reinterpret_cast<float2*>(row + 8 * tt + 2 * tig) = make_float2(o[4 * tt + 2 * hf] * f, o[4 * tt + 2 * hf + 1] * f);
    }
    if (tig == 0) { sw[64 * SBR + r0] = lacc[0] * f0; sw[64 * SBR + r0 + 8] = lacc[2] * f1; }
  }
  csync(NC);
  cl_wait();   // every peer's merge barrier is initialized
  {
    const uint32_t bar_l = smem_u32(&S.mbar);
    for (int e = tid; e < 1024 + 16; e += NC) {
      const bool isl = e >= 1024;
      const int row = isl ? 4 * (e - 1024) : e >> 4, d4 = (e & 15) * 4;
      const int q = row / RPO, ri = row % RPO;
      if (q == rank) continue;
      const int at = isl ? 64 * SBR + row : row * SBR + d4;
      const int to = (rank < q ? rank : rank - 1) * SLOT + (isl ? RPO * 64 + ri : ri * 64 + d4);   // in the owner's rb
      float4 a = *reinterpret_cast<const float4*>(sbw(0) + at);
#pragma unroll
      for (int w = 1; w < NWG; ++w) {
        const float4 v = *reinterpret_cast<const float4*>(sbw(w) + at);
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
      }
      st_async_v4(mapa(smem_u32(&S.rb[to]), q), a, mapa(bar_l, q));
    }
  }
  if (DBG && tid == 0) dbg[14] = clock64();
  for (int x = tid; x < min(RPO, 64 - RPO * rank) * 16; x += NC) {   // this CTA's rows RPO rank + (x >> 4): 16 threads per
                                                                       // row, 4 dims each
    const int ri = x >> 4, d4 = (x & 15) * 4, row = RPO * rank + ri;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float l = 0.f;
#pragma unroll
    for (int w = 0; w < NWG; ++w) {
      const float4 v = *reinterpret_cast<const float4*>(sbw(w) + row * SBR + d4);
      a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
      l += sbw(w)[64 * SBR + row];
    }
    // (the gate's sigmoid while the peers' slices are in flight)
    const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[ri * 64 + d4]);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    const float2 ga = __bfloat1622float2(g2[0]), gb = __bfloat1622float2(g2[1]);
    const float sg[4] = {sigm(ga.x), sigm(ga.y), sigm(gb.x), sigm(gb.y)};
    mbar_wait(&S.mbar, 0);
    if (DBG && tid == 0) dbg[15] = clock64();
#pragma unroll
    for (int s = 0; s < CS - 1; ++s) {
      const float4 v = *reinterpret_cast<const float4*>(&S.rb[s * SLOT + ri * 64 + d4]);
      a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
      l += S.rb[s * SLOT + RPO * 64 + ri];
    }
    if constexpr (NQ > 1) {
      const long long sl0 = ((long long)(b * p.Hkv + h) * CS + rank) * (NQ - 1);   // this row slice's handoff slots
      if (qq < NQ - 1) {   // hand the cluster's sums of these rows to the last cluster and leave
        float* xs = p.xs + (sl0 + qq) * SLOT;
        csync(NC);   // every thread has read the peers' slices: rb's slot 0 is the staging buffer (same layout as xs)
        *reinterpret_cast<float4*>(&S.rb[ri * 64 + d4]) = a;
        if ((x & 15) == 0) S.rb[RPO * 64 + ri] = l;
        fence_proxy_async();   // (st.shared, read by the bulk copy)
        csync(NC);
        if (tid == 0) {
          bulk_store_wait(xs, S.rb, SLOT * 4);
          st_release(p.xf + sl0 + qq, 1);
        }
        continue;   // (one pass: 128 NWG == RPO * 16)
      }
      if (tid == 0) {   // the last cluster: wait for the others' slices, then reset their flags for the next call
        for (int q = 0; q < NQ - 1; ++q) {
          unsigned n = 0;
          while (ld_acquire(p.xf + sl0 + q) == 0)
            if (++n > (1u << 26)) k9_spin_fail();
          p.xf[sl0 + q] = 0;
        }
      }
      csync(NC);
      for (int q = 0; q < NQ - 1; ++q) {
        const float* xs = p.xs + (sl0 + q) * SLOT;
        const float4 v = __ldcg(reinterpret_cast<const float4*>(xs + ri * 64 + d4));
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        l += __ldcg(xs + RPO * 64 + ri);
      }
    }
    const float inv = l > 0.f ? __fdividef(S.scl[1], l) : 0.f;
    float y[4] = {a.x * inv, a.y * inv, a.z * inv, a.w * inv};
    float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(y[0] * rn * sg[0], y[1] * rn * sg[1]);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(y[2] * rn * sg[2], y[3] * rn * sg[3]);
    const int j = row >> 3, gg = row & 7;
    uint2 ov;
    ov.x = *reinterpret_cast<uint32_t*>(&o0);
    ov.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + ((long long)b * L + j) * (p.Hq * 64) + (8 * h + gg) * 64 + d4) = ov;
  }
  if (DBG && tid == 0) { dbg[7] = clock64(); dbg[1] = gtimer(); }
}

template <int CS, int NWG, int T, int NPW, bool NM, bool DBG, int OPT, int NQ = 1>
void launch_t(const P9& p, cudaStream_t stream) {
  auto kern = k9v<CS, NWG, T, NPW, NM, DBG, OPT, NQ>;
  const int sm = (int)sizeof(Sm9<CS, NWG, T>) + 1024;
  static bool init = false;
  if (!init) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess,
                "k9 shared memory ", sm);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CS, (unsigned)p.Hkv, (unsigned)(p.B * NQ));
  cfg.blockDim = dim3(128 * (NWG + NPW), 1, 1);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, p);   // (a cluster that cannot be scheduled fails here, at once)
  TORCH_CHECK(err == cudaSuccess, "k9 launch: ", cudaGetErrorString(err));
}

}  // namespace

// plans (the host checks keys per warpgroup <= T * KT): see PLANS in k9.py
template <bool DBG>
static void dispatch(const P9& p, int64_t plan, cudaStream_t st) {
  switch (plan) {
    case 1: launch_t<2, 4, 4, 1, false, DBG, 1>(p, st); break;
    case 21: launch_t<2, 4, 2, 1, false, DBG, 1, 2>(p, st); break;
    case 38: launch_t<3, 4, 3, 1, false, DBG, 257>(p, st); break;   // one 3-CTA cluster per (request, KV head)
    case 138: launch_t<3, 4, 3, 1, false, DBG, 257 | 4096>(p, st); break;   // (r18 fxr) plan 38 + P codes
    case 101: launch_t<2, 4, 4, 1, false, DBG, 1 | 4096>(p, st); break;     // (r18 fxr) plan 1 + P codes
    default: TORCH_CHECK(false, "k9 plan");
  }
}

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, double scale_log2, int64_t plan, std::optional<torch::Tensor> dbg, torch::Tensor xs,
         torch::Tensor xf) {
  P9 p;
  p.xs = xs.data_ptr<float>();
  p.xf = xf.data_ptr<int>();
  p.qkv = reinterpret_cast<const bf16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  p.scale_log2 = (float)scale_log2;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#ifdef K9_DEV
  if (p.dbg != nullptr) { dispatch<true>(p, plan, st); return; }
#endif
  dispatch<false>(p, plan, st);
}
"""

K9_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, double scale_log2, int64_t plan, std::optional<torch::Tensor> dbg, torch::Tensor xs,
         torch::Tensor xf);
"""

K9_MIN_BATCH, K9_MAX_BATCH = 5, 33   # measured faster than the fused kernel in this range (2 KV heads; r18 rr: from 5)
K9_NQ2_MAX_BATCH = 16   # two clusters per (request, KV head) up to here: B * 2 heads * 4 CTAs <= 128 (one wave)
K9_C3_MIN_BATCH, K9_C3_MAX_BATCH = 5, 18   # plan 38 (B * 2 heads * 3 CTAs <= 108: one CTA per SM, all clusters resident; r18 rr: 5..18, measured; at 20 not every cluster fits and it is +5.6 us)
_K9 = []
_K9_XS = {}


def _k9_module():
    if not _K9:
        from torch.utils.cpp_extension import load_inline
        _K9.append(load_inline(name="okc_att9_r18fxr_a1", cpp_sources=K9_CPP_SRC, cuda_sources=K9_CUDA_SRC, functions=["run"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                               verbose=False))
    return _K9[0]


def _k9_plan(cfg):
    """1, 21 or 38 (see K9_CUDA_SRC's dispatch) for the shapes K9 serves, else None."""
    P, B = cfg["page_size"], cfg["batch"]
    if not (cfg["q_len"] == 8 and cfg["window"] > 0 and cfg["rope_theta"] and cfg["window"] <= 2048
            and cfg["head_dim"] == HEAD_DIM and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16
            and P > 0 and (P & (P - 1)) == 0 and K9_MIN_BATCH <= B <= K9_MAX_BATCH):
        return None
    if K9_C3_MIN_BATCH <= B <= K9_C3_MAX_BATCH:   # one 3-CTA cluster per (request, KV head): no hand-off
        return 38
    return 21 if B <= K9_NQ2_MAX_BATCH else 1   # (B * 2 * 2 <= 132 CTAs for plan 1: one wave)


def _k9_scratch(device):
    """Plan 21's handoff scratch: FP32 row slices (rewritten by their writers every call) and flags (zero between
    calls: the reader resets each flag it consumed). Allocated once, at the largest size the routing allows."""
    key = str(device)
    t = _K9_XS.get(key)
    if t is None:
        t = (torch.zeros(K9_NQ2_MAX_BATCH * 2 * 2 * 32 * 65, dtype=torch.float32, device=device),
             torch.zeros(K9_NQ2_MAX_BATCH * 2 * 2, dtype=torch.int32, device=device))
        _K9_XS[key] = t
    return t


_K9_FX = {38: 138, 1: 101}   # (r18 fxr) the K9 plans with FP16 scores + e4m3 P codes


def _k9_forward(data, plan):
    cfg = data["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    out = torch.empty((B, L, hq * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    xs, xf = _k9_scratch(qkv.device)
    _k9_module().run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
                     data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], qkv.device), out, B, hq, hkv,
                     cfg["page_size"], cfg["window"], 1, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, _K9_FX.get(plan, plan), None,
                     xs, xf)
    return out



# ---------------------------------------------------------------------------------------------------------------------
# K31 (this submission): one request, q_len 1, sliding window <= 2048 keys. Two 16-CTA clusters (one per KV head); CTA r
# of a cluster gathers 128 keys of its head straight into mma.sync registers (FP8 QK^T on m16n8k32 e4m3 with queries
# rounded to E4M3, P in FP16 and FP16 P.V on m16n8k16, V exact in FP16), each warp keeps its own softmax over 16 keys;
# FP32 partials at the fixed reference 2^0 (QK-norm bounds the logits) are summed over the warps in shared memory and
# pushed with st.async to the owner CTA of each q head, which finalizes rmsnorm * sigmoid(gate). No atomics, no
# workspace, no grid barrier.
K31_CUDA_SRC = r"""// (r18 lane b1s: per-lane page ids, 32-bit row offsets, K loads fenced ahead of V)
// ==== k31 (round 8, lane b1s): lean q_len-1 sliding-window attention for ONE request: two 16-CTA clusters ====
// Device helpers adapted from vjeux/okc-2026 (Apache-2.0): e4m3 packing, the e4m3 -> f16 V transpose (prmt + cvt), the
// RoPE angle reduction, the mma wrappers.
// Cluster h (blockIdx.x / 16) serves KV head h and its 8 q heads; CTA r of the cluster owns the window's keys
// [lo + 128 r, +128) (64-byte K and V half rows of head h: 16 KB per SM). Warp w: keys [16 w, +16) of the CTA.
//  - page indices: lanes 0..15 of each warp load the warp's 16 indices (one coalesced load), shuffled to the lanes.
//  - queries: each warp loads (first in its load queue, L1-allocating) and normalizes / ropes / rounds its A fragments.
//  - QK^T on mma.sync m16n8k32 e4m3: A rows 0..7 = the 8 q heads (rows 8..15 zero), B = K rows straight from global
//    (lane quad tig holds bytes [16 tig, +16) of key g of the n-tile); 2 n-tiles x 2 k-steps.
//  - per-warp softmax, P in FP16; O^T = V^T P^T on m16n8k16 f16 (V^T fragments from 8-byte V pieces by byte permutes).
//  - per-warp partials at the fixed reference 2^0, summed over the warps in shared memory, pushed with st.async to the
//    owner CTA (cluster ranks 0..7 own q head 8 h + rank), which finalizes rmsnorm * sigmoid(gate).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace k31ns_r18fw2xd {
typedef __nv_bfloat16 bf16;
constexpr int CS = 16;      // CTAs per cluster
constexpr int KPC = 128;    // keys per CTA
constexpr int NW = 8;       // warps per CTA
constexpr int NTH = 256;
constexpr int RS = 68;      // floats per partial row: 64 dims, row sum, pad
constexpr int NOWN = 8;     // owner CTAs per cluster (one q head each)

struct P31 {
  const bf16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  bf16* out;
  long long* dbg;
  int Hq, Hkv, lp, P, max_pages, window, rope;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
};

struct Sm31 {
  alignas(16) float red[NW][8][RS];    // the 8 warps' rescaled partials (8 q heads)
  alignas(16) float rb[CS][RS];        // owner: one slice per sender CTA
  alignas(16) float2 cs[32];           // RoPE cos / sin at the token's position
  uint64_t mbar;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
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
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {   // x0 in the low byte, saturating
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {   // two e4m3 (low 16 bits) -> f16x2 (low byte -> low half)
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {  // two e4m3 (high 16 bits) -> f16x2
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma_e4m3(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldg8(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ int ldg_i(const int* p) {
  int v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t a, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async_f(uint32_t a, float v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n" ::"r"(a), "f"(v), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// clock64 after register x is available (the fake input makes the read wait on x's scoreboard)
__device__ __forceinline__ long long clk_after(uint32_t x) {
  long long t;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "r"(x) : "memory");
  return t;
}
__device__ __forceinline__ uint32_t fb(float x) { return __float_as_uint(x); }

// 8 bf16 (16 bytes) -> 8 floats
__device__ __forceinline__ void bf8(const uint4 u, float* x) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
}


// x[0..N) = dims d0 .. d0 + N of a 64-dim head spread over W lanes (xor-reduction over lane bits < W): rmsnorm, times
// mul, RoPE (adjacent pairs) with table cs, as N / 4 e4m3 words
template <int N, int W>
__device__ __forceinline__ void norm_rope(float* x, int d0, const float2* cs, bool rope, float mul, uint32_t* w, unsigned mask) {
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < N; ++e) ss = fmaf(x[e], x[e], ss);
#pragma unroll
  for (int o = 1; o < W; o <<= 1) ss += __shfl_xor_sync(mask, ss, o);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * mul;
#pragma unroll
  for (int e = 0; e < N; ++e) x[e] *= r;
  if (rope) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
      const float2 t = cs[d0 / 2 + i];
      const float a0 = x[2 * i], a1 = x[2 * i + 1];
      x[2 * i] = a0 * t.x - a1 * t.y; x[2 * i + 1] = a0 * t.y + a1 * t.x;
    }
  }
#pragma unroll
  for (int i = 0; i < N / 4; ++i) w[i] = e4m3x4f(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
}

__device__ __forceinline__ void rope_cs(int seq, float ifr, float2* cs, int lane) {
  const float ang = (float)seq * ifr;   // fp32 angle, as the reference builds it
  const float kq = rintf(ang * 0.15915493667125702f);   // Cody-Waite reduction mod 2 pi (vjeux)
  float rr = fmaf(-kq, 6.25f, ang);
  rr = fmaf(-kq, 0.03318530693650246f, rr);
  rr = fmaf(-kq, 2.430837753308879e-10f, rr);
  float sv, cv;
  __sincosf(rr, &sv, &cv);
  cs[lane] = make_float2(cv, sv);
}

template <bool DBG>
__global__ void __launch_bounds__(NTH, 1) k31v(const __grid_constant__ P31 p) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  Sm31& S = *reinterpret_cast<Sm31*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int rank = blockIdx.x & (CS - 1), hk = blockIdx.x / CS;
  long long* dbg = DBG ? p.dbg + (long long)blockIdx.x * 32 + (warp == NW - 1 ? 16 : 0) : nullptr;
  const bool stamp = DBG && (lane == 0) && (warp == 0 || warp == NW - 1);
  if (stamp) { dbg[0] = gtimer(); dbg[8] = clock64(); }
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(smem_u32(&S.mbar)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (rank < NOWN)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(&S.mbar)), "r"(CS * (16 * 16 + 4)) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

  // ---- 1. speculated length (page-table row = seq + 1 wide); the warp's 16 page indices (lanes 0..15) ----
  const bf16* qrow = p.qkv;
  // every warp: q head 8 hk + g, dims [16 tig, +16) (L1-allocating: the CTA's 8 warps share the lines)
  uint4 qraw[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) qraw[i] = __ldg(reinterpret_cast<const uint4*>(qrow + (8 * hk + g) * 64 + 16 * tig + 8 * i));
  const int* pt = p.page_table;
  int seq = p.max_pages * p.P - 1;
  const int seq_ld = ldg_i(p.seq_lens);
  int lo, base;
  int pk[2], pv[4];   // this lane's own page ids: K rows 8 j + g, V rows 2 tig + (j & 1) + 8 (j >> 1) (r18 lane b1s)
  auto issue_idx = [&]() {
    lo = max(0, seq + 1 - p.window);
    base = lo + KPC * rank + 16 * warp;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int pos = base + 8 * j + g;
      pk[j] = (pos < seq) ? ldg_i(pt + (pos >> p.lp)) : 0;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int pos = base + 2 * tig + (j & 1) + 8 * (j >> 1);
      pv[j] = (pos < seq) ? ldg_i(pt + (pos >> p.lp)) : 0;
    }
  };
  issue_idx();
  const float ifr = __ldg(p.inv_freq + lane);
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  uint32_t graw = 0;   // owner's gate: lane holds dims 2 lane, 2 lane + 1 of q head 8 hk + rank
  if (warp == 0 && rank < NOWN) graw = __ldg(reinterpret_cast<const uint32_t*>(qrow + (p.Hq + 2 * p.Hkv) * 64 + (8 * hk + rank) * 64) + lane);
  int kn, vslot;
  bool newK, newV;
  uint4 kraw[2], vraw;
  int64_t loc = 0;
  auto issue_new = [&]() {
    kn = seq - base;
    newK = (kn >= 0 && kn < 16) && ((kn & 7) == g);
    newV = (kn >= 0 && kn < 16) && (((kn & 7) >> 1) == tig);
    vslot = (kn & 1) + 2 * ((kn >> 3) & 1);
    if (newK) {
#pragma unroll
      for (int i = 0; i < 2; ++i) kraw[i] = ldg16(qrow + (p.Hq + hk) * 64 + 16 * tig + 8 * i);
    }
    if (newV) vraw = ldg16(qrow + (p.Hq + p.Hkv + hk) * 64 + 8 * g);
    if (newK || newV) loc = __ldg(p.cache_loc);
  };
  issue_new();
  if (seq_ld != seq) {   // speculation missed: the real length's page indices (nothing global written yet)
    seq = seq_ld;
    issue_idx();
    issue_new();
  }

  // ---- 2. this lane's K and V pieces straight into registers ----
  const int ROW = p.Hkv * 64;   // bytes per cache row
  uint32_t kb[2][4];
  uint2 vb[4];
  const uint8_t* kbp = p.k_cache + 64 * hk + 16 * tig;   // per-lane bases; 128-byte rows (Hkv == 2: host-checked)
  const uint8_t* vbp = p.v_cache + 64 * hk + 8 * g;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int kk = 8 * j + g, pos = base + kk;
    const uint8_t* src = kbp + (size_t)((((uint32_t)pk[j]) << p.lp) + (uint32_t)(pos & (p.P - 1))) * 128u;
    uint4 a = make_uint4(0, 0, 0, 0);
    if (pos < seq) a = ldg16(src);
    kb[j][0] = a.x; kb[j][1] = a.y; kb[j][2] = a.z; kb[j][3] = a.w;
  }
  uint32_t fsink;   // a clock read here keeps every K load ahead of the V address math (ptxas does not move code across it)
  asm volatile("mov.u32 %0, %%clock;" : "=r"(fsink) :: "memory");
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int kk = 2 * tig + (j & 1) + 8 * (j >> 1), pos = base + kk;
    const uint8_t* src = vbp + (size_t)((((uint32_t)pv[j]) << p.lp) + (uint32_t)(pos & (p.P - 1))) * 128u;
    vb[j] = make_uint2(0, 0);
    if (pos < seq) vb[j] = ldg8(src);
  }
  if (stamp) dbg[9] = clk_after((uint32_t)pk[0]);

  // ---- 3. while they fly: the RoPE table and the e4m3 queries ----
  uint32_t qf[2][4];
  if (p.rope) rope_cs(seq, ifr, S.cs, lane);   // (every warp writes the same table)
  __syncwarp();
  {
    float x[16];
    bf8(qraw[0], x); bf8(qraw[1], x + 8);
    uint32_t w[4];
    norm_rope<16, 4>(x, 16 * tig, S.cs, p.rope != 0, 1.f, w, 0xffffffffu);
    qf[0][0] = w[0]; qf[0][1] = 0u; qf[0][2] = w[1]; qf[0][3] = 0u;
    qf[1][0] = w[2]; qf[1][1] = 0u; qf[1][2] = w[3]; qf[1][3] = 0u;
  }
  if (newK) {   // rmsnorm + RoPE / k_scale; bytes [16 tig, +16) of head hk of the new row
    float x[16];
    bf8(kraw[0], x); bf8(kraw[1], x + 8);
    uint32_t w[4];
    norm_rope<16, 4>(x, 16 * tig, S.cs, p.rope != 0, __fdividef(1.f, kscale), w, 0xFu << (4 * g));
    *reinterpret_cast<uint4*>(p.k_cache + loc * ROW + 64 * hk + 16 * tig) = make_uint4(w[0], w[1], w[2], w[3]);
    const bool j1 = (kn >> 3) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { kb[0][i] = j1 ? kb[0][i] : w[i]; kb[1][i] = j1 ? w[i] : kb[1][i]; }
  }
  if (newV) {   // v / v_scale, dims [8 g, +8) of head hk
    const float iv = __fdividef(1.f, vscale);
    float x[8];
    bf8(vraw, x);
    const uint2 nv = make_uint2(e4m3x4f(x[0] * iv, x[1] * iv, x[2] * iv, x[3] * iv), e4m3x4f(x[4] * iv, x[5] * iv, x[6] * iv, x[7] * iv));
    *reinterpret_cast<uint2*>(p.v_cache + loc * ROW + 64 * hk + 8 * g) = nv;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j == vslot) vb[j] = nv;
  }
  if (stamp) dbg[3] = clk_after(qf[1][2] ^ qf[0][0]);

  // ---- 4. S = Q K^T: rows g = q head 8 hk + g; columns = keys 8 j + 2 tig, + 1 ----
  if (stamp) dbg[2] = clk_after(kb[1][3] ^ kb[0][0] ^ vb[3].y);
  float c[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
    for (int s = 0; s < 2; ++s) mma_e4m3(c[j], qf[s], kb[j][2 * s], kb[j][2 * s + 1]);
  }
  if (stamp) dbg[4] = clk_after(fb(c[1][1]) ^ fb(c[0][0]));
  const float ssc = p.scale_log2 * kscale;
  float mm0;
  uint32_t pb[2];
  float l0 = 0.f;
  {
    float m0 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int pos = base + 8 * j + 2 * tig + e;
        if (pos > seq) c[j][e] = -INFINITY;
        m0 = fmaxf(m0, c[j][e]);
      }
    m0 = quad_max(m0);
    mm0 = m0 == -INFINITY ? 0.f : m0 * ssc;
    float pe[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) { pe[j][e] = ex2(fmaf(c[j][e], ssc, -mm0)); l0 += pe[j][e]; }
#pragma unroll
    for (int j = 0; j < 2; ++j) pb[j] = pack_h2(pe[j][0], pe[j][1]);
  }
  if (stamp) dbg[5] = clk_after(pb[1] ^ pb[0]);

  // ---- 5. O^T = V^T P^T: m-tile mt rows g / g + 8 = dims 8 g + 2 mt / + 1; columns = q heads 2 tig, + 1 ----
  float o[4][4];
  {
    uint32_t a[2][8];
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const uint2 v0 = vb[2 * kp], v1 = vb[2 * kp + 1];
      uint32_t x;
      x = prmt(v0.x, v1.x, 0x5140); a[kp][0] = cvt2(x); a[kp][1] = cvt2h(x);
      x = prmt(v0.x, v1.x, 0x7362); a[kp][2] = cvt2(x); a[kp][3] = cvt2h(x);
      x = prmt(v0.y, v1.y, 0x5140); a[kp][4] = cvt2(x); a[kp][5] = cvt2h(x);
      x = prmt(v0.y, v1.y, 0x7362); a[kp][6] = cvt2(x); a[kp][7] = cvt2h(x);
    }
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
      mma_f16(o[mt], a[0][2 * mt], a[0][2 * mt + 1], a[1][2 * mt], a[1][2 * mt + 1], pb[0], pb[1]);
    }
  }
  if (stamp) dbg[6] = clk_after(fb(o[3][3]) ^ fb(o[0][0]));
  {
    const float f0 = ex2(fminf(mm0, 126.f));
    l0 = quad_sum(l0) * f0;
    float fo[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) fo[e] = __shfl_sync(0xffffffffu, f0, 4 * (2 * tig + e));
    float* rw = &S.red[warp][0][0];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float* d = rw + (2 * tig + e) * RS + 8 * g;
      const float f = fo[e];
      *reinterpret_cast<float4*>(d) = make_float4(o[0][e] * f, o[0][2 + e] * f, o[1][e] * f, o[1][2 + e] * f);
      *reinterpret_cast<float4*>(d + 4) = make_float4(o[2][e] * f, o[2][2 + e] * f, o[3][e] * f, o[3][2 + e] * f);
    }
    if (tig == 0) rw[g * RS + 64] = l0;
  }
  __syncthreads();
  if (stamp) dbg[10] = clock64();
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");   // every peer's merge barrier is initialized
  if (stamp) dbg[11] = clock64();
  if (tid < 8 * 16) {   // push: owner hh = tid / 16 gets dims 4 (tid % 16) .. + 3 of q head hh (sum of the 8 warps)
    const int hh = tid >> 4, c4 = tid & 15;
    float4 v = *reinterpret_cast<const float4*>(&S.red[0][hh][4 * c4]);
#pragma unroll
    for (int w = 1; w < NW; ++w) {
      const float4 a = *reinterpret_cast<const float4*>(&S.red[w][hh][4 * c4]);
      v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
    }
    st_async_v4(mapa(smem_u32(&S.rb[rank][4 * c4]), hh), v, mapa(smem_u32(&S.mbar), hh));
  } else if (tid < 8 * 16 + 8) {
    const int hh = tid - 8 * 16;
    float l = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) l += S.red[w][hh][64];
    st_async_f(mapa(smem_u32(&S.rb[rank][64]), hh), l, mapa(smem_u32(&S.mbar), hh));
  }
  if (stamp) dbg[12] = clock64();
  if (warp == 0 && rank < NOWN) {   // owner of q head 8 hk + rank: lane holds dims 2 lane, 2 lane + 1
    const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(&graw);
    const float2 gf = __bfloat1622float2(gg);
    const float s0 = sigm(gf.x), s1 = sigm(gf.y);
    mbar_wait(&S.mbar, 0);
    if (stamp) dbg[13] = clock64();
    float ax = 0.f, ay = 0.f, l = 0.f;
#pragma unroll
    for (int s = 0; s < CS; ++s) {
      const float2 t = *reinterpret_cast<const float2*>(&S.rb[s][2 * lane]);
      ax += t.x; ay += t.y; l += S.rb[s][64];
    }
    const float sc = l > 0.f ? __fdividef(vscale, l) : 0.f;
    const float yx = ax * sc, yy = ay * sc;
    float ss = yx * yx + yy * yy;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (8 * hk + rank) * 64 + 2 * lane) = __floats2bfloat162_rn(yx * rn * s0, yy * rn * s1);
  }
  if (stamp) { dbg[7] = clock64(); dbg[1] = gtimer(); }
  if (fsink == 0x9e3779b9u && tid == 1023) p.out[0] = bf16();   // never (tid < 256): keeps the fence's clock read alive
}

template <bool DBG>
void k31_launch(const P31& p, cudaStream_t stream) {
  auto kern = k31v<DBG>;
  const int sm = (int)sizeof(Sm31);
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CS * p.Hkv, 1, 1);
  cfg.blockDim = dim3(NTH, 1, 1);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, p);
  TORCH_CHECK(err == cudaSuccess, "k31 cluster launch: ", cudaGetErrorString(err));
}
}  // namespace k31ns_r18fw2xd

void run30(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
           torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
           torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
           int64_t rope, double scale_log2, std::optional<torch::Tensor> dbg) {
  using namespace k31ns_r18fw2xd;
  P31 p;
  p.qkv = reinterpret_cast<const bf16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  TORCH_CHECK(Hq == 16 && Hkv == 2 && P > 0 && (P & (P - 1)) == 0 && window > 0 && window <= CS * KPC &&
              qkv.size(0) == 1 && out.size(1) == 1, "k31 covers one request, q_len 1, 16 / 2 heads, windows <= 2048");
  p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope;
  p.scale_log2 = (float)scale_log2;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (p.dbg) k31_launch<true>(p, st); else k31_launch<false>(p, st);
}
"""
K31_CPP_SRC = r"""
void run30(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
           torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
           torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
           int64_t rope, double scale_log2, std::optional<torch::Tensor> dbg);
"""
_K31 = []
_K31_OFF = []


def _k31_module():
    if not _K31:
        from torch.utils.cpp_extension import load_inline
        _K31.append(load_inline(name="okc_att31_r18fw2xd_3edb97a0", cpp_sources=K31_CPP_SRC, cuda_sources=K31_CUDA_SRC,
                                functions=["run30"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                                                                        "--expt-relaxed-constexpr"], verbose=False))
    return _K31[0]


def _k31_covers(cfg):
    P = cfg["page_size"]
    return (cfg["batch"] == 1 and cfg["q_len"] == 1 and 0 < cfg["window"] <= 2048 and cfg["rope_theta"]
            and cfg["head_dim"] == HEAD_DIM and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and P > 0
            and (P & (P - 1)) == 0)


def _k31_forward(data):
    cfg = data["config"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    out = torch.empty((1, 1, hq * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    _k31_module().run30(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
                        data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], qkv.device), out, hq, hkv,
                        cfg["page_size"], cfg["window"], 1, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, None)
    return out



# K6H2 (this submission): the K6 kernel for ONE request with two 16-CTA clusters per KV head, each owning 4 of the 8
# tokens (32 query rows in the 64-row wgmma tiles; the other 32 rows are zero padding whose softmax is skipped). Every
# cluster gathers all of its head's keys (as K6); the softmax, the query prologue and the DSMEM merge (2 rows per owner
# CTA) halve. Only the first cluster of a head writes the block's new rows to the cache. Same numerics as K6.
K6H2_CUDA_SRC = r"""#define R9_GE 1
// (r11 lane v1: V11_PR=1 V11_L2H=1 K6_NTH=384; r18 lane b1s: two-warp finalize)
#define R9_BF16 1

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#ifndef R9_H2A
#define R9_H2A 0
#endif
#ifndef R9_H2Q
#define R9_H2Q 0
#endif
#ifndef R9_BF16
#define R9_BF16 0
#endif
#ifndef R9_H2R
#define R9_H2R 0
#endif
#ifndef R9_GE
#define R9_GE 0
#endif

#ifndef K6_NTH
#define K6_NTH 384   // threads per CTA: 2 tile warpgroups + 2 prologue helper warpgroups
#endif

namespace {
typedef __nv_bfloat16 bf16;

// ---- helpers adapted from vjeux/okc-2026 (Apache-2.0) ----
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16h(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ uint4 ldg_kv(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void wgsync(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory"); }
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
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// K-major operand with 128-byte rows, 128B swizzle (8-row atoms of 1024 bytes)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_rs72(float* d, float* e, const uint32_t* a, uint64_t desc) {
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
// D[64x72] (+)= A[64x32] (e4m3, shared memory) * B[72x32]^T (e4m3, shared memory)
__device__ __forceinline__ void wgmma_ss72(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "%36, %37, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(scale_d));
}

// ---- cluster / DSMEM ----
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t a, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async_v4b(uint32_t a, uint4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t bf2u(float lo, float hi) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

constexpr int L = 8;            // q_len (verify block)
constexpr int TR = 80;          // rows of a K / V tile (72 key slots + 8 zero rows for the 16-key V transpose blocks)
constexpr int ROWB = 128;       // tile row stride: this KV head's 64 bytes in 16-byte chunks c ^ (row & 7), c < 4
constexpr int TILEB = TR * ROWB;
constexpr int VTB = 4608;       // one V^T buffer: 72 rows (64 dims + 8 rows of ones) x 64 keys, 64B swizzle
#if R9_BF16
constexpr int SLOTF = 68;       // one merge slice: 2 rows x 64 BF16 (32 floats each), then 2 row sums + 2 pad (272 bytes)
#else
constexpr int SLOTF = 132;      // one merge slice: 2 rows x 64 floats + 2 row sums + 2 pad (528 bytes)
#endif
constexpr int SBR = 72;         // row stride (floats) of a warpgroup's partial in shared memory (bank spread)
constexpr int SBW = 64 * SBR + 64;   // one warpgroup's partial: 64 rows, then the 64 row sums

struct P6 {
  const bf16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  bf16* out;
  long long* dbg;
  int B, Hq, Hkv, P, max_pages, window, rope, ld_qkv, lp, lrb, off32, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
};

struct Sm6 {
  uint8_t k[2][TILEB];          // per warpgroup: its K tile (128B swizzle, the QK^T B operand)
  uint8_t v[2][TILEB];          // per warpgroup: its V tile
  uint8_t vt[2][2][VTB];        // per warpgroup: V^T of keys 0..63 and of keys 64..95 (the PV B operand)
  uint8_t q8s[4096];            // e4m3 queries of this KV head: 64 rows (token j * 8 + head) x 64 dims, 64B swizzle
  float sb[2 * SBW];            // both warpgroups' rescaled partials, [row][dim] (row stride SBR), then the row sums
  float rb[16 * SLOTF];         // received slices of this CTA's 4 rows, one per sender
  alignas(16) bf16 qst[64 * 64];     // raw q rows
  alignas(16) bf16 kvst[16 * 64];    // raw new k rows (8) then v rows (8) of this KV head
  alignas(16) bf16 gst[4 * 64];      // gate rows of this CTA's 4 output rows
  alignas(16) uint8_t kn[L * 64];    // the block's new keys / values, e4m3
  alignas(16) uint8_t vn[L * 64];
  float cs[L * 32];
  float sn[L * 32];
  alignas(16) float ifreq[32];
  float scl[4];
  long long cloc[L];
  int idx[2][TR];
  uint64_t mbar;
};

// NTH threads: warpgroups 0 and 1 run the two tiles; every warp issues a share of the cold copies (a warp keeps only a
// few gathers in flight, so more issuing warps land the tiles sooner) and of the prologue math and the merge pushes.
// DBG (development builds): clock64 stamps of thread 0.

// ==== r18 fxr: FP16 QK^T scores + e4m3 P codes (FX & 1) ===============================================================
// P codes after ZhimaoL's vp2 (keell0renz/muse-open-kernel-challenge kernels/muse_attention_decode.py, Apache-2.0):
// t = max(fma(s, 8c, 1080 - 8d), 1024) in f16 has ulp 1 on [1024, 2048), so its low byte is the e4m3 code of 2^(s c - d)
// with a linear mantissa (exponent = floor, mantissa = 8 frac)
__device__ __forceinline__ void wgmma_ss72h_w(uint32_t* d, uint64_t da, uint64_t db) {   // D = A B (scale-d 0)
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17}, %18, %19, p, 1, 1;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
        "=r"(d[16]), "=r"(d[17])
      : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_ss72h_a(uint32_t* d, uint64_t da, uint64_t db) {   // D += A B
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17}, %18, %19, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17])
      : "l"(da), "l"(db));
}
__device__ __forceinline__ uint32_t fx_hmax2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t fx_hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint32_t fx_code(uint32_t h, uint32_t c8, uint32_t kc) {
  return fx_hmax2(fx_hfma2(h, c8, kc), 0x64006400u);
}
// ==== end r18 fxr helpers ============================================================================================

template <int CS, int NTH, bool SPEC, bool DBG, int FX>
__global__ void __launch_bounds__(NTH, 1) k6v(const __grid_constant__ P6 p) {
  constexpr bool FXR = (FX & 1) != 0;
  constexpr float FXSH = (FX & 4) ? 3.f : 8.f;
  // r18 lane J (k6front) cuts, see r18/k6f/kfp.py
  constexpr bool KB = (FX & 16) != 0, KQ = (FX & 32) != 0, KT = (FX & 64) != 0, KA = (FX & 128) != 0;
  constexpr bool KC = (FX & 256) != 0, KR = (FX & 512) != 0, KF = (FX & 1024) != 0, KS = (FX & 2048) != 0;
  constexpr bool KE = (FX & 4096) != 0, KG = (FX & 8192) != 0, KZ = (FX & 16384) != 0, KP = (FX & 32768) != 0;
  static_assert(!KG || KB, "KG refines KB");
  static_assert(!KZ || KG, "KZ needs KG");
  static_assert(!(KB || KQ || KT || KA || KC || KR || KF || KS || KE || KG || KZ || KP) || FXR, "k6front cuts assume FXR");
  static_assert(!KQ || NTH == 384, "KQ: one copy per thread needs 384 threads");
  static_assert(CS == 16, "4 output rows per CTA");
  static_assert(NTH % 128 == 0 && NTH >= 256, "whole warpgroups, two tiles");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Sm6& S = *reinterpret_cast<Sm6*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wg = warp >> 2, w4 = warp & 3, tw = tid & 127;
  const int g = lane >> 2, tig = lane & 3;
  const int rank = blockIdx.x;   // cluster dims (CS, 1, 1) and gridDim.x == CS
  const int h = blockIdx.y, b = (KB || KQ) ? 0 : (int)(blockIdx.z >> 1), hb = blockIdx.z & 1;   // (KB / KQ: b = 0, one request)   // hb: tokens 4 hb .. 4 hb + 3
  long long* dbg = DBG ? p.dbg + (long long)(blockIdx.x + CS * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 : nullptr;
  if (DBG && tid == 0) { dbg[0] = gtimer(); dbg[8] = clock64(); }

  int ke_seq = 0;   // (KE) the real length, loaded first
  if constexpr (KE) asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(ke_seq) : "l"(p.seq_lens + b));
  auto ke_arrive = [&]() {
    if (tid == 0) {   // the merge barrier: one local arrival (now) + every slice's bytes
      mbar_init_n(&S.mbar, 1);
      mbar_fence_init();
      mbar_expect_tx(&S.mbar, CS * SLOTF * 4);
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");   // peers wait on it before pushing
  };
  if constexpr (!KE) ke_arrive();   // (KE: after the first loads are issued)
#if R9_H2Q
  uint4 qra = make_uint4(0, 0, 0, 0), qrb = make_uint4(0, 0, 0, 0);   // raw q chunk of qrow(tid): row tid >> 2, dims 16 (tid & 3)
  if (tid < 256 && (((tid >> 5) & 1) == 0)) {
    const int rr = tid >> 2, q4 = tid & 3, j = 4 * hb + (rr >> 4), gg = rr & 7;
    const bf16* src = p.qkv + ((long long)b * L + j) * p.ld_qkv + (8 * h + gg) * 64 + q4 * 16;
    qra = __ldg(reinterpret_cast<const uint4*>(src));
    qrb = __ldg(reinterpret_cast<const uint4*>(src + 8));
  }
#endif
#if R9_H2R
  uint2 qr4[4];        // dims 16 kk + 4 tig .. + 3 of q head g, token 4 hb + (warp & 3) (tile threads)
  float2 ifq[4];       // inverse frequencies of pairs 8 kk + 2 tig, + 1
  uint32_t qa[2][4];   // A fragments of the two k-steps (rows g + 8 are padding: zero)
  if (tid < 256) {
    const int jq = 4 * hb + (warp & 3);
    const bf16* src = p.qkv + ((long long)b * L + jq) * p.ld_qkv + (8 * h + g) * 64 + 4 * tig;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) qr4[kk] = __ldg(reinterpret_cast<const uint2*>(src + 16 * kk));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) ifq[kk] = p.rope ? __ldg(reinterpret_cast<const float2*>(p.inv_freq + 8 * kk + 2 * tig)) : make_float2(0.f, 0.f);
  }
  auto qfrag = [&](int sq) {
    float x[16];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr4[kk].x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr4[kk].y));
      x[4 * kk] = f0.x; x[4 * kk + 1] = f0.y; x[4 * kk + 2] = f1.x; x[4 * kk + 3] = f1.y;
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
      const float pos = (float)(sq + 4 * hb + (warp & 3));
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float fr = (e & 1) ? ifq[e >> 1].y : ifq[e >> 1].x;
        const float ang = pos * fr;   // fp32 angle, as the reference builds it
        const float kq = rintf(ang * 0.15915493667125702f);   // Cody-Waite reduction mod 2 pi (vjeux)
        float rr = fmaf(-kq, 6.25f, ang);
        rr = fmaf(-kq, 0.03318530693650246f, rr);
        rr = fmaf(-kq, 2.430837753308879e-10f, rr);
        float sv, cv;
        __sincosf(rr, &sv, &cv);
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * cv - a1 * sv;
        x[2 * e + 1] = a0 * sv + a1 * cv;
      }
    }
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      qa[st][0] = e4m3x4f(x[8 * st], x[8 * st + 1], x[8 * st + 2], x[8 * st + 3]);
      qa[st][1] = 0u;
      qa[st][2] = e4m3x4f(x[8 * st + 4], x[8 * st + 5], x[8 * st + 6], x[8 * st + 7]);
      qa[st][3] = 0u;
    }
  };
#endif
#if R9_H2A
  float ifr_t = 0.f;
  if (tid < 256 && p.rope) ifr_t = __ldg(p.inv_freq + (tid & 31));
  for (int e = tid; e < 640; e += NTH) {   // V^T constant rows (ones for the row sums; keys 64..95 zero)
    const int w = e >= 320, f = e - 320 * w;
    const uint4 ones = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    if (f < 32) reinterpret_cast<uint4*>(S.vt[w][0] + 4096)[f] = ones;
    else if (f < 64) reinterpret_cast<uint4*>(S.vt[w][1] + 4096)[f - 32] = ones;
    else reinterpret_cast<uint4*>(S.vt[w][1])[f - 64] = make_uint4(0, 0, 0, 0);
  }
  auto rope_tab = [&](int sq) {   // thread t < 256: token t >> 5, pair t & 31
    if (tid < 256 && p.rope) {
      const float ang = (float)(sq + (tid >> 5)) * ifr_t;   // fp32 angle, as the reference builds it
      const float kq = rintf(ang * 0.15915493667125702f);   // Cody-Waite reduction mod 2 pi (vjeux)
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      float sv, cv;
      __sincosf(rr, &sv, &cv);
      S.cs[tid] = cv;
      S.sn[tid] = sv;
    }
  };
#endif

  // ---- 1. page indices of both tiles (speculated length for one request with page size 1, whose page_table is
  // seq + L wide: checked against the real length before any K / V address is formed); raw q rows of this KV head,
  // its new k / v rows, the gate rows of this CTA's output rows, constants ----
  const int seq_ld = KE ? ke_seq : __ldg(p.seq_lens + b);
  const int* pt_row = p.page_table + (long long)b * p.max_pages;
  auto ranges = [&](int sq, int& lo_, int& C_) {
    lo_ = p.window ? max(0, sq + 1 - p.window) : 0;
    C_ = (sq + L - lo_ + 2 * CS - 1) / (2 * CS);   // keys per warpgroup (<= 65: the host checks)
  };
  int seq = SPEC ? p.max_pages - L : seq_ld;
  int lo, C;
  auto issue_idx = [&]() {
    ranges(seq, lo, C);
    if (tid < 2 * TR) {
      const int w = tid >= TR, r = tid - TR * w, pos = lo + (2 * rank + w) * C + r;
      if (r < C && pos < seq) cp_async4(smem_u32(&S.idx[w][r]), pt_row + (pos >> p.lp));
    }
    cp_commit();
  };
  constexpr int NPG = (2 * TR * 4 + NTH - 1) / NTH;   // units per thread
  int pgr[NPG];
  auto load_pg = [&]() {
    ranges(seq, lo, C);
#pragma unroll
    for (int k = 0; k < NPG; ++k) {
      const int u = tid + k * NTH;
      pgr[k] = 0;
      if (u < 2 * TR * 4) {
        const int w = u >= TR * 4, r = (u - TR * 4 * w) >> 2;
        const int start = lo + (2 * rank + w) * C, pos = start + r;
        const int cend = min(min(start + C, seq + L), seq);
        if (r < C && pos < cend) pgr[k] = __ldg(pt_row + ((KB && SPEC) ? pos : (pos >> p.lp)));
      }
    }
  };
  int gp[NPG];   // (KG) unit geometry, once per length: position, tile destination, copy / zero flags
  uint32_t gd[NPG];
  bool gv[NPG], gz[NPG];
  auto geom = [&]() {
    ranges(seq, lo, C);
#pragma unroll
    for (int k = 0; k < NPG; ++k) {   // (branch-free: the page-id loads can issue as soon as their predicate is ready)
      const int u = tid + k * NTH;
      const bool in = (k == 0 && NTH <= 2 * TR * 4) || u < 2 * TR * 4;
      const int w = u >= TR * 4, r = (u - TR * 4 * w) >> 2;
      const int start = lo + (2 * rank + w) * C, pos = start + r;
      const int endk = min(start + C, seq + L);
      gp[k] = pos;
      gv[k] = in && r < C && pos < min(endk, seq);
      gz[k] = in && (r >= C || pos >= endk);
      gd[k] = smem_u32(S.k[w]) + r * ROWB + (((tid & 3) ^ (r & 7)) << 4);
    }
  };
  auto load_pg_g = [&]() {
#pragma unroll
    for (int k = 0; k < NPG; ++k) pgr[k] = gv[k] ? __ldg(pt_row + (SPEC ? gp[k] : (gp[k] >> p.lp))) : 0;
  };
  if constexpr (KG) { geom(); load_pg_g(); } else { load_pg(); }
  float kt_ifr = 0.f;   // (KT) inverse frequency of RoPE pair tid & 31
  if constexpr (KT) {
    if (tid < 256 && p.rope) kt_ifr = __ldg(p.inv_freq + (tid & 31));
  }
  cp_commit();   // (empty group: keeps the group count of the base)
  if constexpr (KQ) {   // (KQ) one copy per thread; b = 0
    if (tid < 256) {   // the 32 real q rows (wgmma row 16 (i >> 3) + (i & 7)), 8 chunks each
      const int i = tid >> 3, ch = tid & 7, rr = 16 * (i >> 3) + (i & 7);
      cp_async16(smem_u32(&S.qst[rr * 64 + ch * 8]), p.qkv + (long long)(4 * hb + (i >> 3)) * p.ld_qkv + (8 * h + (i & 7)) * 64 + ch * 8);
    } else {           // threads 256..383: the block's new k rows (8) then v rows (8) of this KV head
      const int f = tid - 256, rr = f >> 3, ch = f & 7, jj = rr & 7;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]),
                 p.qkv + (long long)jj * p.ld_qkv + ((rr >> 3) ? p.Hq + p.Hkv : p.Hq) * 64 + h * 64 + ch * 8);
      const int x = f & 31, wq = f >> 5;   // one more copy on some lanes of each helper warp
      if (wq == 0) {
        if (x < 16) {   // gate rows of this CTA's 2 output rows
          const int i = x >> 3, c2 = x & 7, row = 2 * rank + i, j = 4 * hb + (row >> 3), gg = row & 7;
          cp_async16(smem_u32(&S.gst[i * 64 + c2 * 8]), p.qkv + (long long)j * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (8 * h + gg) * 64 + c2 * 8);
        }
      } else if (wq == 1) {
        if (x < 8) cp_async8(smem_u32(&S.cloc[x]), p.cache_loc + x);
      } else if (wq == 2) {
        if (x < 2) cp_async4(smem_u32(&S.scl[x]), x ? p.v_scale : p.k_scale);
      } else {
        if (!KT && x < 8) cp_async16(smem_u32(&S.ifreq[x * 4]), p.inv_freq + x * 4);
      }
    }
    cp_commit();
  } else {
    const long long tok0 = (long long)b * L;
    for (int e = tid; e < 690; e += NTH) {   // 512 q chunks, 128 new k / v chunks, 32 gate chunks, constants
      if (e < 512) {
        const int rr = e >> 3, ch = e & 7, j = 4 * hb + (rr >> 4), gg = rr & 7;   // (wgmma row rr; rows 16 w + 8 .. are padding)
        if (((rr >> 3) & 1) == 0 && !R9_H2Q && !R9_H2R)
          cp_async16(smem_u32(&S.qst[rr * 64 + ch * 8]), p.qkv + (tok0 + j) * p.ld_qkv + (8 * h + gg) * 64 + ch * 8);
      } else if (e < 640) {
        const int f = e - 512, rr = f >> 3, ch = f & 7, kind = rr >> 3, jj = rr & 7;
        const int col = (kind ? p.Hq + p.Hkv : p.Hq) * 64 + h * 64 + ch * 8;
        cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (tok0 + jj) * p.ld_qkv + col);
      } else if (e < 672) {
        const int f = e - 640, i = f >> 3, ch = f & 7, row = 2 * rank + i, j = 4 * hb + (row >> 3), gg = row & 7;
        if (i < 2)
          cp_async16(smem_u32(&S.gst[i * 64 + ch * 8]),
                     p.qkv + (tok0 + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (8 * h + gg) * 64 + ch * 8);
      } else if (e < 680) {
        cp_async16(smem_u32(&S.ifreq[(e - 672) * 4]), p.inv_freq + (e - 672) * 4);
      } else if (e == 680) {
        cp_async4(smem_u32(&S.scl[0]), p.k_scale);
      } else if (e == 681) {
        cp_async4(smem_u32(&S.scl[1]), p.v_scale);
      } else {
        cp_async8(smem_u32(&S.cloc[e - 682]), p.cache_loc + tok0 + (e - 682));
      }
    }
    cp_commit();
  }
#if R9_H2A
  rope_tab(seq);
#endif
  if constexpr (KZ) {   // (KZ) zero rows now: they need no page id (re-issued after a full wait if the speculation misses)
#pragma unroll
    for (int k = 0; k < NPG; ++k)
      if (gz[k]) { cp_async16_zero(gd[k], p.k_cache); cp_async16_zero(gd[k] + 2 * TILEB, p.v_cache); }
  }
  if constexpr (KE) ke_arrive();
  bool kg_miss = false;
  if (SPEC && seq != seq_ld) {   // speculation missed: the real length's page indices (nothing global written yet)
    seq = seq_ld;
    if constexpr (KG) { kg_miss = true; geom(); load_pg_g(); } else { load_pg(); }
  }
#if R9_H2R == 1
  if (tid < 256) qfrag(seq);
#endif
#if R9_H2Q == 1
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  auto qrow = [&](int t) {   // 64 rows, four threads per row (16 dims each): unit RMS (the qk scale goes into the
                             // scores), RoPE, e4m3
    const int rr = t >> 2, q4 = t & 3, j = 4 * hb + (rr >> 4);
    if ((rr >> 3) & 1) {   // padding row
      *reinterpret_cast<uint4*>(S.q8s + rr * 64 + ((q4 ^ ((rr >> 1) & 3)) << 4)) = make_uint4(0, 0, 0, 0);
      return;
    }
#if R9_H2Q
    const uint4 qa = qra, qb = qrb;
#else
    const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst[rr * 64 + q4 * 16]);
    const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst[rr * 64 + q4 * 16 + 8]);
#endif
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
    *reinterpret_cast<uint4*>(S.q8s + rr * 64 + ((q4 ^ ((rr >> 1) & 3)) << 4)) =
        make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                   e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
  };
  if (tid < 256) qrow(tid);
#endif
  if (DBG && tid == 0) dbg[9] = clock64();

  // ---- 2. both tiles' K / V rows: 2 x 80 rows x (4 K + 4 V) 16-byte chunks, zeros past each warpgroup's keys, the
  // block's new rows left for the patch below; every thread a share ----
  constexpr int NU = (2 * TR * 4 + NTH - 1) / NTH;
  if constexpr (KG) {   // (KG) the geometry from geom(); (KZ) zero rows already issued unless the speculation missed
    static_assert(NPG == NU, "one geometry per unit");
    const int cc = tid & 3;
    const uint8_t* kb0 = p.k_cache + h * 64 + cc * 16;
    const uint8_t* vb0 = p.v_cache + h * 64 + cc * 16;
    const uint32_t rbt = (uint32_t)p.row_bytes;
    if constexpr (KZ) { if (kg_miss) { cp_commit(); cp_wait<0>(); } }   // (wait_all: the early zero rows are in no group yet)
#pragma unroll
    for (int k = 0; k < NPG; ++k) {
      if (gv[k]) {
        const uint32_t row = SPEC ? (uint32_t)pgr[k] : (((uint32_t)pgr[k] << p.lp) + (uint32_t)(gp[k] & (p.P - 1)));
        cp_async16h(gd[k], kb0 + (uint64_t)row * rbt);
        cp_async16h(gd[k] + 2 * TILEB, vb0 + (uint64_t)row * rbt);
      } else if (gz[k] && (!KZ || kg_miss)) {
        cp_async16_zero(gd[k], p.k_cache);
        cp_async16_zero(gd[k] + 2 * TILEB, p.v_cache);
      }
    }
    cp_commit();
  } else if constexpr (KB) {   // (KB) DKF-style addresses: per-lane bases, one IMAD.WIDE.U32 per copy
    const int cc = tid & 3;   // every unit of this thread has chunk tid & 3 (TR * 4 and NTH are multiples of 4)
    const uint8_t* kb0 = p.k_cache + h * 64 + cc * 16;
    const uint8_t* vb0 = p.v_cache + h * 64 + cc * 16;
    const uint32_t rbt = (uint32_t)p.row_bytes;
#pragma unroll
    for (int k = 0; k < NU; ++k) {
      const int u = tid + k * NTH;
      if (u < 2 * TR * 4) {
        const int w = u >= TR * 4, r = (u - TR * 4 * w) >> 2;
        const int start = lo + (2 * rank + w) * C, pos = start + r;
        const int endk = min(start + C, seq + L), cend = min(endk, seq);
        const uint32_t dst = smem_u32(S.k[w]) + r * ROWB + ((cc ^ (r & 7)) << 4);
        if (r < C && pos < cend) {
          const uint32_t row = SPEC ? (uint32_t)pgr[k] : (((uint32_t)pgr[k] << p.lp) + (uint32_t)(pos & (p.P - 1)));
          cp_async16h(dst, kb0 + (uint64_t)row * rbt);
          cp_async16h(dst + 2 * TILEB, vb0 + (uint64_t)row * rbt);
        } else if (r >= C || pos >= endk) {
          cp_async16_zero(dst, p.k_cache);
          cp_async16_zero(dst + 2 * TILEB, p.v_cache);
        }
      }
    }
    cp_commit();
  } else {
    auto kvcp = [&](int k, int kind) {   // kind 0: K chunk, 1: V chunk of unit tid + k NTH
      const int u = tid + k * NTH;
      if (u >= 2 * TR * 4) return;
      const int w = u >= TR * 4, f = u - TR * 4 * w, r = f >> 2, cc = f & 3;
      const int start = lo + (2 * rank + w) * C;
      const int endk = min(start + C, seq + L), cend = min(endk, seq);
      const int pos = start + r;
      const uint32_t dst = smem_u32((kind == 0 ? S.k[w] : S.v[w]) + r * ROWB + ((cc ^ (r & 7)) << 4));
      const uint8_t* base = kind == 0 ? p.k_cache : p.v_cache;
      if (r < C && pos < cend) {
        int pg = 0;
#pragma unroll
        for (int kk = 0; kk < NU; ++kk) if (kk == k) pg = pgr[kk];
        const uint8_t* src;
        if (p.off32) {
          const uint32_t off = ((((uint32_t)pg << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(h * 64 + cc * 16);
          src = base + off;
        } else {
          const long long row = ((long long)pg << p.lp) + (pos & (p.P - 1));
          src = base + row * p.row_bytes + h * 64 + cc * 16;
        }
        cp_async16h(dst, src);
      } else if (r >= C || pos >= endk) {
        if (kind == 0) {
          if (!(0 && C >= 64)) cp_async16_zero(dst, base);
        } else {
          if (!0) cp_async16_zero(dst, base);
        }
      }
    };
#pragma unroll
    for (int k = 0; k < NU; ++k) { kvcp(k, 0); kvcp(k, 1); }
    cp_commit();
  }
  if (DBG && tid == 0) dbg[2] = clock64();
  bool kt_new = true;   // (KA / KC) this CTA's keys include some of the block's new rows
  if constexpr (KA || KC) {
    const int c0 = lo + 2 * rank * C, c1 = min(c0 + 2 * C, seq + L);
    kt_new = max(c0, seq) < c1;
  }
  if constexpr (KT) {   // (KT) RoPE table + V^T constant rows now; cp_wait<1> + one barrier publish them
    if (tid < 256 && p.rope) {   // token j = tid >> 5, pair tid & 31
      const int j = tid >> 5;
      if (!KA || kt_new || (j >> 2) == hb) {
        const float ang = (float)(seq + j) * kt_ifr;   // fp32 angle, as the reference builds it
        const float kq = rintf(ang * 0.15915493667125702f);   // Cody-Waite reduction mod 2 pi (vjeux)
        float rr = fmaf(-kq, 6.25f, ang);
        rr = fmaf(-kq, 0.03318530693650246f, rr);
        rr = fmaf(-kq, 2.430837753308879e-10f, rr);
        float sv, cv;
        __sincosf(rr, &sv, &cv);
        S.cs[tid] = cv;
        S.sn[tid] = sv;
      }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {   // V^T constant rows (ones for the row sums; keys 64..95 zero)
      const int e = tid + k * NTH;
      if (e < 640) {
        const int w = e >= 320, f = e - 320 * w;
        const uint4 ones = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
        if (f < 32) reinterpret_cast<uint4*>(S.vt[w][0] + 4096)[f] = ones;
        else if (f < 64) reinterpret_cast<uint4*>(S.vt[w][1] + 4096)[f - 32] = ones;
        else reinterpret_cast<uint4*>(S.vt[w][1])[f - 64] = make_uint4(0, 0, 0, 0);
      }
    }
  }
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");   // every peer's merge barrier is initialized (r18: early)
  cp_wait<1>();   // the q / new-row / constant group
  __syncthreads();
  if (DBG && tid == 0) dbg[3] = clock64();

  // ---- 3. RoPE table, V^T constant rows (ones for the row sums; keys 64..95 zero except the transposed 16) ----
#if R9_H2Q != 1
  const float kscale = S.scl[0], vscale = S.scl[1];
#endif
#if !R9_H2A
  if constexpr (!KT) {
  for (int e = tid; e < 256 + 640; e += NTH) {
    if (e < 256) {
      if (p.rope) {
        const int j = e >> 5, i = e & 31;
        const float ang = (float)(seq + j) * S.ifreq[i];   // fp32 angle, as the reference builds it
        const float kq = rintf(ang * 0.15915493667125702f);   // Cody-Waite reduction mod 2 pi (vjeux)
        float rr = fmaf(-kq, 6.25f, ang);
        rr = fmaf(-kq, 0.03318530693650246f, rr);
        rr = fmaf(-kq, 2.430837753308879e-10f, rr);
        float sv, cv;
        __sincosf(rr, &sv, &cv);
        S.cs[e] = cv;
        S.sn[e] = sv;
      }
    } else {
      const int f0 = e - 256, w = f0 >= 320, f = f0 - 320 * w;
      const uint4 ones = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
      if (f < 32) reinterpret_cast<uint4*>(S.vt[w][0] + 4096)[f] = ones;
      else if (f < 64) reinterpret_cast<uint4*>(S.vt[w][1] + 4096)[f - 32] = ones;
      else reinterpret_cast<uint4*>(S.vt[w][1])[f - 64] = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();
  }
#endif
  if (DBG && tid == 0) dbg[4] = clock64();

  // ---- 4. queries -> e4m3 (threads 0..255); the block's new keys / values (threads 256..383, or 0..127 after the
  // queries with 256 threads) ----
#if R9_H2Q != 1
  auto qrow = [&](int t) {   // 64 rows, four threads per row (16 dims each): unit RMS (the qk scale goes into the
                             // scores), RoPE, e4m3
    const int rr = t >> 2, q4 = t & 3, j = 4 * hb + (rr >> 4);
    if ((rr >> 3) & 1) {   // padding row
      *reinterpret_cast<uint4*>(S.q8s + rr * 64 + ((q4 ^ ((rr >> 1) & 3)) << 4)) = make_uint4(0, 0, 0, 0);
      return;
    }
#if R9_H2Q
    const uint4 qa = qra, qb = qrb;
#else
    const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst[rr * 64 + q4 * 16]);
    const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst[rr * 64 + q4 * 16 + 8]);
#endif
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
    float cq[8], sq[8];   // (KS) this thread's RoPE pairs, read ahead of the norm
    if constexpr (KS) {   // (asm: keeps the loads ahead of the norm, outside the p.rope branch)
      const uint32_t ca = smem_u32(&S.cs[j * 32 + q4 * 8]), sa = smem_u32(&S.sn[j * 32 + q4 * 8]);
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(cq[0]), "=f"(cq[1]), "=f"(cq[2]), "=f"(cq[3]) : "r"(ca));
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(cq[4]), "=f"(cq[5]), "=f"(cq[6]), "=f"(cq[7]) : "r"(ca + 16));
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(sq[0]), "=f"(sq[1]), "=f"(sq[2]), "=f"(sq[3]) : "r"(sa));
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(sq[4]), "=f"(sq[5]), "=f"(sq[6]), "=f"(sq[7]) : "r"(sa + 16));
    }
    float ss;
    if constexpr (KS) {   // four accumulator chains
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
      for (int e = 0; e < 16; e += 4) { s0 += x[e] * x[e]; s1 += x[e + 1] * x[e + 1]; s2 += x[e + 2] * x[e + 2]; s3 += x[e + 3] * x[e + 3]; }
      ss = (s0 + s1) + (s2 + s3);
    } else {
      ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = q4 * 8 + e;
        const float c = KS ? cq[e] : S.cs[j * 32 + i], sn = KS ? sq[e] : S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    *reinterpret_cast<uint4*>(S.q8s + rr * 64 + ((q4 ^ ((rr >> 1) & 3)) << 4)) =
        make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                   e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
  };
#endif
  auto kvrow = [&](int t) {   // new keys (rmsnorm, RoPE) / values of this KV head -> e4m3; this CTA's ones to the cache
    const int rr = t >> 3, part = t & 7, kind = rr >> 3, jj = rr & 7;
    const uint4 kvv = *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + part * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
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
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float sc;
    if (kind == 0) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = part * 4 + e;
          const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      sc = __fdividef(1.f, kscale);   // (exact for the power-of-two scales)
    } else {
      sc = __fdividef(1.f, vscale);
    }
    const uint32_t w0 = e4m3x4f(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
    const uint32_t w1 = e4m3x4f(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
    if constexpr (!KP) *reinterpret_cast<uint2*>((kind == 0 ? S.kn : S.vn) + jj * 64 + part * 8) = make_uint2(w0, w1);
    const int pos = seq + jj;
    const int c0 = lo + 2 * rank * C, c1 = min(c0 + 2 * C, seq + L);   // this CTA's keys
    if constexpr (KP) {   // (KP) straight into this CTA's tile row (the K / V copies skip the new rows): no patch
      if (pos >= c0 && pos < c1) {
        const int w = (pos - c0) >= C, r = pos - c0 - w * C;
        *reinterpret_cast<uint2*>((kind == 0 ? S.k[w] : S.v[w]) + r * ROWB + (((part >> 1) ^ (r & 7)) << 4) + ((part & 1) << 3)) =
            make_uint2(w0, w1);
      }
    }
    if (hb == 0 && pos >= c0 && pos < c1) {
      const long long row = S.cloc[jj];
      uint8_t* g8 = (kind == 0 ? p.k_cache : p.v_cache) + row * p.row_bytes + h * 64 + part * 8;
      *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
    }
  };
#if R9_H2Q != 1 && !R9_H2R
  if constexpr (KR) {   // (KR) real rows only, on warps 0-3: base thread index with bit 5 clear
    if (tid < 128) qrow(((tid >> 5) << 6) | (tid & 31));
  } else {
  if (tid < 256) qrow(tid);
  }
#endif
#if R9_H2R == 2
  if (tid < 256) qfrag(seq);
#endif
  if constexpr (NTH >= 384) {
    if (tid >= 256 && tid < 384 && (!KC || kt_new)) kvrow(tid - 256);
  } else {
    if (tid < 128) kvrow(tid);
  }
  if constexpr (!KF) fence_proxy_async();   // q8s (st.shared) is read by the QK^T wgmma (KF: the fence below covers it)
  if (DBG && tid == 0) dbg[5] = clock64();
  cp_wait<0>();          // this thread's K / V copies
  fence_proxy_async();   // (cp.async writes are generic-proxy; the wgmmas read the tiles)
  __syncthreads();
  if (DBG && tid == 0) dbg[10] = clock64();
  seq = seq_ld;
  const int start = lo + (2 * rank + wg) * C;
  const int endk = min(start + C, seq + L);   // this warpgroup's keys [start, endk): cached below seq, new from seq on
  if (!KP && wg < 2 && (!KC || kt_new)) {   // the block's new rows of this warpgroup's keys into its tile
    const int nlo = max(start, seq), n = endk - nlo;
    for (int e = tw; e < n * 8; e += 128) {
      const int pos = nlo + (e >> 3), c = e & 7, cc = c & 3, r = pos - start, jn = pos - seq;
      *reinterpret_cast<uint4*>((c < 4 ? S.k[wg] : S.v[wg]) + r * ROWB + ((cc ^ (r & 7)) << 4)) =
          *reinterpret_cast<const uint4*>((c < 4 ? S.kn : S.vn) + jn * 64 + cc * 16);
    }
    if (n > 0) {
      fence_proxy_async();
      wgsync(wg);
    }
  }
  if (DBG && tid == 0) dbg[11] = clock64();

  // ---- 5. tile (warpgroups 0 and 1): QK^T, mask, softmax, P.V ----
  float o[32], lacc[4];
  float cr0 = 0.f, cr1 = 0.f;
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) lacc[e] = 0.f;
  const float ssc = p.scale_log2 * kscale;   // raw e4m3 score -> log2 units
  if (wg < 2) {
  {
    float s[36];
    uint32_t hs[18];   // (r18 fxr) f16x2 scores
    if constexpr (!FXR) {
#pragma unroll
    for (int e = 0; e < 36; ++e) s[e] = 0.f;
    }
    const uint64_t qd = desc_sw64(smem_u32(S.q8s)), kd = desc_sw128(smem_u32(S.k[wg]));
    wgmma_fence();
#if R9_H2R
    (void)qd;
    wgmma_rs72(s, s + 32, qa[0], kd);
    wgmma_rs72(s, s + 32, qa[1], kd + 2);
#else
    if constexpr (FXR) { wgmma_ss72h_w(hs, qd, kd); wgmma_ss72h_a(hs, qd + 2, kd + 2); } else {
    wgmma_ss72(s, qd, kd, 0);
    wgmma_ss72(s, qd + 2, kd + 2, 1);
    }
#endif
    wgmma_commit();
    {   // meanwhile: V -> V^T (e4m3, keys in P-register order: k = 4q + 2h + b for key = 8h + 2q + b in each 16-key
        // block), two ldmatrix.trans + byte permutes + stmatrix per 16-key block (vjeux's transpose, one KV head)
      const int vw = lane >> 2;
      const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
      const int vkey = 16 * w4 + 8 * ((lane >> 3) & 1) + (lane & 7);
      const uint32_t vld = vkey * ROWB + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4);
      const int stj = lane & 7, stm = lane >> 3;
      const uint32_t vst = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((w4 ^ (stj & 3)) << 4);
      const uint32_t vsrc = smem_u32(S.v[wg]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld ^ 32u) : vld), r0, r1, r2, r3);
        stsm_x4(smem_u32(S.vt[wg][0]) + vst + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                prmt(r2, r3, vsel1));
      }
      if (w4 < 2) {   // keys 64..79 (block 0 of the second buffer): dims half u = w4 by warps 0 and 1
        const int u = w4;
        const uint32_t vld0 = (8 * ((lane >> 3) & 1) + (lane & 7)) * ROWB + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4);
        const uint32_t vst0 = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((stj & 3) << 4);
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + 64 * ROWB + (u ? (vld0 ^ 32u) : vld0), r0, r1, r2, r3);
        stsm_x4(smem_u32(S.vt[wg][1]) + vst0 + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                prmt(r2, r3, vsel1));
      }
      fence_proxy_async();   // V^T (st.shared) is read by the PV wgmma
    }
    wgmma_wait<0>();
    if constexpr (FXR) {
#pragma unroll
      for (int e = 0; e < 18; ++e) asm volatile("" : "+r"(hs[e]));
    } else {
#pragma unroll
    for (int e = 0; e < 36; ++e) reg_fence(s[e]);
    }
    if (DBG && tid == 0) dbg[12] = clock64();
    // mask: token j sees keys (seq + j - window, seq + j], within this warpgroup's [start, endk). Interior tiles (every
    // key visible to every token: past the last token's window start, before the first token's position) mask only
    // the columns past the warpgroup's C keys
    const bool interior = (!p.window || start >= seq + (L - 1) - p.window + 1) && start + C - 1 <= seq && endk == start + C;
    if (interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (64 + 2 * tig + e >= C) { if constexpr (FXR) hs[16 + hf] = e ? ((hs[16 + hf] & 0x0000FFFFu) | 0xFC000000u) : ((hs[16 + hf] & 0xFFFF0000u) | 0x0000FC00u); else s[32 + 2 * hf + e] = -INFINITY; }
    } else
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int pj = seq + 4 * hb + w4;
      const int vlo = (p.window ? max(start, pj - p.window + 1) : start) - start;
      const int vhi = min(endk - 1, pj) - start;
#pragma unroll
      for (int t = 0; t < 9; ++t)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int col = 8 * t + 2 * tig + e;
          if (col < vlo || col > vhi) { if constexpr (FXR) hs[2 * t + hf] = e ? ((hs[2 * t + hf] & 0x0000FFFFu) | 0xFC000000u) : ((hs[2 * t + hf] & 0xFFFF0000u) | 0x0000FC00u); else s[4 * t + 2 * hf + e] = -INFINITY; }
        }
    }
    float mlo = -INFINITY;
    if constexpr (FXR) {
      uint32_t a0 = fx_hmax2(hs[0], hs[2]), a1 = fx_hmax2(hs[4], hs[6]), a2 = fx_hmax2(hs[8], hs[10]), a3 = fx_hmax2(hs[12], hs[14]);
      a0 = fx_hmax2(fx_hmax2(a0, a1), fx_hmax2(fx_hmax2(a2, a3), hs[16]));
      mlo = fmaxf(__half2float(__ushort_as_half((unsigned short)(a0 & 0xffffu))), __half2float(__ushort_as_half((unsigned short)(a0 >> 16))));
    } else {
#pragma unroll
    for (int t = 0; t < 9; ++t) mlo = fmaxf(mlo, fmaxf(s[4 * t], s[4 * t + 1]));
    }
    mlo = quad_max(mlo) * ssc;
    cr0 = (mlo == -INFINITY) ? 0.f : mlo;
    cr1 = 0.f;
    uint32_t pa[3][4];
    if constexpr (FXR) {   // (r18 fxr) codes of the live row (g); rows g + 8 are padding (P = 0)
      const __half kh = __float2half_rn(fminf(fmaxf(1080.f - 8.f * (cr0 - FXSH), -60000.f), 60000.f));
      cr0 = (1080.f - __half2float(kh)) * 0.125f;
      const uint32_t kc = (uint32_t)__half_as_ushort(kh) * 0x10001u;
      const uint32_t c8 = (uint32_t)__half_as_ushort(__float2half_rn(8.f * ssc)) * 0x10001u;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        pa[kk][0] = prmt(fx_code(hs[8 * kk], c8, kc), fx_code(hs[8 * kk + 2], c8, kc), 0x6420u);
        pa[kk][1] = 0u;
        pa[kk][2] = prmt(fx_code(hs[8 * kk + 4], c8, kc), fx_code(hs[8 * kk + 6], c8, kc), 0x6420u);
        pa[kk][3] = 0u;
      }
      pa[2][0] = prmt(fx_code(hs[16], c8, kc), 0u, 0x4420u);
    } else {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const float* sv = s + 16 * kk;
      pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -cr0)), ex2(fmaf(sv[1], ssc, -cr0)), ex2(fmaf(sv[4], ssc, -cr0)), ex2(fmaf(sv[5], ssc, -cr0)));
      pa[kk][1] = 0u;
      pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -cr0)), ex2(fmaf(sv[9], ssc, -cr0)), ex2(fmaf(sv[12], ssc, -cr0)), ex2(fmaf(sv[13], ssc, -cr0)));
      pa[kk][3] = 0u;
    }
    // keys 64.. : C <= 65 keys per warpgroup (the host checks), so only column 64 (lane tig 0, element 0) can be live
    pa[2][0] = e4m3x4f(ex2(fmaf(s[32], ssc, -cr0)), 0.f, 0.f, 0.f);
    }
    pa[2][1] = 0u;
    pa[2][2] = 0u;
    pa[2][3] = 0u;
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    if (DBG && tid == 0) dbg[6] = clock64();
    wgsync(wg);   // every warp's V^T written (and fenced)
    const uint64_t vda = desc_sw64(smem_u32(S.vt[wg][0])), vdb = desc_sw64(smem_u32(S.vt[wg][1]));
    wgmma_fence();
    wgmma_rs72(o, lacc, pa[0], vda);
    wgmma_rs72(o, lacc, pa[1], vda + 2);
    wgmma_rs72(o, lacc, pa[2], vdb);
    wgmma_commit();
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  }
  if (DBG && tid == 0) dbg[13] = clock64();

  // ---- 6. merge: rescale to 2^0; both warpgroups' partials to shared memory; every thread pushes 16-byte chunks of
  // their sum to the owning CTAs (st.async, one 1040-byte slice per sender and owner: each warp 512 contiguous bytes
  // to one owner); owners wait for all CS slices on their own mbarrier, then finalize their 4 rows ----
  if (wg < 2) {
    const float f0 = ex2(fminf(cr0, 126.f)), f1 = ex2(fminf(cr1, 126.f));
    const int r0 = 16 * w4 + g;   // rows r0 (token 2 w4) and r0 + 8 (token 2 w4 + 1), head g
    float* sw = &S.sb[wg * SBW];
#pragma unroll
    for (int hf = 0; hf < 1; ++hf) {   // (rows r0 + 8 are padding: P = 0 there, and the push never reads them)
      const float f = hf ? f1 : f0;
      float* row = sw + (r0 + 8 * hf) * SBR;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        *reinterpret_cast<float2*>(row + 8 * t + 2 * tig) = make_float2(o[4 * t + 2 * hf] * f, o[4 * t + 2 * hf + 1] * f);
    }
    if (tig == 0) sw[64 * SBR + r0] = lacc[0] * f0;
  }
  __syncthreads();
  {
    const uint32_t bar_l = smem_u32(&S.mbar);
#if R9_BF16
    for (int e = tid; e < 256 + 16; e += NTH) {   // 8 dims (16 bytes of BF16) per push; row sums FP32
      if (e >= 256) {
        const int q = e - 256, r64 = 16 * ((2 * q) >> 3) + ((2 * q) & 7);
        const float2 a = *reinterpret_cast<const float2*>(&S.sb[64 * SBR + r64]);
        const float2 a1 = *reinterpret_cast<const float2*>(&S.sb[SBW + 64 * SBR + r64]);
        st_async_v4(mapa(smem_u32(&S.rb[rank * SLOTF + 64]), q), make_float4(a.x + a1.x, a.y + a1.y, 0.f, 0.f), mapa(bar_l, q));
      } else {
        const int q = e >> 4, c = e & 15, ri = 2 * q + (c >> 3), r64 = 16 * (ri >> 3) + (ri & 7);
        const int at = r64 * SBR + 8 * (c & 7);
        const float4 a = *reinterpret_cast<const float4*>(&S.sb[at]);
        const float4 a1 = *reinterpret_cast<const float4*>(&S.sb[SBW + at]);
        const float4 b0 = *reinterpret_cast<const float4*>(&S.sb[at + 4]);
        const float4 b1 = *reinterpret_cast<const float4*>(&S.sb[SBW + at + 4]);
        const uint4 v = make_uint4(bf2u(a.x + a1.x, a.y + a1.y), bf2u(a.z + a1.z, a.w + a1.w),
                                   bf2u(b0.x + b1.x, b0.y + b1.y), bf2u(b0.z + b1.z, b0.w + b1.w));
        st_async_v4b(mapa(smem_u32(&S.rb[rank * SLOTF + 32 * (c >> 3) + 4 * (c & 7)]), q), v, mapa(bar_l, q));
      }
    }
#else
    for (int e = tid; e < 512 + 16; e += NTH) {
      const bool isl = e >= 512;
      const int q = isl ? e - 512 : e >> 5, c = e & 31;
      const int ri = 2 * q + (isl ? 0 : (c >> 4)), r64 = 16 * (ri >> 3) + (ri & 7);
      const int at = isl ? 64 * SBR + r64 : r64 * SBR + (c & 15) * 4;
      const int to = isl ? 128 : c * 4;   // offset in the owner's slice
      float4 v;
      if (isl) {
        const float2 a = *reinterpret_cast<const float2*>(&S.sb[at]);
        const float2 a1 = *reinterpret_cast<const float2*>(&S.sb[SBW + at]);
        v = make_float4(a.x + a1.x, a.y + a1.y, 0.f, 0.f);
      } else {
        const float4 a = *reinterpret_cast<const float4*>(&S.sb[at]);
        const float4 a1 = *reinterpret_cast<const float4*>(&S.sb[SBW + at]);
        v = make_float4(a.x + a1.x, a.y + a1.y, a.z + a1.z, a.w + a1.w);
      }
      st_async_v4(mapa(smem_u32(&S.rb[rank * SLOTF + to]), q), v, mapa(bar_l, q));
    }
#endif
  }
  if (DBG && tid == 0) dbg[14] = clock64();
#if !(R9_BF16 && R9_GE)
#error "the two-warp finalize assumes BF16 merge slices and early gates"
#endif
  if (tid < 64) {   // this CTA's rows 2 rank + ri: warp ri finalizes row ri, lane = dims 2 ln, 2 ln + 1 (r18 lane b1s)
    const int ri = tid >> 5, ln = tid & 31;
    float g0, g1;
    {
      const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&S.gst[ri * 64 + 2 * ln]);
      const float2 gf = __bfloat1622float2(g2);
      g0 = sigm(gf.x); g1 = sigm(gf.y);
    }
    mbar_wait(&S.mbar, 0);
    if (DBG && tid == 0) dbg[15] = clock64();
    const uint32_t* rbu = reinterpret_cast<const uint32_t*>(S.rb);
    float ax0 = 0.f, ay0 = 0.f, ax1 = 0.f, ay1 = 0.f, l0 = 0.f, l1 = 0.f;   // two accumulator chains (even / odd slices)
#pragma unroll
    for (int k = 0; k < CS; k += 2) {   // slice words: BF16 dims 2 ln (low half), 2 ln + 1 (high half)
      const uint32_t u0 = rbu[k * SLOTF + ri * 32 + ln], u1 = rbu[(k + 1) * SLOTF + ri * 32 + ln];
      ax0 += __uint_as_float(u0 << 16); ay0 += __uint_as_float(u0 & 0xffff0000u);
      ax1 += __uint_as_float(u1 << 16); ay1 += __uint_as_float(u1 & 0xffff0000u);
      l0 += S.rb[k * SLOTF + 64 + ri]; l1 += S.rb[(k + 1) * SLOTF + 64 + ri];
    }
    const float ax = ax0 + ax1, ay = ay0 + ay1, l = l0 + l1;
    const float inv = l > 0.f ? __fdividef(vscale, l) : 0.f;
    const float yx = ax * inv, yy = ay * inv;
    float ss = yx * yx + yy * yy;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const int row = 2 * rank + ri, j = 4 * hb + (row >> 3), gg = row & 7;
    *reinterpret_cast<__nv_bfloat162*>(p.out + ((long long)b * L + j) * (p.Hq * 64) + (8 * h + gg) * 64 + 2 * ln) =
        __floats2bfloat162_rn(yx * rn * g0, yy * rn * g1);
  }
  if (DBG && tid == 0) { dbg[7] = clock64(); dbg[1] = gtimer(); }
}

template <int CS, int NTH, bool SPEC, bool DBG, int FX>
void launch_t(const P6& p, cudaStream_t stream) {
  auto kern = k6v<CS, NTH, SPEC, DBG, FX>;
  const int sm = (int)sizeof(Sm6) + 1024;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CS, (unsigned)p.Hkv, (unsigned)(2 * p.B));
  cfg.blockDim = dim3(NTH, 1, 1);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, p);   // (a cluster that cannot be scheduled fails here, at once)
  TORCH_CHECK(err == cudaSuccess, "cluster kernel launch: ", cudaGetErrorString(err));
}

}  // namespace

template <bool SPEC, bool DBG>
static void dispatch(const P6& p, int64_t mode, cudaStream_t st) {
  if (mode == 48881) { launch_t<16, K6_NTH, SPEC, DBG, 48881>(p, st); return; }
  launch_t<16, K6_NTH, SPEC, DBG, 0>(p, st);
}

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, double scale_log2, int64_t mode, std::optional<torch::Tensor> dbg) {
  P6 p;
  p.qkv = reinterpret_cast<const bf16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  TORCH_CHECK(B == 1, "k6h2: one request");
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  p.scale_log2 = (float)scale_log2;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const bool spec = B == 1 && P == 1 && p.max_pages >= 8;   // page_table is seq + q_len wide for one request
  const bool dbgon = p.dbg != nullptr;
#ifdef K6_DEV
  if (dbgon) {
    if (spec) dispatch<true, true>(p, mode, st); else dispatch<false, true>(p, mode, st);
    return;
  }
#endif
  if (spec) dispatch<true, false>(p, mode, st); else dispatch<false, false>(p, mode, st);
}
"""
_K6H2 = []
_K6H2_OFF = []


def _k6h2_module():
    if not _K6H2:
        from torch.utils.cpp_extension import load_inline
        _K6H2.append(load_inline(name="okc_att6h2_r18k6f_b48881", cpp_sources=K6_CPP_SRC, cuda_sources=K6H2_CUDA_SRC, functions=["run"],
                                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                                 verbose=False))
    return _K6H2[0]


def _k6h2_forward(data):
    cfg = data["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    out = torch.empty((B, L, hq * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    _k6h2_module().run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
                       data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], qkv.device), out, B, hq, hkv,
                       cfg["page_size"], cfg["window"], 1, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, 48881, None)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Cluster-local q_len-1 sliding-window kernel KE (rounds 8-9): one CS-CTA cluster per request, NTH threads per CTA;
# 64-key chunks per warpgroup: S^T = K Q^T on wgmma (keys in M, the 16 queries block-diagonal in N), a per-chunk max
# per q head, P^T in E4M3, O^T = V^T P^T on wgmma (V^T fragments from ldmatrix.trans), FP32 partials summed in shared
# memory and pushed (st.async) to the owner CTA of each q head, which finalizes rmsnorm * sigmoid(gate).
KE_CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#ifndef K6_NTH
#define K6_NTH 512   // threads per CTA: 2 tile warpgroups + 2 prologue helper warpgroups
#endif

namespace {
typedef __nv_bfloat16 bf16;

// ---- helpers adapted from vjeux/okc-2026 (Apache-2.0) ----
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void wgsync(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory"); }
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
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// K-major operand with 128-byte rows, 128B swizzle (8-row atoms of 1024 bytes)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_rs72(float* d, float* e, const uint32_t* a, uint64_t desc) {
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
// D[64x72] (+)= A[64x32] (e4m3, shared memory) * B[72x32]^T (e4m3, shared memory)
__device__ __forceinline__ void wgmma_ss72(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "%36, %37, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(scale_d));
}

// ---- cluster / DSMEM ----
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t a, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// ==== ke (round 8, lane bs): kd + K-first gathers, per-warpgroup DSMEM push, paired P^T stores ====
// Changes from kd: (1) each warpgroup issues its chunks' K rows, then their V rows (separate commit groups): QK^T,
// softmax and P^T run while the V rows land; (2) no CTA barrier and no slots after the loop: every warpgroup pushes
// its own partial (st.async.v2) straight to the owner CTAs, which sum CS * NWG partials; (3) the V^T fragments use a
// key order in which the two keys a thread holds in S^T (g, g + 8) are adjacent P^T columns: one cvt.e4m3x2 and one
// 16-bit store per q head; (4) key masking only in chunks that reach past the CTA's keys.
// CTA r of request b owns keys [lo + KPC r, + KPC) for both KV heads (128-byte cache rows), KPC = 32 * N32.
// 1024 threads = 8 warpgroups; the keys are cut into 64-key chunks, chunk c belongs to warpgroup c % NWG, which gathers
// its rows itself (cp.async), waits for its own rows only (named barrier of 128 threads) and computes:
//   S^T[64 keys x 16 q heads] = K[64 x 128 B] Qbd^T   (wgmma m64n16k32 e4m3, both operands in shared memory, 128B
//   swizzle; Qbd = the 16 queries, q head 8 h + i on head h's 64 dims, zeros on the other head's)
//   per-chunk max per q head (shuffles + a 4-warp exchange), P = 2^(s - max) in E4M3 stored as P^T (64B swizzle)
//   O^T[64 dims x 8 heads] (per head) = V^T P^T   (wgmma m64n8k32 e4m3, A = V^T from ldmatrix.trans + byte permutes)
//   O += 2^max O_chunk in FP32 (FP8 operands are native on wgmma: no conversions; mma.sync e4m3 compiles to F2FP+HMMA)
// Partials go to per-warpgroup slots (FP32, after one CTA barrier), the 16 rows are summed and pushed (st.async) to
// their owners (q head r, r + CS, ... -> rank r), which finalize rmsnorm * sigmoid(gate).
constexpr int KE_RS = 68;      // floats per row slice: 64 dims, row sums (4 warps)

template <int CS, int MW>
struct KEC {
  static constexpr int N32 = (2048 + 32 * CS - 1) / (32 * CS);   // 32-key units per CTA
  static constexpr int KPC = 32 * N32;                            // keys per CTA
  static constexpr int NCH = (N32 + 1) / 2;                       // 64-key chunks
  static constexpr int MWG = CS == 3 && MW > 6 ? 6 : MW;                    // (CS 3: 6 so that the push slots fit)
  static constexpr int NWG = NCH < MWG ? NCH : MWG;               // warpgroups with chunks
  static constexpr int CPW = (NCH + NWG - 1) / NWG;               // chunks per warpgroup (at most)
  static constexpr int NR = (16 + CS - 1) / CS;                   // most q heads one CTA owns
};

struct PE {
  const bf16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  bf16* out;
  long long* dbg;
  int B, Hq, Hkv, P, lp, max_pages, window, rope, ld_qkv;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
};

template <int CS, int MW>
struct SmE {
  alignas(1024) uint8_t k[KEC<CS, MW>::NCH * 64 * 128];   // K rows, 128B swizzle: 16-byte chunk c of row r at c ^ (r & 7)
  alignas(1024) uint8_t v[KEC<CS, MW>::NCH * 64 * 128];   // V rows, same layout (after the loop: the partial slots)
  alignas(1024) uint8_t qbd[16 * 128];                // e4m3 block-diagonal queries, 128B swizzle
  alignas(16) float mx[KEC<CS, MW>::NWG][4][16];                     // per warpgroup: the warps' chunk maxima
  alignas(16) float rb[CS * KEC<CS, MW>::NR * KE_RS];   // owner: [sender rank][sender wg][owned row][68]
  int idx[KEC<CS, MW>::KPC];
  alignas(16) bf16 qst[16 * 64];     // raw q rows (16 heads)
  alignas(16) bf16 knst[2 * 64];     // raw new k row (2 KV heads)
  alignas(16) bf16 vnst[2 * 64];     // raw new v row
  alignas(16) bf16 gst[KEC<CS, MW>::NR * 64];   // gate rows of the owned q heads
  alignas(16) float ifr[32];         // RoPE inverse frequencies
  float scl[4];
  float ssw[2 * KEC<CS, MW>::NR];
  unsigned int tland, tcomp, tdone;
  long long t0;
  uint64_t mbar;
};

__device__ __forceinline__ void bf8_to_f(const uint4 u, float* x) {   // 8 bf16 -> 8 floats
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
}
// RoPE angle reduced mod 2 pi (vjeux's Cody-Waite constants), fp32 angle as the reference builds it
__device__ __forceinline__ void rope_cs(float pos, float f, float& c, float& s) {
  const float ang = pos * f;
  const float kq = rintf(ang * 0.15915493667125702f);
  float rr = fmaf(-kq, 6.25f, ang);
  rr = fmaf(-kq, 0.03318530693650246f, rr);
  rr = fmaf(-kq, 2.430837753308879e-10f, rr);
  __sincosf(rr, &s, &c);
}
__device__ __forceinline__ int smid_() { int r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_wait_n(int n) {   // n is a compile-time constant after unrolling
  switch (n) {
    case 0: cp_wait<0>(); break; case 1: cp_wait<1>(); break; case 2: cp_wait<2>(); break; case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break; case 5: cp_wait<5>(); break; default: cp_wait<0>(); break;
  }
}
__device__ __forceinline__ void wg_sync(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wg) : "memory"); }
// D[64x16] (+)= A[64x32] (e4m3, smem) * B[16x32]^T (e4m3, smem)
__device__ __forceinline__ void wgmma_ss16(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(scale_d));
}
// D[64x8] (+)= A[64x32] (e4m3, registers) * B[8x32]^T (e4m3, smem)
__device__ __forceinline__ void wgmma_ss8(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_rs8(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}

template <int CS, bool NM, bool DBG, int MG, int NTH, int MINB>
__global__ void __launch_bounds__(NTH, MINB) kev(const __grid_constant__ PE p) {
  using C = KEC<CS, NTH / 128>;
  static_assert((MG & 1) == 1, "ke2: slots merge only");
  constexpr bool RP = (MG & 4) != 0;   // page ids in registers (no page-id copies, no barrier before the gathers)
  static_assert(C::CPW <= 3, "ke2: cp_wait_n");
  static_assert(C::KPC <= NTH, "ke2: page-id threads");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  SmE<CS, NTH / 128>& S = *reinterpret_cast<SmE<CS, NTH / 128>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wg = warp >> 2, w = warp & 3;           // warpgroup, warp in it
  const int g = lane >> 2, t = lane & 3;
  const int rank = blockIdx.x, b = blockIdx.y;
  const int nrow = (16 - rank + CS - 1) / CS;   // q heads rank, rank + CS, ... are this CTA's to finalize
  long long* dbg = DBG ? p.dbg + (long long)(rank + CS * b) * 32 : nullptr;
  if (DBG && tid == 0) { dbg[0] = gtimer(); dbg[8] = clock64(); dbg[14] = smid_(); S.tland = 0; S.tcomp = 0; S.tdone = 0; S.t0 = dbg[8]; }
  if (tid == 0) {
    mbar_init_n(&S.mbar, 1);
    mbar_fence_init();
    mbar_expect_tx(&S.mbar, (MG & 1 ? CS : CS * C::NWG) * nrow * KE_RS * 4);
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

  // ---- 1. length, page indices, and every input row this CTA needs (one trip after the length) ----
  const int seq = __ldg(p.seq_lens + b);
  const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
  const int k0 = lo + C::KPC * rank;
  const int k1 = min(k0 + C::KPC, seq + 1);   // keys [k0, k1): cached below seq, the block's new key at seq
  const int* pt_row = p.page_table + (long long)b * p.max_pages;
  if (!RP && tid < C::KPC) {
    const int pos = k0 + tid;
    if (pos < k1 && pos < seq) cp_async4(smem_u32(&S.idx[tid]), pt_row + (pos >> p.lp));
    else S.idx[tid] = 0;
  }
  const bf16* qrow = p.qkv + (long long)b * p.ld_qkv;
  {
    constexpr int NE = 128 + 16 + 16 + 8 * C::NR + 8 + 2;
    static_assert(NE <= NTH, "ke2: prologue threads");
    const int e = NTH - 1 - tid;   // the top threads (the page ids use the bottom ones)
    if (e < 128) cp_async16(smem_u32(&S.qst[8 * e]), qrow + 8 * e);
    else if (e < 144) cp_async16(smem_u32(&S.knst[8 * (e - 128)]), qrow + p.Hq * 64 + 8 * (e - 128));
    else if (e < 160) cp_async16(smem_u32(&S.vnst[8 * (e - 144)]), qrow + (p.Hq + p.Hkv) * 64 + 8 * (e - 144));
    else if (e < 160 + 8 * C::NR) {
      const int f = e - 160, lr = f >> 3;
      if (lr < nrow) cp_async16(smem_u32(&S.gst[8 * f]), qrow + (p.Hq + 2 * p.Hkv) * 64 + (rank + CS * lr) * 64 + 8 * (f & 7));
    } else if (e < 168 + 8 * C::NR) cp_async16(smem_u32(&S.ifr[4 * (e - 160 - 8 * C::NR)]), p.inv_freq + 4 * (e - 160 - 8 * C::NR));
    else if (e < NE) cp_async4(smem_u32(&S.scl[e - 168 - 8 * C::NR]), e == 168 + 8 * C::NR ? p.k_scale : p.v_scale);
  }
  cp_commit();
  if (!RP) {
    cp_wait<0>();
    __syncthreads();
  }
  if (DBG && tid == 0) dbg[9] = clock64();
  const long long rs = (long long)(p.Hkv * 64);

  // ---- 2. this warpgroup's rows: chunk c = wg + NWG i; first every chunk's K rows (64 keys x 8 pieces = 4 cp.async per
  // thread), one commit group each, then every chunk's V rows; zeros past the CTA's keys; the new token is written below ----
  // thread wt of the warpgroup: 16-byte piece c = wt & 7 of rows 64 ch + (wt >> 3) + 16 j (j < 4); 32-bit offsets (the
  // host routes here only caches below 2^31 bytes); one predicated, zero-filling cp.async per piece (no branches)
  const int wt = tid & 127, pc8 = wt & 7, r16 = wt >> 3;
  uint32_t offs[C::CPW][4];
  const uint32_t sk = smem_u32(S.k), sv = smem_u32(S.v);
#pragma unroll
  for (int i = 0; i < C::CPW; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = 64 * (wg + C::NWG * i) + r16 + 16 * j, pos = k0 + r;
      const bool ok = r < C::KPC && pos < k1 && pos < seq;
      const uint32_t pg = ok ? (uint32_t)(RP ? __ldg(pt_row + (pos >> p.lp)) : S.idx[r]) : 0u;
      offs[i][j] = ok ? (((pg << p.lp) + (uint32_t)(pos & (p.P - 1))) * (uint32_t)rs + 16u * pc8) : 0xffffffffu;
    }
  constexpr bool LR = (MG & 2) != 0;   // LDG.nc into registers, st.shared when this warpgroup needs the rows (no cp.async)
  uint4 rr_[2][LR ? C::CPW : 1][4];
#pragma unroll
  for (int kv = 0; kv < 2; ++kv) {
    const uint8_t* base = kv ? p.v_cache : p.k_cache;
    const uint32_t sbase = kv ? sv : sk;
    if (LR) {
#pragma unroll
      for (int i = 0; i < C::CPW; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t o = offs[i][j];
          rr_[kv][LR ? i : 0][j] = (wg < C::NWG && o != 0xffffffffu) ? ldg16(base + o) : make_uint4(0u, 0u, 0u, 0u);
        }
      continue;
    }
#pragma unroll
    for (int i = 0; i < C::CPW; ++i) {
      const int ch = wg + C::NWG * i;
      if (wg < C::NWG && ch < C::NCH) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = 64 * ch + r16 + 16 * j, pos = k0 + r;
          const uint32_t o = offs[i][j];
          const uint32_t dst = sbase + r * 128 + ((pc8 ^ (r & 7)) << 4);
          const int doit = !(pos == seq && pos < k1);   // the new token's row is written below
          asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n@p cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
                       ::"r"(dst), "l"(base + (o == 0xffffffffu ? 0u : o)), "r"(o == 0xffffffffu ? 0 : 16), "r"(doit));
        }
      }
      cp_commit();
    }
  }
  if (RP) {   // the q / new-row / gate / constant copies (the oldest group), then every thread's
    cp_wait<2 * C::CPW>();
    __syncthreads();
  }
  const float kscale = S.scl[0], vscale = S.scl[1];
  // ---- 3. the block-diagonal e4m3 queries (threads 0..255: q head tid >> 4, dims 4 (tid & 15) + 0..3) ----
  if (tid < 256) {
    const int qh = tid >> 4, d0 = 4 * (tid & 15);
    float x[4];
    {
      const uint2 u = *reinterpret_cast<const uint2*>(&S.qst[qh * 64 + d0]);
      const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&u);
      const float2 a = __bfloat1622float2(hh[0]), c2 = __bfloat1622float2(hh[1]);
      x[0] = a.x; x[1] = a.y; x[2] = c2.x; x[3] = c2.y;
    }
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float r0 = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] *= r0;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {   // pair (d0 + 2 e, + 1): frequency d0 / 2 + e
        float cv, sv;
        rope_cs((float)seq, S.ifr[(d0 >> 1) + e], cv, sv);
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * cv - a1 * sv; x[2 * e + 1] = a0 * sv + a1 * cv;
      }
    }
    const uint32_t wq = e4m3x4f(x[0], x[1], x[2], x[3]);
    const int hq = qh >> 3;
    const int bo = 64 * hq + d0, bz = 64 * (1 - hq) + d0;   // this head's byte, the other head's (zero)
    *reinterpret_cast<uint32_t*>(S.qbd + qh * 128 + ((((bo >> 4) ^ (qh & 7))) << 4) + (bo & 15)) = wq;
    *reinterpret_cast<uint32_t*>(S.qbd + qh * 128 + ((((bz >> 4) ^ (qh & 7))) << 4) + (bz & 15)) = 0u;
  }
  const bool hasnew = seq >= k0 && seq < k1;   // this CTA's range holds the block's new token
  const int newch = (seq - k0) >> 6;
  if (hasnew && newch % C::NWG == wg && w == 0) {   // the block's new K and V rows: 16 lanes each, 8 dims per lane
    const int f = lane & 15, isv = lane >> 4, r = seq - k0, cc = f >> 1;
    float x[8];
    bf8_to_f(*reinterpret_cast<const uint4*>((isv ? S.vnst : S.knst) + 8 * f), x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (!isv) {   // rmsnorm over the head's 64 dims (8 lanes), RoPE at position seq, the k scale
      const float rk = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * __fdividef(1.f, kscale);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= rk;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float cv, sv;
          rope_cs((float)seq, S.ifr[4 * (f & 7) + e], cv, sv);
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * cv - a1 * sv;
          x[2 * e + 1] = a0 * sv + a1 * cv;
        }
      }
    } else {
      const float iv = __fdividef(1.f, vscale);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= iv;
    }
    const uint2 wv = make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
    *reinterpret_cast<uint2*>((isv ? S.v : S.k) + r * 128 + ((cc ^ (r & 7)) << 4) + 8 * (f & 1)) = wv;
    *reinterpret_cast<uint2*>((isv ? p.v_cache : p.k_cache) + __ldg(p.cache_loc + b) * rs + 8 * f) = wv;
  }
  fence_proxy_async();   // qbd (st.shared) is read by the QK wgmma
  __syncthreads();

  // ---- 4. per chunk of this warpgroup: (A) when its K rows land: S^T, softmax, P^T; (B) when its V rows land: PV ----
  const float ssc = p.scale_log2 * kscale;
  float acc[2][4];   // O^T, head hg: rows dim 16 w + 2 g (+1), cols q head 8 hg + 2 t (+1)
#pragma unroll
  for (int hg = 0; hg < 2; ++hg) acc[hg][0] = acc[hg][1] = acc[hg][2] = acc[hg][3] = 0.f;
  float L[4] = {0.f, 0.f, 0.f, 0.f};   // FP32 row sums of q heads 2t, 2t+1, 8+2t, 9+2t (this thread's keys)
  float fs[C::CPW][4];
  const uint64_t qdesc = desc_sw128(smem_u32(S.qbd));
  const bool act = wg < C::NWG;
#pragma unroll
  for (int i = 0; i < C::CPW; ++i) {
    const int ch = wg + C::NWG * i;
    if (act && ch < C::NCH) {
      if (LR) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = 64 * ch + r16 + 16 * j, pos = k0 + r;
          if (!(pos == seq && pos < k1))
            *reinterpret_cast<uint4*>(S.k + r * 128 + ((pc8 ^ (r & 7)) << 4)) = rr_[0][LR ? i : 0][j];
        }
      } else {
        cp_wait_n(2 * C::CPW - 1 - i);   // this chunk's K group (groups: K of every chunk, then V of every chunk)
      }
      fence_proxy_async();   // the cp.async (generic proxy) rows are read by the wgmma
      wg_sync(wg);
      if (DBG && lane == 0 && w == 0) atomicMax(&S.tland, (unsigned)(clock64() - S.t0));
      if (DBG && tid == 0 && i == 0) dbg[5] = clock64();
      if (!NM) {
        float s[8];
        const uint64_t kdesc = desc_sw128(smem_u32(S.k + ch * 8192));
        wgmma_fence();
        wgmma_ss8(s, kdesc, qdesc, 0);                 // head 0: K bytes 0..63, q rows 0..7
        wgmma_ss8(s + 4, kdesc + 4, qdesc + 68, 0);    // head 1: K bytes 64..127, q rows 8..15 (+1024 B)
        wgmma_ss8(s, kdesc + 2, qdesc + 2, 1);
        wgmma_ss8(s + 4, kdesc + 6, qdesc + 70, 1);
        wgmma_commit();
        wgmma_wait<0>();
        if (DBG && tid == 0 && i == 0) dbg[6] = clock64();
        // rows: key 64 ch + 16 w + g (+ 8); cols: q head 8 nb + 2 t (+ 1) for s[4 nb + ...]
        if (k0 + 64 * ch + 64 > k1) {
          const int kr = 64 * ch + 16 * w + g;
          if (k0 + kr >= k1) { s[0] = s[1] = s[4] = s[5] = -INFINITY; }
          if (k0 + kr + 8 >= k1) { s[2] = s[3] = s[6] = s[7] = -INFINITY; }
        }
        float m[4] = {fmaxf(s[0], s[2]), fmaxf(s[1], s[3]), fmaxf(s[4], s[6]), fmaxf(s[5], s[7])};
#pragma unroll
        for (int o = 4; o < 32; o <<= 1)
#pragma unroll
          for (int j = 0; j < 4; ++j) m[j] = fmaxf(m[j], __shfl_xor_sync(0xffffffffu, m[j], o));
        if (g == 0) *reinterpret_cast<float4*>(&S.mx[wg][w][4 * t]) = make_float4(m[0], m[1], m[2], m[3]);
        wg_sync(wg);
        // P^T[q head][col] in E4M3, 64B swizzle, over the chunk's (consumed) K rows; keys g and g + 8 of this warp's band are columns 16 w + cg, + 1
        const int cg = 4 * (g & 3) + 2 * (g >> 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float4 a0 = *reinterpret_cast<const float4*>(&S.mx[wg][0][4 * t]);
          const float4 a1 = *reinterpret_cast<const float4*>(&S.mx[wg][1][4 * t]);
          const float4 a2 = *reinterpret_cast<const float4*>(&S.mx[wg][2][4 * t]);
          const float4 a3 = *reinterpret_cast<const float4*>(&S.mx[wg][3][4 * t]);
          const float* f0 = &a0.x; const float* f1 = &a1.x; const float* f2 = &a2.x; const float* f3 = &a3.x;
          const float mj = fmaxf(fmaxf(f0[j], f1[j]), fmaxf(f2[j], f3[j]));
          const float mmj = mj == -INFINITY ? 0.f : mj * ssc;
          fs[i][j] = ex2(fminf(mmj, 126.f));
          const int e0 = (j >> 1) * 4 + (j & 1);
          const float p0 = ex2(fmaf(s[e0], ssc, -mmj)), p1 = ex2(fmaf(s[e0 + 2], ssc, -mmj));
          L[j] = fmaf(p0 + p1, fs[i][j], L[j]);
          uint16_t pw;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pw) : "f"(p1), "f"(p0));
          const int hg = j >> 1, qr = 2 * t + (j & 1);
          *reinterpret_cast<uint16_t*>(S.k + ch * 8192 + hg * 512 + qr * 64 + ((w ^ ((qr >> 1) & 3)) << 4) + cg) = pw;
        }
      }
    }
  }
  // (S.mx layout: [wg][warp][4 t + j] = max of q head (j >> 1) * 8 + 2 t + (j & 1))
#pragma unroll
  for (int i = 0; i < C::CPW; ++i) {
    const int ch = wg + C::NWG * i;
    if (act && ch < C::NCH) {
      if (LR) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = 64 * ch + r16 + 16 * j, pos = k0 + r;
          if (!(pos == seq && pos < k1))
            *reinterpret_cast<uint4*>(S.v + r * 128 + ((pc8 ^ (r & 7)) << 4)) = rr_[1][LR ? i : 0][j];
        }
      } else {
        cp_wait_n(C::CPW - 1 - i);   // this chunk's V group
      }
      fence_proxy_async();   // V rows (cp.async) and P^T (st.shared) are read by the PV wgmma
      wg_sync(wg);
      if (DBG && lane == 0 && w == 0) atomicMax(&S.tdone, (unsigned)(clock64() - S.t0));
      if (DBG && tid == 0 && i == 0) dbg[11] = clock64();
      if (!NM) {
        // V^T fragments of this warp's 16 dims: lane (m = lane >> 3, r = lane & 7) addresses key
        // 32 kk + 16 (m >> 1) + 4 (m & 1) + (r >> 1) + 8 (r & 1): k index 4 t + {0,1,2,3} <-> keys {t, t+8, 4+t, 12+t} (+16)
        uint32_t va[2][2][4];
        const int ml = lane >> 3, rl = lane & 7;
        const int kofs = 16 * (ml >> 1) + 4 * (ml & 1) + (rl >> 1) + 8 * (rl & 1);
#pragma unroll
        for (int hg = 0; hg < 2; ++hg)
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const int vk = 64 * ch + 32 * kk + kofs;
            uint32_t v0, v1, v2, v3;
            ldsm_x4_t(smem_u32(S.v + vk * 128 + (((4 * hg + w) ^ (vk & 7)) << 4)), v0, v1, v2, v3);
            va[hg][kk][0] = prmt(v0, v1, 0x6420u); va[hg][kk][1] = prmt(v0, v1, 0x7531u);
            va[hg][kk][2] = prmt(v2, v3, 0x6420u); va[hg][kk][3] = prmt(v2, v3, 0x7531u);
          }
        float o[2][4];
        wgmma_fence();
#pragma unroll
        for (int hg = 0; hg < 2; ++hg) {
          const uint64_t pdesc = desc_sw64(smem_u32(S.k + ch * 8192 + hg * 512));
          wgmma_rs8(o[hg], va[hg][0], pdesc, 0);
          wgmma_rs8(o[hg], va[hg][1], pdesc + 2, 1);
        }
        wgmma_commit();
        wgmma_wait<0>();
        if (DBG && tid == 0 && i == 0) dbg[15] = clock64();
#pragma unroll
        for (int hg = 0; hg < 2; ++hg) {
          acc[hg][0] = fmaf(o[hg][0], fs[i][2 * hg], acc[hg][0]); acc[hg][1] = fmaf(o[hg][1], fs[i][2 * hg + 1], acc[hg][1]);
          acc[hg][2] = fmaf(o[hg][2], fs[i][2 * hg], acc[hg][2]); acc[hg][3] = fmaf(o[hg][3], fs[i][2 * hg + 1], acc[hg][3]);
        }
      }
    }
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1)
#pragma unroll
    for (int j = 0; j < 4; ++j) L[j] += __shfl_xor_sync(0xffffffffu, L[j], o);
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");   // every peer's merge barrier is initialized
  if (NM) {
    if (tid < nrow * 64) p.out[(long long)b * (p.Hq * 64) + (rank + CS * (tid >> 6)) * 64 + (tid & 63)] = __float2bfloat16(0.f);
    if (DBG && tid == 0) { dbg[7] = clock64(); dbg[1] = gtimer(); }
    return;
  }
  if ((MG & 1) == 0) {
  if (act) {   // push this warpgroup's partial: q head q -> owner q % CS, slot (rank, wg, q / CS): 64 dims, 4 warps' row sums
    const uint32_t bar_l = smem_u32(&S.mbar);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int hg = j >> 1, q = 8 * hg + 2 * t + (j & 1), own = q % CS, lr = q / CS;
      const uint32_t sl = smem_u32(&S.rb[((rank * C::NWG + wg) * C::NR + lr) * KE_RS]);
      const uint32_t rbar = mapa(bar_l, own);
      const float x0 = (j & 1) ? acc[hg][1] : acc[hg][0], x1 = (j & 1) ? acc[hg][3] : acc[hg][2];
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                   ::"r"(mapa(sl + 4 * (16 * w + 2 * g), own)), "f"(x0), "f"(x1), "r"(rbar) : "memory");
      if (g == 0)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                     ::"r"(mapa(sl + 4 * (64 + w), own)), "r"(__float_as_uint(L[j])), "r"(rbar) : "memory");
    }
  }
  } else {   // slots in the (now free) V rows, one CTA barrier, then the 16 summed rows go to their owners
    if (DBG && lane == 0) atomicMax(&S.tcomp, (unsigned)(clock64() - S.t0));
    __syncthreads();
    float* slot = reinterpret_cast<float*>(S.v) + wg * (16 * KE_RS);
    if (act) {
#pragma unroll
      for (int hg = 0; hg < 2; ++hg) {
        const int q0 = 8 * hg + 2 * t, d = 16 * w + 2 * g;
        *reinterpret_cast<float2*>(&slot[q0 * KE_RS + d]) = make_float2(acc[hg][0], acc[hg][2]);
        *reinterpret_cast<float2*>(&slot[(q0 + 1) * KE_RS + d]) = make_float2(acc[hg][1], acc[hg][3]);
      }
      if (g == 0) {
        slot[(2 * t) * KE_RS + 64 + w] = L[0]; slot[(2 * t + 1) * KE_RS + 64 + w] = L[1];
        slot[(8 + 2 * t) * KE_RS + 64 + w] = L[2]; slot[(9 + 2 * t) * KE_RS + 64 + w] = L[3];
      }
    }
    __syncthreads();
    for (int x_ = tid; x_ < 16 * 17; x_ += NTH) {
      const int q = x_ / 17, pc = x_ - 17 * q;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      const float* sl = reinterpret_cast<const float*>(S.v) + q * KE_RS + 4 * pc;
#pragma unroll
      for (int ww = 0; ww < C::NWG; ++ww) {
        const float4 a = *reinterpret_cast<const float4*>(sl + ww * (16 * KE_RS));
        v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
      }
      const int own = q % CS, lr = q / CS;
      st_async_v4(mapa(smem_u32(&S.rb[(rank * C::NR + lr) * KE_RS + 4 * pc]), own), v, mapa(smem_u32(&S.mbar), own));
    }
    if (DBG && tid == 0) dbg[12] = clock64();
  }
  if (DBG && (MG & 1) == 0 && lane == 0) atomicMax(&S.tcomp, (unsigned)(clock64() - S.t0));
  if (tid < nrow * 64) {   // owner of q head rank + CS lr: one dim per thread, two warps per row
    const int lr = tid >> 6, dim = tid & 63;
    const float sg = sigm(__bfloat162float(S.gst[lr * 64 + dim]));
    mbar_wait(&S.mbar, 0);
    if (DBG && tid == 0) dbg[13] = clock64();
    float a = 0.f, l = 0.f;
#pragma unroll
    for (int s = 0; s < (MG & 1 ? CS : CS * C::NWG); ++s) {
      const float* r_ = &S.rb[(s * C::NR + lr) * KE_RS];
      a += r_[dim];
      const float4 l4 = *reinterpret_cast<const float4*>(r_ + 64);
      l += (l4.x + l4.y) + (l4.z + l4.w);
    }
    const float y = a * (l > 0.f ? __fdividef(vscale, l) : 0.f);
    float ss = y * y;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) S.ssw[tid >> 5] = ss;
    asm volatile("bar.sync %0, 64;\n" ::"r"(9 + lr) : "memory");
    const float rn = rsqrtf((S.ssw[2 * lr] + S.ssw[2 * lr + 1]) * (1.f / 64.f) + 1e-5f);
    p.out[(long long)b * (p.Hq * 64) + (rank + CS * lr) * 64 + dim] = __float2bfloat16(y * rn * sg);
  }
  if (DBG && tid == 0) {
    dbg[2] = S.t0 + S.tland; dbg[3] = S.t0 + S.tdone; dbg[4] = S.t0 + S.tcomp;
    dbg[7] = clock64(); dbg[1] = gtimer();
  }
}

template <int CS, bool NM, bool DBG, int MG, int NTH, int MINB>
static int ke_smem() {
  static_assert(sizeof(SmE<CS, NTH / 128>) + 1024 <= 232448, "ke: shared memory");
  return (int)sizeof(SmE<CS, NTH / 128>) + 1024;
}

template <int CS, bool NM, bool DBG, int MG, int NTH, int MINB>
static void ke_prep(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, int B, cudaStream_t stream) {
  auto kern = kev<CS, NM, DBG, MG, NTH, MINB>;
  const int sm = ke_smem<CS, NM, DBG, MG, NTH, MINB>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cfg = {};
  cfg.gridDim = dim3(CS, (unsigned)B, 1);
  cfg.blockDim = dim3(NTH, 1, 1);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
}

template <int CS, bool NM, bool DBG, int MG, int NTH, int MINB>
static void ke_launch(const PE& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  ke_prep<CS, NM, DBG, MG, NTH, MINB>(cfg, attr, p.B, stream);
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kev<CS, NM, DBG, MG, NTH, MINB>, p);
  TORCH_CHECK(err == cudaSuccess, "ke cluster launch: ", cudaGetErrorString(err));
}

}  // namespace

// code: 1000 CS + 10 (NTH / 128) + MINB
#define KE_DISPATCH(F, ...) \
  switch (code) { \
    case 8081: F<8, false, false, 1, 1024, 1>(__VA_ARGS__); break; \
    case 108081: F<8, false, false, 5, 1024, 1>(__VA_ARGS__); break; \
    case 16022: F<16, false, false, 1, 256, 2>(__VA_ARGS__); break; \
    case 116022: F<16, false, false, 5, 256, 2>(__VA_ARGS__); break; \
    case 16023: F<16, false, false, 1, 256, 3>(__VA_ARGS__); break; \
    case 116023: F<16, false, false, 5, 256, 3>(__VA_ARGS__); break; \
    default: TORCH_CHECK(false, "ke: unknown code ", code); \
  }

void run_ke(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
            torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
            int64_t rope, double scale_log2, int64_t code, std::optional<torch::Tensor> dbg) {
  PE p;
  p.qkv = reinterpret_cast<const bf16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(Hq == 16 && Hkv == 2 && P > 0 && (P & (P - 1)) == 0 && window > 0 && window <= 2048 && out.size(1) == 1,
              "ke covers q_len 1, 16 / 2 heads, power-of-two pages, windows <= 2048");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope;
  p.ld_qkv = (int)qkv.size(-1);
  p.scale_log2 = (float)scale_log2;
  TORCH_CHECK(k_cache.numel() < (1ll << 31) && v_cache.numel() < (1ll << 31), "ke: 32-bit cache offsets");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  KE_DISPATCH(ke_launch, p, st)
}

int64_t cap_ke(int64_t code, int64_t B) {
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  int n = -2;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define KE_CAP(CS_, NTH_, MINB_)                                                                                      \
  { ke_prep<CS_, false, false, 1, NTH_, MINB_>(cfg, attr, (int)B, st);                                                \
    if (cudaOccupancyMaxActiveClusters(&n, kev<CS_, false, false, 1, NTH_, MINB_>, &cfg) != cudaSuccess) { cudaGetLastError(); n = -1; } }
  switch (code) {
    case 8081: KE_CAP(8, 1024, 1) break;
    case 108081: KE_CAP(8, 1024, 1) break;
    case 16022: KE_CAP(16, 256, 2) break;
    case 116022: KE_CAP(16, 256, 2) break;
    case 16023: KE_CAP(16, 256, 3) break;
    case 116023: KE_CAP(16, 256, 3) break;
    default: break;
  }
  return n;
}
"""
KE_CPP_SRC = r"""void run_ke(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
            torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
            int64_t rope, double scale_log2, int64_t code, std::optional<torch::Tensor> dbg);
int64_t cap_ke(int64_t code, int64_t B);"""
KE_ROUTES = {b: [116023, 116022, 108081] for b in range(4, 22)}   # batch -> launch codes in order of preference (1xxxxx: page ids in registers); (r18 rr) 4..21 requests, measured faster than the fused kernel there; the pick below still requires every cluster of the launch to be resident at once (cap_ke)
_KE = []
_KE_OFF = []
_KE_PICK = {}


def _ke_module():
    if not _KE:
        from torch.utils.cpp_extension import load_inline
        _KE.append(load_inline(name="okc_att_r10bs_ke_rp", cpp_sources=KE_CPP_SRC, cuda_sources=KE_CUDA_SRC,
                               functions=["run_ke", "cap_ke"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                               verbose=False))
    return _KE[0]


def _ke_code(data):
    """The launch code KE serves this shape with, else None."""
    cfg = data["config"]
    P, B = cfg["page_size"], cfg["batch"]
    if not (cfg["q_len"] == 1 and cfg["window"] > 0 and cfg["rope_theta"] and cfg["window"] <= 2048
            and cfg["head_dim"] == HEAD_DIM and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16
            and P > 0 and (P & (P - 1)) == 0 and B in KE_ROUTES
            and data["k_cache"].numel() < (1 << 31) and data["v_cache"].numel() < (1 << 31)):
        return None
    if B not in _KE_PICK:   # (device property: how many clusters of each launch fit at once; once per batch size)
        mod = _ke_module()
        _KE_PICK[B] = next((c for c in KE_ROUTES[B] if mod.cap_ke(c, B) >= B), None)
    return _KE_PICK[B]


def _ke_forward(data, code):
    cfg = data["config"]
    B, hq, hkv = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    out = torch.empty((B, 1, hq * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    _ke_module().run_ke(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
                        data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], qkv.device), out, B, hq, hkv,
                        cfg["page_size"], cfg["window"], 1, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, code, None)
    return out


_K6_OFF = []
_K9_OFF = []

# ---------------------------------------------------------------------------------------------------------------------
# Round-8 batch-1 full-layer routes (lane b1f): vjeux's per-request split-KV kernel (attn_kernel above, Apache-2.0,
# same source) built with extra launch modes: a dual CTA (two splits as half-CTAs in one CTA per SM, own shared memory
# and named barriers) whose second half hands its partial to the first through shared memory, so the FP32 merge reds,
# the grid-barrier arrivals and the finalize rows halve (MODE 16 | 32); poll without sleep (MODE 512). Shapes:
# batch 1, full layer, page size 1, tp8 heads, q_len in _B1F_ROUTES; everything else takes the paths above.
B1F_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;   // producer threads
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = 2;   // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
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
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  unsigned ns_magic;    // ceil(2^32 / n_splits) (0: n_splits == 1)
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
// conformance sensitivity probe only : round the attention output, which SGLang keeps in
// BF16 before rmsnorm * gate, to e4m3 -- the precision check must reject that build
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

// the merge / barrier fences as fence.acq_rel.gpu (MEMBAR.ALL.GPU) instead of __threadfence's
// fence.sc.gpu (MEMBAR.SC.GPU + ERRBAR + CCTL.IVALL): the message-passing pattern needs release / acquire only
__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}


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
  // (no early trigger at the end of the tile loop -- the dependent kernel launches when this grid
  // exits; for decode_layer's chain A/B, no effect on standalone launches)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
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
__device__ __forceinline__ int cl_gid(const Params& p) {
  return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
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
  int pgc;            // page-index fills issued in this CTA's earlier segments
  int dbgn;           // debug builds: progress-mark count
  int vidx;           // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];    // V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];    // V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;     // consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];       // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];      // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[(L == 8 && !F ? 2 : 1) * 2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  // L == 8 with FP8 PV and the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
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
  int sense;          // the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks : the producer's segment list of its current chunk, and a queue that hands the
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
  cl_sync(p, 1);
  
  const int row0 = rank * RPC;
  if constexpr (L == 1) {   // compact reduction (this code runs once per launch from a cold instruction cache, so it is kept short):
      // (row, slot) items -- 16 float4 slots of o and one for l -- times the CS peers; CS consecutive lanes load
      // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    int TOT = TOT0;
       // dry pass: same code, no work
    
    for (int k0 = 0; k0 < TOT; k0 += 2 * NT) {   // warp-uniform trip count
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
      } else
  {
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
  
  }
  
  cl_sync(p, 2);   // peers are done reading this CTA's partial

  bool fin = true;
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    // rmsnorm * sigmoid(gate) for the slice: 16 threads per row, 4 dims each
    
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
  if (p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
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
  if (p.nc == 16) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {                   // (the rolled 4-copy loop below took two dependent L2 round trips)
      float4 xa[16], xb[16];
      float lc[16];
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 16 + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(p.ws_l + ((bp * 16 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 16 + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * 16 + c) * L + j) * 16 + hh] = 0.f;
      }
    }
    return;
  }
  if (p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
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
// reset the workspace. Not inlined: this runs once per launch and is otherwise fetched cold.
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

// the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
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
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

#define B1F_STAMP(slot) do { if constexpr ((MODE & 128) != 0) { if (p.dbg) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); p.dbg[(long long)blockIdx.x * 16 + (slot)] = (long long)_t; } } } while (0)
#define B1F_SLEEP() do { if constexpr (((MODE >> 9) & 3) == 0) __nanosleep(64); else if constexpr (((MODE >> 9) & 3) == 2) __nanosleep(16); else if constexpr (((MODE >> 9) & 3) == 3) __nanosleep(256); } while (0)
template <int L> struct DSm { static constexpr int B = ((int)sizeof(Smem<L, false>) + 1023) & ~1023; };
#define SEGSYNC() do { if constexpr (DUALM) bar_sync_n(1 + hlf, NT); else csync<WS, NT>(); } while (0)
#define SEGSYNCT() do { if constexpr (DUALM) bar_sync_n(1 + hlf, NT); else __syncthreads(); } while (0)

// (r9 b1f) BF16 merge partials: 8 bf16 values (16 bytes) added at once, rounded once per add
__device__ __forceinline__ uint32_t bf2u(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void red_bf8(__nv_bfloat16* a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" ::"l"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void bf8_add(float (&y)[8], const uint4 v) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); y[2 * e] += f.x; y[2 * e + 1] += f.y; }
}
__device__ __forceinline__ void bulk_red_add_f32(float* dst, const void* src, int bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
               ::"l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint32_t movm_t(uint32_t a) {   // (r18 SWB) 8x8 b16 transpose across the warp
  uint32_t d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}
__device__ __forceinline__ void load_v_frags_p(uint32_t aa, uint32_t ab, uint32_t* b0, uint32_t* b1) {   // (r18 DTP)
  // load_v_frags from precomputed shared addresses: rows k0, k0 + 8 at aa (+ 8 rows), rows k0 + 1, k0 + 9 at ab
  uint32_t v0x, v0y, v1x, v1y, v2x, v2y, v3x, v3y;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v0x), "=r"(v0y) : "r"(aa));
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v1x), "=r"(v1y) : "r"(ab));
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v2x), "=r"(v2y) : "r"(aa + 8 * ROWB));
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v3x), "=r"(v3y) : "r"(ab + 8 * ROWB));
  uint32_t x;
  x = prmt(v0x, v1x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
  x = prmt(v0x, v1x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
  x = prmt(v0y, v1y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
  x = prmt(v0y, v1y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
  x = prmt(v2x, v3x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
  x = prmt(v2x, v3x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
  x = prmt(v2y, v3y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
  x = prmt(v2y, v3y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}
__device__ __forceinline__ void bulk_commit_wait_all() {   // every bulk op of this thread complete (writes performed)
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
// the workspace copies as BF16 (same row index as the FP32 layout, 2-byte elements: the first half of the buffer)
template <int L>
__device__ __forceinline__ void sum_copies_bf(const Params& p, const int bp, const int j, const int hh, const int part,
                                              const bool act, float (&y)[8], float& lsum) {
  if (!act) return;
  __nv_bfloat16* wb = reinterpret_cast<__nv_bfloat16*>(p.ws_acc);
  auto one = [&](int c) {
    __nv_bfloat16* acc = wb + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
    return __ldcg(reinterpret_cast<const uint4*>(acc));
  };
  auto clr = [&](int c) {
    __nv_bfloat16* acc = wb + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
    *reinterpret_cast<uint4*>(acc) = make_uint4(0u, 0u, 0u, 0u);
    if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
  };
  if (p.nc == 8 || p.nc == 16) {   // every copy's loads in one round trip
    uint4 xs[16];
    float lc[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      if (c < p.nc) { xs[c] = one(c); lc[c] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh); }
    }
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      if (c < p.nc) { bf8_add(y, xs[c]); lsum += lc[c]; clr(c); }
    }
    return;
  }
#pragma unroll 1
  for (int c = 0; c < p.nc; ++c) {
    bf8_add(y, one(c));
    lsum += __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
    clr(c);
  }
}

// ==== r18 fxr: FP16 QK^T scores + e4m3 P codes for the per-request q_len-8 loop (MODE 1<<13) =========================
// P codes after ZhimaoL's softmax_sch / vp2 (keell0renz/muse-open-kernel-challenge kernels/muse_attention_decode.py,
// Apache-2.0): t = max(fma(s, 8c, 1080 - 8d), 1024) in f16 has ulp 1 on [1024, 2048), so its low byte is the e4m3 code
// of 2^(s c - d) with a linear mantissa (exponent = floor(8 (s c - d)) / 8 + 7)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_f16w(uint32_t* d, uint64_t da, uint64_t db) {   // D = A B (scale-d 0)
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_f16a(uint32_t* d, uint64_t da, uint64_t db) {   // D += A B
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(da), "l"(db));
}
__device__ __forceinline__ uint32_t fx_hmax2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t fx_hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
// this thread's max of one row (registers h[2 nt + r], nt = 0..7) as a float (raw score units)
__device__ __forceinline__ float fx_rowmax(const uint32_t* h, int r) {
  uint32_t a0 = fx_hmax2(h[r], h[2 + r]), a1 = fx_hmax2(h[4 + r], h[6 + r]);
  uint32_t a2 = fx_hmax2(h[8 + r], h[10 + r]), a3 = fx_hmax2(h[12 + r], h[14 + r]);
  a0 = fx_hmax2(fx_hmax2(a0, a1), fx_hmax2(a2, a3));
  return fmaxf(__half2float(__ushort_as_half((unsigned short)(a0 & 0xffffu))),
               __half2float(__ushort_as_half((unsigned short)(a0 >> 16))));
}
// the code bias 1080 - 8 d as f16x2; d becomes the reference the f16 bias really encodes
__device__ __forceinline__ uint32_t fx_ref(float& d) {
  const __half k = __float2half_rn(fminf(fmaxf(1080.f - 8.f * d, -60000.f), 60000.f));
  d = (1080.f - __half2float(k)) * 0.125f;
  return (uint32_t)__half_as_ushort(k) * 0x10001u;
}
// one k-step's P fragment (4 registers, keys in the PV A-operand order) from its 8 f16x2 score registers
__device__ __forceinline__ void fx_pack(uint32_t* pa, const uint32_t* h, uint32_t c8, uint32_t klo, uint32_t khi) {
  uint32_t t[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) t[e] = fx_hmax2(fx_hfma2(h[e], c8, (e & 1) ? khi : klo), 0x64006400u);
  pa[0] = prmt(t[0], t[2], 0x6420u);
  pa[1] = prmt(t[1], t[3], 0x6420u);
  pa[2] = prmt(t[4], t[6], 0x6420u);
  pa[3] = prmt(t[5], t[7], 0x6420u);
}
// ==== end r18 fxr helpers ============================================================================================

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
  // (returns false only in the builds, when the speculated length missed: nothing global was written yet and
  // the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts : provably warp-uniform, so ptxas keeps the address math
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
  // MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  // the in-loop copies and the first-tile tests fold at compile time (scout's once-path census, s1 / vs1)
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  // (b1f) MODE & 16: one of the two half-CTAs of a dual CTA (own Smem, own named barriers); & 32: dual
  // merge through shared memory; & 64: only CTAs with finalize rows poll the grid barrier
  constexpr bool DUALM = (MODE & 16) != 0, DMRG = DUALM && (MODE & 32) != 0, E1F = (MODE & 64) != 0;
  constexpr bool QB9 = (MODE & (1 << 21)) != 0 && !WS;
  constexpr bool BKR9 = (MODE & (1 << 20)) != 0 && L == 1 && !FLAT;
  constexpr bool BFM9 = (MODE & (1 << 17)) != 0, QZ9 = (MODE & (1 << 18)) != 0, QZM9 = (MODE & (1 << 19)) != 0;
  constexpr bool T8R = (MODE & 256) != 0 && L == 8 && !FLAT && !WS;   // (r11 T8)
  static_assert(!BFM9 || (MODE & 3) == 3, "BF16 merge: cooperative finalize builds only");
  const int hlf = DUALM ? __shfl_sync(0xffffffffu, (int)threadIdx.x / NT, 0) : 0;
  const int tid = DUALM ? ((int)threadIdx.x & (NT - 1)) : (int)threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;            // rows per producer pass
    constexpr int PK = TILE / PR;         // passes per tile
    if (!skip_init_) {   // (the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);   // F2: one warpgroup per head takes each tile
        }
        
        mbar_fence_init();
      }
      SEGSYNCT();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      // page indices by TMA (q_len 1 flat only: f16 -2.4%, f32 -1.7%; the q_len 8 flat kernel lost ~0.7%)
      constexpr bool TMAPG_ON = (L == 1);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;   // fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
          
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        
      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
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
      
      // tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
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
        
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      
      
      PROF_DUMP;
      
        cp_wait<0>();
        SEGSYNCT();   // matches the consumers' end-of-segment barrier
      
      return true;
    }
  }
  if constexpr (ROLE != 1) {

  constexpr bool WDM = (MODE & 65536) != 0 && L == 8 && !FLAT;   // (r11 WD)
  const int prow = WDM ? ((tid & 127) >> 1) : (tid >> 1), phalf = tid & 1;
  const int wgo = WDM ? (tid >> 7) * IDX_SLOTS * TILE : 0;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;

  // ---- producer helpers ----
  // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
  // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
  const int cchunk = WDM ? (4 * (tid >> 7) + (tid & 3)) : (tid & 7), crow0 = WDM ? ((tid & 127) >> 2) : (tid >> 3);
  constexpr int RPP = NT / 8;   // rows per pass
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[wgo + (x % IDX_SLOTS) * TILE];
    bool generic = false;   // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
    // every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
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
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[wgo + (y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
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
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;   // (re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool QDIR = L == 8 && !WS;
  constexpr bool IDXF = !WS;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (!WS && (MODE & 8)) {   // (speculative builds only) a late copy of tid: the q / new-row / table math below cannot be hoisted above the page-index
    // copies (or out of the speculative retry loop to the kernel top: scout's v200 census, segment head 21 -> 62/97)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    if constexpr (DUALM) tidL &= NT - 1;
    partL = tidL & 7;
  }

  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
  // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
  if constexpr (QB9) {   // (r9 b1f) q rows by TMA bulk copies, one per token (16 heads x 64 dims bf16 = 2 KB)
    if (tidL == 0) {
      mbar_init_n(&S.mbar[0], 1);
      mbar_fence_init();
      mbar_expect_tx(&S.mbar[0], L * 16 * 64 * 2);
#pragma unroll
      for (int j = 0; j < L; ++j)
        bulk_load(&S.qst()[j * 16 * 64], p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair) * 64, 16 * 64 * 2, &S.mbar[0]);
    }
  } else
  if constexpr (!(QZ9 || QZM9)) tfor<L * 16 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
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
  else if (!FLAT && M_COOP && tidL == 10)   // the coop barrier's flag / epoch, early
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
  // (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<IDXF ? 1 : 0>();
  SEGSYNC();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    // this CTA's ranges and page indices came from the speculated length (see the kernel); the real
    // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
    // written: drain the copies and let the caller redo the segment with the real length (today's path)
    if (seq_real_ != seq) {
      if constexpr (QB9) mbar_wait_full(&S.mbar[0], 0);   // the q bulk copies landed before the retry re-inits
      cp_wait<0>();
      SEGSYNCT();
      return false;
    }
  }
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
    bool one = false;
    // a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line (one
    // shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits the
    // pipeline's group count expects (scout's census: ~168 instr, 11 taken branches here on s1, cold)
    if (ONE && p.off32 && p.lp == 0) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        
          // branch-free (scout's v200 census: the per-row branches cost 16 instr + 4 taken branches per warp, cold):
          // cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's new
          // rows are skipped (written by the patch pass after the new-k/v pass)
          const int pr = start + r;
          const bool cached = pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
            // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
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
  }

  if constexpr (IDXF) {   // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
    cp_wait<STAGES - 1>();
    SEGSYNC();
  }
  if constexpr (QB9) mbar_wait_full(&S.mbar[0], 0);   // (r9 b1f) the q rows (bulk copies) landed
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
  SEGSYNC();

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (QDIR) {
    // (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
    // layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
    constexpr int RP4 = NT / 4;                    // rows per pass
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < QP4; ++ps) {
      const int rr = ps * RP4 + (tidL >> 2);
      const int j = rr >> 4, hh = rr & 15;
      if constexpr (QZM9) {   // (timing only) constant e4m3 q tile, no q math
        const int r4z = j * 8 + (hh & 7), kbz = q4 * 16;
        *reinterpret_cast<uint4*>(S.q8s + (hh >> 3) * 4096 + r4z * 64 + (((kbz >> 4) ^ ((r4z >> 1) & 3)) << 4)) =
            make_uint4(0x30303030u, 0x30303030u, 0x30303030u, 0x30303030u);
        continue;
      }
      const uint4 qa = QZ9 ? make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u) : *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
      const uint4 qb = QZ9 ? make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u) : *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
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
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      // straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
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
      } else {                          // exact for the power-of-two scales)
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
  SEGSYNC();
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
    for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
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

  
  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  // (lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);      // L==8: warpgroup = KV head
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = hk;          // named barrier of this warpgroup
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
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  // (r18 DTP) q_len-1 K / V fragment addressing pinned: per-thread shared offsets + a loop-carried stage offset
  constexpr bool DTP = (MODE & (1 << 29)) != 0 && L == 1 && !WS && !FLAT;
  uint32_t d_st = 0u, dp_k = 0u, dp_va = 0u, dp_vb = 0u;
  if constexpr (DTP) {
    const int ch_ = hk * 4 + (g >> 1), of_ = (g & 1) * 8;
    dp_k = smem_u32(S.k) + (uint32_t)((32 * wsub + g) * ROWB + (((hk * 4 + tig) ^ g) << 4));
    dp_va = smem_u32(S.v) + (uint32_t)((32 * wsub + 2 * tig) * ROWB + ((ch_ ^ ((2 * tig) & 7)) << 4) + of_);
    dp_vb = smem_u32(S.v) + (uint32_t)((32 * wsub + 2 * tig + 1) * ROWB + ((ch_ ^ ((2 * tig + 1) & 7)) << 4) + of_);
  }
  // (r18 SWB) XQA SWAP_AB layout for the q_len-1 tile (TensorRT-LLM cpp/kernels/xqa/mha_sm90.cu SWAP_AB idea,
  // Apache-2.0; no code copied): per thread the heads 2tig, 2tig+1; O^T rows = dims 8g + 2md (+1)
  constexpr bool SWB = (MODE & (1 << 24)) != 0 && DTP && !ONE;   // (= swb_on<L, MODE>() on the b1f dual routes)
  constexpr bool SWL = SWB && (MODE & (1 << 25)) != 0;
  float sm_r[2] = {-INFINITY, -INFINITY}, sl_r[2] = {0.f, 0.f}, oT[4][4];
#pragma unroll
  for (int md = 0; md < 4; ++md)
#pragma unroll
    for (int e = 0; e < 4; ++e) oT[md][e] = 0.f;
  // (r18 LKV) lean K/V copies in the per-request tile loops (b1f only: page size 1, 128-byte cache rows): one
  // IMAD.WIDE per row and cache from pinned 64-bit row bases, loop-carried stage / page-index slot offsets, the
  // fully cached tile bound precomputed; tiles with new or missing rows take issue_kv as before
  constexpr bool LKV = (MODE & (1 << 23)) != 0 && !WS && !FLAT;
  uint64_t lk_b = (uint64_t)(p.k_cache + (pair * 128 + cchunk * 16));
  uint64_t lv_b = (uint64_t)(p.v_cache + (pair * 128 + cchunk * 16));
  uint32_t l_so = smem_u32(S.k) + (uint32_t)(crow0 * ROWB + ((cchunk ^ (crow0 & 7)) << 4));
  uint32_t l_ix = smem_u32(&S.idx[wgo + crow0]);
  const int l_nfast = (min(end, seq) - start) >> 6;   // tiles [0, l_nfast) fully cached (negative: none)
  uint32_t l_st = (uint32_t)((STAGES - 1) % STAGES) * STAGE_BYTES;
  int l_xs = (STAGES - 1) % IDX_SLOTS;
  auto lean_kv = [&](int i_) {
    const int x = i_ + STAGES - 1;
    if (x < ntiles) {
      if (x < l_nfast) {
        const uint32_t ia = l_ix + (uint32_t)(l_xs * TILE * 4);
        uint32_t id[TILE / RPP];
#pragma unroll
        for (int k = 0; k < TILE / RPP; ++k) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(id[k]) : "r"(ia + RPP * 4 * k));
        const uint32_t kd = l_so + l_st;
#pragma unroll
        for (int k = 0; k < TILE / RPP; ++k) {
          cp_async16(kd + k * RPP * ROWB, reinterpret_cast<const void*>(lk_b + (uint64_t)id[k] * 128u), 16);
          cp_async16(kd + STAGES * STAGE_BYTES + k * RPP * ROWB, reinterpret_cast<const void*>(lv_b + (uint64_t)id[k] * 128u), 16);
        }
      } else {
        issue_kv(x, true);
      }
    }
    l_st = (l_st == (uint32_t)((STAGES - 1) * STAGE_BYTES)) ? 0u : l_st + STAGE_BYTES;
    l_xs = (l_xs == IDX_SLOTS - 1) ? 0 : l_xs + 1;
  };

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

  for (int i = 0; i < ntiles; ++i) {
    if constexpr (DTP) asm volatile("" : "+r"(dp_k), "+r"(dp_va), "+r"(dp_vb));   // (r18 DTP) pinned
    if constexpr (LKV) asm volatile("" : "+l"(lk_b), "+l"(lv_b), "+r"(l_so), "+r"(l_ix));   // (r18 LKV) pinned
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) SEGSYNC();
    } else {
      cp_wait<STAGES - 2>();
      SEGSYNCT();
      if constexpr (LKV) lean_kv(i); else   // (r18 LKV)
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }

    const uint32_t d_cur = d_st;   // (r18 DTP) this tile's stage offset
    if constexpr (DTP) d_st = (d_st == (uint32_t)((STAGES - 1) * STAGE_BYTES)) ? 0u : d_st + STAGE_BYTES;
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
      uint4 kb;
      if constexpr (DTP) asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(kb.x), "=r"(kb.y), "=r"(kb.z), "=r"(kb.w) : "r"(dp_k + d_cur + 8 * nt * ROWB));
      else kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
    if constexpr (SWB) {   // (r18 SWB) S^T m-tile mt: rows g / g+8 = keys 32 wsub + 16 mt + g (+8) = kw[2mt] / kw[2mt+1]
      float sT[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        float ca[4] = {0.f, 0.f, 0.f, 0.f}, cb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
          mma_f16((ks & 1) ? cb : ca, cvt2(kw[2 * mt][ks]), cvt2(kw[2 * mt + 1][ks]), cvt2h(kw[2 * mt][ks]),
                  cvt2h(kw[2 * mt + 1][ks]), qa[2 * (ks >> 1)][ks & 1], qa[2 * (ks >> 1) + 1][ks & 1]);
#pragma unroll
        for (int e = 0; e < 4; ++e) sT[mt][e] = ca[e] + cb[e];
      }
      if (!interior) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (t0 + 32 * wsub + 16 * mt + g + 8 * (e >> 1) >= end) sT[mt][e] = -INFINITY;
      }
      float mA = fmaxf(fmaxf(sT[0][0], sT[0][2]), fmaxf(sT[1][0], sT[1][2]));
      float mB = fmaxf(fmaxf(sT[0][1], sT[0][3]), fmaxf(sT[1][1], sT[1][3]));
      bool upd = true;
      if constexpr (SWL) upd = __any_sync(0xffffffffu, mA > sm_r[0] + 8.f || mB > sm_r[1] + 8.f);
      if (upd) {
#pragma unroll
        for (int x = 4; x <= 16; x <<= 1) {
          mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, x));
          mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, x));
        }
        const float nA = fmaxf(sm_r[0], mA), nB = fmaxf(sm_r[1], mB);
        if (nA != -INFINITY) {   // (every head sees the same keys: all finite or all -inf)
          const float aA = ex2(sm_r[0] - nA), aB = ex2(sm_r[1] - nB);
          sm_r[0] = nA; sm_r[1] = nB;
          sl_r[0] *= aA; sl_r[1] *= aB;
#pragma unroll
          for (int md = 0; md < 4; ++md) { oT[md][0] *= aA; oT[md][1] *= aB; oT[md][2] *= aA; oT[md][3] *= aB; }
        }
      }
      if (sm_r[0] != -INFINITY) {
        const float mcA = sm_r[0], mcB = sm_r[1];
        float lA = 0.f, lB = 0.f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          sT[mt][0] = ex2(sT[mt][0] - mcA); sT[mt][1] = ex2(sT[mt][1] - mcB);
          sT[mt][2] = ex2(sT[mt][2] - mcA); sT[mt][3] = ex2(sT[mt][3] - mcB);
          lA += sT[mt][0] + sT[mt][2]; lB += sT[mt][1] + sT[mt][3];
        }
        sl_r[0] += lA; sl_r[1] += lB;
        uint32_t pb0[2], pb1[2];   // P^T B fragments: (keys 16 mt + 2 tig, +1 | +8, +9; head g)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          pb0[mt] = movm_t(pack_h2(sT[mt][0], sT[mt][1]));
          pb1[mt] = movm_t(pack_h2(sT[mt][2], sT[mt][3]));
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t b0[8], b1[8];
          load_v_frags_p(dp_va + d_cur + 16 * ks * ROWB, dp_vb + d_cur + 16 * ks * ROWB, b0, b1);
#pragma unroll
          for (int md = 0; md < 4; ++md) mma_f16(oT[md], b0[2 * md], b0[2 * md + 1], b1[2 * md], b1[2 * md + 1], pb0[ks], pb1[ks]);
        }
      }
    } else {   // (r18 SWB) the current layout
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
      for (int ks = 0; ks < 2; ++ks) {   // (timing probe only, wrong results)
        uint32_t b0[8], b1[8];
        if constexpr (DTP) load_v_frags_p(dp_va + d_cur + 16 * ks * ROWB, dp_vb + d_cur + 16 * ks * ROWB, b0, b1); else   // (r18 DTP)
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    }   // (r18 SWB)
    if constexpr (WS) {   // this warp is done with the stage
      __syncwarp();
      mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_TILE;
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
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
       // the A tile for the SS QK^T wgmma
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
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = sl2;   // raw score -> log2 units
  // the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
  // (r18 fxr) P codes: f16x2 bias per row (1080 - 8 d) and the f16x2 score scale 8 ssc
  constexpr bool FXR = (MODE & 8192) != 0 && L == 8 && !WS && !FLAT;
  constexpr int FXB = (MODE >> 14) & 3;
  constexpr float FXSH = (float)FXB;   // (g1/t1 used the table {3, 0, 5, 8})
  constexpr float FXTH = FXR ? 8.5f : 8.f;
  uint32_t fx_kc[2] = {0x64386438u, 0x64386438u};
  uint32_t fx_c8 = 0u;
  if constexpr (FXR) fx_c8 = (uint32_t)__half_as_ushort(__float2half_rn(8.f * ssc)) * 0x10001u;
     // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  
  const int ckey = tid >> 2, cq = tid & 3;   // V conversion: key, two 16-byte chunks
  // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
  constexpr bool STSM_ON = !FLAT;
  // (r18 VTP) V^T addressing pinned (opaque loop-carried values: ptxas cannot rematerialize them from tid each tile)
  constexpr bool VTP = (MODE & 4096) != 0 && L == 8 && !WS && !FLAT;
  uint32_t vp_src0 = smem_u32(S.v) + vld_off0, vp_src1 = smem_u32(S.v) + (vld_off0 ^ 32u);
  uint32_t vp_dst = smem_u32(S.kvq + hk * 4608) + vst_off;
  uint32_t vp_tog = 0u;   // 0 / 9216: the V^T double buffer (uniform)
  uint32_t vp_s0 = vsel0, vp_s1 = vsel1;
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  // per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  // per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
  constexpr bool LSYNCN = !WS && !FLAT;
  constexpr bool LSYNC = WS;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  // interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;
  

  // (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
  // exact mask test and the new-row patch run only on the rare tiles
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  // (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (scout: the exps segment
  // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)
  
  int i_cur = 0, cnt2 = 0;   // F2: this warpgroup's claimed tile, and how many it has taken
  
  const int nit = ntiles;
  constexpr int UNR8 = WS ? 2 : 1;   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
  // (r11 T8) exp-phase turn ring over the CTA's warpgroups (named barriers 12..15): 2 = the CTA's two heads; in a
  // dual CTA whose other half has tiles, 4 = both halves' warpgroups (the shorter half runs dummy turns at the end)
  int t8_R = 2, t8_my = hk, t8_turns = nit;
  if constexpr (T8R && DUALM) {
    const int s2 = start + (hlf ? -chunk : chunk);
    const int e2 = min(seq + L, s2 + chunk);
    const int n2 = (s2 < e2) ? (e2 - s2 + TILE - 1) / TILE : 0;
    if (n2 > 0) { t8_R = 4; t8_my = 2 * hlf + hk; t8_turns = max(nit, n2); }
  }
  const int t8_bar = (t8_R == 4) ? 12 + t8_my : 12 + 2 * hlf + hk;
  const int t8_nxt = (t8_R == 4) ? 12 + ((t8_my + 1) & 3) : 12 + 2 * hlf + (1 - hk);
  const int t8_first = (t8_R == 4) ? 12 : 12 + 2 * hlf;
  if constexpr (T8R) { if (t8_my == t8_R - 1 && t8_turns > 0) bar_arrive_n(t8_first, 256); }   // ring member 0 goes first
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;   // S2: tiles 2jj and 2jj + 1; F2: claimed
    if constexpr (VTP) asm volatile("" : "+r"(vp_src0), "+r"(vp_src1), "+r"(vp_dst), "+r"(vp_s0), "+r"(vp_s1));
    
      if constexpr (WS) {
      // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
      // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
      bool patched;
      
        mbar_wait_full(&S.full[st_c], ph_c);
        patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
        
       
      if (patched || i == 0) SEGSYNC();
      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
      // buffer, so the tile needs no warpgroup barrier before its transpose)
    } else {
      cp_wait<STAGES - 2>();   // (timing probe only, wrong results)
      if constexpr (WDM) { if (jj == 0) SEGSYNCT(); else bar_sync_n(8 + 2 * hlf + hk, 128); } else   // (r11 WD)
      SEGSYNCT();       // tile i landed; previous tile's PV done (V16 free)
    }
      
    

    const int st = st_c;
    
    float s[32];
    uint32_t hs[16];   // (r18 fxr) f16x2 scores
    wgmma_fence();
    
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      
      if constexpr (FXR) { wgmma_m64n64k32_e4m3_f16w(hs, qdesc0, kd); wgmma_m64n64k32_e4m3_f16a(hs, qd2, kd2); } else {
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
      }
     
    wgmma_commit();
    if constexpr (!WS) {   // the copies for tile i + STAGES - 1
      if constexpr (LKV) lean_kv(i); else   // (r18 LKV)
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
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
    uint8_t* V16t = V16 + 0;   // PV reads it asynchronously: double buffer
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = vtb_c;
    
      if (jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    
         // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        if constexpr (VTP) ldsm_x4_t((u ? vp_src1 : vp_src0) + st * STAGE_BYTES, r0, r1, r2, r3); else   // (r18 VTP)
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);   // (scout: off1 == off0 ^ 32)
        // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
        if constexpr (STSM_ON) {
          if constexpr (VTP) stsm_x4(vp_dst + vp_tog + 2048 * u, prmt(r0, r1, vp_s0), prmt(r0, r1, vp_s1), prmt(r2, r3, vp_s0),
                                     prmt(r2, r3, vp_s1)); else   // (r18 VTP)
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
      if (!LSYNC && !LSYNCN) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
     
      if (LSYNC || LSYNCN) {   // (/ N: fence + barrier just before the PV)
    } else wgsync(wgi + 2 * hlf);   // this head's V16 / V^T ready
                              // V16 ready
    wgmma_wait<0>();
    if constexpr (FXR) {
#pragma unroll
      for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(hs[e]));
    } else {
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    }
    
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    
    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      mbar_arrive(&S.empty[st]);
    }
    

    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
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
            if (pos < vlo || pos > vhi) {
              if constexpr (FXR) hs[2 * nt + hf] = e ? ((hs[2 * nt + hf] & 0x0000FFFFu) | 0xFC000000u)
                                                    : ((hs[2 * nt + hf] & 0xFFFF0000u) | 0x0000FC00u);
              else s[4 * nt + 2 * hf + e] = -INFINITY;
            }
          }
      }
    }
    // after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
    constexpr bool PCHK = WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if constexpr (FXR) { mlo = fx_rowmax(hs, 0); mhi = fx_rowmax(hs, 1); } else
    if (!chk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
    // partial max; only the (rare) offset move and the first tile reduce over the row's quad
    if (!chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); mhi = quad_max(mhi); 
      
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      if constexpr (FXR) { dlo -= FXSH; dhi -= FXSH; fx_kc[0] = fx_ref(dlo); fx_kc[1] = fx_ref(dhi); }
      cr[0] = dlo; cr[1] = dhi;
      
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + FXTH || mhi > cr[1] + FXTH))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
         mlo = quad_max(mlo); mhi = quad_max(mhi);    // (warp-uniform branch: full-mask shuffles)
        
        float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        if constexpr (FXR) {
          nlo = fmaxf(mlo - FXSH, cr[0]); nhi = fmaxf(mhi - FXSH, cr[1]);
          fx_kc[0] = fx_ref(nlo); fx_kc[1] = fx_ref(nhi);
        }
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        
      }
    }
       // my turn for the exponentials
    
       // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      constexpr bool PK2 = PCHK;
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
          constexpr uint32_t PB = 0x07070707u;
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
          wgsync(wgi + 2 * hlf);
        }
        wgmma_fence();
        
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
         
        wgmma_commit();
      }
      if constexpr (T8R) bar_sync_n(t8_bar, 256);   // (r11 T8) my turn for the exponentials
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        for (;;) {   // (repeated once after a rare offset move; otherwise a single pass)
        if constexpr (FXR) fx_pack(pa[kk], hs + 8 * kk, fx_c8, fx_kc[0], fx_kc[1]); else {
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        }
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            // (test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
            constexpr uint32_t PB = 0x07070707u;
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
              if ((kk == 1)) {   // (a PV wgmma may still accumulate into o)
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
           // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {   // every warp's V^T for this tile written (and visible to the async proxy)
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi + 2 * hlf);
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
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          
          wgmma_commit();
        
      }
      
      
      float* od = &o[0][0][0];
      
          if constexpr (T8R) { if (!(t8_my == t8_R - 1 && jj == t8_turns - 1)) bar_arrive_n(t8_nxt, 256); }   // (r11 T8) next turn
           // done before the next tile (no wgmma in flight across the loop edge)
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        
          // (!PVSPLIT)
     
    PROF_TILE;
    
    
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
      if constexpr (VTP) vp_tog ^= 9216u;   // (r18 VTP)
    
  }
  if constexpr (T8R) {   // (r11 T8) dummy turns of a warpgroup with fewer tiles than the ring's longest
    for (int t = nit; t < t8_turns; ++t) { bar_sync_n(t8_bar, 256); if (!(t8_my == t8_R - 1 && t == t8_turns - 1)) bar_arrive_n(t8_nxt, 256); }
  }
  PROF_DUMP;
  pdl_launch_dependents();
  
  wgmma_wait<0>();
  
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
  
  }

  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
     // stream 1's state was merged into stream 0
  if (L == 1) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    // (outside cluster mode both halves add their own rescaled state to the workspace instead)
    cp_wait<0>();
    SEGSYNC();
    if constexpr (SWB) {   // (r18 SWB) per thread: offsets / row sums of heads 2tig, 2tig+1, then oT
      float4* xv = reinterpret_cast<float4*>(S.k) + ((warp & 1) * 32 + lane) * 5;
      if (wsub == 1) {
        xv[0] = make_float4(sm_r[0], sm_r[1], sl_r[0], sl_r[1]);
#pragma unroll
        for (int md = 0; md < 4; ++md) xv[1 + md] = make_float4(oT[md][0], oT[md][1], oT[md][2], oT[md][3]);
      }
      SEGSYNC();
      if (wsub == 0) {
        const float4 x0 = xv[0];
        const float m1[2] = {x0.x, x0.y}, l1[2] = {x0.z, x0.w};
        float f0[2], f1[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float mm = fmaxf(sm_r[e], m1[e]);
          f0[e] = (sm_r[e] == -INFINITY) ? 0.f : ex2(sm_r[e] - mm);
          f1[e] = (m1[e] == -INFINITY) ? 0.f : ex2(m1[e] - mm);
          sm_r[e] = mm;
          sl_r[e] = sl_r[e] * f0[e] + l1[e] * f1[e];
        }
#pragma unroll
        for (int md = 0; md < 4; ++md) {
          const float4 y = xv[1 + md];
          oT[md][0] = oT[md][0] * f0[0] + y.x * f1[0]; oT[md][1] = oT[md][1] * f0[1] + y.y * f1[1];
          oT[md][2] = oT[md][2] * f0[0] + y.z * f1[0]; oT[md][3] = oT[md][3] * f0[1] + y.w * f1[1];
        }
      } else {
        do_red = false;
      }
    } else {   // (r18 SWB) the current layout
    float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
    if (wsub == 1) {
      xs[0] = m_r[0];
      xs[1] = l_r[0];
#pragma unroll
      for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
    }
    SEGSYNC();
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
    }   // (r18 SWB)
  }
  if (M_CL) {
    cp_wait<0>();
    SEGSYNC();
    float* PB = reinterpret_cast<float*>(S.k);
    float* PL = PB + L * 16 * 64;
    // two tile streams (Cfg::S2): stream 0 writes its rows, then stream 1 (same rows) adds its own
#pragma unroll 1
    for (int ph = 0; ph < 1; ++ph) {
    if (ph == 1) SEGSYNC();
    const bool mine = true;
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
    SEGSYNC();
    cluster_finish<L>(p, S, b, pair, n_keys, chunk);
    return true;
  }

  int dmine1 = 0;   // (dual merge) half 1's key count, arrived with half 0's
  if constexpr (DMRG) {
    // b1f dual merge: half 1 hands its per-thread state (row offsets, row sums, o) to half 0 through shared memory,
    // structure of arrays by thread (the two halves' threads hold the same rows / dims); half 0 merges it in registers
    // exactly as the key halves of L == 1 merge above, then alone does the workspace reds and the barrier arrival
    constexpr int NV = (L == 1) ? (SWB ? 20 : 18) : 36;
    float* mb = reinterpret_cast<float*>(hlf ? ((L == 1) ? S.v : S.k)
                                             : ((L == 1) ? reinterpret_cast<Smem<L, FLAT>*>(reinterpret_cast<uint8_t*>(&S) + DSm<L>::B)->v
                                                         : reinterpret_cast<Smem<L, FLAT>*>(reinterpret_cast<uint8_t*>(&S) + DSm<L>::B)->k));
    if (hlf) {
      if constexpr (L == 8) { cp_wait<0>(); SEGSYNC(); }   // both warpgroups of half 1 are past their last tile (S.k free)
      if (do_red) {
        if constexpr (SWB) {   // (r18 SWB)
          mb[tid] = sm_r[0]; mb[NT + tid] = sm_r[1]; mb[2 * NT + tid] = sl_r[0]; mb[3 * NT + tid] = sl_r[1];
#pragma unroll
          for (int md = 0; md < 4; ++md)
#pragma unroll
            for (int c = 0; c < 4; ++c) mb[(4 + 4 * md + c) * NT + tid] = oT[md][c];
        } else
        if constexpr (L == 1) {
          mb[tid] = m_r[0];
          mb[NT + tid] = l_r[0];
#pragma unroll
          for (int t = 0; t < 8; ++t) { mb[(2 + 2 * t) * NT + tid] = o[0][t][0]; mb[(3 + 2 * t) * NT + tid] = o[0][t][1]; }
        } else {
          mb[tid] = m_r[0]; mb[NT + tid] = m_r[1]; mb[2 * NT + tid] = l_r[0]; mb[3 * NT + tid] = l_r[1];
#pragma unroll
          for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int e = 0; e < 4; ++e) mb[(4 + 4 * t + e) * NT + tid] = o[0][t][e];
        }
      }
      if (tid == 0) reinterpret_cast<int*>(mb)[NV * NT] = end - start;
      bar_arrive_n(7, 2 * NT);
      return true;
    }
    bar_sync_n(7, 2 * NT);
    if (do_red) {
      if constexpr (SWB) {   // (r18 SWB)
        float f0[2], f1[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float m1 = mb[e * NT + tid], l1 = mb[(2 + e) * NT + tid];
          const float mm = fmaxf(sm_r[e], m1);
          f0[e] = (sm_r[e] == -INFINITY) ? 0.f : ex2(sm_r[e] - mm);
          f1[e] = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
          sm_r[e] = mm;
          sl_r[e] = sl_r[e] * f0[e] + l1 * f1[e];
        }
#pragma unroll
        for (int md = 0; md < 4; ++md)
#pragma unroll
          for (int c = 0; c < 4; ++c) oT[md][c] = oT[md][c] * f0[c & 1] + mb[(4 + 4 * md + c) * NT + tid] * f1[c & 1];
      } else
      if constexpr (L == 1) {
        const float m1 = mb[tid], l1 = mb[NT + tid];
        const float mm = fmaxf(m_r[0], m1);
        const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
        const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m_r[0] = mm;
        l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          o[0][t][0] = o[0][t][0] * f0 + mb[(2 + 2 * t) * NT + tid] * f1;
          o[0][t][1] = o[0][t][1] * f0 + mb[(3 + 2 * t) * NT + tid] * f1;
        }
      } else {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float m1 = mb[r * NT + tid], l1 = mb[(2 + r) * NT + tid];
          const float mm = fmaxf(m_r[r], m1);
          const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
          const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
          m_r[r] = mm;
          l_r[r] = l_r[r] * f0 + l1 * f1;
#pragma unroll
          for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int c = 0; c < 2; ++c)
              o[0][t][2 * r + c] = o[0][t][2 * r + c] * f0 + mb[(4 + 4 * t + 2 * r + c) * NT + tid] * f1;
        }
      }
    }
    dmine1 = reinterpret_cast<const int*>(mb)[NV * NT];
  }
  if (tid == 0) B1F_STAMP(7);
  if (do_red) {   // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
  if constexpr (SWB) {   // (r18 SWB)
    float lt[2] = {sl_r[0], sl_r[1]};
#pragma unroll
    for (int x = 4; x <= 16; x <<= 1) { lt[0] += __shfl_xor_sync(0xffffffffu, lt[0], x); lt[1] += __shfl_xor_sync(0xffffffffu, lt[1], x); }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int hh = hk * 8 + 2 * tig + e;
      const float f = (sm_r[e] == -INFINITY) ? 0.f : ex2(fminf(sm_r[e], 126.f));
      float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L) * 16 + hh) * 64 + 8 * g;
      red_v4(acc, oT[0][e] * f, oT[0][e + 2] * f, oT[1][e] * f, oT[1][e + 2] * f);
      red_v4(acc + 4, oT[2][e] * f, oT[2][e + 2] * f, oT[3][e] * f, oT[3][e + 2] * f);
      if (g == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L) * 16 + hh, lt[e] * f);
    }
  } else
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
    if constexpr (BKR9) {   // (L == 1) the partial into this half's free V stages, same 64-float row layout
      float* pbuf = reinterpret_cast<float*>(S.v);
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          *reinterpret_cast<float4*>(pbuf + hh * 64 + 16 * tig + 8 * c + t4) =
              make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                          o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
      if (tig == 0) pbuf[16 * 64 + hh] = lsum * f;
      continue;
    } else
    if constexpr (BFM9) {
      __nv_bfloat16* accb = reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
      if constexpr (L == 1) {   // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t: 8 consecutive dims per c
#pragma unroll
        for (int c = 0; c < 2; ++c)
          red_bf8(accb + 16 * tig + 8 * c, bf2u(o[mt][0][2 * hf + c] * f, o[mt][1][2 * hf + c] * f),
                  bf2u(o[mt][2][2 * hf + c] * f, o[mt][3][2 * hf + c] * f), bf2u(o[mt][4][2 * hf + c] * f, o[mt][5][2 * hf + c] * f),
                  bf2u(o[mt][6][2 * hf + c] * f, o[mt][7][2 * hf + c] * f));
      } else {   // slot 4r + tig holds dims 8(4r + k) + 2tig + {0, 1}, k = 0..3 (the finalize un-permutes)
#pragma unroll
        for (int r4 = 0; r4 < 2; ++r4)
          red_bf8(accb + 8 * (4 * r4 + tig), bf2u(o[mt][4 * r4][2 * hf] * f, o[mt][4 * r4][2 * hf + 1] * f),
                  bf2u(o[mt][4 * r4 + 1][2 * hf] * f, o[mt][4 * r4 + 1][2 * hf + 1] * f),
                  bf2u(o[mt][4 * r4 + 2][2 * hf] * f, o[mt][4 * r4 + 2][2 * hf + 1] * f),
                  bf2u(o[mt][4 * r4 + 3][2 * hf] * f, o[mt][4 * r4 + 3][2 * hf + 1] * f));
      }
    } else
    if constexpr (L == 1) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else {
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
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  if constexpr (BKR9) {   // one bulk reduction of the staged partial (16 rows x 64 floats) + one of the 16 row sums
    fence_proxy_async();   // the partial's st.shared, visible to the async proxy
    SEGSYNC();
    if (tid == 0) {
      const float* pbuf = reinterpret_cast<const float*>(S.v);
      bulk_red_add_f32(p.ws_acc + (ix_t)((bp * p.nc + copy) * L) * 16 * 64, pbuf, L * 16 * 64 * 4);
      bulk_red_add_f32(p.ws_l + ((bp * p.nc + copy) * L) * 16, pbuf + 16 * 64, L * 16 * 4);
      bulk_commit_wait_all();   // performed, and ordered (through the barrier below) before the arrival's release
    }
  }
  // (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
  // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
  // others' for the last CTA's reads
  const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);
  // the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
  if (!(mode1 || !mode1)) gpu_fence();
  SEGSYNC();
  if ((FLAT && (L == 8)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = DMRG ? (int)blockIdx.x : (DUALM ? 2 * (int)blockIdx.x + hlf : (int)blockIdx.x);
    int nact = DMRG ? fdiv_i(n_keys + 2 * chunk - 1, 2 * chunk) : fdiv_i(n_keys + chunk - 1, chunk);    // splits (dual merge: CTAs) with keys
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    asm volatile("" : "+r"(nact), "+r"(R));
      if (tid == 0) B1F_STAMP(1);
      if (tid == 0) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start + dmine1;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      B1F_STAMP(5);
      
      if (old + mine == n_keys) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else if (!E1F || split_idx * R < L * 16) {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= n_keys) break;
          SPIN_CHECK;
          B1F_SLEEP();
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
        
        B1F_SLEEP();
      }
    }
    SEGSYNC();
    if (tid == 0) B1F_STAMP(2);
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
      if constexpr (BFM9) {
        if constexpr ((MODE & (1 << 27)) != 0) {   // (r18 lane D) the 8 BF16 copies of the v1f route: compile-time count,
          if (act) {                               // all 16 loads issued before the first use (the generic loop took 0.4 us more)
            __nv_bfloat16* wb = reinterpret_cast<__nv_bfloat16*>(p.ws_acc);
            uint4 xs[8];
            float lc[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              xs[c] = __ldcg(reinterpret_cast<const uint4*>(wb + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8));
              lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              bf8_add(y, xs[c]);
              lsum += lc[c];
              *reinterpret_cast<uint4*>(wb + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8) = make_uint4(0u, 0u, 0u, 0u);
              if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
            }
          }
        } else
        sum_copies_bf<L>(p, bp, j, hh, part, act, y, lsum);
        if constexpr (L == 8) {   // slot `part` holds dims 32(part >> 2) + 8k + 2(part & 3) + {0, 1}: back to 8 consecutive
          float* sc = reinterpret_cast<float*>(S.q8s) + (tid >> 3) * 64;
          const int d0 = 32 * (part >> 2) + 2 * (part & 3);
          __syncwarp();
#pragma unroll
          for (int k = 0; k < 4; ++k) *reinterpret_cast<float2*>(sc + d0 + 8 * k) = make_float2(y[2 * k], y[2 * k + 1]);
          __syncwarp();
          const float4 ya = *reinterpret_cast<const float4*>(sc + 8 * part), yb = *reinterpret_cast<const float4*>(sc + 8 * part + 4);
          y[0] = ya.x; y[1] = ya.y; y[2] = ya.z; y[3] = ya.w; y[4] = yb.x; y[5] = yb.y; y[6] = yb.z; y[7] = yb.w;
        }
      } else
      sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
      if constexpr ((MODE & 128) != 0) { if (tid == 0 && rbase == r_lo && p.dbg) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) : "f"(y[0] + y[7] + lsum) : "memory"); p.dbg[(long long)blockIdx.x * 16 + 6] = (long long)_t; } }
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
    if (tid == 0) B1F_STAMP(3);
    
  } else {
  if (tid == 0) {
    const int mine = end - start + dmine1;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    
    S.flag = (old + mine == n_keys);
  }
  SEGSYNC();
  if (S.flag) {
  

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
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 6] = 1;
  }
  }
     // consumers' shared memory is reused by the next segment
   SEGSYNCT();                   // shared memory is reused by the next segment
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
     // (thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  if (tid == 0) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      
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
  } else   if (tid == 0) {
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
  if (threadIdx.x == 0) { B1F_STAMP(0); if constexpr ((MODE & 128) != 0) if (p.dbg) { unsigned sm_; asm("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[(long long)blockIdx.x * 16 + 4] = sm_; } }
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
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
    chunk = (chunk + 15) & -16;
    // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    // Not for clusters (an empty cluster CTA still runs the cluster epilogue: measured slower)
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      // of the ~20-instruction fdiv_i on the once-path (scout's census)
      chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    // splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
    // at least one tile, so all splits have keys and the cooperative finalize counts all of them)
    
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (an empty split only on the real length)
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
    seq = seq_ld;   // (miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {   // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  // the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  // the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  
  
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = L == 1;   // (compile time: no run-time branch in the main flow)
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {   // the first segment's stage barriers (segment skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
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
        constexpr int SEGKF = (L == 8) ? 600 : 400;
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
      constexpr int SEGKF = (L == 8) ? 600 : 400;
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
      if (mi != 0u && csf < cef) {   // the first segment's first STAGES tiles of page indices toward L2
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
  const int64_t T0 = S.cum[p.B];
  // every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge: ~7 us at q_len 8), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? 600 : 400;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  // (experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = c;
  int cs, ce;
  if constexpr (fpart) {   // (computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }   // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)
  
  int vc = c;
  
  
  if (!fpart) {   // virtual -> real key positions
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
  if (cs >= ce) {
    if constexpr (L == 8) {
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
  if (!fpart) __syncthreads();   // (warp 0 wrote the list before the barrier above)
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
      
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            0, 0,
                            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      
    }
       // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}


// ---- b1f: dual CTA (two vjeux splits per CTA, one CTA per SM) ----
template <int L, int MODE>
__host__ __device__ constexpr bool swb_on() {   // (r18 SWB) the swapped q_len-1 layout (needs DTP, not ONE, not WS)
  return L == 1 && (MODE & (1 << 24)) != 0 && (MODE & (1 << 29)) != 0 && (MODE & 4) == 0 && !Cfg<L, false>::WS;
}
template <int L, int MODE>   // (r18 SWB: MODE)
__device__ __forceinline__ void dual_empty_half(Smem<L, false>& S) {
  // half 1 without keys (dual merge): an empty state (offsets -inf, sums and o zero) and no keys
  constexpr bool SWB = swb_on<L, MODE>();   // (r18 SWB) 20 rows: offsets of 2 heads, row sums of 2 heads, oT
  constexpr int NT = Cfg<L, false>::NT, NV = (L == 1) ? (SWB ? 20 : 18) : 36, NM = (L == 1) ? (SWB ? 2 : 1) : 2;
  float* mb = reinterpret_cast<float*>((L == 1) ? S.v : S.k);
  const int tid = (int)threadIdx.x & (NT - 1);
  cp_wait<0>();
  for (int k = 0; k < NV; ++k) mb[k * NT + tid] = (k < NM) ? -INFINITY : 0.f;
  if (tid == 0) reinterpret_cast<int*>(mb)[NV * NT] = 0;
  bar_arrive_n(7, 2 * NT);
}

template <int L, int MODE>
__global__ void __launch_bounds__(2 * Cfg<L, false>::NTX, 1) attn_dual(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr bool DMRG = (MODE & 32) != 0;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const int hlf = __shfl_sync(0xffffffffu, (int)threadIdx.x / NT, 0);
  Smem<L, false>& S = *reinterpret_cast<Smem<L, false>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u) + hlf * DSm<L>::B);
  const int pair = blockIdx.z;
  if (threadIdx.x == 0) { B1F_STAMP(0); if constexpr ((MODE & 128) != 0) if (p.dbg) { unsigned sm_; asm("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[(long long)blockIdx.x * 16 + 4] = sm_; } }
  const int split = 2 * (int)blockIdx.x + hlf, b = blockIdx.y;
  const int seq_ld = __ldg(p.seq_lens + b);
  constexpr bool SPEC = (MODE & 8) != 0;
  int seq = SPEC ? p.max_pages - L : seq_ld;
  for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
    const int chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
    const int start = lo + split * chunk;
    const int end = min(seq + L, start + chunk);
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
      if (DMRG && hlf == 1) dual_empty_half<L, MODE>(S);
      return;
    }
    // (dual merge: half 0 reds for the CTA, into copy blockIdx.x % nc, so all copies stay in use)
    const int cpy = DMRG ? (int)blockIdx.x - fdiv_i((int)blockIdx.x, p.nc) * p.nc : split - fdiv_i(split, p.nc) * p.nc;
    if (segment<L, false, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, cpy, chunk, 0, SPEC ? seq_ld : seq))
      return;
    seq = seq_ld;
  }
}
}  // namespace

template <int L, int MODE>
static void b1f_launch(const Params& p, cudaStream_t stream) {
  static int occ = -1, nsm = 0;
  constexpr bool DUAL = (MODE & 16) != 0;
  if constexpr (DUAL) {
    const int sm = 2 * DSm<L>::B + 1024;
    if (occ < 0) {
      cudaFuncSetAttribute(attn_dual<L, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, attn_dual<L, MODE>, 2 * Cfg<L, false>::NTX, sm);
      int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    }
    TORCH_CHECK(p.n_splits % 2 == 0 && occ >= 1 && p.n_splits / 2 <= occ * nsm, "b1f dual: grid not resident");
    attn_dual<L, MODE><<<dim3((unsigned)(p.n_splits / 2), 1u, 1u), 2 * Cfg<L, false>::NTX, sm, stream>>>(p);
  } else {
    const int sm = (int)sizeof(Smem<L, false>) + 1024;
    if (occ < 0) {
      cudaFuncSetAttribute(attn_kernel<L, false, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, attn_kernel<L, false, MODE>, Cfg<L, false>::NTX, sm);
      int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    }
    TORCH_CHECK(p.n_splits <= occ * nsm, "b1f: grid not resident");
    attn_kernel<L, false, MODE><<<dim3((unsigned)p.n_splits, 1u, 1u), Cfg<L, false>::NTX, sm, stream>>>(p);
  }
}

int64_t b1f_smem(int64_t L) { return L == 1 ? (int64_t)DSm<1>::B : (int64_t)DSm<8>::B; }

void run_b1f(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
             torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
             torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
             torch::Tensor ws_cnt, int64_t L, int64_t Hq, int64_t Hkv, int64_t n_splits, int64_t nc, double scale_log2,
             int64_t mode, c10::optional<torch::Tensor> dbg) {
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
  p.B = 1; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = 1; p.lp = 0;
  TORCH_CHECK(Hkv == 2 && Hq == 16, "b1f: tp8 heads only");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.max_pages = (int)page_table.size(1);
  p.window = 0; p.rope = 0; p.n_splits = (int)n_splits; p.flat = 0; p.nc = (int)nc;
  TORCH_CHECK(n_splits >= 2 && n_splits <= 1024, "b1f: 2 <= n_splits <= 1024");
  p.ns_magic = (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits);
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = 0; p.ncl = 1;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  p.lrb = 7;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  p.scale_log2 = (float)scale_log2;
  p.coop = 1;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (mode == 571) { if (L == 1) b1f_launch<1, 571>(p, stream); else b1f_launch<8, 571>(p, stream); return; }
  if (mode == 196875) { if (L == 1) b1f_launch<1, 196875>(p, stream); else b1f_launch<8, 196875>(p, stream); return; }
  if (mode == 200971 && L == 8) { b1f_launch<8, 200971>(p, stream); return; }
  if (mode == 225291 && L == 8) { b1f_launch<8, 225291>(p, stream); return; }
  if (mode == 134443019 && L == 8) { b1f_launch<8, 134443019>(p, stream); return; }   // (r18 lane D: + 1 << 27, 8 BF16 copies)
  if (mode == 545260091 && L == 1) { b1f_launch<1, 545260091>(p, stream); return; }
  if (mode == 595591739 && L == 1) { b1f_launch<1, 595591739>(p, stream); return; }
  TORCH_CHECK(false, "b1f: mode not built");
}
"""
# Round-9 lane b1f: the batch-1 full-layer module (B1F_CUDA_SRC) adds MODE 1<<17 (BF16 merge partials:
# red.global.add.noftz.v4.bf16x2 into BF16 workspace copies, FP32 row sums and FP32 finalize sums) and MODE 1<<20
# (BULKRED: the q_len-1 partial staged in shared memory and added by one cp.reduce.async.bulk .add.f32; after
# Madhavan113/ParadigmKernelChallenge c0f3460 / dab77b3 / 012d92b as carried in keell0renz/muse-open-kernel-challenge,
# Apache-2.0). Routes: _B1F_ROUTES.
# Round-11 lane big: v1f (q_len 8, batch 1, full) route MODE 196875 = 131083 + (1<<16) decoupled warpgroups (each
# warpgroup copies its own KV head's half rows and page indices; per-warpgroup tile barriers, after r8 lane b1f) +
# (1<<8) exponential-phase ping-pong between the two warpgroups (FA3-style named-barrier turns). Exact.
B1F_CPP_SRC = r"""
void run_b1f(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
             torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
             torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
             torch::Tensor ws_cnt, int64_t L, int64_t Hq, int64_t Hkv, int64_t n_splits, int64_t nc, double scale_log2,
             int64_t mode, c10::optional<torch::Tensor> dbg);
int64_t b1f_smem(int64_t L);
"""
_B1F = []
_B1F_OFF = []
_B1F_ROUTES = {1: (595591739, 252, 8), 8: (134443019, 252, 8)}


def _b1f_module():
    if not _B1F:
        from torch.utils.cpp_extension import load_inline
        _B1F.append(load_inline(name="okc_attn_r18b1e_b8m", cpp_sources=B1F_CPP_SRC, cuda_sources=B1F_CUDA_SRC,
                                functions=["run_b1f", "b1f_smem"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"]))
    return _B1F[0]


def _b1f_shape_ok(data, r):
    cfg = data["config"]
    return (cfg["batch"] == 1 and cfg["window"] == 0 and not cfg["rope_theta"] and cfg["page_size"] == 1
            and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16 and cfg["head_dim"] == HEAD_DIM
            and data["page_table"].shape[1] >= cfg["q_len"] and _num_sms(data["qkv"].device) * 2 >= r[1])


def _b1f_covers(data):
    r = _B1F_ROUTES.get(data["config"]["q_len"])
    return r is not None and _b1f_shape_ok(data, r)


def _b1f_forward(data, plan=None):
    cfg = data["config"]
    L = cfg["q_len"]
    mode, n_splits, nc = plan or _B1F_ROUTES[L]
    qkv = data["qkv"]
    dev = qkv.device
    out = torch.empty((1, L, cfg["num_q_heads"] * HEAD_DIM), dtype=torch.bfloat16, device=dev)
    ws_acc, ws_l, ws_cnt = _workspace(nc * L * Q_HEADS_PER_PAIR, dev)
    _b1f_module().run_b1f(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
                          data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], dev), out, ws_acc, ws_l, ws_cnt,
                          L, cfg["num_q_heads"], cfg["num_kv_heads"], n_splits, nc,
                          cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, mode, None)
    return out




def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    if _fits(data) and torch.cuda.get_device_capability(data["qkv"].device) == (9, 0):
        if not _B1F_OFF and _b1f_covers(data):
            try:
                return _b1f_forward(data)
            except RuntimeError as e:   # (build failure, first eager call): the fused kernel serves it
                print("b1f kernel unavailable, using the fused kernel:", str(e)[:200])
                _B1F_OFF.append(True)
        if not _K31_OFF and _k31_covers(cfg):
            try:
                return _k31_forward(data)
            except RuntimeError as e:   # build or cluster-launch failure (first, eager call): the fused kernel serves it
                print("k31 kernel unavailable, using the fused kernel:", str(e)[:200])
                _K31_OFF.append(True)
        tiny8 = cfg["q_len"] == 8 and data["page_table"].shape[1] * cfg["page_size"] - 8 < 64   # (shape only)
        if not tiny8 and not _K6H2_OFF and _k6_covers(cfg) and cfg["batch"] == 1 and cfg["num_kv_heads"] == 2:
            try:
                return _k6h2_forward(data)
            except RuntimeError as e:   # build or cluster-launch failure (first, eager call): k6 serves it
                print("k6h2 kernel unavailable, using k6:", str(e)[:200])
                _K6H2_OFF.append(True)
        if not tiny8 and not _K6_OFF and _k6_covers(cfg):
            try:
                return _k6_forward(data)
            except RuntimeError as e:   # build or cluster-launch failure (first, eager call): the fused kernel serves it
                print("cluster kernel unavailable, using the fused kernel:", str(e)[:200])
                _K6_OFF.append(True)
        if not _KE_OFF:
            try:
                code = _ke_code(data)
                if code is not None:
                    return _ke_forward(data, code)
            except RuntimeError as e:   # (as above)
                print("ke kernel unavailable, using the fused kernel:", str(e)[:200])
                _KE_OFF.append(True)
        plan = None if _K9_OFF else _k9_plan(cfg)
        if plan is not None:
            try:
                return _k9_forward(data, plan)
            except RuntimeError as e:   # (as above)
                print("k9 kernel unavailable, using the fused kernel:", str(e)[:200])
                _K9_OFF.append(True)
    return _vj_kernel_fn(data)
