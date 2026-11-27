# okc: problem=muse_attention_decode
# Modifications (team v2 w206): shapes the CUDA kernel does not cover (q_len not in {1, 8}, batch > 512, other head
#   layouts) run SGLang's own attention path in _fallback, as problems/muse_attention_decode/baseline.py does (SGLang commit
#   a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f, Apache License 2.0: FusedQKNorm, store_cache, FA3 flash_attn_with_kvcache,
#   rms_norm_gate); the plain PyTorch path stays for head dims other than 64 and an image without sglang.
# Modifications (team v2 w201): FP16 QK^T accumulation in attention (official rules 2026-11-03 12:15 PT): see the F16_Q8 / F16_Q1 switches.
# Modifications (team v2 w188): BF16 merge partials (W188_C2V 1, W188_WSB 3): see the W188_* switches.
# Modifications (team v2 w172): flat q_len 8 retuned on today's 3-stage evict_first stream: virtual keys per request crossing 800 (was 1200),
#   PM share of the lower-blockIdx member 590 / 1024 (was 575).
# Modifications (team v2 w170): flat q_len 8 (B <= 32): key range and segment list by warp 0 ahead of the first CTA barrier, in the
#   ballot form the q_len 1 flat kernel uses, so the 384 threads skip the divides, two binary searches, the request scan and a second barrier.
# Modifications (team v2 w118): one-request sliding verify (c2v, c8v) keeps o and l in FP32 through both merge levels, as the other merge kernels do; the f16 o / l partials are gone.
# Modifications (team v2 w152): one-request page-size-1 (speculative) per-request builds take 32-bit cache offsets as a compile-time fact; the host
# launches them only for caches below 4 GB (larger caches take the plain build), so their K/V issue code carries no 64-bit or paged copies.
# Modifications (team v2 w144): flat q_len 8 finalize: every CTA but the last few runs one storeless pass of its finalize after arriving at the grid barrier, so the
# finalize code is in L2 and the SM's instruction cache when all SMs enter it together (it sits past the 64 KB line, w94): barrier to last store 2.0 -> .8 us.
# Modifications (team v2 w109): q_len 8 flat kernels take the LEX offset (max - 2) too: P's floor stood 7 log2 under the row's largest key and cut the coherent tail.
# Modifications (team v2 w106): q_len 8 row sums kept out of the wgmma accumulator, restarted per tile. Restart idea from ZhimaoL/sglang okc/x-n72-naw fold_l72 via keell0renz/muse-open-kernel-challenge (commit 8e30e1be994db4310794b8d04e90d18d895deb84, Apache-2.0).
# Portions adapted from vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e), Apache License 2.0.
# Modifications (team top10 attn_t10): decoupled warpgroups in the one-request q_len 8 kernels with short splits (TOP10 comments).
# Modifications (team top10 attn_r3): full-line merge reds in the q_len 1 per-request kernels; the block's new K/V rows
#   written straight into the issued pipeline stage (attn_r3 comments).
# Modifications (team top10 attn_r3): head-split CTAs for one-request, one-tile q_len 8 sliding grids (attn_r3 HS).
# Modifications (team top10 attn_c16): one-request q_len 1 sliding-window decode (page size 1) as one 16-CTA cluster kernel:
#   SPEC prologue, two tiles per CTA on 8 warps, partials merged through distributed shared memory (attn_c16).
# Modifications (team top10 attn_c16): one-request q_len 8 sliding verify (page size 1) as one 16-CTA cluster kernel: CTAs
#   split by KV head, four tiles per CTA on four concurrent warpgroups, f16 partials merged through distributed shared memory.
# Modifications (team top10 attn_cb): several-request (2..16) q_len 1 sliding-window decode (page size 1) as one 8-CTA cluster
#   per request: 256 keys per CTA on 8 warps, partials merged through distributed shared memory (attn_cb CBD).
# Modifications (team v2 attn_w2 LEX): q_len 8 softmax P = 2^t written straight as e4m3 bytes on the FMA pipe
#   (round(8t + 56), clamped; no MUFU), offsets 1/8-quantized and set LEX_SHIFT below the row max (attn_w2 LEX).
# Modifications (team v2 w21): one-request sliding decode as one 16-CTA cluster per KV head.
# Modifications (team v2 w21): one-request sliding verify as one 16-CTA cluster per KV head.
# Modifications (team v2 w62): one-request sliding verify as one 16-CTA cluster per (KV head, token parity): rows of different tokens share no merge, so they share no cluster.
# Modifications (team v2 w8): no upper P clamp in the q_len 8 loops with an exact offset.
# Modifications (team v2 w20): q_len 1 flat producers gather in one address sweep after a table-order head (lists built in place while the stream runs).
# Modifications (team v2 w8): q_len 8 flat producers read page indices through one per-tile TMA box (no per-lane LDGs); PM share and SEGK retuned.
# Modifications (team v2 w71): q_len 1 flat K/V stream read with L2 evict_first: each row is read once, so it should not displace anything else in L2.
# Modifications (team v2 w157): q_len 8 flat kernel on 3 K/V stages (4 bought nothing). q_len 8 flat K/V stream read with L2 evict_first too, through a non-inlined copy helper (inlined hinted copies hit a ptxas encoding fault at q_len 8).
# Modifications (team v2 w43): torch headers moved out of the CUDA translation unit; no device code change.
# Modifications (team top10 attn_stack): flat q_len 8 cooperative grids pair the two CTAs of each SM on one contiguous key
#   range, the lower blockIdx (the warp schedulers' priority) taking 552/1024 of it (attn_stack PM).
# Modifications (team v2 w81): proxy fence between generic reads of K / V stages and page-index slots and the async copies into them.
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
cover fall back to _fallback(), SGLang's own path (FusedQKNorm, store_cache, FA3,
rms_norm_gate, as the problem's baseline.py runs them), or _torch_fallback(), a plain
PyTorch implementation of the same math, where those kernels do not apply.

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
PM_TMA = (2 << 26) | (595 << 32)   # attn_stack PM: tma bits 26-27 = 2 (member 0 = lower blockIdx), bits 32-41 = its share / 1024
PDL_BIT = 16   # bit 16: programmatic dependent launch
C8V_BIT = 512  # attn_c16: one-request q_len 8 sliding cluster kernel (bit 9)
C16_BIT = 256  # attn_c16: q_len 1 sliding cluster kernel, one cluster per request (bit 8)
CBD8_BIT = 1024   # attn_cb: q_len 1 sliding, B >= 2, one cluster of 8 per request (bit 10)
CBD4_BIT = 2048   # attn_cb: q_len 1 sliding, B >= 2, one cluster of 4 per request (bit 11)
CBV8_BIT = 4096   # attn_cb: q_len 8 sliding, B >= 2, one cluster of 8 per request (bit 12)
C16_BMAX = 1   # attn_c16: requests routed to it (measured: B > 1 gains too little for its risk; the kernel supports more)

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
#include <algorithm>
#include <thrust/complex.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

#ifndef W188_C2V
#define W188_C2V 1
#endif
#ifndef W188_C2D
#define W188_C2D 0
#endif
#ifndef W188_CBD
#define W188_CBD 0
#endif
#ifndef W188_WSB
#define W188_WSB 3
#endif
#ifndef W188_WSL1
#define W188_WSL1 0
#endif
#if W188_WSB
// w188: which merge workspaces hold BF16 sums: q_len 8 always under W188_WSB, q_len 1 only with W188_WSL1
constexpr bool w188_bfl(int L) { return L == 8 || W188_WSL1 != 0; }
#endif
#ifndef TOP10_WGD
#define TOP10_WGD 2
#endif
#ifndef R3_FLR
#define R3_FLR 2
#endif
static_assert(!(W188_WSB == 3 && R3_FLR == 1), "WSB 3's q_len 8 layout is written by the register path only");
#ifndef R3_KDS
#define R3_KDS 1
#endif
__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
#ifndef ST_TS
#define ST_TS 0
#endif
__device__ __forceinline__ long long st_now() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define ST_STAMP(k, v) do { if (ST_TS && p.dbg) p.dbg[(long long)(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 32 + (k)] = (long long)(v); } while (0)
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
  static constexpr int STAGES = 3;   // (q_len 8 flat ran 4 until w157: 3 measured equal there, 16 KB less shared memory)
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
// q_len 1 flat segments: address-ordered gather. All CTAs sweeping the pool once lifts random 128-B rows from 4.1 to 4.4 TB/s, but only as one sweep per
// segment, so the order is built without stopping the stream: the first tiles go in table order while the lanes turn the landed page indices, in place,
// into one list per row slot (word = row << 10 | next tile + 1), bucketed by address high bits, then chain the buckets. Walking the chain is one
// shared-memory load per row, as in the table path. Rows and tiles stay a permutation of the segment's cached tiles (full layers only: no RoPE, no mask there).
constexpr int SRT_KS = 2, SRT_PS = 3, SRT_MINT = 32, SRT_MAXK = 10240, SRT_NBK = 16;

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
  unsigned srt_k;       // q_len 1 flat: bucket = (row * srt_k) >> 32, 0 = table order
  int cs, ncl;          // cluster mode: cs CTAs per cluster (DSMEM reduction), ncl clusters per request
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  unsigned ns_magic;    // ceil(2^32 / n_splits) (0: n_splits == 1)
  int hs;               // attn_r3 HS: head-split one-tile q_len 8 CTAs (grid.z doubled, head = blockIdx.z & 1)
  int pmode;            // attn_stack PM: flat q_len 8 coop SM-paired ranges (0 off, 1 registration order, 2 blockIdx order)
  int pw;               // attn_stack PM: member 0's share of its SM's range, / 1024
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
// a K/V row the stream reads once: L2 evict_first (full layers pass 5-11 x L2 through these copies). ptxas note: with a uniform shared-memory base this
// form takes a uniform register pair; check the SASS of any kernel using it for LDGSTS [R+UR0], desc[UR1] (an unwritten pair, illegal instruction at run time, seen on attn_kernel<8, true>)
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src) {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" ::"r"(dst), "l"(src), "l"(pol) : "memory");
}
// q_len 8 flat producer: one thread's 8 copies of a tile (rows 2048 B apart in the stage, K then V per row) with L2 evict_first.
// Out of line on purpose: inlined into attn_kernel<8, true>, the hinted copies take an unwritten uniform pair (see above); behind
// the call the shared-memory destination is a plain register and ptxas encodes [R], desc[URn]. Check the SASS after any change.
__device__ __noinline__ void cp_kv8_ef(uint32_t kd, uint32_t vd, const uint8_t* kc, const uint8_t* vc, uint32_t o0, uint32_t o1,
                                       uint32_t o2, uint32_t o3) {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;" : "=l"(pol));
  const uint32_t o[4] = {o0, o1, o2, o3};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" ::"r"(kd + k * 2048u), "l"(kc + o[k]), "l"(pol) : "memory");
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" ::"r"(vd + k * 2048u), "l"(vc + o[k]), "l"(pol) : "memory");
  }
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

// ---- w201: FP16 QK^T accumulation (official rules 2026-11-03 12:15 PT: attention may accumulate QK^T and P.V in FP16).
// Scores are bounded: |q| <= 8 (RMS-normed) and every cached key row has |k| <= 448 * 8, so a q_len 8 raw score is below
// 8.5 * 3584 = 30464 < 65504 at any kv_scale <= 1; q_len 1 scores are pre-scaled to log2 units, |s| <= 8.5 * 0.987 * |k| * kv_scale.
// PV and the row sums stay FP32 (o and l sum across tiles and splits: 1M keys would overflow or swamp an f16 sum).
#ifndef F16_Q8
#define F16_Q8 1
#endif
#ifndef F16_Q1
#define F16_Q1 1
#endif
#ifndef F16_Q1C
#define F16_Q1C 0   // (c2d1, d1s: its own switch; no gain measured in j1 / j2)
#endif
#if F16_Q8 || F16_Q1
__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) { return h2u(__hmax2(u2h(a), u2h(b))); }
// the larger half of a word, as a float
__device__ __forceinline__ float hmaxf(uint32_t a) {
  const __half2 h = u2h(a);
  return __half2float(__hmax(__low2half(h), __high2half(h)));
}
// half e (0 = low) of a word set to -inf (a masked score)
__device__ __forceinline__ uint32_t hninf(uint32_t a, int e) {
  return e ? ((a & 0x0000ffffu) | 0xfc000000u) : ((a & 0xffff0000u) | 0x0000fc00u);
}
#endif
#if F16_Q1
// D (16x8, f16: word 0 = row g, word 1 = row g + 8, each columns 2 tig, 2 tig + 1) += A (16x16 f16) * B (16x8 f16)
__device__ __forceinline__ void mma_h16(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ex2h2u(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
#endif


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
#if W188_WSB || W188_C2V || W188_C2D || W188_CBD
// w188: two FP32 values as one bf16x2 word (x in the low half), round to nearest even; and back
__device__ __forceinline__ uint32_t w188_bf2(float x, float y) {
  __nv_bfloat162 r = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ float w188_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float w188_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
#endif
#if W188_WSB
// w188: the merge workspace holds BF16 sums, 64 dims = 128 B per row, at the FP32 layout's element index (l stays FP32)
__device__ __forceinline__ __nv_bfloat16* w188_ws(const Params& p, const float* a) {
  return reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + (a - p.ws_acc);
}
__device__ __forceinline__ void red_b4(__nv_bfloat16* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1, %2};" ::"l"(a), "r"(w188_bf2(x, y)), "r"(w188_bf2(z, w)) : "memory");
}
__device__ __forceinline__ void red_b8(__nv_bfloat16* a, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" ::"l"(a), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
}
__device__ __forceinline__ void w188_ld8(const Params& p, const float* a, float4& x, float4& y) {   // 8 dims
  const uint4 u = __ldcg(reinterpret_cast<const uint4*>(w188_ws(p, a)));
  x = make_float4(w188_lo(u.x), w188_hi(u.x), w188_lo(u.y), w188_hi(u.y));
  y = make_float4(w188_lo(u.z), w188_hi(u.z), w188_lo(u.w), w188_hi(u.w));
}
__device__ __forceinline__ void w188_z8(const Params& p, float* a) {
  *reinterpret_cast<uint4*>(w188_ws(p, a)) = make_uint4(0u, 0u, 0u, 0u);
}
#endif
// w188 WSB 3: a q_len 8 row's 8-dim block t holds its four bf16x2 words in lane order t & 3, (t & 3) ^ 1, ^ 2, ^ 3 (the
// writer's quad transpose leaves them so); natural pair q sits at word q ^ (t & 3). Undone once, after the copies are summed.
template <int L>
__device__ __forceinline__ void w188_unperm(float (&y)[8], const int part) {
#if W188_WSB == 3
  if constexpr (L == 8) {
    const bool s1 = part & 1, s2 = part & 2;
    float z[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) z[e] = s1 ? y[e ^ 2] : y[e];
#pragma unroll
    for (int e = 0; e < 8; ++e) y[e] = s2 ? z[e ^ 4] : z[e];
  }
#endif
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
// Slot reuse, proxy rule. K / V stages and the page-index rings are read generically (LDS, LDSM) and then overwritten through the async
// proxy, so a proxy fence between the two is what makes that order legal (CCCL for_each_canceled: "generic->async release + acquire
// synchronization of prior reads"; CUTLASS's epilogue and FMHA's circular buffer fence the same pair on the reader). No stale value was seen
// without it, but that is the machine's behaviour, not a guarantee. Sites: flat, every producer warp behind the stage's empty wait, every
// tile, which also covers its page-index slots through bar.sync 2; flat, head of each later segment, for whatever the last one left in shared
// memory; per-request q_len 1, ahead of each in-loop copy. Per-request q_len 8 already has one on every tile: the V^T fence, behind the
// ldmatrix reads and ahead of the barrier in front of the next copies. Landing needs none: complete_tx or wait_group, then the read, as CUTLASS's epilogue reads.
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
#if F16_Q8
// w201: D[64x64] (+)= A[64x32] * B[64x32]^T (e4m3, shared memory descriptors), FP16 accumulators: word i holds the FP32
// form's accumulators 2i (low half) and 2i + 1
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "%16, %17, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(da), "l"(db), "r"(scale_d));
}
// LEX on a packed f16 score pair: round(8 t + 56) + 1024 as f16 integers from one HFMA2 (s * 8 ssc + bias, one rounding),
// clamped below at 1024 (P = 0); lexh_h also above at 1150 (P = 448, the flat loop's exact-offset-free form)
__device__ __forceinline__ uint32_t lexl_h(uint32_t s, __half2 sc8, __half2 bias) {
  __half2 h = __hfma2(u2h(s), sc8, bias);
  h = __hmax2(h, __half2half2(__ushort_as_half((unsigned short)0x6400u)));
  return h2u(h);
}
__device__ __forceinline__ uint32_t lexh_h(uint32_t s, __half2 sc8, __half2 bias) {
  __half2 h = __hfma2(u2h(s), sc8, bias);
  h = __hmin2(__hmax2(h, __half2half2(__ushort_as_half((unsigned short)0x6400u))),
              __half2half2(__ushort_as_half((unsigned short)(0x6400u + 126u))));
  return h2u(h);
}
// the FP32 LEX_PACK / LEX_PACKL pairs (SV[0], SV[1]) ... as words: SV + 16 kk <-> SH = sh + 8 kk, pair (2w, 2w + 1) = word w
#define LEX_PACKH(PA, SH, SC8, BLO, BHI) do { \
    (PA)[0] = prmt(lexh_h((SH)[0], SC8, BLO), lexh_h((SH)[2], SC8, BLO), 0x6420u); \
    (PA)[1] = prmt(lexh_h((SH)[1], SC8, BHI), lexh_h((SH)[3], SC8, BHI), 0x6420u); \
    (PA)[2] = prmt(lexh_h((SH)[4], SC8, BLO), lexh_h((SH)[6], SC8, BLO), 0x6420u); \
    (PA)[3] = prmt(lexh_h((SH)[5], SC8, BHI), lexh_h((SH)[7], SC8, BHI), 0x6420u); \
  } while (0)
#define LEX_PACKLH(PA, SH, SC8, BLO, BHI) do { \
    (PA)[0] = prmt(lexl_h((SH)[0], SC8, BLO), lexl_h((SH)[2], SC8, BLO), 0x6420u); \
    (PA)[1] = prmt(lexl_h((SH)[1], SC8, BHI), lexl_h((SH)[3], SC8, BHI), 0x6420u); \
    (PA)[2] = prmt(lexl_h((SH)[4], SC8, BLO), lexl_h((SH)[6], SC8, BLO), 0x6420u); \
    (PA)[3] = prmt(lexl_h((SH)[5], SC8, BHI), lexl_h((SH)[7], SC8, BHI), 0x6420u); \
  } while (0)
#endif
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

// ---- attn_w2 LEX: P = 2^t as an e4m3 byte without MUFU: the float fma(s, 8 ssc, MAGIC + 56 - 8 d) holds round(8t + 56)
// in its low mantissa bits (MAGIC = 1.5 * 2^23), clamped to [0, 126] (126 = 448, the e4m3 max; NaN / -inf -> 0) and
// gathered by byte permutes. Between powers of two the mantissa is linear in t (within +6.1% of 2^t); the same bytes
// feed P V and the ones-column row sums, so the bias largely cancels. Offsets are multiples of 1/8 (bias exact) ----
#ifndef LEX_ON
#define LEX_ON 1
#endif
#define LEX_SHIFT_V 2.0f
constexpr float LEX_MAGIC = 12582912.0f;
__device__ __forceinline__ float lex_off(float m) { return rintf((m - LEX_SHIFT_V) * 8.f) * 0.125f; }
__device__ __forceinline__ float lex_bias(float d) { return LEX_MAGIC + 56.f - 8.f * d; }
__device__ __forceinline__ float lexb(float s, float sc8, float bias) {
  return fminf(fmaxf(fmaf(s, sc8, bias), LEX_MAGIC), LEX_MAGIC + 126.f);
}
__device__ __forceinline__ uint32_t lex4(float a, float b, float c, float d) {
  return prmt(prmt(__float_as_uint(a), __float_as_uint(b), 0x0040u), prmt(__float_as_uint(c), __float_as_uint(d), 0x0040u),
              0x5410u);
}
#define LEX_MODE 2
// LEX_MODE 2: the same integer as an f16 in [1024, 2048) (ulp 1): fp32 fma, f16x2 pack (rounds), packed clamp to
// [1024, 1150], one byte permute per 4 (each f16's low byte is the e4m3 byte)
__device__ __forceinline__ uint32_t lexh(float s0, float s1, float sc8, float bias) {
  __half2 h = __floats2half2_rn(fmaf(s0, sc8, bias), fmaf(s1, sc8, bias));
  h = __hmin2(__hmax2(h, __half2half2(__ushort_as_half((unsigned short)0x6400u))),
              __half2half2(__ushort_as_half((unsigned short)(0x6400u + 126u))));
  return *reinterpret_cast<uint32_t*>(&h);
}
#if LEX_MODE == 2
#define LEX_PACK(PA, SV, SC8, BLO, BHI) do { \
    (PA)[0] = prmt(lexh((SV)[0], (SV)[1], SC8, BLO), lexh((SV)[4], (SV)[5], SC8, BLO), 0x6420u); \
    (PA)[1] = prmt(lexh((SV)[2], (SV)[3], SC8, BHI), lexh((SV)[6], (SV)[7], SC8, BHI), 0x6420u); \
    (PA)[2] = prmt(lexh((SV)[8], (SV)[9], SC8, BLO), lexh((SV)[12], (SV)[13], SC8, BLO), 0x6420u); \
    (PA)[3] = prmt(lexh((SV)[10], (SV)[11], SC8, BHI), lexh((SV)[14], (SV)[15], SC8, BHI), 0x6420u); \
  } while (0)
#define lex_bias(d) (1080.f - 8.f * (d))
__device__ __forceinline__ uint32_t lexl(float s0, float s1, float sc8, float bias) {   // lower clamp only: the offset bounds the top
  __half2 h = __floats2half2_rn(fmaf(s0, sc8, bias), fmaf(s1, sc8, bias));
  h = __hmax2(h, __half2half2(__ushort_as_half((unsigned short)0x6400u)));
  return *reinterpret_cast<uint32_t*>(&h);
}
#define LEX_PACKL(PA, SV, SC8, BLO, BHI) do { \
    (PA)[0] = prmt(lexl((SV)[0], (SV)[1], SC8, BLO), lexl((SV)[4], (SV)[5], SC8, BLO), 0x6420u); \
    (PA)[1] = prmt(lexl((SV)[2], (SV)[3], SC8, BHI), lexl((SV)[6], (SV)[7], SC8, BHI), 0x6420u); \
    (PA)[2] = prmt(lexl((SV)[8], (SV)[9], SC8, BLO), lexl((SV)[12], (SV)[13], SC8, BLO), 0x6420u); \
    (PA)[3] = prmt(lexl((SV)[10], (SV)[11], SC8, BHI), lexl((SV)[14], (SV)[15], SC8, BHI), 0x6420u); \
  } while (0)
#else
#define LEX_PACK(PA, SV, SC8, BLO, BHI) do { \
    (PA)[0] = lex4(lexb((SV)[0], SC8, BLO), lexb((SV)[1], SC8, BLO), lexb((SV)[4], SC8, BLO), lexb((SV)[5], SC8, BLO)); \
    (PA)[1] = lex4(lexb((SV)[2], SC8, BHI), lexb((SV)[3], SC8, BHI), lexb((SV)[6], SC8, BHI), lexb((SV)[7], SC8, BHI)); \
    (PA)[2] = lex4(lexb((SV)[8], SC8, BLO), lexb((SV)[9], SC8, BLO), lexb((SV)[12], SC8, BLO), lexb((SV)[13], SC8, BLO)); \
    (PA)[3] = lex4(lexb((SV)[10], SC8, BHI), lexb((SV)[11], SC8, BHI), lexb((SV)[14], SC8, BHI), lexb((SV)[15], SC8, BHI)); \
  } while (0)
#endif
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
  alignas(16) uint32_t sword[(F && L == 1) ? SRT_MAXK + 16 : 4];   // the segment's page indices, then the lists
  alignas(16) uint16_t shd[(F && L == 1) ? 64 * SRT_NBK : 8];      // list heads per (row slot, bucket)
  alignas(16) uint16_t stl[(F && L == 1) ? 64 * SRT_NBK : 8];      // list tails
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
#if W188_WSB
  if constexpr (w188_bfl(L)) {
      red_b4(w188_ws(p, acc), a.x, a.y, a.z, a.w);
  } else {
      red_v4(acc, a.x, a.y, a.z, a.w);
  }
#else
      red_v4(acc, a.x, a.y, a.z, a.w);
#endif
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
#if W188_WSB
  if constexpr (w188_bfl(L)) {
          if (c < p.nc) {
            const uint2 u = __ldcg(reinterpret_cast<const uint2*>(w188_ws(p, p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4)));
            v[c] = make_float4(w188_lo(u.x), w188_hi(u.x), w188_lo(u.y), w188_hi(u.y));
          }
  } else {
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
  }
#else
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
#endif
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCM; ++c) {
          if (c < p.nc) {
            a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
#if W188_WSB
  if constexpr (w188_bfl(L)) {
            *reinterpret_cast<uint2*>(w188_ws(p, p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4)) = make_uint2(0u, 0u);
  } else {
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
#else
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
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
                                           const bool act, float (&y)[8], float& lsum, const bool zero_ws = true) {
  if (p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
#if W188_WSB
      float4 xa, xb;
      if constexpr (w188_bfl(L)) {
        w188_ld8(p, acc, xa, xb);
      } else {
        xa = __ldcg(reinterpret_cast<const float4*>(acc));
        xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      }
#else
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
#endif
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      if (zero_ws) {
#if W188_WSB
  if constexpr (w188_bfl(L)) {
        w188_z8(p, acc);
  } else {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
#else
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
    }
#if W188_WSB == 3
    w188_unperm<L>(y, part);
#endif
    return;
  }
  if (p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {                   // (the rolled 4-copy loop below took two dependent L2 round trips)
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
#if W188_WSB
  if constexpr (w188_bfl(L)) {
        w188_ld8(p, acc, xa[c], xb[c]);
  } else {
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
  }
#else
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
#endif
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
#if W188_WSB
  if constexpr (w188_bfl(L)) {
        w188_z8(p, acc);
  } else {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
#else
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
        if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
      }
    }
#if W188_WSB == 3
    w188_unperm<L>(y, part);
#endif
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
#if W188_WSB
  if constexpr (w188_bfl(L)) {
        w188_ld8(p, acc, xa[u], xb[u]);
  } else {
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
  }
#else
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
#endif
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
        if (zero_ws) {
#if W188_WSB
  if constexpr (w188_bfl(L)) {
          w188_z8(p, acc);
  } else {
          *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
          *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
#else
          *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
          *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
          if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
        }
      }
    }
  }
#if W188_WSB == 3
  w188_unperm<L>(y, part);
#endif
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
#if W188_WSB
  if constexpr (w188_bfl(L)) {
      w188_ld8(p, acc, xa[u], xb[u]);
  } else {
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
  }
#else
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
#endif
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
#if W188_WSB
  if constexpr (w188_bfl(L)) {
        w188_z8(p, acc);
  } else {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
#else
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
                    pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
#if W188_WSB == 3
      w188_unperm<L>(y, part);
#endif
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

#ifndef W152K
#define W152K 1
#endif
#ifndef W152R
#define W152R 1
#endif
// w152: the speculative builds (MODE & 8) run only for page size 1 and caches below 4 GB (host, launch<L>)
#define W152_O32 (K32 || p.off32)
#define W152_LP (K32 ? 0 : p.lp)
#define W152_PM (K32 ? 0 : (p.P - 1))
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
#define OPQ(x) __shfl_xor_sync(0xffffffffu, (x), 0)   /* a per-thread constant the register allocator cannot rematerialize in the tile loop */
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
  constexpr bool K32 = W152K && !FLAT && (MODE & 8) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  // attn_r3 HS: head-split CTA (one KV head of the pair: its 64 query rows, its warpgroup, its reds)
  constexpr bool HSM = !FLAT && L == 8 && (MODE & 32) != 0;
  const int hsel = HSM ? (int)(blockIdx.z & 1) : 0;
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
      fence_proxy_async();   // (slot reuse: everything the last segment read or wrote)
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
      // page indices by TMA: f16 -2.4%, f32 -1.7% (q_len 1); v32f -1% with SEGK 1200 / PM 575 (q_len 8)
      constexpr bool TMAPG_ON = true;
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
      constexpr bool SRT = L == 1 && FLAT;
      const int nct = max(0, cache_end - start) / TILE;   // tiles with every row cached: no mask, no new rows
      const bool srt = SRT && pfast && p.srt_k != 0u && nct >= SRT_MINT && end - start <= SRT_MAXK;
      const long long sr_e0 = (long long)b * p.max_pages + start;
      const int sr_dl = (int)(sr_e0 & 3);
      const int sr_bt = ((nct - SRT_KS) >> SRT_PS) + 1;   // tiles of list building, from SRT_KS; two more chain the buckets
      const int sr_h = SRT_KS + sr_bt + 2;                // first tile of the sweep
      const int sr_pk = (1 << SRT_PS) - 1;
      int sr_nx = sr_h;
      uint32_t sr_cur[PK];
#pragma unroll
      for (int k = 0; k < PK; ++k) sr_cur[k] = 0u;
      const int sr_bs = r0 + PR * ch;     // the row slot this lane builds (ch < PK)
      uint32_t sr_lnk = 0u;
      if constexpr (SRT) {
        if (srt) {
          if (q == 0) {
            const long long w0 = sr_e0 & -4, w1 = (sr_e0 + (SRT_KS + 1) * TILE + 3) & -4, w2 = min(pt_lim, (sr_e0 + ntiles * TILE + 3) & -4);
            mbar_expect_tx(&S.pbar[0], (int)(w1 - w0) * 4);
            bulk_load(&S.sword[0], p.page_table + w0, (int)(w1 - w0) * 4, &S.pbar[0]);
            mbar_expect_tx(&S.pbar[1], (int)(w2 - w1) * 4);
            bulk_load(&S.sword[w1 - w0], p.page_table + w1, (int)(w2 - w1) * 4, &S.pbar[1]);
          }
          mbar_wait_full(&S.pbar[0], 0);
        }
      }
      if constexpr (TMAPG_ON) {
        if (!srt) for (int x = 0; x < PD; ++x) fetch_pages(x);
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
        if constexpr (SRT) {
          if (srt) {
            if (x == sr_h) {
#pragma unroll
              for (int k = 0; k < PK; ++k) sr_cur[k] = S.shd[(r0 + PR * k) * SRT_NBK];
            }
            if (x < sr_h || x >= nct) {
#pragma unroll
              for (int k = 0; k < PK; ++k) pg[k] = (int)S.sword[sr_dl + x * TILE + r0 + PR * k];
            } else {
#pragma unroll
              for (int k = 0; k < PK; ++k) {
                const uint32_t w = S.sword[sr_dl + (int)(sr_cur[k] - 1u) * TILE + r0 + PR * k];
                pg[k] = (int)(w >> 10);
                sr_cur[k] = w & 1023u;
              }
            }
          } else {
            fetch_pages(x + PD);
            load_pages_t(x, pg);
          }
        } else if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        fence_proxy_async();   // (slot reuse: this stage, then this tile's page-index slot, through bar.sync 2)
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        // common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
        // branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
        if (pfast && start + x * TILE + TILE <= cache_end) {
          if constexpr (L == 8) {   // (evict_first through the out-of-line helper, see cp_kv8_ef)
            static_assert(L != 8 || (PK == 4 && PR * ROWB == 2048), "cp_kv8_ef: 4 rows per thread, 2048 B apart");
            cp_kv8_ef(kb + pso, vb + pso, p.k_cache, p.v_cache, ((uint32_t)pg[0] << p.lrb) + pcol, ((uint32_t)pg[1 % PK] << p.lrb) + pcol,
                      ((uint32_t)pg[2 % PK] << p.lrb) + pcol, ((uint32_t)pg[3 % PK] << p.lrb) + pcol);
          } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16_ef(kb + pso + k * (PR * ROWB), p.k_cache + off);
            cp_async16_ef(vb + pso + k * (PR * ROWB), p.v_cache + off);
          }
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
        if constexpr (SRT) {
          if (srt) {
            if (x < sr_h) {
            if (x == SRT_KS) {
              mbar_wait_full(&S.pbar[1], 0);
              if (ch < PK) {
#pragma unroll
                for (int e = 0; e < SRT_NBK / 8; ++e) *reinterpret_cast<uint4*>(S.shd + sr_bs * SRT_NBK + e * 8) = make_uint4(0, 0, 0, 0);
              }
            }
            if (ch < PK) {
              if (x >= SRT_KS && x < SRT_KS + sr_bt) {
                const int ez = min(sr_nx + sr_pk, nct);
                for (; sr_nx < ez; ++sr_nx) {
                  const int at = sr_dl + sr_nx * TILE + sr_bs;
                  const uint32_t w = S.sword[at];
                  const int bb = (int)__umulhi(w, p.srt_k);
                  const uint32_t old = S.shd[sr_bs * SRT_NBK + bb];
                  S.sword[at] = (w << 10) | old;
                  S.shd[sr_bs * SRT_NBK + bb] = (uint16_t)(sr_nx + 1);
                  if (old == 0u) S.stl[sr_bs * SRT_NBK + bb] = (uint16_t)(sr_nx + 1);
                }
              } else if (x >= SRT_KS + sr_bt && x < sr_h) {   // chain the buckets, last to first, half per tile
                const int b1 = (x == sr_h - 2) ? SRT_NBK : SRT_NBK / 2, b0 = b1 - SRT_NBK / 2;   // (bucket 0's head is read before the last line replaces it)
                for (int bb = b1 - 1; bb >= b0; --bb) {
                  const uint32_t h = S.shd[sr_bs * SRT_NBK + bb];
                  if (h != 0u) {
                    const uint32_t t = S.stl[sr_bs * SRT_NBK + bb];
                    S.sword[sr_dl + (int)(t - 1u) * TILE + sr_bs] |= sr_lnk;
                    sr_lnk = h;
                  }
                }
                if (x == sr_h - 1) S.shd[sr_bs * SRT_NBK] = (uint16_t)sr_lnk;
              }
            }
            }
          } else {
            asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
          }
        } else if constexpr (TMAPG_ON) {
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

  // TOP10 WGD: per-request q_len 8 kernels: each warpgroup (= KV head) copies its own head's half of every row and
  // keeps its own page-index ring, so the tile loop needs only warpgroup barriers
  constexpr bool WGD = (L == 8) && !WS && !FLAT && (TOP10_WGD != 0) && ((MODE & 12) == 8);
  const int prow = WGD ? ((tid & 127) >> 1) : (tid >> 1), phalf = tid & 1;
  // (warpgroup 1's ring lives in S.gst: cluster-mode gate staging, unused here; 4 KB >= 2 * STAGES * 64 ints)
  static_assert(!WGD || sizeof(S.gst) >= sizeof(int) * IDX_SLOTS * TILE, "gst holds a page-index ring");
  int* const idxw = (WGD && (tid >> 7)) ? reinterpret_cast<int*>(S.gst) : S.idx;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;

  // ---- producer helpers ----
  // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
  // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
  const int cchunk = WGD ? (((tid >> 7) << 2) | (tid & 3)) : (tid & 7);
  const int crow0 = WGD ? ((tid & 127) >> 2) : (tid >> 3);
  constexpr int RPP = NT / 8;   // rows per pass
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &idxw[(x % IDX_SLOTS) * TILE];
    bool generic = false;   // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
    // every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
    // per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
    if (with_new && W152_O32 && W152_LP == 0 && start + x * TILE + TILE <= min(end, seq)) {   // (in-loop issues only: the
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
    auto grow = [&](int k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        if (W152_O32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
          const uint32_t off = ((((uint32_t)idxs[r] << W152_LP) + (uint32_t)(pos & W152_PM)) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
        {
          const int64_t row = ((int64_t)idxs[r] << W152_LP) + (pos & W152_PM);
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
    };
    if (W152R && K32 && with_new) {   // (w152: rare in the loop; rolled, so the fast path skips one row copy)
#pragma unroll 1
      for (int k = 0; k < TILE / RPP; ++k) grow(k);
    } else {
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) grow(k);
    }
    if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&idxw[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> W152_LP));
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
  constexpr bool LATE1 = !WS && !FLAT && (MODE & 15) == 11;   // w33: full, one request, several tiles per CTA: tile 1's copies wait for the q work, so that all CTAs' tile 0 land first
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
  if constexpr (HSM) {   // attn_r3 HS: this head's 64 query rows only
    tfor<L * 8 * 8, NT>(tidL, [&](int e) {
      const int r8 = e >> 3, ch = e & 7;
      const int j = r8 >> 3, hh = hsel * 8 + (r8 & 7), rr = j * 16 + hh;
      cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
    });
  } else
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
    if (ONE && W152_O32 && W152_LP == 0) {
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
          const uint32_t off = ((uint32_t)idxw[r] << p.lrb) + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
            // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
    if (!one) {
#pragma unroll
    for (int k = 0; k < (LATE1 ? 1 : STAGES - 1); ++k) {   // (unrolled: no loop branches; rolled: one copy of the issue code)
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  }

  if constexpr (IDXF) {   // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
    cp_wait<(LATE1 ? 1 : STAGES - 1)>();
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
    for (int ps = 0; ps < (HSM ? 1 : QP4); ++ps) {   // (attn_r3 HS: one pass, this head's rows)
      const int rr = HSM ? (((tidL >> 2) >> 3) * 16 + hsel * 8 + ((tidL >> 2) & 7)) : ps * RP4 + (tidL >> 2);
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
      const bool live = rr < L * 4 && (!HSM || (rr & 1) == hsel);   // (attn_r3 HS: this head's rows)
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
#if R3_KDS
          if constexpr (!WS) {   // attn_r3 KDS: straight into the already-issued stage (no patch pass)
            const int kx = (pos - start) >> 6;
            if (kx < STAGES - 1) {
              const int kr = pos - start - kx * TILE, kc = hh * 4 + (partL >> 1);
              *reinterpret_cast<uint2*>((kind == 0 ? S.k : S.v) + (kx % STAGES) * STAGE_BYTES + kr * ROWB +
                                        ((kc ^ (kr & 7)) << 4) + (partL & 1) * 8) = make_uint2(w0, w1);
            }
          }
#endif
        }
      }
    }
#if R3_KDS
    if (L == 8 && !WS) fence_proxy_async();   // attn_r3 KDS: new K rows read by the wgmma
#endif
  }
  csync<WS, NT>();
  if (!WS && has_new && !R3_KDS) {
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

  if constexpr (LATE1) {   // tile 1's copies, one group, as the loop's next issue expects
    if (1 < ntiles) issue_kv(1, false);
    issue_idx(STAGES);
    cp_commit();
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
      if (i + STAGES - 1 < ntiles) {
        fence_proxy_async();   // (slot reuse: K / V of tile i - 1, on the first pass q's staging, and the page-index slots)
        issue_kv(i + STAGES - 1, true);
      }
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }

    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    // warp: kv head hk, keys [32*wsub, 32*wsub+32) of the tile
#if F16_Q1
    uint32_t sh[4];   // w201: f16 scores (QK^T accumulated in FP16), word nt = keys 2 tig, 2 tig + 1 of n-tile nt
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {   // (even k-steps -> row g of se, odd -> row g + 8 of so: one HADD2)
      uint32_t se[2] = {0u, 0u}, so[2] = {0u, 0u};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_h16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_h16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      sh[nt] = h2u(__hadd2(u2h(se[0]), u2h(so[1])));
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) sh[nt] = hninf(sh[nt], e);
        }
    }
    float mx = hmaxf(hmax2u(hmax2u(sh[0], sh[1]), hmax2u(sh[2], sh[3])));
    mx = quad_max(mx);
    const float m_new = fmaxf(m_r[0], mx);
    if (m_new != -INFINITY) {
      const float alpha = ex2(m_r[0] - m_new);
      m_r[0] = m_new;
      const __half2 mh = __float2half2_rn(m_new);   // (an f16 score: exact)
      uint32_t ph[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) ph[nt] = ex2h2u(h2u(__hsub2(u2h(sh[nt]), mh)));
      const __half2 lh = __hadd2(__hadd2(u2h(ph[0]), u2h(ph[1])), __hadd2(u2h(ph[2]), u2h(ph[3])));
      const float ls = __low2float(lh) + __high2float(lh);
      if constexpr (ONE) {   // (scout: the only tile: o = 0 and l = 0, alpha would only multiply zeros)
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], ph[2 * ks], 0u, ph[2 * ks + 1], 0u, b0[t], b1[t]);
      }
    }
#else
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
#endif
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
#if F16_Q8
  const __half2 sc8h = __float2half2_rn(8.f * ssc);   // (w201: LEX scale as f16, 2^-11 relative: a common temperature)
#endif
  // the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  float lf[2] = {0.f, 0.f};   // w106: FP32 sum of the finished tiles' row sums (the wgmma accumulator drops small addends: a tile's sum stays in lacc only until the fold)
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
  const uint32_t vsel0 = OPQ((vw >= 4) ? 0x7531u : 0x6420u), vsel1 = OPQ((vw >= 4) ? 0x6420u : 0x7531u);
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = OPQ(vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4));
  // the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = OPQ(smem_u32(S.kvq + hk * 4608) + 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4));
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
  uint8_t* const vtb_c = S.kvq + hk * 4608;
  // (one V^T buffer per head: every tile ends in wgmma_wait<0>, so no PV is reading it when the next tile writes it)
  const uint64_t vdesc_c = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(vtb_c) & 0x3FFFFu) >> 4) | 0x10000u, 0);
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
      if constexpr (WGD && TOP10_WGD == 2) {   // TOP10: warpgroup 1 starts after warpgroup 0's first QK^T
        if (jj == 0 && wgi == 1) bar_sync_n(5, 256);
      }
      cp_wait<STAGES - 2>();   // (timing probe only, wrong results)
      if constexpr (WGD) wgsync(wgi);   // TOP10: this warpgroup's half of tile i landed (its own copies)
      else
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
    }
    if constexpr (HSM) {   // attn_r3 HS: not this CTA's head: issue its share of the copies, skip the tile
      if (hk != hsel) {
        if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
        issue_idx(i + 2 * STAGES - 2);
        cp_commit();
        continue;
      }
    }
      
    

    const int st = st_c;
    
#if F16_Q8
    constexpr bool H8 = !FLAT;   // w201: f16 scores in the per-request kernels (flat keeps FP32: slower at v16f / v32f, j2)
    uint32_t sh[16];
    float s[32];
#else
    float s[32];
#endif
    wgmma_fence();
    
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      
#if F16_Q8
      if constexpr (H8) {
      wgmma_m64n64k32_e4m3_ss_h(sh, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss_h(sh, qd2, kd2, 1);
      } else {
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
      }
#else
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
#endif
     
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
          stsm_x4(vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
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
#if F16_Q8
    wgmma_wait<0>();
    if constexpr (H8) {
#pragma unroll
    for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(sh[e]));
    } else {
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    }
#else
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
#endif
    if constexpr (WGD && TOP10_WGD == 2) {
      if (jj == 0 && wgi == 0) bar_arrive_n(5, 256);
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
#if F16_Q8
            if (pos < vlo || pos > vhi) { if constexpr (H8) sh[2 * nt + hf] = hninf(sh[2 * nt + hf], e); else s[4 * nt + 2 * hf + e] = -INFINITY; }
#else
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
#endif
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
#if F16_Q8
    if constexpr (H8) {   // w201: packed row maxima (row g: even words, row g + 8: odd words)
      uint32_t a = sh[0], b = sh[1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { a = hmax2u(a, sh[2 * nt]); b = hmax2u(b, sh[2 * nt + 1]); }
      mlo = hmaxf(a); mhi = hmaxf(b);
    } else {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
#else
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
#endif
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
      
      dlo = (mlo == -INFINITY) ? 0.f : (LEX_ON && (L == 8 || !FLAT) ? lex_off(mlo) : mlo);
      dhi = (mhi == -INFINITY) ? 0.f : (LEX_ON && (L == 8 || !FLAT) ? lex_off(mhi) : mhi);
      cr[0] = dlo; cr[1] = dhi;
      
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
         mlo = quad_max(mlo); mhi = quad_max(mhi);    // (warp-uniform branch: full-mask shuffles)
        
        const float nlo = fmaxf(LEX_ON && (L == 8 || !FLAT) ? lex_off(mlo) : mlo, cr[0]), nhi = fmaxf(LEX_ON && (L == 8 || !FLAT) ? lex_off(mhi) : mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi; lf[0] *= alo; lf[1] *= ahi;   // (FP8 PV: the row sums live here too)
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
            if constexpr (LEX_ON) {   // attn_w2 LEX
              LEX_PACK(pa[kk], sv, 8.f * ssc, lex_bias(dlo), lex_bias(dhi));
            } else {
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
            }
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
            const float nlo = fmaxf(LEX_ON && (L == 8 || !FLAT) ? lex_off(hlo) : hlo, cr[0]), nhi = fmaxf(LEX_ON && (L == 8 || !FLAT) ? lex_off(hhi) : hhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi; lf[0] *= alo; lf[1] *= ahi;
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
#if F16_Q8
        const uint32_t* svh = sh + 8 * kk;   // w201
#define EXQ(x, q) ex2(x)
#else
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
#endif
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        for (;;) {   // (repeated once after a rare offset move; otherwise a single pass)
#if F16_Q8
        static_assert(LEX_ON, "w201: f16 scores take the LEX form only");
        LEX_PACKLH(pa[kk], svh, sc8h, __float2half2_rn(lex_bias(dlo)), __float2half2_rn(lex_bias(dhi)));
#else
        if constexpr (LEX_ON) {   // attn_w2 LEX
          LEX_PACKL(pa[kk], sv, 8.f * ssc, lex_bias(dlo), lex_bias(dhi));
        } else {
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        }
#endif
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
#if F16_Q8
              float hlo = hmaxf(hmax2u(hmax2u(svh[0], svh[2]), hmax2u(svh[4], svh[6])));
              float hhi = hmaxf(hmax2u(hmax2u(svh[1], svh[3]), hmax2u(svh[5], svh[7])));
#else
              float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
#endif
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(LEX_ON && (L == 8 || !FLAT) ? lex_off(hlo) : hlo, cr[0]), nhi = fmaxf(LEX_ON && (L == 8 || !FLAT) ? lex_off(hhi) : hhi, cr[1]);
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
              lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi; lf[0] *= alo; lf[1] *= ahi;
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
          {   // tied asm in place: written in C this temporary-free fold serializes every wgmma (C7511)
            float z0;
            asm("mov.b32 %0, 0;" : "=f"(z0));
            asm volatile("add.rn.f32 %0, %0, %1;" : "+f"(lf[0]) : "f"(lacc[0]));
            asm volatile("add.rn.f32 %0, %0, %1;" : "+f"(lf[1]) : "f"(lacc[2]));
            asm volatile("mul.rn.f32 %0, %0, %1;" : "+f"(lacc[0]) : "f"(z0));
            asm volatile("mul.rn.f32 %0, %0, %1;" : "+f"(lacc[2]) : "f"(z0));
          }
        
          // (!PVSPLIT)
     
    PROF_TILE;
    
    
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
    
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
  l_r[0] = 0.25f * (lacc[0] + lf[0]);   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * (lacc[2] + lf[1]);
  
  }

  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
  if constexpr (HSM) do_red = (hk == hsel);   // attn_r3 HS: this head's rows only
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
#if R3_FLR
  if constexpr (!FLAT && (R3_FLR == 1 || L == 1)) {   // attn_r3 FLR: full-line merge reds (2: q_len 1 only)
    constexpr int PSR = 72;   // padded row stride (floats)
    float* PB = reinterpret_cast<float*>((L == 1) ? S.v : S.k);
    float* PL = PB + L * 16 * PSR;
    if constexpr (L == 8) csync<WS, NT>();   // every warp is done reading the stages
    if (do_red) {
#pragma unroll
      for (int r = 0; r < NROW; ++r) {
        const int mt = r >> 1, hf = r & 1;
        const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
        const int row = j * 16 + hk * 8 + g;
        const float lsum = quad_sum(l_r[r]);
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {   // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * PSR + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {                  // natural dims: n-tile t, column c <-> dim 8*t + 2*tig + c
#pragma unroll
          for (int t = 0; t < 8; ++t)
            *reinterpret_cast<float2*>(&PB[row * PSR + 8 * t + 2 * tig]) =
                make_float2(o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
        }
        if (tig == 0) PL[row] = lsum * f;
      }
    }
    csync<WS, NT>();
    float* accb = p.ws_acc + (ix_t)((bp * p.nc + copy) * L) * 16 * 64;
#if W188_WSB >= 2 && W188_WSL1
#pragma unroll
    for (int k = 0; k < (L * 16 * 8 + NT - 1) / NT; ++k) {   // (w188: 8 dims per 16-B bf16x2 op)
      const int e = tid + k * NT, row = e >> 3, c = e & 7;
      if (e < L * 16 * 8) {
        const float4 v = *reinterpret_cast<const float4*>(&PB[row * PSR + 8 * c]), w = *reinterpret_cast<const float4*>(&PB[row * PSR + 8 * c + 4]);
        red_b8(w188_ws(p, accb + row * 64 + 8 * c), w188_bf2(v.x, v.y), w188_bf2(v.z, v.w), w188_bf2(w.x, w.y), w188_bf2(w.z, w.w));
      }
    }
#elif W188_WSB && W188_WSL1
#pragma unroll
    for (int k = 0; k < L * 16 * 16 / NT; ++k) {
      const int e = tid + k * NT, row = e >> 4, c = e & 15;
      const float4 v = *reinterpret_cast<const float4*>(&PB[row * PSR + 4 * c]);
      red_b4(w188_ws(p, accb + row * 64 + 4 * c), v.x, v.y, v.z, v.w);
    }
#else
#pragma unroll
    for (int k = 0; k < L * 16 * 16 / NT; ++k) {
      const int e = tid + k * NT, row = e >> 4, c = e & 15;
      const float4 v = *reinterpret_cast<const float4*>(&PB[row * PSR + 4 * c]);
      red_v4(accb + row * 64 + 4 * c, v.x, v.y, v.z, v.w);
    }
#endif
    if (tid < L * 16) red_f32(p.ws_l + ((bp * p.nc + copy) * L) * 16 + tid, PL[tid]);
    do_red = false;
  }
#endif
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
#if W188_WSB >= 2 && W188_WSL1
#pragma unroll
      for (int c = 0; c < 2; ++c)   // (w188: dims 16 tig + 8 c + 0..7 in one 16-B bf16x2 op)
        red_b8(w188_ws(p, acc + 16 * tig + 8 * c), w188_bf2(o[mt][0][2 * hf + c] * f, o[mt][1][2 * hf + c] * f),
               w188_bf2(o[mt][2][2 * hf + c] * f, o[mt][3][2 * hf + c] * f), w188_bf2(o[mt][4][2 * hf + c] * f, o[mt][5][2 * hf + c] * f),
               w188_bf2(o[mt][6][2 * hf + c] * f, o[mt][7][2 * hf + c] * f));
#elif W188_WSB && W188_WSL1
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_b4(w188_ws(p, acc + 16 * tig + 8 * c + t4), o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
#else
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
#endif
    } else {
      // 16-byte atomics (half the L2 atomic operations of 8-byte ones): lane pairs (tig, tig ^ 1) swap halves so
      // each lane holds 4 consecutive dims: even tig keeps t even, odd tig keeps t odd (dims 8t + 4(tig >> 1) + 0..3)
#if W188_WSB == 3
      // w188 WSB 3: 16-B bf16x2 ops of 8 dims. 4 x 4 word transpose in the quad (xor 2, then xor 1): lane tig ends with
      // dims 8 t .. 8 t + 7 of t = tig and t = tig + 4, words in lane order tig, tig ^ 1, tig ^ 2, tig ^ 3 (w188_unperm undoes it)
      uint32_t W[8];
#pragma unroll
      for (int t = 0; t < 8; ++t) W[t] = w188_bf2(o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
      const bool b1 = tig & 2, a0 = tig & 1;
#pragma unroll
      for (int gq = 0; gq < 8; gq += 4) {
        // xor 2: keep t = gq + 2 b1 + j, send t = gq + 2 (1 - b1) + j (the partner sends this lane's kept t's)
        const uint32_t k0 = b1 ? W[gq + 2] : W[gq], k1 = b1 ? W[gq + 3] : W[gq + 1];
        const uint32_t s0 = b1 ? W[gq] : W[gq + 2], s1 = b1 ? W[gq + 1] : W[gq + 3];
        const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        // xor 1: keep j = a0 (t = gq + tig), send j = 1 - a0
        const uint32_t m0 = a0 ? k1 : k0, m2 = a0 ? r1 : r0;   // lanes tig, tig ^ 2
        const uint32_t u0 = a0 ? k0 : k1, u2 = a0 ? r0 : r1;
        const uint32_t m1 = __shfl_xor_sync(0xffffffffu, u0, 1), m3 = __shfl_xor_sync(0xffffffffu, u2, 1);   // lanes tig ^ 1, tig ^ 3
        red_b8(w188_ws(p, acc + 8 * (gq + tig)), m0, m1, m2, m3);
      }
#elif W188_WSB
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
        red_b4(w188_ws(p, acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1)), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
#else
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
#endif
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
  csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx_ = (int)blockIdx.x;
    const int split_idx = HSM ? 2 * split_idx_ + hsel : split_idx_;   // (attn_r3 HS: both heads' CTAs finalize)
    int nact = fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    if constexpr (HSM) nact *= 2;   // (attn_r3 HS: two CTAs per split)
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    asm volatile("" : "+r"(nact), "+r"(R));
    // Prep beside the arrival. The barrier above lets the last warp arrive for the whole CTA (release cumulative through
    // bar.sync, as with thread 0 before); the other warps read their gate rows now. qkv is an input, already past
    // pdl_wait: this read orders with nothing. All that the counter orders, the workspace loads, stays below the barrier.
    const int fp_tp = L == 8 ? NT - 32 : 0;      // the thread that arrives and polls (q_len 1: no prep, thread 0 as before)
    const bool fp_lw = tid >= fp_tp;             // its warp prepares after the barrier
    const bool fp_one = L == 8 && R <= NT / 8;   // one pass of the warps covers the slice
    const int fp_lo = split_idx * R, fp_hi = min(L * 16, fp_lo + R), fp_rr = fp_lo + (tid >> 3);
    const bool fp_act = fp_one && fp_rr < fp_hi;
    const int fp_j = fp_act ? fp_rr >> 4 : 0, fp_hh = fp_act ? fp_rr & 15 : 0;
    float fp_sg[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) fp_sg[e] = 0.f;
    const auto fp_prep = [&]() {
      const uint4 gr = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + fp_j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + fp_hh) * 64 + (tid & 7) * 8);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gr);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        fp_sg[2 * e] = sigm(gt.x); fp_sg[2 * e + 1] = sigm(gt.y);
      }
    };
    if (fp_act && !fp_lw) fp_prep();
      if (tid == fp_tp) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      
      if (old + mine == (HSM ? 2 * n_keys : n_keys)) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= (HSM ? 2 * n_keys : n_keys)) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    }
    csync<WS, NT>();
    if (fp_act && fp_lw) fp_prep();
    const int r_lo = fp_lo, r_hi = fp_hi;
    const int part = tid & 7;
    if (fp_one) {
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L>(p, bp, fp_j, fp_hh, part, fp_act, y, lsum);
      if constexpr (!FLAT) { if (ST_TS && tid == 0) ST_STAMP(15, st_now()); }
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * fp_sg[2 * e], y[2 * e + 1] * rn * fp_sg[2 * e + 1]);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if constexpr (!FLAT) { if (ST_TS && tid == 0) ST_STAMP(26, st_now()); }
      if (fp_act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + fp_j) * (p.Hq * 64) + (16 * pair + fp_hh) * 64 + part * 8) = ov;
    } else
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
    
    S.flag = (old + mine == (HSM ? 2 * n_keys : n_keys));
  }
  csync<WS, NT>();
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
   __syncthreads();                   // shared memory is reused by the next segment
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
  // thread 0's acq_rel arrive releases the CTA's reds. Then one dry pass of the body below, with no store and no reset, ahead of the wait: every SM enters this code
  // at the same moment after a cold L2, past the 64 KB line (w94), and CTAs that arrive early have time to spare. Its results are dropped; its workspace loads are strong
  // (L2, never L1), so the real pass after the barrier reads the merged values. The last arrivals skip it: they would hold the others up.
  constexpr int DRY_SKIP = 16;   // arrivals that go straight to the barrier
  int* const dry_f = const_cast<int*>(sense_s) - 1;   // S.flag (free in this mode), just ahead of S.sense
  csync<WS, NT>();
  int ep = 0, old = 0;
  int* ac = p.ws_cnt;
  if (tid == 0) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    ep = *reinterpret_cast<const volatile int*>(sense_s);
    ac = p.ws_cnt + 30020 + (ep & 1);
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
    }
    *dry_f = old + 1 + DRY_SKIP <= G;
  }
  csync<WS, NT>();
  const int pass0 = __shfl_sync(0xffffffffu, *dry_f, 0) ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int pass = pass0; pass < 2; ++pass) {
    if (pass == 1) {
      if (tid == 0 && old + 1 != G) {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
          if (v >= G) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
      csync<WS, NT>();
      if (L == 8 && p.pmode && tid == 0 && c < (G >> 1))   // attn_stack PM: every CTA has registered and read its word
        reinterpret_cast<unsigned long long*>(p.ws_cnt + 31744)[c] = 0ull;
      if (L == 8 && tid == 0) ST_STAMP(7, st_now());
    }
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
      sum_copies<L>(p, bp, j, hh, part, act, y, lsum, pass == 1);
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
      if (act && pass == 1) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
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
  const int pair = ((MODE & 32) != 0) ? (int)(blockIdx.z >> 1) : (int)blockIdx.z;   // (attn_r3 HS)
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
  // attn_stack PM: SM registration (the result is first needed after the prefix sums)
  unsigned long long pm_old = 0ull;
  unsigned pm_smid = 0u, pm_nsm = 0u;
  bool pm_on = false;
  if constexpr (FLAT && (L == 8)) {
    if (threadIdx.x == 0) {
      ST_STAMP(0, st_now());
      asm volatile("mov.u32 %0, %%smid;" : "=r"(pm_smid));
      asm volatile("mov.u32 %0, %%nsmid;" : "=r"(pm_nsm));
      pm_on = p.pmode != 0 && p.coop != 0 && gridDim.y == 1 && gridDim.z == 1 && gridDim.x == 2 * pm_nsm && pm_smid < pm_nsm;
      if (pm_on)
        pm_old = atomicAdd(reinterpret_cast<unsigned long long*>(p.ws_cnt + 31744) + pm_smid, (1ull << 32) | (unsigned long long)blockIdx.x);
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
    if constexpr (FLAT && (L == 8)) {
      if (threadIdx.x == 0) {
        int vi = -1;
        if (pm_on) {
          const unsigned rk = (unsigned)(pm_old >> 32);
          unsigned partner = (unsigned)pm_old;   // (rank 1: the first registrant's blockIdx)
          int mem = rk ? 1 : 0;
          if (p.pmode == 2) {
            if (rk == 0) {   // first on this SM: wait for the partner (co-resident: cooperative grid)
              unsigned long long v;
              SPIN_T0;
              for (;;) {
                asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(reinterpret_cast<unsigned long long*>(p.ws_cnt + 31744) + pm_smid) : "memory");
                if ((v >> 32) >= 2ull) break;
                SPIN_CHECK;
              }
              partner = (unsigned)v - blockIdx.x;
            }
            mem = blockIdx.x < partner ? 0 : 1;
          }
          if (rk >= 2) spin_fail();
          vi = 2 * (int)pm_smid + mem;
          ST_STAMP(3, 1000 + (long long)partner);
        }
        S.vidx = vi;
        ST_STAMP(1, 1000 + (long long)pm_smid);
        ST_STAMP(2, 1000 + (long long)vi);
        ST_STAMP(9, 1000 + (long long)pm_nsm);
      }
    }
#if 1
    if constexpr (FLAT && L == 8) {
      if (p.B <= 32) {   // (one prefix-sum pass: lane b holds cum[b + 1] = incl_l, cum[b] = incl_l - n_l; lanes >= B: n = 0)
        const unsigned FULL = 0xffffffffu;
        const int lane_f = (int)threadIdx.x;
        __syncwarp();   // (thread 0 wrote S.vidx above)
        const int vi = S.vidx;
        constexpr int SEGKW = 800;   // = SEGK below
        const int excl = incl_l - n_l;
        const int64_t Tw = (int64_t)__shfl_sync(FULL, incl_l, 31) + (int64_t)(p.B - 1) * SEGKW;
        const int Gw = gridDim.x;
        int csf, cef;
        if (vi >= 0) {   // attn_stack PM: range vi >> 1 of G / 2, member vi & 1
          const int nR = Gw >> 1, s_ = vi >> 1;
          const int64_t A_ = (int64_t)s_ * Tw / nR, B_ = (int64_t)(s_ + 1) * Tw / nR;
          const int64_t M_ = A_ + (B_ - A_) * p.pw / 1024;
          csf = (int)((vi & 1) ? M_ : A_);
          cef = (int)((vi & 1) ? B_ : M_);
        } else {
          csf = (int)((int64_t)blockIdx.x * Tw / Gw);
          cef = (int)((int64_t)(blockIdx.x + 1) * Tw / Gw);
        }
        {   // virtual -> real: the last request whose virtual start (cum[b] + b * SEGK) is <= v
          const int vstart = excl + lane_f * SEGKW;
          const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
          const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
          const int bs = 31 - __clz(ms), be = 31 - __clz(me);   // (lane 0 always qualifies: virtual start 0)
          const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
          csf = min(csf - bs * SEGKW, is);
          cef = min(cef - be * SEGKW, ie);
        }
        // segment list: the requests with cum[b + 1] > cs and cum[b] < ce (a contiguous run of lanes), none if cs >= ce
        const bool in = lane_f < p.B && incl_l > csf && excl < cef && csf < cef;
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
        if (mi != 0u && p.window == 0) {   // the first segment's first STAGES tiles of page indices toward L2 (full layers: lo = 0)
          const int b0 = __ffs(mi) - 1;
          const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
          const int s0 = max(csf, exb) - exb, s1 = min(cef, inb) - exb;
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
#endif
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
  // merge: ~7 us at q_len 8 on 4 stages; w172: ~half on today's 3-stage evict_first stream), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? 800 : 400;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  const bool wl = 1 && FLAT && L == 8 && p.B <= 32;   // (warp 0 computed the range and the list)
  // (experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = c;
  int cs, ce;
  if (fpart || wl) {   // (computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    int vi_ = -1;
    if constexpr (FLAT && (L == 8)) vi_ = S.vidx;
    if (vi_ >= 0) {   // attn_stack PM: range vi_ >> 1 of G / 2, member vi_ & 1
      const int nR = G >> 1, s_ = vi_ >> 1;
      const int64_t A_ = (int64_t)s_ * T / nR, B_ = (int64_t)(s_ + 1) * T / nR;
      const int64_t M_ = A_ + (B_ - A_) * p.pw / 1024;
      cs = (int)((vi_ & 1) ? M_ : A_);
      ce = (int)((vi_ & 1) ? B_ : M_);
    } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
    }
  }   // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)
  
  int vc = c;
  
  
  if (!fpart && !wl) {   // virtual -> real key positions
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
  // A CTA with no keys joins the grid-wide finalize through the common path below with nseg = 0: no second inlined copy of
  // flat_finalize ahead of the tile loop. Kernel text past ~64 KB is fetched at ~1.2 B/clk after a cold L2 (w94), so space there counts.
  if constexpr (L != 8) { if (cs >= ce) return; }
  
  
  // segment list in shared memory (keeps the per-segment loop state out of registers)
  if (threadIdx.x == 0 && !fpart && !wl) {
    int n = 0;
    if (cs < ce) { int b = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    }
    S.nseg = n;
  }
  if (!fpart && !wl) __syncthreads();   // (warp 0 wrote the list before the barrier above)
  if constexpr (FLAT && (L == 8)) {
    if (threadIdx.x == 0) { ST_STAMP(4, st_now()); ST_STAMP(10, 1 + (long long)cs); ST_STAMP(11, 1 + (long long)ce); ST_STAMP(12, 1000 + (long long)S.nseg); }
  }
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
    if constexpr (L == 8) {
      // Consumers in the if, producers in the else: ptxas lays the else out first, so the producer warps, which every SM enters together at launch,
      // sit in the first 64 KB of this 96 KB kernel. Code past ~64 KB runs at ~1.2 B/clk on its first pass after a cold L2 (w94).
      if (threadIdx.x < Cfg<L, FLAT>::NT) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
        run_segments(std::integral_constant<int, 2>());
        if (threadIdx.x == 0) ST_STAMP(5, st_now());
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        if (threadIdx.x == 0) ST_STAMP(8, st_now());
      } else {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
        run_segments(std::integral_constant<int, 1>());
      }
    } else if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

// ===== attn_c16: q_len 1, page size 1, one KV pair, sliding window <= 2048 keys: a cluster of 16 CTAs per request =====
// (grid 16 x B, cluster 16 x 1). CTA r of a cluster takes keys [lo + 128 r, lo + 128 r + 128) (two 64-key tiles) and owns output row (query head) r.
// Prologue: every independent load (cache_seqlens, the speculated length's page indices, q, RoPE frequencies, scales,
// the new K / V rows, the owned gate row) in one DRAM trip; each thread issues its own K / V rows as soon as its own
// page indices land (no shared-memory index ring, no CTA barrier), tile A first, one mbarrier per tile. q is prepared
// in registers by each warp (4 lanes per query row = its MMA A fragment), the block's new K / V row by the warp whose
// key quarter holds it. 8 warps = (KV head, key quarter of 32 keys); each warp waits only for its own tile.
// Merge: partials rescaled to vjeux's fixed reference 2^0 (QK-norm bounds the logits), summed over the CTA's 4 key
// quarters in shared memory, then pushed with st.async straight into the owner CTAs' shared memory (one 16-byte
// store per (row, 4 dims); complete_tx on the owner's mbarrier); the owner sums the 16 sources, normalizes, applies
// RMSNorm * sigmoid(gate) and stores. No global workspace, no counter, no grid-wide wait.
#ifndef C16_SMEM
#define C16_SMEM 0          // dynamic shared memory request (0: the layout's size; > ~114 KB forces one CTA per SM)
#endif
#ifndef C16_BMAX
#define C16_BMAX 1          // run() routes at most this many requests (one cluster each; B > 1 measured not worth it)
#endif
#ifndef C16_ARV
#define C16_ARV 1           // cluster arrive: 1 relaxed (after fence.mbarrier_init), 0 release
#endif
#ifndef C16_CW
#define C16_CW 1            // cluster wait: 1 after the q prep (off the critical path), 0 just before the pushes
#endif
#ifndef C16_PUSH
#define C16_PUSH 0          // 1: every warp pushes its own partial (no CTA combine); the owner sums 16 x NQ sources
#endif
#ifndef C16_NKW
#define C16_NKW 32          // keys per warp (32: 8 warps, 16: 16 warps)
#endif
constexpr int C16_NQ = 128 / C16_NKW;          // key groups per CTA
constexpr int C16_NTH = 64 * C16_NQ;           // threads: (KV head, key group) warps
constexpr int C16_IP = 128 * 8 / C16_NTH;      // K / V issue passes (rows r0 + (NTH / 8) k)
constexpr int C16_NSRC = C16_PUSH ? 16 * C16_NQ : 16;   // partials received per output row
static_assert(!C16_PUSH || C16_CW, "direct pushes need the cluster wait before the tile loop");
constexpr int C16_RXB = C16_NSRC * 260;   // bytes each owner receives
#ifndef C16_STG
#define C16_STG 1           // q / new rows / RoPE frequencies / scales: one CTA copy into shared memory (cp.async)
#endif
#ifndef C16_ZF
#define C16_ZF 1            // zero-fill only the rows of key quarters that hold keys
#endif
#if defined(FX_TS) && FX_TS
#define C16TS(k, t_) do { if (p.dbg && threadIdx.x == (t_)) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) :: "memory"); p.dbg[(blockIdx.x + 16 * blockIdx.y) * 32 + (k)] = (long long)_t; } } while (0)
#define C16SM() do { if (p.dbg && threadIdx.x == 0) { unsigned _s; asm volatile("mov.u32 %0, %%smid;" : "=r"(_s)); p.dbg[(blockIdx.x + 16 * blockIdx.y) * 32 + 11] = (long long)_s; } } while (0)
#else
#define C16TS(k, t_) do {} while (0)
#define C16SM() do {} while (0)
#endif

struct C16Smem {
  uint8_t k[128 * ROWB];   // this CTA's 128 keys (rows swizzled as the pipeline stages: chunk c at c ^ (row & 7))
  uint8_t v[128 * ROWB];
  float pb[C16_NQ][16][72];   // per key-group partials, rows = the pair's 16 query heads (padded stride)
  float pl[C16_NQ][16];
  float rcv[C16_NSRC][68];   // partials of this CTA's output row: [source rank][64 dims | l | pad]
  alignas(16) uint32_t rsv[36];   // spare, keeps the offsets below
  uint64_t mb[4];          // tile A landed, tile B landed, every source's partial received, small inputs landed
  alignas(16) __nv_bfloat16 qs[16][64];   // C16_STG: the pair's 16 query rows, new key / value rows, frequencies, scales
  alignas(16) __nv_bfloat16 ks[2][64];
  alignas(16) __nv_bfloat16 vs[2][64];
  alignas(16) float ifq[32];
  float scl[4];
};

#ifndef C16_LDI
#define C16_LDI 0           // seq / page-index loads: 0 ld.global.nc, 1 ld.global.cg (L2 only)
#endif
__device__ __forceinline__ int c16_ldi(const int* a) {
  int v;
#if C16_LDI
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(a));
#else
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(a));
#endif
  return v;
}
__device__ __forceinline__ long long c16_ldl(const long long* a) {
  long long v;
  asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(a));
  return v;
}
__device__ __forceinline__ float c16_ldf(const float* a) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(a));
  return v;
}
__device__ __forceinline__ uint32_t c16_ldu(const void* a) {
  uint32_t v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(a));
  return v;
}
__device__ __forceinline__ uint4 c16_ld16(const void* a) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}
__device__ __forceinline__ uint32_t c16_mapa(uint32_t a, int r) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r));
  return d;
}
__device__ __forceinline__ void c16_sta4(uint32_t a, float4 x, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(a), "f"(x.x), "f"(x.y), "f"(x.z), "f"(x.w), "r"(mb) : "memory");
}
__device__ __forceinline__ void c16_sta1(uint32_t a, float x, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
               :: "r"(a), "r"(__float_as_uint(x)), "r"(mb) : "memory");
}
#if W188_C2V || W188_C2D || W188_CBD
__device__ __forceinline__ void c16_sta4u(uint32_t a, uint4 x, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(a), "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w), "r"(mb) : "memory");
}
#endif
__device__ __forceinline__ void c16_unpack16(uint4 a, uint4 b, float* x) {
  const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 fa = __bfloat1622float2(ha[e]), fb = __bfloat1622float2(hb[e]);
    x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
    x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
  }
}

template <bool SPEC>   // SPEC: one request (B == 1), length speculated from the page-table width
__global__ void __launch_bounds__(C16_NTH, 1) c16_d1s(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) uint8_t c16_raw[];
  C16Smem& S = *reinterpret_cast<C16Smem*>(c16_raw);
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int hk = warp & 1, kq = warp >> 1;   // KV head, key group (NKW keys)
  uint32_t rank_u;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_u));
  const int rank = (int)rank_u;
  C16TS(0, 0);
  C16SM();
  // ---- t0: every independent load in flight (one DRAM trip after the judge's L2 flush) ----
  // one request (B == 1): SGLang's FA3 page table of one request is seq_len + q_len wide (see attn_kernel's SPEC
  // builds): speculate the length from the table width and fetch its page indices in the same trip as cache_seqlens
  // (checked below); several requests (one cluster each): the length first, then the indices
  const int b = blockIdx.y;
  const __nv_bfloat16* qkvb = p.qkv + (size_t)b * p.ld_qkv;
  const int* ptb = p.page_table + (size_t)b * p.max_pages;
  const int ch = tid & 7, r0 = tid >> 3;   // K / V issue: 16-byte chunk ch of rows r0 + (NTH / 8) k
  int idx[C16_IP];
  int start, end;
  auto range = [&](int sq) {
    const int lo = max(0, sq + 1 - p.window);
    start = lo + rank * 128;
    end = min(sq + 1, start + 128);
  };
  auto load_idx = [&](int sq) {
    const int cend = min(end, sq);
#pragma unroll
    for (int k = 0; k < C16_IP; ++k) {
      const int pos = start + r0 + (C16_NTH / 8) * k;
      idx[k] = 0;
      if (pos < cend) idx[k] = c16_ldi(ptb + pos);
    }
  };
  const int seq_ld = c16_ldi(p.seq_lens + b);
  int seq = p.max_pages - 1;   // (SPEC; the real length otherwise, below)
  if constexpr (SPEC) {   // the speculated length's page indices first: they gate the K / V issue
    range(seq);
    load_idx(seq);
  }
#if C16_STG
  {   // one copy per CTA (170 threads x 16 B / 4 B) instead of every warp loading its own rows
    if (tid < 160) {
      const int t = tid < 128 ? tid : tid < 144 ? tid - 128 : tid - 144;
      const __nv_bfloat16* src = qkvb + (tid < 128 ? 0 : tid < 144 ? p.Hq * 64 : (p.Hq + p.Hkv) * 64) + t * 8;
      const uint32_t dst = (tid < 128 ? smem_u32(&S.qs[0][0]) : tid < 144 ? smem_u32(&S.ks[0][0]) : smem_u32(&S.vs[0][0])) + t * 16;
      cp_async16(dst, src, 16);
    } else if (tid < 168) {
      if (p.rope) cp_async16(smem_u32(&S.ifq[0]) + (tid - 160) * 16, p.inv_freq + (tid - 160) * 4, 16);
    } else if (tid == 168) {
      cp_async4(smem_u32(&S.scl[0]), p.k_scale);
    } else if (tid == 169) {
      cp_async4(smem_u32(&S.scl[1]), p.v_scale);
    }
  }
#else
  const __nv_bfloat16* qrow = qkvb + (hk * 8 + g) * 64 + 16 * tig;   // query head hk * 8 + g, dims 16 tig ..
  const uint4 qra = c16_ld16(qrow), qrb = c16_ld16(qrow + 8);
  uint4 ifa = make_uint4(0, 0, 0, 0), ifb = make_uint4(0, 0, 0, 0);
  if (p.rope) { ifa = c16_ld16(p.inv_freq + 8 * tig); ifb = c16_ld16(p.inv_freq + 8 * tig + 4); }
  const float kscale = c16_ldf(p.k_scale), vscale = c16_ldf(p.v_scale);
  uint4 nra = make_uint4(0, 0, 0, 0), nrb = make_uint4(0, 0, 0, 0);
  if (g < 2) {   // the block's new key (g = 0) / value (g = 1) of head hk, dims 16 tig ..
    const __nv_bfloat16* nr = qkvb + (p.Hq + g * p.Hkv) * 64 + hk * 64 + 16 * tig;
    nra = c16_ld16(nr);
    nrb = c16_ld16(nr + 8);
  }
#endif
  const long long cloc = c16_ldl(reinterpret_cast<const long long*>(p.cache_loc) + b);
  uint32_t gate2 = 0;
  if (warp == 0) gate2 = c16_ldu(qkvb + (p.Hq + 2 * p.Hkv) * 64 + rank * 64 + 2 * lane);
  if constexpr (!SPEC) {   // several requests: the length, then its indices (two trips)
    seq = seq_ld;
    range(seq);
    load_idx(seq);
  }
  if (tid == 0) {
    mbar_init_n(&S.mb[0], C16_NTH);
    mbar_init_n(&S.mb[1], C16_NTH);
    mbar_init_n(&S.mb[2], 1);
    mbar_init_n(&S.mb[3], C16_NTH);
    mbar_fence_init();
    mbar_expect_tx(&S.mb[2], C16_RXB);   // (its one arrival + the bytes of all 16 sources' partials)
  }
  __syncthreads();
#if C16_STG
  cp_async_mbar_arrive(&S.mb[3]);   // (the small-input copies above)
#endif
#if C16_ARV
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // (mbarrier inits fenced above; waited for before the first push)
#else
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
  // ---- the real length (landed with the indices); a miss refetches the real length's indices ----
  if (SPEC && seq_ld != seq) {
    seq = seq_ld;
    range(seq);
    load_idx(seq);
  }
  C16TS(1, 0);
  // ---- K / V rows: cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the
  // block's new row is written by its warp below ----
  {
    const int cend = min(end, seq);
    const uint32_t kb = smem_u32(S.k), vb = smem_u32(S.v);
#pragma unroll
    for (int k = 0; k < C16_IP; ++k) {
      const int r = r0 + (C16_NTH / 8) * k, pos = start + r;
      const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
      const bool cached = pos < cend;
      const bool doit = cached || (pos >= end && (!C16_ZF || start + (r & -C16_NKW) < end));
      const int64_t off = (int64_t)idx[k] * p.row_bytes + ch * 16;
      cp_async16_pred(kb + so, p.k_cache + off, cached ? 16 : 0, doit);
      cp_async16_pred(vb + so, p.v_cache + off, cached ? 16 : 0, doit);
      if (k == C16_IP / 2 - 1) {
        cp_async_mbar_arrive(&S.mb[0]);
        C16TS(2, 0);
      }
    }
    cp_async_mbar_arrive(&S.mb[1]);
  }
  C16TS(12, 0);
  // ---- RoPE angles of this thread's 8 pairs (8 tig .. 8 tig + 7), as attn_kernel builds them ----
#if C16_STG
  mbar_wait_full(&S.mb[3], 0);
  const float kscale = S.scl[0], vscale = S.scl[1];
  const uint4 ifa = *reinterpret_cast<const uint4*>(&S.ifq[8 * tig]), ifb = *reinterpret_cast<const uint4*>(&S.ifq[8 * tig + 4]);
  const uint4 qra = *reinterpret_cast<const uint4*>(&S.qs[hk * 8 + g][16 * tig]), qrb = *reinterpret_cast<const uint4*>(&S.qs[hk * 8 + g][16 * tig + 8]);
#endif
  float cs8[8], sn8[8];
  if (p.rope) {
    const float ifr[8] = {__uint_as_float(ifa.x), __uint_as_float(ifa.y), __uint_as_float(ifa.z), __uint_as_float(ifa.w),
                          __uint_as_float(ifb.x), __uint_as_float(ifb.y), __uint_as_float(ifb.z), __uint_as_float(ifb.w)};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float ang = (float)seq * ifr[e];
      const float kr = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kr, 6.25f, ang);
      rr = fmaf(-kr, 0.03318530693650246f, rr);
      rr = fmaf(-kr, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sn8[e], &cs8[e]);
    }
  }
  // ---- q A fragments (f16, pre-scaled to log2 units): dims 16 tig .. 16 tig + 15 of row g (attn_kernel's L == 1
  // layout: words (0,1) (4,5) | (2,3) (6,7) | (8,9) (12,13) | (10,11) (14,15)) ----
  uint32_t qa[4][2];
  {
    float x[16];
    c16_unpack16(qra, qrb, x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * cs8[e] - a1 * sn8[e];
        x[2 * e + 1] = a0 * sn8[e] + a1 * cs8[e];
      }
    }
    const float sl2 = p.scale_log2 * kscale;
    uint32_t w[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) w[e] = pack_h2(x[2 * e] * sl2, x[2 * e + 1] * sl2);
    qa[0][0] = w[0]; qa[0][1] = w[2]; qa[1][0] = w[1]; qa[1][1] = w[3];
    qa[2][0] = w[4]; qa[2][1] = w[6]; qa[3][0] = w[5]; qa[3][1] = w[7];
  }
  C16TS(13, 0);
#if C16_CW
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every CTA's mbarriers are initialized
  C16TS(14, 0);
#endif
  // ---- the block's new token (row rn of this CTA): its key quarter's warps build their head's K / V row ----
  const int rn = seq - start;
  if (rn >= 0 && rn / C16_NKW == kq) {   // (warp-uniform)
    float y[16];
#if C16_STG
    const __nv_bfloat16* nrs = (g == 0 ? &S.ks[hk][0] : &S.vs[hk][0]) + 16 * tig;   // (lanes g >= 2: unused values)
    const uint4 nra = *reinterpret_cast<const uint4*>(nrs), nrb = *reinterpret_cast<const uint4*>(nrs + 8);
#endif
    c16_unpack16(nra, nrb, y);
    float s2 = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) s2 += y[e] * y[e];
    s2 = quad_sum(s2);   // (lanes g = 0: the key's 64 dims)
    float sc;
    if (g == 0) {
      const float r = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) y[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float a0 = y[2 * e], a1 = y[2 * e + 1];
          y[2 * e] = a0 * cs8[e] - a1 * sn8[e];
          y[2 * e + 1] = a0 * sn8[e] + a1 * cs8[e];
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    if (g < 2) {
      const uint4 e8 = make_uint4(e4m3x4f(y[0] * sc, y[1] * sc, y[2] * sc, y[3] * sc),
                                  e4m3x4f(y[4] * sc, y[5] * sc, y[6] * sc, y[7] * sc),
                                  e4m3x4f(y[8] * sc, y[9] * sc, y[10] * sc, y[11] * sc),
                                  e4m3x4f(y[12] * sc, y[13] * sc, y[14] * sc, y[15] * sc));
      *reinterpret_cast<uint4*>((g == 0 ? S.k : S.v) + rn * ROWB + (((hk * 4 + tig) ^ (rn & 7)) << 4)) = e8;
      *reinterpret_cast<uint4*>((g == 0 ? p.k_cache : p.v_cache) + cloc * p.row_bytes + hk * 64 + 16 * tig) = e8;
    }
    __syncwarp();
  }
  // ---- this warp's 32 keys (attn_kernel's L == 1 tile body) ----
  float o[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[t][e] = 0.f;
  float mrow = -INFINITY, lrow = 0.f;
  const int t_lo = start + C16_NKW * kq;
  const int tile = (C16_NKW * kq) >> 6;
  if (t_lo < end) {   // (warp-uniform)
    mbar_wait_full(&S.mb[tile], 0);
    C16TS(3, 0);
    C16TS(4, C16_NTH / 2);
    const uint8_t* K = S.k + tile * 64 * ROWB;
    const uint8_t* V = S.v + tile * 64 * ROWB;
    const int kb0 = (C16_NKW * kq) & 63;   // first key of this warp in its tile
    constexpr int NTL = C16_NKW / 8, KSL = C16_NKW / 16;
    const bool interior = t_lo + C16_NKW <= end;
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const int key = kb0 + 8 * nt + g;
      const uint4 kv = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kv.x; kw[nt][1] = kv.y; kw[nt][2] = kv.z; kw[nt][3] = kv.w;
    }
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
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
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (t_lo + 8 * nt + 2 * tig + e >= end) s[nt][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    if (mx != -INFINITY) {
      mrow = mx;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - mx);
          s[nt][e] = pv;
          ls += pv;
        }
      lrow = ls;
#pragma unroll
      for (int ks = 0; ks < KSL; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, kb0 + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    C16TS(5, 0);
    C16TS(6, C16_NTH / 2);
  }
  // ---- merge (fixed reference 2^0: no max exchange) ----
  const float f = (mrow == -INFINITY) ? 0.f : ex2(fminf(mrow, 126.f));
  const float lsum = quad_sum(lrow);
#if C16_PUSH
  // every warp pushes its own scaled partial straight to the owners (no CTA barrier): row hk * 8 + g, dims 16 tig ..
  {
    const int row = hk * 8 + g, src = rank * C16_NQ + kq;
    const uint32_t mbr = c16_mapa(smem_u32(&S.mb[2]), row);
#pragma unroll
    for (int c = 0; c < 2; ++c)   // n-tile t, column c <-> dim 16 tig + 8 c + t
#pragma unroll
      for (int t4 = 0; t4 < 8; t4 += 4)
        c16_sta4(c16_mapa(smem_u32(&S.rcv[src][16 * tig + 8 * c + t4]), row),
                 make_float4(o[t4][c] * f, o[t4 + 1][c] * f, o[t4 + 2][c] * f, o[t4 + 3][c] * f), mbr);
    if (tig == 0) c16_sta1(c16_mapa(smem_u32(&S.rcv[src][64]), row), lsum * f, mbr);
  }
  C16TS(7, 0);
#else
  {   // the CTA's key groups summed in shared memory, then one 16-byte push per (row, 4 dims)
    float* pb = &S.pb[kq][hk * 8 + g][0];
#pragma unroll
    for (int c = 0; c < 2; ++c)   // n-tile t, column c <-> dim 16 tig + 8 c + t
#pragma unroll
      for (int t4 = 0; t4 < 8; t4 += 4)
        *reinterpret_cast<float4*>(pb + 16 * tig + 8 * c + t4) =
            make_float4(o[t4][c] * f, o[t4 + 1][c] * f, o[t4 + 2][c] * f, o[t4 + 3][c] * f);
    if (tig == 0) S.pl[kq][hk * 8 + g] = lsum * f;
  }
  __syncthreads();
  C16TS(7, 0);
  C16TS(16, 0);   // (back-to-back stamp: the stamp's own cost)
#if !C16_CW
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every CTA's mbarriers are initialized
  C16TS(14, 0);
#endif
  if (tid < 256) {
    const int row = tid >> 4, c4 = tid & 15;   // output row (query head) = owner rank, 4 dims
    float4 a = *reinterpret_cast<const float4*>(&S.pb[0][row][4 * c4]);
#pragma unroll
    for (int k = 1; k < C16_NQ; ++k) {
      const float4 b = *reinterpret_cast<const float4*>(&S.pb[k][row][4 * c4]);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    float lq = 0.f;
    if (c4 == 0) {
#pragma unroll
      for (int k = 0; k < C16_NQ; ++k) lq += S.pl[k][row];
    }
    C16TS(15, 0);
    const uint32_t mbr = c16_mapa(smem_u32(&S.mb[2]), row);
    c16_sta4(c16_mapa(smem_u32(&S.rcv[rank][4 * c4]), row), a, mbr);
    if (c4 == 0) c16_sta1(c16_mapa(smem_u32(&S.rcv[rank][64]), row), lq, mbr);
  }
#endif
  C16TS(8, 0);
  // ---- owner: sum the sources' partials of row `rank`, normalize, RMSNorm * sigmoid(gate), store ----
  if (warp == 0) {
    __nv_bfloat162 g2;
    *reinterpret_cast<uint32_t*>(&g2) = gate2;
    const float2 gt = __bfloat1622float2(g2);
    const float sg0 = sigm(gt.x), sg1 = sigm(gt.y);   // (before the wait: off the critical path)
    mbar_wait_full(&S.mb[2], 0);
    C16TS(9, 0);
    float ax[4] = {0.f, 0.f, 0.f, 0.f}, ay[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < C16_NSRC; ++s) {
      const float2 u = *reinterpret_cast<const float2*>(&S.rcv[s][2 * lane]);
      ax[s & 3] += u.x; ay[s & 3] += u.y;
    }
    const float sx = (ax[0] + ax[1]) + (ax[2] + ax[3]), sy = (ay[0] + ay[1]) + (ay[2] + ay[3]);
    float ls = 0.f;
#pragma unroll
    for (int s = lane; s < C16_NSRC; s += 32) ls += S.rcv[s][64];
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, x);
    const float inv = ls > 0.f ? __fdividef(vscale, ls) : 0.f;
    const float y0 = pr8(sx * inv), y1 = pr8(sy * inv);
    float sq = y0 * y0 + y1 * y1;
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, x);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 r2 = __floats2bfloat162_rn(y0 * rq * sg0, y1 * rq * sg1);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * p.Hq * 64 + rank * 64 + 2 * lane) = r2;
    C16TS(10, 0);
  }
}

#define C2D_NTH 128
#define C2D_SMEM 120000
// w21: d1s with one cluster per KV head: 16 CTAs x 128 keys of one head, 4 warps (the heads never interact). Owners of the head's 8 query rows: ranks 0..7.
__global__ void __launch_bounds__(C2D_NTH, 1) c2d1_kernel(const __grid_constant__ Params p) {
  constexpr bool SPEC = true;
  extern __shared__ __align__(128) uint8_t c16_raw[];
  C16Smem& S = *reinterpret_cast<C16Smem*>(c16_raw);
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int hk = blockIdx.y, kq = warp;   // KV head (cluster), key group (NKW keys)
  uint32_t rank_u;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_u));
  const int rank = (int)rank_u;
  C16TS(0, 0);
  C16SM();
  // ---- t0: every independent load in flight (one DRAM trip after the judge's L2 flush) ----
  // one request (B == 1): SGLang's FA3 page table of one request is seq_len + q_len wide (see attn_kernel's SPEC
  // builds): speculate the length from the table width and fetch its page indices in the same trip as cache_seqlens
  // (checked below); several requests (one cluster each): the length first, then the indices
  const int b = 0;
  const __nv_bfloat16* qkvb = p.qkv + (size_t)b * p.ld_qkv;
  const int* ptb = p.page_table + (size_t)b * p.max_pages;
  const int ch = hk * 4 + (tid & 3), r0 = tid >> 2;   // K / V issue: 16-byte chunk ch of rows r0 + 32 k
  int idx[C16_IP];
  int start, end;
  auto range = [&](int sq) {
    const int lo = max(0, sq + 1 - p.window);
    start = lo + rank * 128;
    end = min(sq + 1, start + 128);
  };
  auto load_idx = [&](int sq) {
    const int cend = min(end, sq);
#pragma unroll
    for (int k = 0; k < C16_IP; ++k) {
      const int pos = start + r0 + (32) * k;
      idx[k] = 0;
      if (pos < cend) idx[k] = c16_ldi(ptb + pos);
    }
  };
  const int seq_ld = c16_ldi(p.seq_lens + b);
  int seq = p.max_pages - 1;   // (SPEC; the real length otherwise, below)
  if constexpr (SPEC) {   // the speculated length's page indices first: they gate the K / V issue
    range(seq);
    load_idx(seq);
  }
#if C16_STG
  {   // one copy per CTA (170 threads x 16 B / 4 B) instead of every warp loading its own rows
    if (tid < 64) {
      cp_async16(smem_u32(&S.qs[hk * 8][0]) + tid * 16, qkvb + hk * 8 * 64 + tid * 8, 16);
    } else if (tid < 80) {
      const int t = (tid - 64) & 7;
      cp_async16((tid < 72 ? smem_u32(&S.ks[hk][0]) : smem_u32(&S.vs[hk][0])) + t * 16, qkvb + (tid < 72 ? p.Hq * 64 : (p.Hq + p.Hkv) * 64) + hk * 64 + t * 8, 16);
    } else if (tid < 88) {
      if (p.rope) cp_async16(smem_u32(&S.ifq[0]) + (tid - 80) * 16, p.inv_freq + (tid - 80) * 4, 16);
    } else if (tid == 88) {
      cp_async4(smem_u32(&S.scl[0]), p.k_scale);
    } else if (tid == 89) {
      cp_async4(smem_u32(&S.scl[1]), p.v_scale);
    }
  }
#else
  const __nv_bfloat16* qrow = qkvb + (hk * 8 + g) * 64 + 16 * tig;   // query head hk * 8 + g, dims 16 tig ..
  const uint4 qra = c16_ld16(qrow), qrb = c16_ld16(qrow + 8);
  uint4 ifa = make_uint4(0, 0, 0, 0), ifb = make_uint4(0, 0, 0, 0);
  if (p.rope) { ifa = c16_ld16(p.inv_freq + 8 * tig); ifb = c16_ld16(p.inv_freq + 8 * tig + 4); }
  const float kscale = c16_ldf(p.k_scale), vscale = c16_ldf(p.v_scale);
  uint4 nra = make_uint4(0, 0, 0, 0), nrb = make_uint4(0, 0, 0, 0);
  if (g < 2) {   // the block's new key (g = 0) / value (g = 1) of head hk, dims 16 tig ..
    const __nv_bfloat16* nr = qkvb + (p.Hq + g * p.Hkv) * 64 + hk * 64 + 16 * tig;
    nra = c16_ld16(nr);
    nrb = c16_ld16(nr + 8);
  }
#endif
  const long long cloc = c16_ldl(reinterpret_cast<const long long*>(p.cache_loc) + b);
  uint32_t gate2 = 0;
  if (warp == 0 && rank < 8) gate2 = c16_ldu(qkvb + (p.Hq + 2 * p.Hkv) * 64 + (hk * 8 + rank) * 64 + 2 * lane);
  if constexpr (!SPEC) {   // several requests: the length, then its indices (two trips)
    seq = seq_ld;
    range(seq);
    load_idx(seq);
  }
  if (tid == 0) {
    mbar_init_n(&S.mb[0], C2D_NTH);
    mbar_init_n(&S.mb[1], C2D_NTH);
    mbar_init_n(&S.mb[2], 1);
    mbar_init_n(&S.mb[3], C2D_NTH);
    mbar_fence_init();
    mbar_expect_tx(&S.mb[2], W188_C2D ? C16_NSRC * 132 : C16_RXB);   // (its one arrival + the bytes of all 16 sources' partials)
  }
  __syncthreads();
#if C16_STG
  cp_async_mbar_arrive(&S.mb[3]);   // (the small-input copies above)
#endif
#if C16_ARV
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // (mbarrier inits fenced above; waited for before the first push)
#else
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
  // ---- the real length (landed with the indices); a miss refetches the real length's indices ----
  if (SPEC && seq_ld != seq) {
    seq = seq_ld;
    range(seq);
    load_idx(seq);
  }
  C16TS(1, 0);
  // ---- K / V rows: cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the
  // block's new row is written by its warp below ----
  {
    const int cend = min(end, seq);
    const uint32_t kb = smem_u32(S.k), vb = smem_u32(S.v);
#pragma unroll
    for (int k = 0; k < C16_IP; ++k) {
      const int r = r0 + (32) * k, pos = start + r;
      const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
      const bool cached = pos < cend;
      const bool doit = cached || (pos >= end && (!C16_ZF || start + (r & -C16_NKW) < end));
      const int64_t off = (int64_t)idx[k] * p.row_bytes + ch * 16;
      cp_async16_pred(kb + so, p.k_cache + off, cached ? 16 : 0, doit);
      cp_async16_pred(vb + so, p.v_cache + off, cached ? 16 : 0, doit);
      if (k == C16_IP / 2 - 1) {
        cp_async_mbar_arrive(&S.mb[0]);
        C16TS(2, 0);
      }
    }
    cp_async_mbar_arrive(&S.mb[1]);
  }
  C16TS(12, 0);
  // ---- RoPE angles of this thread's 8 pairs (8 tig .. 8 tig + 7), as attn_kernel builds them ----
#if C16_STG
  mbar_wait_full(&S.mb[3], 0);
  const float kscale = S.scl[0], vscale = S.scl[1];
  const uint4 ifa = *reinterpret_cast<const uint4*>(&S.ifq[8 * tig]), ifb = *reinterpret_cast<const uint4*>(&S.ifq[8 * tig + 4]);
  const uint4 qra = *reinterpret_cast<const uint4*>(&S.qs[hk * 8 + g][16 * tig]), qrb = *reinterpret_cast<const uint4*>(&S.qs[hk * 8 + g][16 * tig + 8]);
#endif
  float cs8[8], sn8[8];
  if (p.rope) {
    const float ifr[8] = {__uint_as_float(ifa.x), __uint_as_float(ifa.y), __uint_as_float(ifa.z), __uint_as_float(ifa.w),
                          __uint_as_float(ifb.x), __uint_as_float(ifb.y), __uint_as_float(ifb.z), __uint_as_float(ifb.w)};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float ang = (float)seq * ifr[e];
      const float kr = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kr, 6.25f, ang);
      rr = fmaf(-kr, 0.03318530693650246f, rr);
      rr = fmaf(-kr, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sn8[e], &cs8[e]);
    }
  }
  // ---- q A fragments (f16, pre-scaled to log2 units): dims 16 tig .. 16 tig + 15 of row g (attn_kernel's L == 1
  // layout: words (0,1) (4,5) | (2,3) (6,7) | (8,9) (12,13) | (10,11) (14,15)) ----
  uint32_t qa[4][2];
  {
    float x[16];
    c16_unpack16(qra, qrb, x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * cs8[e] - a1 * sn8[e];
        x[2 * e + 1] = a0 * sn8[e] + a1 * cs8[e];
      }
    }
    const float sl2 = p.scale_log2 * kscale;
    uint32_t w[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) w[e] = pack_h2(x[2 * e] * sl2, x[2 * e + 1] * sl2);
    qa[0][0] = w[0]; qa[0][1] = w[2]; qa[1][0] = w[1]; qa[1][1] = w[3];
    qa[2][0] = w[4]; qa[2][1] = w[6]; qa[3][0] = w[5]; qa[3][1] = w[7];
  }
  C16TS(13, 0);
#if C16_CW
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every CTA's mbarriers are initialized
  C16TS(14, 0);
#endif
  // ---- the block's new token (row rn of this CTA): its key quarter's warps build their head's K / V row ----
  const int rn = seq - start;
  if (rn >= 0 && rn / C16_NKW == kq) {   // (warp-uniform)
    float y[16];
#if C16_STG
    const __nv_bfloat16* nrs = (g == 0 ? &S.ks[hk][0] : &S.vs[hk][0]) + 16 * tig;   // (lanes g >= 2: unused values)
    const uint4 nra = *reinterpret_cast<const uint4*>(nrs), nrb = *reinterpret_cast<const uint4*>(nrs + 8);
#endif
    c16_unpack16(nra, nrb, y);
    float s2 = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) s2 += y[e] * y[e];
    s2 = quad_sum(s2);   // (lanes g = 0: the key's 64 dims)
    float sc;
    if (g == 0) {
      const float r = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) y[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float a0 = y[2 * e], a1 = y[2 * e + 1];
          y[2 * e] = a0 * cs8[e] - a1 * sn8[e];
          y[2 * e + 1] = a0 * sn8[e] + a1 * cs8[e];
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    if (g < 2) {
      const uint4 e8 = make_uint4(e4m3x4f(y[0] * sc, y[1] * sc, y[2] * sc, y[3] * sc),
                                  e4m3x4f(y[4] * sc, y[5] * sc, y[6] * sc, y[7] * sc),
                                  e4m3x4f(y[8] * sc, y[9] * sc, y[10] * sc, y[11] * sc),
                                  e4m3x4f(y[12] * sc, y[13] * sc, y[14] * sc, y[15] * sc));
      *reinterpret_cast<uint4*>((g == 0 ? S.k : S.v) + rn * ROWB + (((hk * 4 + tig) ^ (rn & 7)) << 4)) = e8;
      *reinterpret_cast<uint4*>((g == 0 ? p.k_cache : p.v_cache) + cloc * p.row_bytes + hk * 64 + 16 * tig) = e8;
    }
    __syncwarp();
  }
  // ---- this warp's 32 keys (attn_kernel's L == 1 tile body) ----
  float o[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[t][e] = 0.f;
  float mrow = -INFINITY, lrow = 0.f;
  const int t_lo = start + C16_NKW * kq;
  const int tile = (C16_NKW * kq) >> 6;
  if (t_lo < end) {   // (warp-uniform)
    mbar_wait_full(&S.mb[tile], 0);
    C16TS(3, 0);
    C16TS(4, C2D_NTH / 2);
    const uint8_t* K = S.k + tile * 64 * ROWB;
    const uint8_t* V = S.v + tile * 64 * ROWB;
    const int kb0 = (C16_NKW * kq) & 63;   // first key of this warp in its tile
    constexpr int NTL = C16_NKW / 8, KSL = C16_NKW / 16;
    const bool interior = t_lo + C16_NKW <= end;
#if F16_Q1C
    uint32_t sh[NTL];   // w201: f16 scores (QK^T accumulated in FP16)
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const int key = kb0 + 8 * nt + g;
      const uint4 kv = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kv.x; kw[nt][1] = kv.y; kw[nt][2] = kv.z; kw[nt][3] = kv.w;
    }
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      uint32_t se[2] = {0u, 0u}, so[2] = {0u, 0u};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_h16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_h16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      sh[nt] = h2u(__hadd2(u2h(se[0]), u2h(so[1])));
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (t_lo + 8 * nt + 2 * tig + e >= end) sh[nt] = hninf(sh[nt], e);
    }
    uint32_t hm = sh[0];
#pragma unroll
    for (int nt = 1; nt < NTL; ++nt) hm = hmax2u(hm, sh[nt]);
    float mx = quad_max(hmaxf(hm));
    if (mx != -INFINITY) {
      mrow = mx;
      const __half2 mh = __float2half2_rn(mx);   // (an f16 score: exact)
      uint32_t ph[NTL];
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) ph[nt] = ex2h2u(h2u(__hsub2(u2h(sh[nt]), mh)));
      __half2 lh = u2h(ph[0]);
#pragma unroll
      for (int nt = 1; nt < NTL; ++nt) lh = __hadd2(lh, u2h(ph[nt]));
      lrow = __low2float(lh) + __high2float(lh);
#pragma unroll
      for (int ks = 0; ks < KSL; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, kb0 + 16 * ks, hk, g, tig, b0, b1);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[t], ph[2 * ks], 0u, ph[2 * ks + 1], 0u, b0[t], b1[t]);
      }
    }
#else
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const int key = kb0 + 8 * nt + g;
      const uint4 kv = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kv.x; kw[nt][1] = kv.y; kw[nt][2] = kv.z; kw[nt][3] = kv.w;
    }
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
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
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (t_lo + 8 * nt + 2 * tig + e >= end) s[nt][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    if (mx != -INFINITY) {
      mrow = mx;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - mx);
          s[nt][e] = pv;
          ls += pv;
        }
      lrow = ls;
#pragma unroll
      for (int ks = 0; ks < KSL; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, kb0 + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
#endif
    C16TS(5, 0);
    C16TS(6, C2D_NTH / 2);
  }
  // ---- merge (fixed reference 2^0: no max exchange) ----
  const float f = (mrow == -INFINITY) ? 0.f : ex2(fminf(mrow, 126.f));
  const float lsum = quad_sum(lrow);
#if C16_PUSH
  // every warp pushes its own scaled partial straight to the owners (no CTA barrier): row hk * 8 + g, dims 16 tig ..
  {
    const int row = hk * 8 + g, src = rank * C16_NQ + kq;
    const uint32_t mbr = c16_mapa(smem_u32(&S.mb[2]), row);
#pragma unroll
    for (int c = 0; c < 2; ++c)   // n-tile t, column c <-> dim 16 tig + 8 c + t
#pragma unroll
      for (int t4 = 0; t4 < 8; t4 += 4)
        c16_sta4(c16_mapa(smem_u32(&S.rcv[src][16 * tig + 8 * c + t4]), row),
                 make_float4(o[t4][c] * f, o[t4 + 1][c] * f, o[t4 + 2][c] * f, o[t4 + 3][c] * f), mbr);
    if (tig == 0) c16_sta1(c16_mapa(smem_u32(&S.rcv[src][64]), row), lsum * f, mbr);
  }
  C16TS(7, 0);
#else
  {   // the CTA's key groups summed in shared memory, then one 16-byte push per (row, 4 dims)
    float* pb = &S.pb[kq][hk * 8 + g][0];
#pragma unroll
    for (int c = 0; c < 2; ++c)   // n-tile t, column c <-> dim 16 tig + 8 c + t
#pragma unroll
      for (int t4 = 0; t4 < 8; t4 += 4)
        *reinterpret_cast<float4*>(pb + 16 * tig + 8 * c + t4) =
            make_float4(o[t4][c] * f, o[t4 + 1][c] * f, o[t4 + 2][c] * f, o[t4 + 3][c] * f);
    if (tig == 0) S.pl[kq][hk * 8 + g] = lsum * f;
  }
  __syncthreads();
  C16TS(7, 0);
  C16TS(16, 0);   // (back-to-back stamp: the stamp's own cost)
#if !C16_CW
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every CTA's mbarriers are initialized
  C16TS(14, 0);
#endif
#if W188_C2D
  if (tid < 64) {   // (w188: 8 dims per thread, pushed as 4 bf16x2 words in one 16-B st.async)
    const int row = tid >> 3, c8 = tid & 7, rw = hk * 8 + row;   // output row (query head) = owner rank in the head's cluster, 8 dims
    float4 a = *reinterpret_cast<const float4*>(&S.pb[0][rw][8 * c8]), a2 = *reinterpret_cast<const float4*>(&S.pb[0][rw][8 * c8 + 4]);
#pragma unroll
    for (int k = 1; k < C16_NQ; ++k) {
      const float4 b = *reinterpret_cast<const float4*>(&S.pb[k][rw][8 * c8]), b2 = *reinterpret_cast<const float4*>(&S.pb[k][rw][8 * c8 + 4]);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      a2.x += b2.x; a2.y += b2.y; a2.z += b2.z; a2.w += b2.w;
    }
    float lq = 0.f;
    if (c8 == 0) {
#pragma unroll
      for (int k = 0; k < C16_NQ; ++k) lq += S.pl[k][rw];
    }
    C16TS(15, 0);
    const uint32_t mbr = c16_mapa(smem_u32(&S.mb[2]), row);
    c16_sta4u(c16_mapa(smem_u32(&S.rcv[rank][4 * c8]), row),
              make_uint4(w188_bf2(a.x, a.y), w188_bf2(a.z, a.w), w188_bf2(a2.x, a2.y), w188_bf2(a2.z, a2.w)), mbr);
    if (c8 == 0) c16_sta1(c16_mapa(smem_u32(&S.rcv[rank][64]), row), lq, mbr);
  }
#else
  {
    const int row = tid >> 4, c4 = tid & 15, rw = hk * 8 + row;   // output row (query head) = owner rank in the head's cluster, 4 dims
    float4 a = *reinterpret_cast<const float4*>(&S.pb[0][rw][4 * c4]);
#pragma unroll
    for (int k = 1; k < C16_NQ; ++k) {
      const float4 b = *reinterpret_cast<const float4*>(&S.pb[k][rw][4 * c4]);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    float lq = 0.f;
    if (c4 == 0) {
#pragma unroll
      for (int k = 0; k < C16_NQ; ++k) lq += S.pl[k][rw];
    }
    C16TS(15, 0);
    const uint32_t mbr = c16_mapa(smem_u32(&S.mb[2]), row);
    c16_sta4(c16_mapa(smem_u32(&S.rcv[rank][4 * c4]), row), a, mbr);
    if (c4 == 0) c16_sta1(c16_mapa(smem_u32(&S.rcv[rank][64]), row), lq, mbr);
  }
#endif
#endif
  C16TS(8, 0);
  // ---- owner: sum the sources' partials of row `rank`, normalize, RMSNorm * sigmoid(gate), store ----
  if (warp == 0 && rank < 8) {
    __nv_bfloat162 g2;
    *reinterpret_cast<uint32_t*>(&g2) = gate2;
    const float2 gt = __bfloat1622float2(g2);
    const float sg0 = sigm(gt.x), sg1 = sigm(gt.y);   // (before the wait: off the critical path)
    mbar_wait_full(&S.mb[2], 0);
    C16TS(9, 0);
    float ax[4] = {0.f, 0.f, 0.f, 0.f}, ay[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < C16_NSRC; ++s) {
#if W188_C2D
      const uint32_t w = __float_as_uint(S.rcv[s][lane]);   // (w188: bf16 dims 2 lane, 2 lane + 1)
      ax[s & 3] += w188_lo(w); ay[s & 3] += w188_hi(w);
#else
      const float2 u = *reinterpret_cast<const float2*>(&S.rcv[s][2 * lane]);
      ax[s & 3] += u.x; ay[s & 3] += u.y;
#endif
    }
    const float sx = (ax[0] + ax[1]) + (ax[2] + ax[3]), sy = (ay[0] + ay[1]) + (ay[2] + ay[3]);
    float ls = 0.f;
#pragma unroll
    for (int s = lane; s < C16_NSRC; s += 32) ls += S.rcv[s][64];
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, x);
    const float inv = ls > 0.f ? __fdividef(vscale, ls) : 0.f;
    const float y0 = pr8(sx * inv), y1 = pr8(sy * inv);
    float sq = y0 * y0 + y1 * y1;
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, x);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 r2 = __floats2bfloat162_rn(y0 * rq * sg0, y1 * rq * sg1);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (hk * 8 + rank) * 64 + 2 * lane) = r2;
    C16TS(10, 0);
  }
}

bool c2d1_launch(const Params& p, cudaStream_t stream) {
  static int state = 0;
  static int smem = 0;
  auto config = [&](cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr) {
    cfg = cudaLaunchConfig_t{};
    cfg.gridDim = dim3(16, 2, 1);   // one cluster per KV head
    cfg.blockDim = dim3(C2D_NTH, 1, 1);
    cfg.dynamicSmemBytes = smem;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 16;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  };
  if (state == 0) {
    smem = (int)sizeof(C16Smem) > C2D_SMEM ? (int)sizeof(C16Smem) : C2D_SMEM;
    state = 1;
    int ncl = 0;
    cudaLaunchConfig_t cfg;
    cudaLaunchAttribute attr[1];
    config(cfg, attr);
    if (cudaFuncSetAttribute(c2d1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
        cudaFuncSetAttribute(c2d1_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess ||
        cudaOccupancyMaxActiveClusters(&ncl, c2d1_kernel, &cfg) != cudaSuccess || ncl < 2)
      state = -1;
    cudaGetLastError();
  }
  if (state != 1) return false;
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  config(cfg, attr);
  cfg.stream = stream;
  return cudaLaunchKernelEx(&cfg, c2d1_kernel, p) == cudaSuccess;
}

// host: launch the cluster kernels (false: not available here -> the caller takes the attn_kernel path)
bool c16_launch(const Params& p, cudaStream_t stream) {
  static int state = 0;   // 0 unchecked, 1 ok, -1 unavailable
  static int smem = 0;
  typedef void (*KF)(const Params);
  const KF k1 = c16_d1s<true>, kn = c16_d1s<false>;
  auto config = [&](cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, unsigned nb) {
    cfg = cudaLaunchConfig_t{};
    cfg.gridDim = dim3(16, nb, 1);   // one cluster per request
    cfg.blockDim = dim3(C16_NTH, 1, 1);
    cfg.dynamicSmemBytes = smem;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 16;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  };
  if (state == 0) {
    smem = (int)sizeof(C16Smem) > C16_SMEM ? (int)sizeof(C16Smem) : C16_SMEM;
    state = 1;
    for (KF k : {k1, kn}) {
      int ncl = 0;
      cudaLaunchConfig_t cfg;
      cudaLaunchAttribute attr[1];
      config(cfg, attr, 1);
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
          cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess ||
          cudaOccupancyMaxActiveClusters(&ncl, k, &cfg) != cudaSuccess || ncl < 1)
        state = -1;
    }
    cudaGetLastError();   // (clear any error from the probe; the attn_kernel path then runs)
  }
  if (state != 1) return false;
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  config(cfg, attr, (unsigned)p.B);
  cfg.stream = stream;
  return cudaLaunchKernelEx(&cfg, p.B == 1 ? k1 : kn, p) == cudaSuccess;
}

// ===== attn_c16 C8V: one request, q_len 8 (verify), page size 1, one KV pair, sliding window 2048: one cluster of 16
// CTAs. CTA r: KV head hk = r >> 3, key part pp = r & 7 of the newest 2048 keys [M0, seq + 8) (M0 = max(0, seq - 2040));
// 4 warpgroups, warpgroup w computes tile w (64 keys) of the part for the head's 64 query rows (8 tokens x 8 heads), all
// four concurrently (attn_kernel's q_len 8 tile body: SS QK^T wgmma, V^T by ldmatrix.trans / stmatrix, P e4m3, PV
// wgmma with a ones block for the row sums). No window mask inside [M0, seq + 8) (every token's window starts at or
// below M0); the <= 7 oldest keys [max(0, seq - 2047), M0) are attended on CUDA cores by the owners. Owner of query
// head r = CTA r (same KV head): the 8 CTAs of the head push their combined partial rows (FP32 o and l) into
// its shared memory (st.async, complete_tx); the owner adds the old keys, normalizes, RMSNorm * sigmoid(gate), stores.
#ifndef C8V_XP
#define C8V_XP 1            // the oldest keys: 1 lane groups of 4 per key (parallel), 0 one warp-reduced dot per key
#endif
#ifndef C8V_SPAD
#define C8V_SPAD 0
#endif
#if defined(FX_TS) && FX_TS
#define C8TS(k, t_) do { if (p.dbg && threadIdx.x == (t_)) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) :: "memory"); p.dbg[blockIdx.x * 32 + (k)] = (long long)_t; } } while (0)
#define C8SM() do { if (p.dbg && threadIdx.x == 0) { unsigned _s; asm volatile("mov.u32 %0, %%smid;" : "=r"(_s)); p.dbg[blockIdx.x * 32 + 11] = (long long)_s; } } while (0)
#else
#define C8TS(k, t_) do {} while (0)
#define C8SM() do {} while (0)
#endif

struct C8VSmem {
  uint8_t k[4][STAGE_BYTES];     // tile w's keys: 64 rows x 128 B (both heads' layout, 128B swizzle; head hk's half filled)
  uint8_t v[4][STAGE_BYTES];
  uint8_t vt[4][4608];           // warpgroup w's V^T (72 x 64, 64B swizzle; rows 64..71 = e4m3 ones)
  uint8_t q8s[4096];             // the head's 64 query rows (j * 8 + local head), e4m3, 64B swizzle (wgmma A)
  alignas(16) float pf[4][64][72];   // per-warpgroup partials: FP32 o at reference 2^0 | pad
  float pw[4][64];               // their weights l (fixed reference 2^0)
  alignas(16) float rc[8][8][68];   // owner: [source part][token][64 fp32 o | l | pad]
  __nv_bfloat16 qraw[8][8][64];  // [token][local head][dim]
  __nv_bfloat16 kraw[8][64];     // the block's new key / value rows (head hk)
  __nv_bfloat16 vraw[8][64];
  __nv_bfloat16 graw[8][64];     // owner: gate rows (query head = rank) of the 8 tokens
  uint8_t xk[8][64];             // owner: the <= 7 oldest keys' K / V (head hk)
  uint8_t xv[8][64];
  float cs[8][32], sn[8][32];
  float ifq[32];
  float scl[4];
  long long cloc[8];
  uint64_t mb[8];                // 0..3 tile w landed, 4 partials received, 5 small inputs landed
};

__global__ void __launch_bounds__(512, 1) c8v_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t c8_raw[];
  C8VSmem& S = *reinterpret_cast<C8VSmem*>(c8_raw + ((1024u - (smem_u32(c8_raw) & 1023u)) & 1023u));
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wgi = warp >> 2, wsub = warp & 3;    // warpgroup = tile, warp in the warpgroup = m16 slice (tokens 2 wsub, +1)
  const int g = lane >> 2, tig = lane & 3;
  uint32_t rank_u;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_u));
  const int rank = (int)rank_u;
  const int hk = rank >> 3, pp = rank & 7;
  C8TS(0, 0);
  C8SM();
  constexpr int L = 8;
  // ---- t0: cache_seqlens + the speculated length's page indices (one request: table width = seq + 8) ----
  const int seq_ld = c16_ldi(p.seq_lens);
  int seq = p.max_pages - L;
  const int r_t = (tid >> 3) & 63, kind_t = (tid >> 2) & 1, cc_t = tid & 3;   // K/V copies: row, K or V, 16-B chunk of the head's half
  int idx[4], xidx = 0;
  int M0, X0, start, end;
  auto range = [&](int sq) {
    M0 = max(0, sq + L - p.window);   // (window <= 2048: [M0, sq + 8) is at most 2048 keys)
    X0 = max(0, sq + 1 - p.window);
    start = M0 + 256 * pp;
    end = sq + L;
  };
  auto load_idx = [&](int sq) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int pos = start + 64 * k + r_t;
      idx[k] = 0;
      if (pos < sq) idx[k] = c16_ldi(p.page_table + pos);
    }
    xidx = 0;
    if (tid < 56 && X0 + (tid >> 3) < M0) xidx = c16_ldi(p.page_table + X0 + (tid >> 3));
  };
  range(seq);
  load_idx(seq);
  {   // small inputs, one CTA copy: q (8 tokens x the head's 8 query rows), new K / V rows, gate rows of the owned head,
      // RoPE frequencies, scales, cache rows of the new tokens
    const int j = tid >> 6, h8 = (tid >> 3) & 7, c = tid & 7;
    cp_async16(smem_u32(&S.qraw[j][h8][c * 8]), p.qkv + (ix_t)j * p.ld_qkv + (hk * 8 + h8) * 64 + c * 8, 16);
    if (tid < 64) {
      cp_async16(smem_u32(&S.kraw[tid >> 3][(tid & 7) * 8]), p.qkv + (ix_t)(tid >> 3) * p.ld_qkv + p.Hq * 64 + hk * 64 + (tid & 7) * 8, 16);
    } else if (tid < 128) {
      const int t2 = tid - 64;
      cp_async16(smem_u32(&S.vraw[t2 >> 3][(t2 & 7) * 8]), p.qkv + (ix_t)(t2 >> 3) * p.ld_qkv + (p.Hq + p.Hkv) * 64 + hk * 64 + (t2 & 7) * 8, 16);
    } else if (tid < 192) {
      const int t2 = tid - 128;
      cp_async16(smem_u32(&S.graw[t2 >> 3][(t2 & 7) * 8]), p.qkv + (ix_t)(t2 >> 3) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + rank * 64 + (t2 & 7) * 8, 16);
    } else if (tid < 200) {
      if (p.rope) cp_async16(smem_u32(&S.ifq[(tid - 192) * 4]), p.inv_freq + (tid - 192) * 4, 16);
    } else if (tid == 200) {
      cp_async4(smem_u32(&S.scl[0]), p.k_scale);
    } else if (tid == 201) {
      cp_async4(smem_u32(&S.scl[1]), p.v_scale);
    } else if (tid >= 204 && tid < 208) {
      cp_async16(smem_u32(&S.cloc[2 * (tid - 204)]), p.cache_loc + 2 * (tid - 204), 16);
    }
  }
  if (tid == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) mbar_init_n(&S.mb[k], 512);
    mbar_init_n(&S.mb[4], 1);
    mbar_init_n(&S.mb[5], 512);
    mbar_fence_init();
    mbar_expect_tx(&S.mb[4], 8 * 8 * 260);   // 8 source parts x 8 tokens x (64 fp32 + l)
  }
  // ones rows of this warpgroup's V^T (row sums from the PV wgmma)
  if ((tid & 127) < 64) *reinterpret_cast<uint2*>(&S.vt[wgi][4096 + (tid & 63) * 8]) = make_uint2(0x38383838u, 0x38383838u);
  __syncthreads();
  cp_async_mbar_arrive(&S.mb[5]);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (seq_ld != seq) {   // speculation missed: the real length's indices
    seq = seq_ld;
    range(seq);
    load_idx(seq);
  }
  C8TS(1, 0);
  // ---- K / V copies, pass k = tile k (cached rows copy, rows past the block zero-fill, the new rows come below);
  // the <= 7 oldest keys with the last pass ----
  {
    const int pcol = hk * 64 + cc_t * 16;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int pos = start + 64 * k + r_t;
      uint8_t* dst = (kind_t ? S.v[k] : S.k[k]) + r_t * ROWB + (((hk * 4 + cc_t) ^ (r_t & 7)) << 4);
      const bool cached = pos < seq;
      const bool doit = cached || (pos >= end && start + 64 * k < end);
      cp_async16_pred(smem_u32(dst), (kind_t ? p.v_cache : p.k_cache) + (int64_t)idx[k] * p.row_bytes + pcol, cached ? 16 : 0, doit);
      if (k == 3 && tid < 56 && X0 + (tid >> 3) < M0)
        cp_async16(smem_u32((kind_t ? &S.xv[0][0] : &S.xk[0][0]) + (tid >> 3) * 64 + cc_t * 16),
                   (kind_t ? p.v_cache : p.k_cache) + (int64_t)xidx * p.row_bytes + pcol, 16);
      cp_async_mbar_arrive(&S.mb[k]);
    }
  }
  C8TS(2, 0);
  // ---- RoPE table of the 8 positions, then q (e4m3 A tile) and the new K / V rows ----
  mbar_wait_full(&S.mb[5], 0);
  const float kscale = S.scl[0], vscale = S.scl[1];
  if (tid < 256) {
    const int j = tid >> 5, i = tid & 31;
    float sv = 0.f, cv = 1.f;
    if (p.rope) {
      const float ang = (float)(seq + j) * S.ifq[i];
      const float kr = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kr, 6.25f, ang);
      rr = fmaf(-kr, 0.03318530693650246f, rr);
      rr = fmaf(-kr, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
    }
    S.cs[j][i] = cv;
    S.sn[j][i] = sv;
  }
  __syncthreads();
  if (tid < 256) {   // q: row r4 = j * 8 + local head, 4 threads per row (16 dims each)
    const int r4 = tid >> 2, q4 = tid & 3, j = r4 >> 3, h8 = r4 & 7;
    float x[16];
    c16_unpack16(*reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4]), *reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4 + 8]), x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float c = S.cs[j][q4 * 8 + e], sn = S.sn[j][q4 * 8 + e];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    *reinterpret_cast<uint4*>(S.q8s + r4 * 64 + ((q4 ^ ((r4 >> 1) & 3)) << 4)) =
        make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                   e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
  } else if (tid < 320) {   // the block's new key (rows 0..7) / value (rows 8..15) rows of head hk
    const int t2 = tid - 256, rr = t2 >> 2, q4 = t2 & 3, j = rr & 7;
    const bool isk = rr < 8;
    const __nv_bfloat16* src = isk ? &S.kraw[j][16 * q4] : &S.vraw[j][16 * q4];
    float x[16];
    c16_unpack16(*reinterpret_cast<const uint4*>(src), *reinterpret_cast<const uint4*>(src + 8), x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    float sc;
    if (isk) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float c = S.cs[j][q4 * 8 + e], sn = S.sn[j][q4 * 8 + e];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    const uint4 e8 = make_uint4(e4m3x4f(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), e4m3x4f(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc),
                                e4m3x4f(x[8] * sc, x[9] * sc, x[10] * sc, x[11] * sc), e4m3x4f(x[12] * sc, x[13] * sc, x[14] * sc, x[15] * sc));
    const int pos = seq + j;
    if (pos >= start && pos < start + 256) {   // this CTA's range holds it: cache row + its tile (exactly one CTA per head)
      *reinterpret_cast<uint4*>((isk ? p.k_cache : p.v_cache) + (int64_t)S.cloc[j] * p.row_bytes + hk * 64 + 16 * q4) = e8;
      const int kx = (pos - start) >> 6, kr = (pos - start) & 63;
      *reinterpret_cast<uint4*>((isk ? S.k[kx] : S.v[kx]) + kr * ROWB + (((hk * 4 + q4) ^ (kr & 7)) << 4)) = e8;
    }
  }
  fence_proxy_async();   // q8s, the new K rows, the ones rows (st.shared) are read by wgmma
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every CTA's mbarriers are initialized
  C8TS(13, 0);

  // ---- warpgroup wgi: tile wgi (attn_kernel's q_len 8 tile body, one tile) ----
  float o[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[t][e] = 0.f;
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  float cr[2] = {0.f, 0.f};
  const int t0 = start + 64 * wgi;
  if (t0 < end) {   // (warpgroup-uniform)
    const float ssc = p.scale_log2 * kscale;
    float* oz = &o[0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    const int vwq = wsub, vq = lane & 3, vw = lane >> 2;
    const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
    const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
    const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
    const int stj = lane & 7, stm = lane >> 3;
    const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
    const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)(smem_u32(S.q8s) >> 4) | 0x10000u, 0);
    const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k[wgi]) + hk * 64) >> 4) | 0x10000u, 0);
    const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
    const uint64_t vdesc = desc_sw64(smem_u32(S.vt[wgi]));
    uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    mbar_wait_full(&S.mb[wgi], 0);
    C8TS(3, 0);
    C8TS(4, 384);
    float s[32];
    wgmma_fence();
    {
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (klo0 + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
    }
    wgmma_commit();
    {   // this head's V tile -> V^T (FP8, keys in P-register order)
      const uint32_t vsrc = smem_u32(S.v[wgi]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
        stsm_x4(smem_u32(S.vt[wgi]) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                prmt(r2, r3, vsel1));
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    // causal mask (no window mask in [M0, seq + 8)): key pos visible to token pj iff pos <= pj
    if (t0 + 63 > seq) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (t0 + 8 * nt + 2 * tig + e > pj) s[4 * nt + 2 * hf + e] = -INFINITY;
      }
    }
    float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    mlo = quad_max(mlo) * ssc;
    mhi = quad_max(mhi) * ssc;
    const float dlo = (mlo == -INFINITY) ? 0.f : (LEX_ON ? lex_off(mlo) : mlo),
                dhi = (mhi == -INFINITY) ? 0.f : (LEX_ON ? lex_off(mhi) : mhi);
    cr[0] = dlo; cr[1] = dhi;
    fence_proxy_async();   // V^T written with st.shared (stmatrix), read by the PV wgmma
    wgsync(wgi);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const float* sv = s + 16 * kk;
      if constexpr (LEX_ON) {   // attn_w2 LEX
        LEX_PACKL(pa[kk], sv, 8.f * ssc, lex_bias(dlo), lex_bias(dhi));
      } else {
      pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
      pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
      pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
      pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
      }
    }
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    wgmma_fence();
    wgmma_m64n72k32_e4m3(oz, lacc, pa[0], vdesc);
    wgmma_m64n72k32_e4m3(oz, lacc, pa[1], vdesc + 2);
    wgmma_commit();
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    C8TS(5, 0);
    C8TS(6, 384);
  }
  // ---- warpgroup partial into shared memory: FP32 o at the fixed reference 2^0, plus its weight l ----
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const float f = (t0 < end) ? ex2(fminf(cr[hf], 126.f)) : 0.f;
    const float lsum = quad_sum(0.25f * lacc[2 * hf]);
    const int row = (2 * wsub + hf) * 8 + g;
#pragma unroll
    for (int t = 0; t < 8; ++t)   // natural dims: n-tile t, column c <-> dim 8 t + 2 tig + c
      *reinterpret_cast<float2*>(&S.pf[wgi][row][8 * t + 2 * tig]) = make_float2(o[t][2 * hf] * f, o[t][2 * hf + 1] * f);
    if (tig == 0) S.pw[wgi][row] = lsum * f;
  }
  __syncthreads();
  C8TS(7, 0);
  {   // combine the 4 tiles (sum_w o_w, sum_w l_w); push row (token j, local head h8) in FP32 to owner
    const int row = tid >> 3, c8 = tid & 7, j = row >> 3, h8 = row & 7;
    const float4 u0 = *reinterpret_cast<const float4*>(&S.pf[0][row][8 * c8]), v0 = *reinterpret_cast<const float4*>(&S.pf[0][row][8 * c8 + 4]);
    const float4 u1 = *reinterpret_cast<const float4*>(&S.pf[1][row][8 * c8]), v1 = *reinterpret_cast<const float4*>(&S.pf[1][row][8 * c8 + 4]);
    const float4 u2 = *reinterpret_cast<const float4*>(&S.pf[2][row][8 * c8]), v2 = *reinterpret_cast<const float4*>(&S.pf[2][row][8 * c8 + 4]);
    const float4 u3 = *reinterpret_cast<const float4*>(&S.pf[3][row][8 * c8]), v3 = *reinterpret_cast<const float4*>(&S.pf[3][row][8 * c8 + 4]);
    const float a[8] = {u0.x + u1.x + u2.x + u3.x, u0.y + u1.y + u2.y + u3.y, u0.z + u1.z + u2.z + u3.z, u0.w + u1.w + u2.w + u3.w, v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y, v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w};
    const float lq = S.pw[0][row] + S.pw[1][row] + S.pw[2][row] + S.pw[3][row];
    const int own = hk * 8 + h8;
    const uint32_t mbr = c16_mapa(smem_u32(&S.mb[4]), own);
    c16_sta4(c16_mapa(smem_u32(&S.rc[pp][j][8 * c8]), own), make_float4(a[0], a[1], a[2], a[3]), mbr);
    c16_sta4(c16_mapa(smem_u32(&S.rc[pp][j][8 * c8 + 4]), own), make_float4(a[4], a[5], a[6], a[7]), mbr);
    if (c8 == 0) c16_sta1(c16_mapa(smem_u32(&S.rc[pp][j][64]), own), lq, mbr);
  }
  C8TS(8, 0);
  // ---- owner (query head rank): warp j = token j; the oldest keys on CUDA cores (lane groups of 4 = one key), then the
  // 8 parts ----
  if (warp < 8) {
    const int j = warp, h8 = rank & 7;
    const float2 gt = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&S.graw[j][2 * lane]));
    const float sg0 = sigm(gt.x), sg1 = sigm(gt.y);
    float ox = 0.f, oy = 0.f, lx = 0.f;
#if C8V_XP
    if (X0 < M0) {   // (block-uniform) q of (token j, head rank) in fp32: lane (e, q4) holds dims 16 q4 .. of key slot e
      const int e = lane >> 2, q4 = lane & 3;
      float x[16];
      c16_unpack16(*reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4]), *reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4 + 8]), x);
      float ss = 0.f;
#pragma unroll
      for (int d = 0; d < 16; ++d) ss += x[d] * x[d];
      ss = quad_sum(ss);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int d = 0; d < 16; ++d) x[d] *= r;
      if (p.rope) {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const float c = S.cs[j][q4 * 8 + d], sn = S.sn[j][q4 * 8 + d];
          const float a0 = x[2 * d], a1 = x[2 * d + 1];
          x[2 * d] = a0 * c - a1 * sn;
          x[2 * d + 1] = a0 * sn + a1 * c;
        }
      }
      mbar_wait_full(&S.mb[3], 0);   // (the old keys' copies went with the last tile's group)
      const int kpos = X0 + e;
      const bool ok = kpos < M0 && kpos >= seq + j + 1 - p.window;
      float dsum = 0.f;
      {
        const uint4 kr = *reinterpret_cast<const uint4*>(&S.xk[e][16 * q4]);
        const uint32_t kw[4] = {kr.x, kr.y, kr.z, kr.w};
#pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(hh ? (kw[w4] >> 16) : (kw[w4] & 0xffffu)), __NV_E4M3);
            const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kh));
            dsum = fmaf(x[4 * w4 + 2 * hh], kf.x, dsum);
            dsum = fmaf(x[4 * w4 + 2 * hh + 1], kf.y, dsum);
          }
        }
      }
      dsum = quad_sum(dsum);
      const float pe = ok ? ex2(dsum * p.scale_log2 * kscale) : 0.f;   // (fixed reference 2^0)
      float lsum = pe;   // (the 4 lanes of a key group hold the same pe: xor over the groups gives every lane the sum)
#pragma unroll
      for (int x2 = 4; x2 < 32; x2 <<= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, x2);
      lx = lsum;
#pragma unroll
      for (int e2 = 0; e2 < 7; ++e2) {
        if (e2 >= M0 - X0) break;   // (uniform; rows past the old keys are not loaded)
        const float pv = __shfl_sync(0xffffffffu, pe, 4 * e2);
        const __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(&S.xv[e2][2 * lane]), __NV_E4M3);
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
        ox = fmaf(pv, vf.x, ox);
        oy = fmaf(pv, vf.y, oy);
      }
    }
#else
    if (X0 < M0) {   // (serial: lane = dims 2 lane, 2 lane + 1; one warp-reduced dot per key)
      const float2 qv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&S.qraw[j][h8][2 * lane]));
      float ss = qv.x * qv.x + qv.y * qv.y;
#pragma unroll
      for (int x = 16; x >= 1; x >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      float q0 = qv.x * r, q1 = qv.y * r;
      if (p.rope) {
        const float c = S.cs[j][lane], sn = S.sn[j][lane];
        const float a0 = q0, a1 = q1;
        q0 = a0 * c - a1 * sn;
        q1 = a0 * sn + a1 * c;
      }
      const float ssc = p.scale_log2 * kscale;
      mbar_wait_full(&S.mb[3], 0);
      for (int e = 0; e < M0 - X0; ++e) {
        const int kpos = X0 + e;
        if (kpos < seq + j + 1 - p.window) continue;
        const __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(&S.xk[e][2 * lane]), __NV_E4M3);
        const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kh));
        float d = q0 * kf.x + q1 * kf.y;
#pragma unroll
        for (int x = 16; x >= 1; x >>= 1) d += __shfl_xor_sync(0xffffffffu, d, x);
        const float pw = ex2(d * ssc);
        const __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(&S.xv[e][2 * lane]), __NV_E4M3);
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
        ox = fmaf(pw, vf.x, ox);
        oy = fmaf(pw, vf.y, oy);
        lx += pw;
      }
    }
#endif
    mbar_wait_full(&S.mb[4], 0);
    C8TS(9, 0);
    float ax = ox, ay = oy, ls = lx;
#pragma unroll
    for (int s2 = 0; s2 < 8; ++s2) {   // o = sum_s o_s; l = sum_s l_s
      const float2 u = *reinterpret_cast<const float2*>(&S.rc[s2][j][2 * lane]);
      ax += u.x; ay += u.y; ls += S.rc[s2][j][64];
    }
    const float inv = ls > 0.f ? __fdividef(vscale, ls) : 0.f;
    const float y0 = pr8(ax * inv), y1 = pr8(ay * inv);
    float sq = y0 * y0 + y1 * y1;
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, x);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (ix_t)j * (p.Hq * 64) + rank * 64 + 2 * lane) =
        __floats2bfloat162_rn(y0 * rq * sg0, y1 * rq * sg1);
    C8TS(10, 0);
  }
}

bool c8v_launch(const Params& p, cudaStream_t stream) {
  static int state = 0;
  static int smem = 0;
  auto config = [&](cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr) {
    cfg = cudaLaunchConfig_t{};
    cfg.gridDim = dim3(16, 1, 1);
    cfg.blockDim = dim3(512, 1, 1);
    cfg.dynamicSmemBytes = smem;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 16;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  };
  if (state == 0) {
    smem = (int)sizeof(C8VSmem) + 1024 + C8V_SPAD;
    state = 1;
    int ncl = 0;
    cudaLaunchConfig_t cfg;
    cudaLaunchAttribute attr[1];
    config(cfg, attr);
    if (cudaFuncSetAttribute(c8v_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
        cudaFuncSetAttribute(c8v_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess ||
        cudaOccupancyMaxActiveClusters(&ncl, c8v_kernel, &cfg) != cudaSuccess || ncl < 1)
      state = -1;
    cudaGetLastError();
  }
  if (state != 1) return false;
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  config(cfg, attr);
  cfg.stream = stream;
  return cudaLaunchKernelEx(&cfg, c8v_kernel, p) == cudaSuccess;
}

struct C2VSmem {
  uint8_t k[2][STAGE_BYTES];     // tile w's keys: 64 rows x 128 B (both heads' layout, 128B swizzle; head hk's half filled)
  uint8_t v[2][STAGE_BYTES];
  uint8_t vt[2][4608];           // warpgroup w's V^T (72 x 64, 64B swizzle; rows 64..71 = e4m3 ones)
  uint8_t q8s[4096];             // the head's 64 query rows (j * 8 + local head), e4m3, 64B swizzle (wgmma A)
  alignas(16) float pf[2][64][72];   // per-warpgroup partials: FP32 o at reference 2^0 | pad
  float pw[2][64];               // their weights l (fixed reference 2^0)
  alignas(16) float rc[16][2][68];   // owner: [source part][local token][64 fp32 o | l | pad]
  __nv_bfloat16 qraw[8][8][64];  // [token][local head][dim]
  __nv_bfloat16 kraw[8][64];     // the block's new key / value rows (head hk)
  __nv_bfloat16 vraw[8][64];
  __nv_bfloat16 graw[4][64];     // owner: gate rows of its 4 (token, head) rows
  uint8_t xk[8][64];             // owner: the <= 7 oldest keys' K / V (head hk)
  uint8_t xv[8][64];
  float cs[8][32], sn[8][32];
  float ifq[32];
  float scl[4];
  long long cloc[8];
  uint64_t mb[8];                // 0..1 tile w landed, 4 partials received, 5 small inputs landed
};

// w21: q_len 8 sliding, one cluster per KV head: 16 CTAs x 128 keys of the head, 2 warpgroups.
// w62: one cluster per (KV head, token parity grp): a row needs all keys, not the other rows, so rows of the two parities need no merge. Each CTA keeps its 128 keys
// (K / V are read by both clusters of a head) and 32 rows, one per thread: slots m = 16 (token >> 1) + head, hf = 0 only. Owner rank o = 2 h8 + (token >> 3) of 2 rows.
// Odd warps push nothing, so warps 1 and 3 own the rows and start the oldest keys at the CTA barrier, beside the pushes.
__global__ void __launch_bounds__(320, 1) c2v_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t c8_raw[];
  C2VSmem& S = *reinterpret_cast<C2VSmem*>(c8_raw + ((1024u - (smem_u32(c8_raw) & 1023u)) & 1023u));
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wgi = warp >> 2, wsub = warp & 3;    // warpgroup = tile, warp in the warpgroup = m16 slice (tokens 2 wsub, +1)
  const int g = lane >> 2, tig = lane & 3;
  uint32_t rank_u;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_u));
  const int rank = (int)rank_u;
  const int hk = blockIdx.y >> 1, grp = blockIdx.y & 1, pp = rank;
  C8TS(0, 0);
  C8SM();
  constexpr int L = 8;
  // ---- t0: cache_seqlens + the speculated length's page indices (one request: table width = seq + 8) ----
  const int seq_ld = c16_ldi(p.seq_lens);
  int seq = p.max_pages - L;
  const int r_t = tid >> 2, cc_t = tid & 3;   // K/V copies: row, 16-B chunk of the head's half
  int idx[2], xidx = 0;
  int M0, X0, start, end;
  auto range = [&](int sq) {
    M0 = max(0, sq + L - p.window);   // (window <= 2048: [M0, sq + 8) is at most 2048 keys)
    X0 = max(0, sq + 1 - p.window);
    start = M0 + 128 * pp;
    end = sq + L;
  };
  auto load_idx = [&](int sq) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int pos = start + 64 * k + r_t;
      idx[k] = 0;
      if (tid < 256 && pos < sq) idx[k] = c16_ldi(p.page_table + pos);
    }
    xidx = 0;
    if (tid < 28 && X0 + (tid >> 2) < M0) xidx = c16_ldi(p.page_table + X0 + (tid >> 2));
  };
  range(seq);
  load_idx(seq);
  {   // small inputs, one CTA copy: q (8 tokens x the head's 8 query rows), new K / V rows, gate rows of the owned head,
      // RoPE frequencies, scales, cache rows of the new tokens
    const int j = tid >> 5, h8 = (tid >> 2) & 7, c4 = tid & 3;
#pragma unroll
    for (int c = 2 * c4; c < 2 * c4 + 2; ++c)
      if (tid < 256 && (j & 1) == grp) cp_async16(smem_u32(&S.qraw[j][h8][c * 8]), p.qkv + (ix_t)j * p.ld_qkv + (hk * 8 + h8) * 64 + c * 8, 16);
    if (tid < 64) {
      cp_async16(smem_u32(&S.kraw[tid >> 3][(tid & 7) * 8]), p.qkv + (ix_t)(tid >> 3) * p.ld_qkv + p.Hq * 64 + hk * 64 + (tid & 7) * 8, 16);
    } else if (tid < 128) {
      const int t2 = tid - 64;
      cp_async16(smem_u32(&S.vraw[t2 >> 3][(t2 & 7) * 8]), p.qkv + (ix_t)(t2 >> 3) * p.ld_qkv + (p.Hq + p.Hkv) * 64 + hk * 64 + (t2 & 7) * 8, 16);
    } else if (tid < 160) {
      const int t2 = tid - 128;
      cp_async16(smem_u32(&S.graw[t2 >> 3][(t2 & 7) * 8]), p.qkv + (ix_t)(2 * ((rank & 1) * 2 + ((t2 >> 3) & 1)) + grp) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (hk * 8 + (rank >> 1)) * 64 + (t2 & 7) * 8, 16);
    } else if (tid >= 192 && tid < 200) {
      if (p.rope) cp_async16(smem_u32(&S.ifq[(tid - 192) * 4]), p.inv_freq + (tid - 192) * 4, 16);
    } else if (tid == 200) {
      cp_async4(smem_u32(&S.scl[0]), p.k_scale);
    } else if (tid == 201) {
      cp_async4(smem_u32(&S.scl[1]), p.v_scale);
    } else if (tid >= 204 && tid < 208) {
      cp_async16(smem_u32(&S.cloc[2 * (tid - 204)]), p.cache_loc + 2 * (tid - 204), 16);
    }
  }
  if (tid == 0) {
#pragma unroll
    for (int k = 0; k < 2; ++k) mbar_init_n(&S.mb[k], 256);
    mbar_init_n(&S.mb[4], 1);
    mbar_init_n(&S.mb[5], 320);
    mbar_fence_init();
    mbar_expect_tx(&S.mb[4], 16 * 2 * (W188_C2V ? 132 : 260));   // 16 source parts x 2 rows x (64 fp32 + l; w188 C2V: 64 bf16 + l)
  }
  // ones rows of this warpgroup's V^T (row sums from the PV wgmma)
  if (tid < 256 && (tid & 127) < 64) *reinterpret_cast<uint2*>(&S.vt[wgi][4096 + (tid & 63) * 8]) = make_uint2(0x38383838u, 0x38383838u);
  __syncthreads();
  cp_async_mbar_arrive(&S.mb[5]);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (seq_ld != seq) {   // speculation missed: the real length's indices
    seq = seq_ld;
    range(seq);
    load_idx(seq);
  }
  C8TS(1, 0);
  // ---- K / V copies, pass k = tile k (cached rows copy, rows past the block zero-fill, the new rows come below);
  // the <= 7 oldest keys with the last pass ----
  if (tid < 256) {
    const int pcol = hk * 64 + cc_t * 16;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int pos = start + 64 * k + r_t;
      const bool cached = pos < seq;
      const bool doit = cached || (pos >= end && start + 64 * k < end);
#pragma unroll
      for (int kind_t = 0; kind_t < 2; ++kind_t) {
        uint8_t* dst = (kind_t ? S.v[k] : S.k[k]) + r_t * ROWB + (((hk * 4 + cc_t) ^ (r_t & 7)) << 4);
        cp_async16_pred(smem_u32(dst), (kind_t ? p.v_cache : p.k_cache) + (int64_t)idx[k] * p.row_bytes + pcol, cached ? 16 : 0, doit);
        if (k == 1 && tid < 28 && X0 + (tid >> 2) < M0)
          cp_async16(smem_u32((kind_t ? &S.xv[0][0] : &S.xk[0][0]) + (tid >> 2) * 64 + cc_t * 16),
                     (kind_t ? p.v_cache : p.k_cache) + (int64_t)xidx * p.row_bytes + pcol, 16);
      }
      cp_async_mbar_arrive(&S.mb[k]);
    }
  }
  C8TS(2, 0);
  // ---- RoPE table of the 8 positions, then q (e4m3 A tile) and the new K / V rows ----
  mbar_wait_full(&S.mb[5], 0);
  const float kscale = S.scl[0], vscale = S.scl[1];
  if (tid < 256) {
    const int j = tid >> 5, i = tid & 31;
    float sv = 0.f, cv = 1.f;
    if (p.rope) {
      const float ang = (float)(seq + j) * S.ifq[i];
      const float kr = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kr, 6.25f, ang);
      rr = fmaf(-kr, 0.03318530693650246f, rr);
      rr = fmaf(-kr, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
    }
    S.cs[j][i] = cv;
    S.sn[j][i] = sv;
  }
  __syncthreads();
  if (tid < 256 && ((tid >> 5) & 1) != grp) {   // (a token of the other parity)
  } else if (tid < 256) {   // q: row r4 = (j >> 1) * 16 + local head, 4 threads per row (16 dims each)
    const int r4t = tid >> 2, q4 = tid & 3, j = r4t >> 3, h8 = r4t & 7, r4 = r4t - 8 * grp;
    float x[16];
    c16_unpack16(*reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4]), *reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4 + 8]), x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float c = S.cs[j][q4 * 8 + e], sn = S.sn[j][q4 * 8 + e];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    *reinterpret_cast<uint4*>(S.q8s + r4 * 64 + ((q4 ^ ((r4 >> 1) & 3)) << 4)) =
        make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                   e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
  }
  else if (seq + 7 >= start && seq < start + 128) {   // the block's new key (rows 0..7) / value (rows 8..15) rows of head hk
    const int t2 = tid - 256, rr = t2 >> 2, q4 = t2 & 3, j = rr & 7;
    const bool isk = rr < 8;
    const __nv_bfloat16* src = isk ? &S.kraw[j][16 * q4] : &S.vraw[j][16 * q4];
    float x[16];
    c16_unpack16(*reinterpret_cast<const uint4*>(src), *reinterpret_cast<const uint4*>(src + 8), x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    float sc;
    if (isk) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float c = S.cs[j][q4 * 8 + e], sn = S.sn[j][q4 * 8 + e];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    const uint4 e8 = make_uint4(e4m3x4f(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), e4m3x4f(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc),
                                e4m3x4f(x[8] * sc, x[9] * sc, x[10] * sc, x[11] * sc), e4m3x4f(x[12] * sc, x[13] * sc, x[14] * sc, x[15] * sc));
    const int pos = seq + j;
    if (pos >= start && pos < start + 128) {   // this CTA's range holds it: cache row + its tile (exactly one CTA per head)
      if (grp == 0) *reinterpret_cast<uint4*>((isk ? p.k_cache : p.v_cache) + (int64_t)S.cloc[j] * p.row_bytes + hk * 64 + 16 * q4) = e8;   // (both parities' tiles, one cache write)
      const int kx = (pos - start) >> 6, kr = (pos - start) & 63;
      *reinterpret_cast<uint4*>((isk ? S.k[kx] : S.v[kx]) + kr * ROWB + (((hk * 4 + q4) ^ (kr & 7)) << 4)) = e8;
    }
  }
  fence_proxy_async();   // q8s, the new K rows, the ones rows (st.shared) are read by wgmma
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every CTA's mbarriers are initialized
  C8TS(13, 0);
  if (tid >= 256) {   // (the new-row warps only join the last barrier)
    __syncthreads();
    return;
  }

  // ---- warpgroup wgi: tile wgi (attn_kernel's q_len 8 tile body, one tile) ----
  float o[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[t][e] = 0.f;
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  float cr[2] = {0.f, 0.f};
  const int t0 = start + 64 * wgi;
  if (t0 < end) {   // (warpgroup-uniform)
    const float ssc = p.scale_log2 * kscale;
    float* oz = &o[0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    const int vwq = wsub, vq = lane & 3, vw = lane >> 2;
    const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
    const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
    const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
    const int stj = lane & 7, stm = lane >> 3;
    const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
    const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)(smem_u32(S.q8s) >> 4) | 0x10000u, 0);
    const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k[wgi]) + hk * 64) >> 4) | 0x10000u, 0);
    const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
    const uint64_t vdesc = desc_sw64(smem_u32(S.vt[wgi]));
    uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    mbar_wait_full(&S.mb[wgi], 0);
    C8TS(3, 0);
    C8TS(4, 384);
#if F16_Q8
    uint32_t sh[16];   // w201: f16 scores
#else
    float s[32];
#endif
    wgmma_fence();
    {
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (klo0 + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
#if F16_Q8
      wgmma_m64n64k32_e4m3_ss_h(sh, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss_h(sh, qd2, kd2, 1);
#else
      wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
#endif
    }
    wgmma_commit();
    {   // this head's V tile -> V^T (FP8, keys in P-register order)
      const uint32_t vsrc = smem_u32(S.v[wgi]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
        stsm_x4(smem_u32(S.vt[wgi]) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                prmt(r2, r3, vsel1));
      }
    }
#if F16_Q8
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(sh[e]));
#else
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
#endif
    // causal mask (no window mask in [M0, seq + 8)): key pos visible to token pj iff pos <= pj
    if (t0 + 63 > seq) {
#pragma unroll
      {
        const int pj = seq + 2 * wsub + grp;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e)
#if F16_Q8
            if (t0 + 8 * nt + 2 * tig + e > pj) sh[2 * nt] = hninf(sh[2 * nt], e);
#else
            if (t0 + 8 * nt + 2 * tig + e > pj) s[4 * nt + e] = -INFINITY;
#endif
      }
    }
#if F16_Q8
    float mlo;
    {   // w201: packed row maximum (row g: even words)
      uint32_t a = sh[0];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) a = hmax2u(a, sh[2 * nt]);
      mlo = hmaxf(a);
    }
#else
    float mlo = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
#endif
    mlo = quad_max(mlo) * ssc;
    const float dlo = (mlo == -INFINITY) ? 0.f : lex_off(mlo);
    cr[0] = dlo;
    fence_proxy_async();   // V^T written with st.shared (stmatrix), read by the PV wgmma
    wgsync(wgi);
#pragma unroll
#if F16_Q8
    for (int kk = 0; kk < 2; ++kk) {   // w201: one HFMA2 per score pair
      const uint32_t* sv = sh + 8 * kk;
      const __half2 sc8h = __float2half2_rn(8.f * ssc), bh = __float2half2_rn(lex_bias(dlo));
      pa[kk][0] = prmt(lexl_h(sv[0], sc8h, bh), lexl_h(sv[2], sc8h, bh), 0x6420u);
      pa[kk][2] = prmt(lexl_h(sv[4], sc8h, bh), lexl_h(sv[6], sc8h, bh), 0x6420u);
    }
#else
    for (int kk = 0; kk < 2; ++kk) {
      const float* sv = s + 16 * kk;
      pa[kk][0] = prmt(lexl(sv[0], sv[1], 8.f * ssc, lex_bias(dlo)), lexl(sv[4], sv[5], 8.f * ssc, lex_bias(dlo)), 0x6420u);
      pa[kk][2] = prmt(lexl(sv[8], sv[9], 8.f * ssc, lex_bias(dlo)), lexl(sv[12], sv[13], 8.f * ssc, lex_bias(dlo)), 0x6420u);
    }
#endif
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    wgmma_fence();
    wgmma_m64n72k32_e4m3(oz, lacc, pa[0], vdesc);
    wgmma_m64n72k32_e4m3(oz, lacc, pa[1], vdesc + 2);
    wgmma_commit();
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    C8TS(5, 0);
    C8TS(6, 384);
  }
  // ---- warpgroup partial into shared memory: FP32 o at the fixed reference 2^0, plus its weight l ----
  {
    const float f = (t0 < end) ? ex2(fminf(cr[0], 126.f)) : 0.f;
    const float lsum = quad_sum(0.25f * lacc[0]);
    const int row = 2 * wsub * 8 + g;
#pragma unroll
    for (int t = 0; t < 8; ++t)   // natural dims: n-tile t, column c <-> dim 8 t + 2 tig + c
      *reinterpret_cast<float2*>(&S.pf[wgi][row][8 * t + 2 * tig]) = make_float2(o[t][0] * f, o[t][1] * f);
    if (tig == 0) S.pw[wgi][row] = lsum * f;
  }
  __syncthreads();
  C8TS(7, 0);
  if (!(warp & 1)) {   // combine the 4 tiles (sum_w o_w, sum_w l_w); push row (slot j, local head h8) in FP32 to owner
    const int row = tid >> 2, c4 = tid & 3, j = row >> 3, h8 = row & 7;
    const int own = 2 * h8 + (j >> 2), jl = (j >> 1) & 1;
    const uint32_t mbr = c16_mapa(smem_u32(&S.mb[4]), own);
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int c8 = 2 * c4 + cc;
      const float4 u0 = *reinterpret_cast<const float4*>(&S.pf[0][row][8 * c8]), v0 = *reinterpret_cast<const float4*>(&S.pf[0][row][8 * c8 + 4]);
      const float4 u1 = *reinterpret_cast<const float4*>(&S.pf[1][row][8 * c8]), v1 = *reinterpret_cast<const float4*>(&S.pf[1][row][8 * c8 + 4]);
      const float a[8] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w, v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w};
      const float lq = S.pw[0][row] + S.pw[1][row];
#if W188_C2V
      c16_sta4u(c16_mapa(smem_u32(&S.rc[pp][jl][4 * c8]), own),   // (w188: dims 8 c8 .. as bf16 words 4 c8 ..)
                make_uint4(w188_bf2(a[0], a[1]), w188_bf2(a[2], a[3]), w188_bf2(a[4], a[5]), w188_bf2(a[6], a[7])), mbr);
#else
      c16_sta4(c16_mapa(smem_u32(&S.rc[pp][jl][8 * c8]), own), make_float4(a[0], a[1], a[2], a[3]), mbr);
      c16_sta4(c16_mapa(smem_u32(&S.rc[pp][jl][8 * c8 + 4]), own), make_float4(a[4], a[5], a[6], a[7]), mbr);
#endif
      if (c8 == 0) c16_sta1(c16_mapa(smem_u32(&S.rc[pp][jl][64]), own), lq, mbr);
    }
  }
  C8TS(8, 0);
  // ---- owner (query head rank): warp j = token j; the oldest keys on CUDA cores (lane groups of 4 = one key), then the
  // 8 parts ----
  if ((warp & 1) && warp < 4) {
    const int jl = warp >> 1, j = 2 * ((rank & 1) * 2 + jl) + grp, h8 = rank >> 1;
    const float2 gt = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&S.graw[jl][2 * lane]));
    const float sg0 = sigm(gt.x), sg1 = sigm(gt.y);
    float ox = 0.f, oy = 0.f, lx = 0.f;
#if C8V_XP
    if (X0 < M0) {   // (block-uniform) q of (token j, head rank) in fp32: lane (e, q4) holds dims 16 q4 .. of key slot e
      const int e = lane >> 2, q4 = lane & 3;
      float x[16];
      c16_unpack16(*reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4]), *reinterpret_cast<const uint4*>(&S.qraw[j][h8][16 * q4 + 8]), x);
      float ss = 0.f;
#pragma unroll
      for (int d = 0; d < 16; ++d) ss += x[d] * x[d];
      ss = quad_sum(ss);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int d = 0; d < 16; ++d) x[d] *= r;
      if (p.rope) {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const float c = S.cs[j][q4 * 8 + d], sn = S.sn[j][q4 * 8 + d];
          const float a0 = x[2 * d], a1 = x[2 * d + 1];
          x[2 * d] = a0 * c - a1 * sn;
          x[2 * d + 1] = a0 * sn + a1 * c;
        }
      }
      mbar_wait_full(&S.mb[1], 0);   // (the old keys' copies went with the last tile's group)
      const int kpos = X0 + e;
      const bool ok = kpos < M0 && kpos >= seq + j + 1 - p.window;
      float dsum = 0.f;
      {
        const uint4 kr = *reinterpret_cast<const uint4*>(&S.xk[e][16 * q4]);
        const uint32_t kw[4] = {kr.x, kr.y, kr.z, kr.w};
#pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(hh ? (kw[w4] >> 16) : (kw[w4] & 0xffffu)), __NV_E4M3);
            const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kh));
            dsum = fmaf(x[4 * w4 + 2 * hh], kf.x, dsum);
            dsum = fmaf(x[4 * w4 + 2 * hh + 1], kf.y, dsum);
          }
        }
      }
      dsum = quad_sum(dsum);
      const float pe = ok ? ex2(dsum * p.scale_log2 * kscale) : 0.f;   // (fixed reference 2^0)
      float lsum = pe;   // (the 4 lanes of a key group hold the same pe: xor over the groups gives every lane the sum)
#pragma unroll
      for (int x2 = 4; x2 < 32; x2 <<= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, x2);
      lx = lsum;
#pragma unroll
      for (int e2 = 0; e2 < 7; ++e2) {
        if (e2 >= M0 - X0) break;   // (uniform; rows past the old keys are not loaded)
        const float pv = __shfl_sync(0xffffffffu, pe, 4 * e2);
        const __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(&S.xv[e2][2 * lane]), __NV_E4M3);
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
        ox = fmaf(pv, vf.x, ox);
        oy = fmaf(pv, vf.y, oy);
      }
    }
#else
    if (X0 < M0) {   // (serial: lane = dims 2 lane, 2 lane + 1; one warp-reduced dot per key)
      const float2 qv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&S.qraw[j][h8][2 * lane]));
      float ss = qv.x * qv.x + qv.y * qv.y;
#pragma unroll
      for (int x = 16; x >= 1; x >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      float q0 = qv.x * r, q1 = qv.y * r;
      if (p.rope) {
        const float c = S.cs[j][lane], sn = S.sn[j][lane];
        const float a0 = q0, a1 = q1;
        q0 = a0 * c - a1 * sn;
        q1 = a0 * sn + a1 * c;
      }
      const float ssc = p.scale_log2 * kscale;
      mbar_wait_full(&S.mb[1], 0);
      for (int e = 0; e < M0 - X0; ++e) {
        const int kpos = X0 + e;
        if (kpos < seq + j + 1 - p.window) continue;
        const __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(&S.xk[e][2 * lane]), __NV_E4M3);
        const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kh));
        float d = q0 * kf.x + q1 * kf.y;
#pragma unroll
        for (int x = 16; x >= 1; x >>= 1) d += __shfl_xor_sync(0xffffffffu, d, x);
        const float pw = ex2(d * ssc);
        const __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(&S.xv[e][2 * lane]), __NV_E4M3);
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
        ox = fmaf(pw, vf.x, ox);
        oy = fmaf(pw, vf.y, oy);
        lx += pw;
      }
    }
#endif
    mbar_wait_full(&S.mb[4], 0);
    C8TS(9, 0);
    float ax = ox, ay = oy, ls = lx;
#pragma unroll
    for (int s2 = 0; s2 < 16; ++s2) {   // o = sum_s o_s; l = sum_s l_s
#if W188_C2V
      const uint32_t w = __float_as_uint(S.rc[s2][jl][lane]);   // (w188: bf16 dims 2 lane, 2 lane + 1)
      ax += w188_lo(w); ay += w188_hi(w); ls += S.rc[s2][jl][64];
#else
      const float2 u = *reinterpret_cast<const float2*>(&S.rc[s2][jl][2 * lane]);
      ax += u.x; ay += u.y; ls += S.rc[s2][jl][64];
#endif
    }
    const float inv = ls > 0.f ? __fdividef(vscale, ls) : 0.f;
    const float y0 = pr8(ax * inv), y1 = pr8(ay * inv);
    float sq = y0 * y0 + y1 * y1;
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, x);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (ix_t)j * (p.Hq * 64) + (hk * 8 + h8) * 64 + 2 * lane) =
        __floats2bfloat162_rn(y0 * rq * sg0, y1 * rq * sg1);
    C8TS(10, 0);
  }
}

bool c2v_launch(const Params& p, cudaStream_t stream) {
  static int state = 0;
  static int smem = 0;
  auto config = [&](cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr) {
    cfg = cudaLaunchConfig_t{};
    cfg.gridDim = dim3(16, 4, 1);   // one cluster per (KV head, token parity)
    cfg.blockDim = dim3(320, 1, 1);
    cfg.dynamicSmemBytes = smem;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 16;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  };
  if (state == 0) {
    smem = max((int)sizeof(C2VSmem) + 1024, 120000);
    state = 1;
    int ncl = 0;
    cudaLaunchConfig_t cfg;
    cudaLaunchAttribute attr[1];
    config(cfg, attr);
    if (cudaFuncSetAttribute(c2v_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
        cudaFuncSetAttribute(c2v_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess ||
        cudaOccupancyMaxActiveClusters(&ncl, c2v_kernel, &cfg) != cudaSuccess || ncl < 4)
      state = -1;
    cudaGetLastError();
  }
  if (state != 1) return false;
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  config(cfg, attr);
  cfg.stream = stream;
  return cudaLaunchKernelEx(&cfg, c2v_kernel, p) == cudaSuccess;
}

// ===== attn_cb CBD: q_len 1, page size 1, one KV pair, sliding window <= 2048, several requests: one cluster of CS CTAs
// per request (grid CS x B, cluster CS x 1). CTA r of a cluster takes keys [lo + KPC r, lo + KPC r + KPC) (KPC = 2048 / CS:
// NT = KPC / 64 tiles) and owns output rows (query heads) R r .. R r + R - 1 (R = 16 / CS). Warps = (KV head, tile): each
// warp attends its head's 64 keys of one tile (attn_c16's q_len 1 tile body, 8 n-tiles), waiting only for its tile's
// mbarrier. Prologue as attn_c16 (several requests: the length, then its page indices; each thread issues its own K / V
// rows; small inputs one cp.async copy per CTA). Merge: fixed reference 2^0, the CTA's tiles summed in shared memory, one
// st.async per (row, 4 dims) into the row's owner CTA (complete_tx), the owner warp sums CS sources, normalizes,
// RMSNorm * sigmoid(gate), stores. No global workspace, counter or grid-wide wait.
#ifndef CB_SMEM
#define CB_SMEM 0           // dynamic shared memory request floor (> ~114 KB forces one CTA per SM)
#endif
#ifndef CBD8_NKW
#define CBD8_NKW 64         // keys per warp of the cluster-8 kernel (64: 8 warps, 32: 16 warps)
#endif
#ifndef CBD4_NKW
#define CBD4_NKW 64         // keys per warp of the cluster-4 kernel (64: 16 warps)
#endif
#ifndef CB_FIT
#define CB_FIT 1            // 1: launch only if all B clusters are co-resident (cudaOccupancyMaxActiveClusters >= B)
#endif
#if defined(FX_TS) && FX_TS
#define CBTS(k, t_) do { if (p.dbg && threadIdx.x == (t_)) { unsigned long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) :: "memory"); p.dbg[(blockIdx.x + CS * blockIdx.y) * 32 + (k)] = (long long)_t; } } while (0)
#define CBSM() do { if (p.dbg && threadIdx.x == 0) { unsigned _s; asm volatile("mov.u32 %0, %%smid;" : "=r"(_s)); p.dbg[(blockIdx.x + CS * blockIdx.y) * 32 + 11] = (long long)_s; p.dbg[(blockIdx.x + CS * blockIdx.y) * 32 + 18] = (long long)p.ncl; } } while (0)
#else
#define CBTS(k, t_) do {} while (0)
#define CBSM() do {} while (0)
#endif

template <int CS>
struct CBDCfg {
  static constexpr int NKW = CS == 8 ? CBD8_NKW : CBD4_NKW;   // keys per warp
  static constexpr int KPC = 2048 / CS;      // keys per CTA
  static constexpr int NT = KPC / 64;        // tiles per CTA
  static constexpr int NG = KPC / NKW;       // key groups per CTA
  static constexpr int NW = 2 * NG;          // warps: (KV head, key group)
  static constexpr int NTH = 32 * NW;
  static constexpr int R = 16 / CS;          // output rows owned per CTA
  static constexpr int IP = KPC * 8 / NTH;   // K / V issue passes per thread (rows r0 + (NTH / 8) k)
  static constexpr int PPT = 512 / NTH;      // passes per tile
  static_assert(PPT >= 1 && IP == NT * PPT, "issue passes must tile the tiles");
  static_assert(NKW == 32 || NKW == 64, "keys per warp");
};

template <int CS>
struct CBDSmem {
  uint8_t k[CBDCfg<CS>::KPC * ROWB];   // this CTA's keys (rows swizzled as the pipeline stages: chunk c at c ^ (row & 7))
  uint8_t v[CBDCfg<CS>::KPC * ROWB];
  float pb[CBDCfg<CS>::NG][16][72];    // per key group partials, rows = the pair's 16 query heads (padded stride)
  float pl[CBDCfg<CS>::NG][16];
  float rcv[CS][CBDCfg<CS>::R][68];    // owner: [source rank][owned row][64 dims | l | pad]
  uint64_t mb[CBDCfg<CS>::NT + 2];     // tiles landed, every source's partial received, small inputs landed
  alignas(16) __nv_bfloat16 qs[16][64];
  alignas(16) __nv_bfloat16 ks[2][64];
  alignas(16) __nv_bfloat16 vs[2][64];
  alignas(16) float ifq[32];
  float scl[4];
};

template <int CS>
__global__ void __launch_bounds__(CBDCfg<CS>::NTH, 1) cbd_kernel(const __grid_constant__ Params p) {
  using C = CBDCfg<CS>;
  constexpr int NT = C::NT, NTH = C::NTH, R = C::R, IP = C::IP, PPT = C::PPT, KPC = C::KPC, NKW = C::NKW, NG = C::NG;
  extern __shared__ __align__(128) uint8_t cb_raw[];
  CBDSmem<CS>& S = *reinterpret_cast<CBDSmem<CS>*>(cb_raw);
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int hk = warp & 1, kq = warp >> 1;   // KV head, key group (NKW keys)
  uint32_t rank_u;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_u));
  const int rank = (int)rank_u;
  CBTS(0, 0);
  CBSM();
  const int b = blockIdx.y;
  const __nv_bfloat16* qkvb = p.qkv + (size_t)b * p.ld_qkv;
  const int* ptb = p.page_table + (size_t)b * p.max_pages;
  const int ch = tid & 7, r0 = tid >> 3;   // K / V issue: 16-byte chunk ch of rows r0 + (NTH / 8) k
  const int seq_ld = c16_ldi(p.seq_lens + b);
  {   // small inputs: one copy per CTA (q rows, new K / V rows, RoPE frequencies, scales)
    if (tid < 160) {
      const int t = tid < 128 ? tid : tid < 144 ? tid - 128 : tid - 144;
      const __nv_bfloat16* src = qkvb + (tid < 128 ? 0 : tid < 144 ? p.Hq * 64 : (p.Hq + p.Hkv) * 64) + t * 8;
      const uint32_t dst = (tid < 128 ? smem_u32(&S.qs[0][0]) : tid < 144 ? smem_u32(&S.ks[0][0]) : smem_u32(&S.vs[0][0])) + t * 16;
      cp_async16(dst, src, 16);
    } else if (tid < 168) {
      if (p.rope) cp_async16(smem_u32(&S.ifq[0]) + (tid - 160) * 16, p.inv_freq + (tid - 160) * 4, 16);
    } else if (tid == 168) {
      cp_async4(smem_u32(&S.scl[0]), p.k_scale);
    } else if (tid == 169) {
      cp_async4(smem_u32(&S.scl[1]), p.v_scale);
    }
  }
  const long long cloc = c16_ldl(reinterpret_cast<const long long*>(p.cache_loc) + b);
  uint32_t gate2 = 0;
  if (warp < R) gate2 = c16_ldu(qkvb + (p.Hq + 2 * p.Hkv) * 64 + (rank * R + warp) * 64 + 2 * lane);
  // ---- the length, then its page indices (two trips) ----
  const int seq = seq_ld;
  const int lo = max(0, seq + 1 - p.window);
  const int start = lo + rank * KPC;
  const int end = min(seq + 1, start + KPC);
  const int cend = min(end, seq);
  int idx[IP];
#pragma unroll
  for (int k = 0; k < IP; ++k) {
    const int pos = start + r0 + (NTH / 8) * k;
    idx[k] = 0;
    if (pos < cend) idx[k] = c16_ldi(ptb + pos);
  }
  if (tid == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t) mbar_init_n(&S.mb[t], NTH);
    mbar_init_n(&S.mb[NT], 1);
    mbar_init_n(&S.mb[NT + 1], NTH);
    mbar_fence_init();
    mbar_expect_tx(&S.mb[NT], CS * R * (W188_CBD ? 132 : 260));   // (its one arrival + the bytes of all sources' partials)
  }
  __syncthreads();
  cp_async_mbar_arrive(&S.mb[NT + 1]);   // (the small-input copies above)
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // (mbarrier inits fenced above)
  CBTS(1, 0);
  // ---- K / V rows: cached rows copy, rows past the range zero-fill in tiles that hold keys (masked out of S; V must
  // be finite), the block's new row is written by its warps below ----
  {
    const uint32_t kb = smem_u32(S.k), vb = smem_u32(S.v);
#pragma unroll
    for (int k = 0; k < IP; ++k) {
      const int r = r0 + (NTH / 8) * k, pos = start + r;
      const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
      const bool cached = pos < cend;
      const bool doit = cached || (pos >= end && start + (r & -NKW) < end);
      const int64_t off = (int64_t)idx[k] * p.row_bytes + ch * 16;
      cp_async16_pred(kb + so, p.k_cache + off, cached ? 16 : 0, doit);
      cp_async16_pred(vb + so, p.v_cache + off, cached ? 16 : 0, doit);
      if ((k + 1) % PPT == 0) cp_async_mbar_arrive(&S.mb[k / PPT]);
      if (k == PPT - 1) CBTS(2, 0);
    }
  }
  CBTS(12, 0);
  mbar_wait_full(&S.mb[NT + 1], 0);
  const float kscale = S.scl[0], vscale = S.scl[1];
  const uint4 ifa = *reinterpret_cast<const uint4*>(&S.ifq[8 * tig]), ifb = *reinterpret_cast<const uint4*>(&S.ifq[8 * tig + 4]);
  const uint4 qra = *reinterpret_cast<const uint4*>(&S.qs[hk * 8 + g][16 * tig]), qrb = *reinterpret_cast<const uint4*>(&S.qs[hk * 8 + g][16 * tig + 8]);
  float cs8[8], sn8[8];
  if (p.rope) {
    const float ifr[8] = {__uint_as_float(ifa.x), __uint_as_float(ifa.y), __uint_as_float(ifa.z), __uint_as_float(ifa.w),
                          __uint_as_float(ifb.x), __uint_as_float(ifb.y), __uint_as_float(ifb.z), __uint_as_float(ifb.w)};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float ang = (float)seq * ifr[e];
      const float kr = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kr, 6.25f, ang);
      rr = fmaf(-kr, 0.03318530693650246f, rr);
      rr = fmaf(-kr, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sn8[e], &cs8[e]);
    }
  }
  uint32_t qa[4][2];
  {
    float x[16];
    c16_unpack16(qra, qrb, x);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss = quad_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * cs8[e] - a1 * sn8[e];
        x[2 * e + 1] = a0 * sn8[e] + a1 * cs8[e];
      }
    }
    const float sl2 = p.scale_log2 * kscale;
    uint32_t w[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) w[e] = pack_h2(x[2 * e] * sl2, x[2 * e + 1] * sl2);
    qa[0][0] = w[0]; qa[0][1] = w[2]; qa[1][0] = w[1]; qa[1][1] = w[3];
    qa[2][0] = w[4]; qa[2][1] = w[6]; qa[3][0] = w[5]; qa[3][1] = w[7];
  }
  CBTS(13, 0);
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every CTA's mbarriers are initialized
  CBTS(14, 0);
  // ---- the block's new token (row rn of this CTA): its key group's two warps build their head's K / V row ----
  const int rn = seq - start;
  if (rn >= 0 && rn < KPC && rn / NKW == kq) {   // (warp-uniform)
    float y[16];
    const __nv_bfloat16* nrs = (g == 0 ? &S.ks[hk][0] : &S.vs[hk][0]) + 16 * tig;   // (lanes g >= 2: unused values)
    const uint4 nra = *reinterpret_cast<const uint4*>(nrs), nrb = *reinterpret_cast<const uint4*>(nrs + 8);
    c16_unpack16(nra, nrb, y);
    float s2 = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) s2 += y[e] * y[e];
    s2 = quad_sum(s2);
    float sc;
    if (g == 0) {
      const float r = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) y[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float a0 = y[2 * e], a1 = y[2 * e + 1];
          y[2 * e] = a0 * cs8[e] - a1 * sn8[e];
          y[2 * e + 1] = a0 * sn8[e] + a1 * cs8[e];
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    if (g < 2) {
      const uint4 e8 = make_uint4(e4m3x4f(y[0] * sc, y[1] * sc, y[2] * sc, y[3] * sc),
                                  e4m3x4f(y[4] * sc, y[5] * sc, y[6] * sc, y[7] * sc),
                                  e4m3x4f(y[8] * sc, y[9] * sc, y[10] * sc, y[11] * sc),
                                  e4m3x4f(y[12] * sc, y[13] * sc, y[14] * sc, y[15] * sc));
      *reinterpret_cast<uint4*>((g == 0 ? S.k : S.v) + rn * ROWB + (((hk * 4 + tig) ^ (rn & 7)) << 4)) = e8;
      *reinterpret_cast<uint4*>((g == 0 ? p.k_cache : p.v_cache) + cloc * p.row_bytes + hk * 64 + 16 * tig) = e8;
    }
    __syncwarp();
  }
  // ---- this warp's NKW keys (attn_c16's q_len 1 tile body over NKW / 8 n-tiles) ----
  float o[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[t][e] = 0.f;
  float mrow = -INFINITY, lrow = 0.f;
  constexpr int NTL = NKW / 8, KSL = NKW / 16;
  const int t_lo = start + NKW * kq;
  if (t_lo < end) {   // (warp-uniform)
    const int tile = (NKW * kq) >> 6, kb0 = (NKW * kq) & 63;
    mbar_wait_full(&S.mb[tile], 0);
    CBTS(3, 0);
    CBTS(4, NTH - 32);
    const uint8_t* K = S.k + tile * 64 * ROWB;
    const uint8_t* V = S.v + tile * 64 * ROWB;
    const bool interior = t_lo + NKW <= end;
#if F16_Q1
    uint32_t sh[NTL];   // w201: f16 scores (QK^T accumulated in FP16)
#pragma unroll
    for (int nh = 0; nh < NTL / 4; ++nh) {   // halves of 4 n-tiles (bounded registers for the K words)
      uint32_t kw[4][4];
#pragma unroll
      for (int n4 = 0; n4 < 4; ++n4) {
        const int key = kb0 + 32 * nh + 8 * n4 + g;
        const uint4 kv = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
        kw[n4][0] = kv.x; kw[n4][1] = kv.y; kw[n4][2] = kv.z; kw[n4][3] = kv.w;
      }
#pragma unroll
      for (int n4 = 0; n4 < 4; ++n4) {
        uint32_t se[2] = {0u, 0u}, so[2] = {0u, 0u};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          mma_h16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[n4][2 * h]), cvt2h(kw[n4][2 * h]));
          mma_h16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[n4][2 * h + 1]), cvt2h(kw[n4][2 * h + 1]));
        }
        sh[4 * nh + n4] = h2u(__hadd2(u2h(se[0]), u2h(so[1])));
      }
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (t_lo + 8 * nt + 2 * tig + e >= end) sh[nt] = hninf(sh[nt], e);
    }
    uint32_t hm = sh[0];
#pragma unroll
    for (int nt = 1; nt < NTL; ++nt) hm = hmax2u(hm, sh[nt]);
    float mx = quad_max(hmaxf(hm));
    if (mx != -INFINITY) {
      mrow = mx;
      const __half2 mh = __float2half2_rn(mx);   // (an f16 score: exact)
      uint32_t ph[NTL];
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) ph[nt] = ex2h2u(h2u(__hsub2(u2h(sh[nt]), mh)));
      __half2 lh = u2h(ph[0]);
#pragma unroll
      for (int nt = 1; nt < NTL; ++nt) lh = __hadd2(lh, u2h(ph[nt]));
      lrow = __low2float(lh) + __high2float(lh);
#pragma unroll
      for (int ks = 0; ks < KSL; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, kb0 + 16 * ks, hk, g, tig, b0, b1);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[t], ph[2 * ks], 0u, ph[2 * ks + 1], 0u, b0[t], b1[t]);
      }
    }
#else
    float s[NTL][2];
#pragma unroll
    for (int nh = 0; nh < NTL / 4; ++nh) {   // halves of 4 n-tiles (bounded registers for the K words)
      uint32_t kw[4][4];
#pragma unroll
      for (int n4 = 0; n4 < 4; ++n4) {
        const int key = kb0 + 32 * nh + 8 * n4 + g;
        const uint4 kv = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
        kw[n4][0] = kv.x; kw[n4][1] = kv.y; kw[n4][2] = kv.z; kw[n4][3] = kv.w;
      }
#pragma unroll
      for (int n4 = 0; n4 < 4; ++n4) {
        float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[n4][2 * h]), cvt2h(kw[n4][2 * h]));
          mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[n4][2 * h + 1]), cvt2h(kw[n4][2 * h + 1]));
        }
        s[4 * nh + n4][0] = se[0] + so[2];
        s[4 * nh + n4][1] = se[1] + so[3];
      }
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (t_lo + 8 * nt + 2 * tig + e >= end) s[nt][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    if (mx != -INFINITY) {
      mrow = mx;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - mx);
          s[nt][e] = pv;
          ls += pv;
        }
      lrow = ls;
#pragma unroll
      for (int ks = 0; ks < KSL; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, kb0 + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
#endif
    CBTS(5, 0);
    CBTS(6, NTH - 32);
  }
  // ---- merge (fixed reference 2^0: no max exchange) ----
  const float f = (mrow == -INFINITY) ? 0.f : ex2(fminf(mrow, 126.f));
  const float lsum = quad_sum(lrow);
  {   // the CTA's tiles summed in shared memory, then one 16-byte push per (row, 4 dims)
    float* pb = &S.pb[kq][hk * 8 + g][0];
#pragma unroll
    for (int c = 0; c < 2; ++c)   // n-tile t, column c <-> dim 16 tig + 8 c + t
#pragma unroll
      for (int t4 = 0; t4 < 8; t4 += 4)
        *reinterpret_cast<float4*>(pb + 16 * tig + 8 * c + t4) =
            make_float4(o[t4][c] * f, o[t4 + 1][c] * f, o[t4 + 2][c] * f, o[t4 + 3][c] * f);
    if (tig == 0) S.pl[kq][hk * 8 + g] = lsum * f;
  }
  __syncthreads();
  CBTS(7, 0);
#if W188_CBD
#pragma unroll
  for (int e0 = 0; e0 < 128; e0 += NTH) {   // (w188: 8 dims per thread, pushed as 4 bf16x2 words in one 16-B st.async)
    const int e = e0 + tid;
    if (e < 128) {
      const int row = e >> 3, c8 = e & 7;   // output row (query head), 8 dims
      float4 a = *reinterpret_cast<const float4*>(&S.pb[0][row][8 * c8]), a2 = *reinterpret_cast<const float4*>(&S.pb[0][row][8 * c8 + 4]);
#pragma unroll
      for (int k = 1; k < NG; ++k) {
        const float4 x = *reinterpret_cast<const float4*>(&S.pb[k][row][8 * c8]), x2 = *reinterpret_cast<const float4*>(&S.pb[k][row][8 * c8 + 4]);
        a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w;
        a2.x += x2.x; a2.y += x2.y; a2.z += x2.z; a2.w += x2.w;
      }
      const int own = row / R, slot = row % R;
      const uint32_t mbr = c16_mapa(smem_u32(&S.mb[NT]), own);
      c16_sta4u(c16_mapa(smem_u32(&S.rcv[rank][slot][4 * c8]), own),
                make_uint4(w188_bf2(a.x, a.y), w188_bf2(a.z, a.w), w188_bf2(a2.x, a2.y), w188_bf2(a2.z, a2.w)), mbr);
      if (c8 == 0) {
#else
#pragma unroll
  for (int e0 = 0; e0 < 256; e0 += NTH) {
    const int e = e0 + tid;
    if (e < 256) {
      const int row = e >> 4, c4 = e & 15;   // output row (query head), 4 dims
      float4 a = *reinterpret_cast<const float4*>(&S.pb[0][row][4 * c4]);
#pragma unroll
      for (int k = 1; k < NG; ++k) {
        const float4 x = *reinterpret_cast<const float4*>(&S.pb[k][row][4 * c4]);
        a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w;
      }
      const int own = row / R, slot = row % R;
      const uint32_t mbr = c16_mapa(smem_u32(&S.mb[NT]), own);
      c16_sta4(c16_mapa(smem_u32(&S.rcv[rank][slot][4 * c4]), own), a, mbr);
      if (c4 == 0) {
#endif
        float lq = 0.f;
#pragma unroll
        for (int k = 0; k < NG; ++k) lq += S.pl[k][row];
        c16_sta1(c16_mapa(smem_u32(&S.rcv[rank][slot][64]), own), lq, mbr);
      }
    }
  }
  CBTS(8, 0);
  // ---- owner: warp w sums the sources' partials of row R rank + w, normalizes, RMSNorm * sigmoid(gate), stores ----
  if (warp < R) {
    __nv_bfloat162 g2;
    *reinterpret_cast<uint32_t*>(&g2) = gate2;
    const float2 gt = __bfloat1622float2(g2);
    const float sg0 = sigm(gt.x), sg1 = sigm(gt.y);   // (before the wait: off the critical path)
    mbar_wait_full(&S.mb[NT], 0);
    CBTS(9, 0);
    float ax[4] = {0.f, 0.f, 0.f, 0.f}, ay[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < CS; ++s) {
#if W188_CBD
      const uint32_t w = __float_as_uint(S.rcv[s][warp][lane]);   // (w188: bf16 dims 2 lane, 2 lane + 1)
      ax[s & 3] += w188_lo(w); ay[s & 3] += w188_hi(w);
#else
      const float2 u = *reinterpret_cast<const float2*>(&S.rcv[s][warp][2 * lane]);
      ax[s & 3] += u.x; ay[s & 3] += u.y;
#endif
    }
    const float sx = (ax[0] + ax[1]) + (ax[2] + ax[3]), sy = (ay[0] + ay[1]) + (ay[2] + ay[3]);
    float ls = lane < CS ? S.rcv[lane][warp][64] : 0.f;
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, x);
    const float inv = ls > 0.f ? __fdividef(vscale, ls) : 0.f;
    const float y0 = pr8(sx * inv), y1 = pr8(sy * inv);
    float sq = y0 * y0 + y1 * y1;
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, x);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 r2 = __floats2bfloat162_rn(y0 * rq * sg0, y1 * rq * sg1);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * p.Hq * 64 + (rank * R + warp) * 64 + 2 * lane) = r2;
    CBTS(10, 0);
  }
}

// host: launch the per-request cluster kernel (false: not available / not one wave -> the caller takes another path)
template <int CS>
bool cbd_launch(const Params& p0, cudaStream_t stream) {
  using C = CBDCfg<CS>;
  static int state = 0;   // 0 unchecked, 1 ok, -1 unavailable
  static int smem = 0, ncl = 0;
  auto config = [&](cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, unsigned nb) {
    cfg = cudaLaunchConfig_t{};
    cfg.gridDim = dim3(CS, nb, 1);   // one cluster per request
    cfg.blockDim = dim3(C::NTH, 1, 1);
    cfg.dynamicSmemBytes = smem;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CS;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  };
  if (state == 0) {
    smem = (int)sizeof(CBDSmem<CS>) > CB_SMEM ? (int)sizeof(CBDSmem<CS>) : CB_SMEM;
    state = 1;
    cudaLaunchConfig_t cfg;
    cudaLaunchAttribute attr[1];
    config(cfg, attr, 1);
    if (cudaFuncSetAttribute(cbd_kernel<CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
        (CS > 8 && cudaFuncSetAttribute(cbd_kernel<CS>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) ||
        cudaOccupancyMaxActiveClusters(&ncl, cbd_kernel<CS>, &cfg) != cudaSuccess || ncl < 1)
      state = -1;
    cudaGetLastError();   // (clear any error from the probe; the caller's path then runs)
  }
  if (state != 1 || (CB_FIT && p0.B > ncl)) return false;
  Params p = p0;
  p.ncl = ncl;   // (stamped builds record it)
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[1];
  config(cfg, attr, (unsigned)p.B);
  cfg.stream = stream;
  return cudaLaunchKernelEx(&cfg, cbd_kernel<CS>, p) == cudaSuccess;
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
  static const KernFn khs[2] = {attn_kernel<8, false, 45>, attn_kernel<8, false, 47>};   // attn_r3 HS (plain, coop)
  static int occ_hs = 0;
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
    cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    if (L == 8) {   // attn_r3 HS
      cudaFuncSetAttribute(khs[0], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(khs[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_hs, khs[1], Cfg<L, false>::NTX, sm_n);
    }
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
  if (!p.flat && !cl) {
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  // one request, page size 1: the speculative-length builds (; the kernel verifies and falls back)
  // TOP10: the speculative q_len 8 instances run the decoupled-warpgroup loop, measured faster with few tiles per
  // split (B1 80k: +2.5%) but slower with long splits (B1 1M: -10%): long q_len 8 splits keep vjeux's plain instance
  const long long kmx = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                 : (long long)p.max_pages * p.P;
  const bool spec_ok = L != 8 || ((kmx + 63) / 64 + p.n_splits - 1) / p.n_splits <= 8;
  if (!p.flat && !cl && p.B == 1 && p.P == 1 && (!W152K || p.off32) && p.max_pages >= L && (int)grid.y == 1 && spec_ok) {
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
  dim3 gl = grid;   // attn_r3 HS: the launched grid
  if (L == 8 && p.hs && !p.flat && !cl && (kern == ksp1[1] || kern == ksp1[3])) {
    gl.z = grid.z * 2;
    if (kern == ksp1[3] && (long long)gl.x * gl.y * gl.z > (long long)occ_hs * nsm) gl = grid;   // (not resident)
    else kern = (kern == ksp1[3]) ? khs[1] : khs[0];
  }
  if (cl || pdl) {
    // cluster dims and / or programmatic stream serialization (PDL: this grid may start while the preceding
    // kernel finishes; the kernel waits with griddepcontrol.wait before reading qkv)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = gl;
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
    kern<<<gl, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// [rows, row_bytes] byte view of a cache, boxes of one 128-byte row (one KV pair), 128-byte swizzle

void okc_attn_launch(const void* qkv, const int* seq_lens, const int64_t* cache_loc, void* k_cache, void* v_cache,
                     const int* page_table, const float* k_scale, const float* v_scale, const float* inv_freq, void* out,
                     float* ws_acc, float* ws_l, int* ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P,
                     int64_t max_pages, int64_t window, int64_t rope, int64_t n_splits, int64_t flat, int64_t nc,
                     double scale_log2, long long* dbg, int64_t cs, int64_t ncl, int64_t tma, int64_t ld_qkv,
                     int64_t k_numel, int64_t v_numel, cudaStream_t stream) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv);
  p.seq_lens = seq_lens;
  p.cache_loc = cache_loc;
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache);
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache);
  p.page_table = page_table;
  p.k_scale = k_scale;
  p.v_scale = v_scale;
  p.inv_freq = inv_freq;
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.ws_acc = ws_acc;
  p.ws_l = ws_l;
  p.ws_cnt = ws_cnt;
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)max_pages;
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  p.dbg = dbg;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.ld_qkv = (int)ld_qkv;
  p.row_bytes = (int)(Hkv * 64);
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_numel < (1LL << 32) && v_numel < (1LL << 32)) ? 1 : 0;   // larger caches: 64-bit offsets
  p.scale_log2 = (float)scale_log2;
  p.srt_k = 0u;
  if (flat && L == 1 && P == 1 && Hkv == 2) {
    const long long rows_ = k_numel / (Hkv * 64);
    // 22 bits of row + 10 bits of tile in a list word; row < rows_ gives bucket < SRT_NBK
    if (rows_ >= SRT_NBK && rows_ < (1LL << 22)) p.srt_k = (unsigned)((((unsigned long long)SRT_NBK) << 32) / (unsigned long long)rows_);
  }
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  p.coop = (int)((tma >> 1) & 1);
  p.hs = (int)((tma >> 5) & 1);   // attn_r3 HS
  p.pmode = (int)((tma >> 26) & 3);   // attn_stack PM
  p.pw = (int)((tma >> 32) & 1023);
  if (p.pw == 0) p.pw = 512;
  const bool pdl = ((tma >> 16) & 1);   // programmatic dependent launch (off by default)
  // attn_c16: q_len 1, page size 1, one KV pair, sliding window <= 2048 keys, <= C16_BMAX requests: one cluster each
  if (((tma >> 8) & 1) && L == 1 && B == 1 && P == 1 && Hkv == 2 && Hq == 16 && window > 0 && window <= 2048 && !flat
      && !pdl && c2d1_launch(p, stream))
    return;
  if (((tma >> 8) & 1) && L == 1 && B >= 1 && B <= C16_BMAX && P == 1 && Hkv == 2 && Hq == 16 && window > 0 && window <= 2048 && !flat
      && !pdl && c16_launch(p, stream))
    return;
  // attn_c16 C8V: one request, q_len 8, page size 1, one KV pair, sliding window 8..2048: one 16-CTA cluster
  if (((tma >> 9) & 1) && L == 8 && B == 1 && P == 1 && Hkv == 2 && Hq == 16 && window >= 8 && window <= 2048 && !flat
      && !pdl && c2v_launch(p, stream))
    return;
  if (((tma >> 9) & 1) && L == 8 && B == 1 && P == 1 && Hkv == 2 && Hq == 16 && window >= 8 && window <= 2048 && !flat
      && !pdl && c8v_launch(p, stream))
    return;
  // attn_cb CBD: q_len 1, page size 1, one KV pair, sliding window <= 2048, B >= 2: one cluster of 8 (bit 10) / 4 (bit 11)
  // CTAs per request (the launcher declines unless all clusters are co-resident)
  if (((tma >> 10) & 3) && L == 1 && B >= 2 && P == 1 && Hkv == 2 && Hq == 16 && window > 0 && window <= 2048 && !flat && !pdl
      && (((tma >> 10) & 1) ? cbd_launch<8>(p, stream) : cbd_launch<4>(p, stream)))
    return;
  if (L == 1) launch<1>(p, grid, stream, (int)cs, pdl);
  else launch<8>(p, grid, stream, (int)cs, pdl);
}
"""


CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void okc_attn_launch(const void* qkv, const int* seq_lens, const int64_t* cache_loc, void* k_cache, void* v_cache,
                     const int* page_table, const float* k_scale, const float* v_scale, const float* inv_freq, void* out,
                     float* ws_acc, float* ws_l, int* ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P,
                     int64_t max_pages, int64_t window, int64_t rope, int64_t n_splits, int64_t flat, int64_t nc,
                     double scale_log2, long long* dbg, int64_t cs, int64_t ncl, int64_t tma, int64_t ld_qkv,
                     int64_t k_numel, int64_t v_numel, cudaStream_t stream);

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma) {
  // Same accessors and checks in the same order as the former CUDA-side run(); nothing launches before the last check.
  void* qkv_p = qkv.data_ptr();
  int* seq_lens_p = seq_lens.data_ptr<int>();
  int64_t* cache_loc_p = cache_loc.data_ptr<int64_t>();
  void* k_cache_p = k_cache.data_ptr();
  void* v_cache_p = v_cache.data_ptr();
  int* page_table_p = page_table.data_ptr<int>();
  float* k_scale_p = k_scale.data_ptr<float>();
  float* v_scale_p = v_scale.data_ptr<float>();
  float* inv_freq_p = inv_freq.data_ptr<float>();
  void* out_p = out.data_ptr();
  float* ws_acc_p = ws_acc.data_ptr<float>();
  float* ws_l_p = ws_l.data_ptr<float>();
  int* ws_cnt_p = ws_cnt.data_ptr<int>();
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  const int64_t max_pages = page_table.size(1);
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
  long long* dbg_p = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  const int64_t ld_qkv = qkv.size(-1);
  const int row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((row_bytes & (row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  okc_attn_launch(qkv_p, seq_lens_p, cache_loc_p, k_cache_p, v_cache_p, page_table_p, k_scale_p, v_scale_p, inv_freq_p,
                  out_p, ws_acc_p, ws_l_p, ws_cnt_p, B, L, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc,
                  scale_log2, dbg_p, cs, ncl, tma, ld_qkv, k_cache.numel(), v_cache.numel(), stream);
}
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
    (16, 8, True, 1): dict(n_splits=8, nc=2, coop=1),
}



def _build(tag="", flags=()):
    # Fixed build: sm_90a only.
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name=f"okc_attn_w201{tag}_90a",
        cpp_sources=CPP_SRC,
        cuda_sources=CUDA_SRC,
        functions=["run"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                           "--expt-relaxed-constexpr", *flags],
        extra_cflags=["-O3"],
        no_implicit_headers=True,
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


_CB_ROUTE = {(1, 2): CBD8_BIT, (1, 3): CBD8_BIT, (1, 4): CBD8_BIT, (1, 5): CBD8_BIT, (1, 6): CBD8_BIT, (1, 7): CBD8_BIT, (1, 8): CBD8_BIT, (1, 9): CBD8_BIT, (1, 10): CBD8_BIT, (1, 11): CBD8_BIT, (1, 12): CBD8_BIT, (1, 13): CBD8_BIT, (1, 14): CBD8_BIT, (1, 15): CBD8_BIT, (1, 16): CBD8_BIT}   # attn_cb: (q_len, batch) -> per-request cluster kernel bit (run() re-checks; falls back)


def _plan(B, pairs, L, window, max_pages, P, device):
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    sms = _num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= MAX_BATCH:
        # Full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair.
        if L == 8:   # attn_stack PM: the two CTAs of an SM share one key range, split by blockIdx order (run() re-checks)
            return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1, tma=PM_TMA)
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
        if B <= C16_BMAX and pairs == 1 and P == 1 and window <= 2048:   # attn_c16: the cluster kernel (run() re-checks)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, tma=C16_BIT)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16:
        # q_len 8, few requests: plain split-KV with one tile per CTA and the cooperative finalize
        # (every CTA normalizes a slice of the rows) beats clusters.
        n = _splits(tiles, target // reqs)
        # attn_r3 HS (tma bit 5): one request, page size 1, one tile per split -> head-split CTAs (the launcher engages
        # it only for those speculative one-tile instances)
        if B == 1 and pairs == 1 and P == 1 and 8 <= window <= 2048:   # attn_c16 C8V: one cluster (run() re-checks)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1, tma=32 | C8V_BIT)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1, tma=32)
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
    cb = _CB_ROUTE.get((L, B))
    if cb and pairs == 1 and P == 1 and window and 8 <= window <= 2048:   # attn_cb (run() re-checks; else the c16d plan)
        plan["tma"] = int(plan.get("tma", 0)) | cb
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


def _torch_fallback(data):
    """Plain PyTorch path for shapes neither the CUDA kernel nor SGLang's kernels cover (see _fallback)."""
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


# ---- SGLang's path for the shapes the CUDA kernel does not cover (w206) ----
# The calls follow problems/muse_attention_decode/baseline.py (SGLang commit a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f,
# MuseSpark1xAttention.gated_attention, Apache License 2.0), so these shapes run at SGLang's speed at worst.
SGL_ROPE_POSITIONS = 1 << 21   # baseline.py's cos | sin table length; grown to the page table's span when longer
_SGL = {}
_SGL_NORMS = {}
_SGL_ROPE = {}


def _sgl_ops():
    """SGLang's kernels from the image, imported on first use (None if the image has no sglang)."""
    if "ops" not in _SGL:
        try:
            from sgl_kernel.flash_attn import flash_attn_with_kvcache
            from sglang.kernels.ops.kvcache.kvcache import store_cache
            from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
            from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
            _SGL["ops"] = (flash_attn_with_kvcache, store_cache, FusedQKNorm, rms_norm_gate)
        except ImportError:
            _SGL["ops"] = None
    return _SGL["ops"]


def _sgl_qk_norm(norm_cls, hq, hkv, d):
    key = (hq, hkv, d)
    if key not in _SGL_NORMS:
        _SGL_NORMS[key] = norm_cls(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=1e-5)
    return _SGL_NORMS[key]


def _sgl_cos_sin(theta, d, rows, device):
    """[rows, d] float32 cos | sin, as SGLang's RotaryEmbedding builds it, cached per (theta, device). rows comes
    from shapes only (the page table's span bounds every position), so no input value is read."""
    key = (float(theta), d, str(device))
    cache = _SGL_ROPE.get(key)
    if cache is None or cache.shape[0] < rows:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(rows, dtype=torch.float, device=device), inv_freq)
        cache = _SGL_ROPE[key] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache


def _fallback(data):
    """Shapes the CUDA kernel does not cover: SGLang's own kernels, called as baseline.py calls them. Head dims other
    than 64 (the layout those kernels serve here), Hq not a multiple of Hkv, or no sglang in the image: plain PyTorch."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    ops = _sgl_ops() if d == HEAD_DIM and hkv > 0 and hq % hkv == 0 else None
    if ops is None:
        return _torch_fallback(data)
    flash_attn_with_kvcache, store_cache, norm_cls, rms_norm_gate = ops
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    if cfg["rope_theta"]:
        rows = max(SGL_ROPE_POSITIONS, data["page_table"].shape[1] * cfg["page_size"])
        q, k = _sgl_qk_norm(norm_cls, hq, hkv, d)(qkv, data["positions"], _sgl_cos_sin(cfg["rope_theta"], d, rows, device))
    else:
        q, k = _sgl_qk_norm(norm_cls, hq, hkv, d)(qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    # The new K/V rows land in the cache from the freshly normalized values (every slot is a live row here).
    store_cache(k.to(torch.float8_e4m3fn).view(torch.uint8), v.to(torch.float8_e4m3fn).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(torch.float8_e4m3fn),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],   # the query factor folded in, as SGLang does
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=1e-5, has_norm=True)
    return o.view(batch, length, hq * d)


def _fits(data):
    """Sizes the CUDA path's 32-bit indexing covers (caches of any size are fine: 64-bit offsets past 4 GB)."""
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (data["qkv"].numel() < INDEX_LIMIT and data["page_table"].numel() < INDEX_LIMIT
            and out_elems < INDEX_LIMIT)


def kernel_fn(data: Inputs) -> torch.Tensor:
    if not _supported(data["config"]) or not _fits(data):
        return _fallback(data)
    return _launch(data)
