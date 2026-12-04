"""CUDA attention for Muse Spark's full-attention layers in DFlash verify steps on Hopper (okc_cu_verify).

Where it plugs in (hooks in srt/models/muse_spark.py, bracketed "okc P2 begin/end"; nothing else is touched):
  * MuseSpark1xForCausalLM.post_load_weights calls prepare(model) once per process. With ATTN_ENABLED it compiles the
    kernel (NVRTC) and self-tests it against the image's own stock path (FusedQKNorm, the FP8 KV store, q to E4M3,
    FA3, rms_norm_gate) on synthetic inputs, before KV-pool sizing and CUDA-graph capture. The result is the process's
    plan; any failure keeps stock everywhere.
  * MuseSpark1xAttention.gated_attention calls forward(self, qkv, forward_batch) first. A tensor return is the layer's
    attention output [T, 1024] BF16 (what stock's norm-gate returns); None runs stock's code unchanged.
  * ATTN_ENABLED = False (the default) restores stock exactly: prepare returns at once and forward is never called.

When ours runs (all host-side checks of shapes, dtypes and backend settings; never data; decided per call, so a
captured graph bakes in its batch size's choice):
  full-attention layers (no RoPE, no window; ATTN_LAYERS) in TARGET_VERIFY at ATTN_MIN_BATCH <= batch <= ATTN_MAX_BATCH,
  T = 8 x batch, 16 query / 2 KV heads of 64 per GPU, FA3 (fa_impl_ver 3) with an FP8 E4M3 KV cache at page size 1,
  unit KV scales (layer.k_scale is None), top-k 1 (no cascade), num_splits 0 (FA3's own split heuristic), uniform verify
  blocks (no ragged layout), no context parallelism, NHD rows of 128 bytes (both KV heads). Prefill, decode, the 46
  sliding-window layers, the DFlash drafter and every other case run stock.

What runs: okc_cu_verify (vendored from muse_attention_decode p2-agree @ 4333b9e, compiled with STOCK_ROUND and SEQ_FROM_CACHE,
named okc_cu_verify_sr) then okc_attn_merge (Triton). One CTA per (request, split), both KV heads per CTA (8 query
heads x 8 tokens = 64 wgmma rows per head), nsplit = min(256, SMs // batch), end-aligned chunks of 128-key tiles
(computed on device from cache_seqlens), 4 load warps (cp.async gather through page_table, V transposed in shared
memory) and 2 consumer warpgroups (E4M3 x E4M3 wgmma for QK^T and P.V, FP32 accumulation, online softmax in FP32).
The last split first writes the block's new keys (RMSNorm) and values to the KV cache at out_cache_loc. The merge
combines the splits per row, then RMSNorm x sigmoid(gate) -> BF16.

Numerics: stock's rounding points (ROUNDING "stock", the only value):
  q        RMSNorm in FP32 -> BF16 (FusedQKNorm's output) -> E4M3 (SGLang's q.to(fp8) before FA3)
  new k    RMSNorm in FP32 -> BF16 -> E4M3 in the cache (set_kv_buffer's cast); v BF16 -> E4M3
  P        exp2(S c - m c + 8) at the running max m, E4M3 for P.V, row sums of the unrounded FP32 P: FA3's FP8 rule
           (Max_offset 8); c = fp32(fp32(scaling) x log2 e), the constant FA3 computes from softmax_scale
  O        rounded to BF16 (FA3's output dtype) before RMSNorm x sigmoid(gate), as stock's norm-gate reads it
  FA3_ORDER visits the existing end-aligned128-key tiles newest first; NEWKV_SMEM stages the new rows in the first ring tile.
  Differences from stock that remain: tile-grid alignment (FA3 uses zero-aligned tiles), split count, FP32 summation orders, ex2 /
  rsqrt / sigmoid approximation ulps, and hardware approximation ulps. Q/K/V overflow now follows torch's non-saturating cast.
  The plan residual is measured against stock's own split noise in emu/serving_attn/attn_agree.py and on H200
  (SERVING_P2_NOTES.md); ATTN_MIN_BATCH keeps the batch sizes where it was not shown small on stock FA3.

Fallback (attention holds no weights and no memory at rest, so falling back is taking stock's branch):
  per process  ATTN_ENABLED = False; or prepare's self-test or compile failed (logged); or a call raised before the
               first CUDA-graph capture (logged; the process runs stock from then on). After a capture began a failure
               re-raises: a graph cannot be re-recorded, and the failure would be systematic (same kernel and launch
               shape for every layer).
  per layer    ATTN_LAYERS (None = every full-attention layer).
  per batch    ATTN_MIN_BATCH .. ATTN_MAX_BATCH.
No host synchronization on the step path: lengths, chunks and the causal limit are read on device; the error flag of the
kernel's bounded mbarrier waits is only read by the self-test.

Standalone: imports nothing from okc_moe.py (the MoE patch), so this file plus the muse_spark.py hooks apply on stock
SGLang 297e54fd as well as on top of the MoE patch.
"""

from __future__ import annotations

import gc
import logging
import time
import warnings

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# ---- switches (module constants: no env var, no server flag) ------------------------------------------------
ATTN_ENABLED = True   # True: full-attention verify blocks in the batch range below run okc_cu_verify (self-tested)
ATTN_MIN_BATCH = 13    # User-fixed serving range; below13 runs stock FA3. No shape/data autotuning.
                       # FA3_ORDER + NEWKV_SMEM donor: Claude p2-agree4333b9e; serving port/review GPT-6.
ATTN_MAX_BATCH = 32    # --max-running-requests / --cuda-graph-max-bs-decode
ATTN_LAYERS = None     # None: every full-attention layer; else a set of layer ids (the others stay on stock FA3)
ROUNDING = "stock"     # stock's rounding points (the module docstring); the board's single rounding is not offered

LQ = 8                 # DFlash verify block (--speculative-num-draft-tokens 8)
HQ, HKV, HD = 16, 2, 64  # heads per GPU under TP8, head dim
QKV_WIDTH = (2 * HQ + 2 * HKV) * HD  # 2304: q, k, v, gate per token
LOG2E = 1.4426950408889634
FP8 = torch.float8_e4m3fn
# Self-test bounds. Ours vs the image's stock path on synthetic inputs: the split / tile plan alone moves stock's own
# output by ~1e-3..1e-2 (rel L2), a layout or index fault by O(1). Ours vs a torch model of our own plan and rounding
# points: FP8 tensor-core accumulation only (board, H200: 1.6e-4..2.7e-3). New-key bytes: stock's rounding points
# leave only FP32 summation-order flips (expected ~0); value bytes are the same cast.
SELFTEST_REL_TOL = 2e-2
SELFTEST_MODEL_TOL = 5e-3
SELFTEST_MAX_DM = 2e-2
SELFTEST_K_BYTES_TOL = 1e-3


def _log(*a):
    logger.info("[okc_attn] " + " ".join(str(x) for x in a))


def _warn(*a):
    logger.warning("[okc_attn] " + " ".join(str(x) for x in a))


def _cdiv(a, b):
    return -(-a // b)


def _np2(n):
    return 1 << max(0, int(n) - 1).bit_length()


# =================================================================================================================
# VENDOR: okc_cu_verify (muse_attention_decode/submission.py @ 0c17688, _CU_VERIFY_SRC). Serving edits, each under a
# define that is 0 by default (emu/serving_attn/attn_vendor.py check: module == board + these edits):
#   STOCK_ROUND     q and the new keys FP32 -> BF16 -> E4M3 (stock's points) instead of FP32 -> E4M3
#   SEQ_FROM_CACHE  the seq_lens argument is FA3's cache_seqlens (cached tokens + LQ)
# Built here with both set and KNAME okc_cu_verify_sr. The LQ 1 (decode) branches stay in the text, uncompiled.
# =================================================================================================================
_CU_SRC = r'''
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

#ifndef BN
#define BN 128                            // keys per tile
#endif
#ifndef LQ
#define LQ 8                              // query tokens per request: 8 (verify block) or 1 (decode step)
#endif
#ifndef KNAME
#define KNAME okc_cu_verify
#endif
// serving: STOCK_ROUND 1 rounds q and the new keys FP32 -> BF16 -> E4M3 at stock's points (FusedQKNorm writes
// BF16; SGLang then casts q, and the KV store the keys, to E4M3); 0 is the board's single FP32 -> E4M3 rounding.
// SEQ_FROM_CACHE 1: the seq_lens argument is FA3's cache_seqlens (cached tokens + LQ), as SGLang keeps it.
#ifndef STOCK_ROUND
#define STOCK_ROUND 0
#endif
#ifndef SEQ_FROM_CACHE
#define SEQ_FROM_CACHE 0
#endif
// FA3_ORDER (serving P2 agreement; 0 = the board's order): each split visits its tiles newest first, as FA3's mainloop
// does (n_block from max - 1 down, sgl-flash-attn v4.0.5), so the running max at which each tile's P is rounded to E4M3
// follows FA3's sequence (CPU attribution: emu/serving_attn/attn_attrib.py). TILE_AT(j) = the j-th visited tile's index.
#ifndef FA3_ORDER
#define FA3_ORDER 0
#endif
#if FA3_ORDER
#define TILE_AT(j) (n_tiles - 1 - (j))
#else
#define TILE_AT(j) (it0 + (j))
#endif
// NEWKV_SMEM (with FA3_ORDER, LQ 8, BN 128): the last split's consumers also write the block's new K / V rows into ring
// stage 0 (rows BN - LQ .. BN - 1 of the newest tile), so the producer never waits for their global stores to issue
// tile 0; it waits only before transposing tile 0's V (PF tiles later). PV_PROMOTE: each tile's P.V is accumulated
// from zero and added to O in FP32 (diagnostic of the FP8 tensor core's accumulation; more precise than FA3).
#ifndef NEWKV_SMEM
#define NEWKV_SMEM 0
#endif
#ifndef PV_PROMOTE
#define PV_PROMOTE 0
#endif
#if NEWKV_SMEM && !(FA3_ORDER && LQ == 8 && BN == 128)
#error "NEWKV_SMEM needs FA3_ORDER, LQ 8 and BN 128"
#endif
// Decode steps (LQ 1) reuse this kernel with each warpgroup's 64 wgmma rows padded: the KV head's 8 query heads sit
// in rows r0 of warp h (so the two warpgroups' softmax runs on different SM sub-partitions); every other row has zero
// queries and zero P, and the padding warps skip the softmax (a warp-uniform branch with no wgmma inside).
#if BN == 128
#define NSTAGE 4                          // ring stages: K tile 16 KB, V tile 16 KB, V^T tile 16 KB each
#define PF 3                              // tiles in flight ahead of use (96 KB per SM)
#define PTSLOTS 4                         // page-table slots (>= PF + 1; a power of two)
#else
#define NSTAGE 8                          // ring stages: K tile 8 KB, V tile 8 KB, V^T tile 8 KB each
#define PF 6
#define PTSLOTS 8
#endif
#define TILE_BYTES (BN * 128)             // BN cache rows of 128 bytes (both KV heads)
#define STAGE_BYTES (3 * TILE_BYTES)
#define V_OFF TILE_BYTES                  // V tile inside a stage
#define VT_OFF (2 * TILE_BYTES)           // V^T tile (per head: 64 rows of BN key bytes), written by the load warps
#define VT_HEAD (64 * BN)                 // bytes of one head's V^T
#define KPW (BN / 4)                      // keys gathered (and transposed) by each load warp
#define NG (BN / 8)                       // 8-key column groups of the S accumulator
#define PT_OFF (NSTAGE * STAGE_BYTES)     // PTSLOTS slots x BN page-table entries
#define BAR_OFF (PT_OFF + PTSLOTS * BN * 4)  // full[NSTAGE], empty[NSTAGE], newkv
#define SMEM_USED (BAR_OFF + 8 * (2 * NSTAGE + 1))

static __device__ __forceinline__ u32 smem_u32(const void* p) {
  u32 r;
  asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
  return r;
}
static __device__ __forceinline__ void mbar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
static __device__ __forceinline__ void mbar_arrive(u32 bar) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(bar) : "memory");
}
static __device__ __forceinline__ bool mbar_try(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
// Bounded wait: after 2^22 failed polls the thread records an error code and stops waiting.
static __device__ __forceinline__ void mbar_wait(u32 bar, u32 parity, bool& dead, int* err, int code) {
  if (dead) return;
  u32 n = 0;
  while (!mbar_try(bar, parity)) {
    if (++n > (1u << 22)) { dead = true; atomicExch(err, code); return; }
  }
}
static __device__ __forceinline__ void cp16(u32 dst, const void* src, u32 sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
static __device__ __forceinline__ void cp4(u32 dst, const void* src, u32 sz) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> static __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
static __device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
#if NEWKV_SMEM
static __device__ __forceinline__ void sts32(u32 a, u32 x) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(x) : "memory"); }
#endif
static __device__ __forceinline__ void wg_bar(u32 id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
static __device__ __forceinline__ u32 lds32(u32 a) {
  u32 v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
static __device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
static __device__ __forceinline__ void sts128(u32 a, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
// E4M3 pair (low byte -> low half) to FP16 pair, exact.
static __device__ __forceinline__ u32 e4m3x2_f16x2(u32 x) {
  u32 r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((u16)(x & 0xFFFFu)));
  return r;
}
// Two FP32 -> E4M3 pair (lo in the low byte), round to nearest even, saturating as Triton's casts.
static __device__ __forceinline__ u32 f32x2_e4m3x2(float lo, float hi) {
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return (u32)r;
}
// Match torch's non-saturating E4M3 cast for BF16 Q/K/V, including signed overflow/NaN.
static __device__ __forceinline__ u32 stock_e4m3_byte(float x, u32 saturated) {
  const u32 bits = __float_as_uint(x), mag = bits & 0x7fffffffu;
  // 464 is the RNE boundary: the tie rounds to finite448; values above it become NaN.
  return mag > 0x43e80000u ? ((bits >> 24) & 0x80u) | 0x7fu : saturated;
}
static __device__ __forceinline__ u32 stock_f32x2_e4m3x2(float lo, float hi) {
  const u32 pair = f32x2_e4m3x2(lo, hi);
  return stock_e4m3_byte(lo, pair & 255u) | (stock_e4m3_byte(hi, pair >> 8) << 8);
}
// Two FP32 -> FP16 pair (lo in the low half), round to nearest even.
static __device__ __forceinline__ u32 f32x2_f16x2(float lo, float hi) {
  u32 r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
static __device__ __forceinline__ float ex2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
static __device__ __forceinline__ float rsqf(float x) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
static __device__ __forceinline__ float bflo(u32 w) { return __uint_as_float(w << 16); }
static __device__ __forceinline__ float bfhi(u32 w) { return __uint_as_float(w & 0xFFFF0000u); }
#if STOCK_ROUND
// serving: x rounded to BF16 (nearest even, as FusedQKNorm's BF16 store) and widened back.
static __device__ __forceinline__ float bfr(float x) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return __uint_as_float(((u32)r) << 16);
}
#endif

// wgmma shared-memory matrix descriptor, 128-byte swizzle (layout type 1 in bits 62-63); start
// address, leading and stride byte offsets in 16-byte units (CUTLASS GmmaDescriptor).
static __device__ __forceinline__ u64 sw128_desc(u32 addr, u32 lbo_bytes, u32 sbo_bytes) {
  return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo_bytes >> 4) << 16) | ((u64)(sbo_bytes >> 4) << 32) | (1ull << 62);
}
static __device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
static __device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
static __device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
template <int N> static __device__ __forceinline__ void fence_regs_n(float* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
static __device__ __forceinline__ void fence_regs(float* d) { fence_regs_n<32>(d); }
// S (64 x 64 FP32) = A (64 x 32 E4M3, registers) x B (32 x 64 E4M3, K-major smem); scale_d 0 overwrites.
static __device__ __forceinline__ void wgmma_qk(float* d, const u32* a, u64 desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %36, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {@D32@}, {%32, %33, %34, %35}, %37, p, 1, 1;\n}\n"
               : @DCON@
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc));
}
// S (64 x 128 FP32) = A (64 x 32 E4M3, registers) x B (32 x 128 E4M3, K-major smem); scale_d 0 overwrites.
static __device__ __forceinline__ void wgmma_qk128(float* d, const u32* a, u64 desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %68, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {@D64@}, {%64, %65, %66, %67}, %69, p, 1, 1;\n}\n"
               : @DCON64@
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc));
}
// S of one tile: n = BN keys (rows of the K tile), k = this head's 64 dims in two k-steps.
static __device__ __forceinline__ void qk_tile(float* sc, u32 (*qa)[4], u32 kt) {
#if BN == 128
  wgmma_qk128(sc, qa[0], sw128_desc(kt, 16, 1024), 0);
  wgmma_qk128(sc, qa[1], sw128_desc(kt + 32, 16, 1024), 1);
#else
  wgmma_qk(sc, qa[0], sw128_desc(kt, 16, 1024), 0);
  wgmma_qk(sc, qa[1], sw128_desc(kt + 32, 16, 1024), 1);
#endif
}
// O (64 x 64 FP32) += P (64 x 32 E4M3, registers) x V (32 x 64 E4M3, K-major smem: the V^T tile).
static __device__ __forceinline__ void wgmma_pv8(float* d, const u32* a, u64 desc) { wgmma_qk(d, a, desc, 1); }
static __device__ __forceinline__ void fence_regs8(u32* d) {  // P fragment registers: no reuse before this point
#pragma unroll
  for (int i = 0; i < BN / 8; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
}
static __device__ __forceinline__ void ldsm4t(u32 a, u32* r) {  // four 8x8 b16 matrices, transposed
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
static __device__ __forceinline__ void stsm4(u32 a, u32 r0, u32 r1, u32 r2, u32 r3) {  // four 8x8 b16 matrices
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// V^T of 16 keys (k0 .. k0 + 15, k0 a multiple of 16, both heads; 16-key group G = k0 / 16), as FA3 transposes FP8
// values: ldmatrix.trans on 2-byte pairs, a byte permute, stmatrix. Instruction u loads the 8x8 b16 matrices
// (key block kb = m % 2: keys k0 + 8kb .. + 7) x (16-byte chunk pb = 2u + m / 2 of the row); lane t then holds, for
// pair p = 8pb + t / 4 (dims 2p, 2p + 1) and q = t % 4, keys 8kb + 2q and 8kb + 2q + 1. Two permutes give V^T rows
// 2p and 2p + 1, bytes 4q .. 4q + 3 = keys (2q, 2q + 1, 8 + 2q, 9 + 2q) of the group: the K-major 128B-swizzled B
// layout of P.V (one matrix per head: row = dim, BN key bytes, 16 per group). Key order inside each 16-key group:
// byte 4q + b holds key 8(b / 2) + 2q + b % 2, the order in which the S accumulator fragment holds a thread's keys,
// so P goes from the accumulator registers into the E4M3 A fragment without moving between threads; only the order
// of the key sum inside the FP8 tensor-core dot changes.
static __device__ __forceinline__ void transpose16(u32 vst, u32 vtt, int k0, int lane) {
  const int m = lane >> 3, j = lane & 7, G = k0 >> 4;
  u32 R[4][4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {  // this lane addresses row j of matrix m: key k0 + 8(m % 2) + j ((key & 7) == j)
    const int pb = 2 * u + (m >> 1);
    ldsm4t(vst + (k0 + 8 * (m & 1) + j) * 128 + ((pb ^ j) << 4), R[u]);
  }
#pragma unroll
  for (int u = 0; u < 4; ++u) {  // matrix m = (chunk pb = 2u + m / 2, parity e = m % 2); this lane addresses its row j
    const int pb = 2 * u + (m >> 1), e = m & 1;
    const int n = 16 * (pb & 3) + 2 * j + e;  // V^T row: dim of head pb / 4
    const u32 row = vtt + (pb >> 2) * VT_HEAD + n * 128;
#if BN == 128
    const u32 a = row + ((G ^ (n & 7)) << 4);
#else
    const u32 a = row - (pb >> 2) * VT_HEAD + (((4 * (pb >> 2) + G) ^ (n & 7)) << 4);  // both heads in one 128-byte row
#endif
    stsm4(a, __byte_perm(R[u][0], R[u][1], 0x6420), __byte_perm(R[u][0], R[u][1], 0x7531),
          __byte_perm(R[u][2], R[u][3], 0x6420), __byte_perm(R[u][2], R[u][3], 0x7531));
  }
}
// V^T of one stage, by load warp pw for the KPW keys it gathered (KPW pw .. KPW pw + KPW - 1).
static __device__ __forceinline__ void transpose_v(u32 stage, int pw, int lane) {
#pragma unroll
  for (int gg = 0; gg < KPW / 16; ++gg) transpose16(stage + V_OFF, stage + VT_OFF, KPW * pw + 16 * gg, lane);
}
// Online softmax of one tile in place. sc[4g + e] = (row r0, key key0 + 8g + 2q4 + e), sc[4g + 2 + e] = (row r1, same
// key); rows r0 / r1 are tokens 2w / 2w + 1 (positions seq + 2w, seq + 2w + 1). S -> P = exp2(S c - m c + 8) with the
// new running maxima m0 / m1 (FP32): FA3's FP8 scaling (Max_offset 8, largest P 256 < 448, the E4M3 maximum); row
// sums l of the unrounded FP32 P (the 2^8 cancels in acc / l). Returns the rescale factors of O.
static __device__ __forceinline__ void softmax_tile(float* sc, int key0, int seq, int w, int q4, float qk_scale,
                                                    float& m0, float& m1, float& l0, float& l1, float& al0, float& al1) {
  const float NEG_INF = __uint_as_float(0xff800000u);
  if (key0 < 0 || key0 + BN - 1 > seq) {
#if LQ == 8
    const int lim0 = seq + 2 * w, lim1 = lim0 + 1;
#else
    const int lim0 = seq, lim1 = seq;  // decode: token 0 at position seq; rows r1 are padding
#endif
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kp = key0 + 8 * g + 2 * q4 + e;
        if (kp < 0 || kp > lim0) sc[4 * g + e] = NEG_INF;
        if (kp < 0 || kp > lim1) sc[4 * g + 2 + e] = NEG_INF;
      }
  }
  float mx0 = m0, mx1 = m1;
#pragma unroll
  for (int g = 0; g < NG; ++g) {
    mx0 = fmaxf(mx0, fmaxf(sc[4 * g], sc[4 * g + 1]));
    mx1 = fmaxf(mx1, fmaxf(sc[4 * g + 2], sc[4 * g + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mu0 = mx0 == NEG_INF ? 0.f : mx0, mu1 = mx1 == NEG_INF ? 0.f : mx1;
  al0 = ex2f((m0 - mu0) * qk_scale);
#if LQ == 8
  al1 = ex2f((m1 - mu1) * qk_scale);
#else
  al1 = 1.f;
#endif
  const float nb0 = 8.f - mu0 * qk_scale, nb1 = 8.f - mu1 * qk_scale;
  float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
  for (int g = 0; g < NG; ++g) {
    sc[4 * g] = ex2f(fmaf(sc[4 * g], qk_scale, nb0));
    sc[4 * g + 1] = ex2f(fmaf(sc[4 * g + 1], qk_scale, nb0));
#if LQ == 8
    sc[4 * g + 2] = ex2f(fmaf(sc[4 * g + 2], qk_scale, nb1));
    sc[4 * g + 3] = ex2f(fmaf(sc[4 * g + 3], qk_scale, nb1));
#else
    sc[4 * g + 2] = 0.f;  // decode: rows r1 are padding (P = 0, no exponentials)
    sc[4 * g + 3] = 0.f;
#endif
    ls0 += sc[4 * g] + sc[4 * g + 1];
    ls1 += sc[4 * g + 2] + sc[4 * g + 3];
  }
  l0 = l0 * al0 + ls0;
  l1 = l1 * al1 + ls1;
  m0 = mx0;
#if LQ == 8
  m1 = mx1;
#endif
}
// P (E4M3, round to nearest even, saturating) as the A fragments of the two k-steps: register (ks, 2hf + rr) holds rows
// r_rr, logical keys 32ks + 16hf + 4q4 .. + 3 = physical keys 32ks + 16hf + {2q4, 2q4 + 1, 8 + 2q4, 9 + 2q4}.
static __device__ __forceinline__ void pack_p8(const float* sc, u32 (*pa)[4]) {
#pragma unroll
  for (int ks = 0; ks < BN / 32; ++ks)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf)
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int g0 = 4 * ks + 2 * hf;
        pa[ks][2 * hf + rr] = f32x2_e4m3x2(sc[4 * g0 + 2 * rr], sc[4 * g0 + 2 * rr + 1])
                            | (f32x2_e4m3x2(sc[4 * g0 + 4 + 2 * rr], sc[4 * g0 + 5 + 2 * rr]) << 16);
      }
}

extern "C" __global__ void __launch_bounds__(384, 1) KNAME(  // 12 warps, one CTA per SM (<= 168 registers)
    const u16* __restrict__ qkv, long long qkv_stride, const long long* __restrict__ loc,
    unsigned char* kc, unsigned char* vc, const int* __restrict__ pt, long long pt_stride,
    const int* __restrict__ seq_lens, float* __restrict__ pacc, float* __restrict__ pml,
    const float* __restrict__ ks_ptr, const float* __restrict__ vs_ptr,
    double qkf_d, double sml2_d, double eps_d, long long nsplit_ll, long long page_ll, int* err) {
  extern __shared__ unsigned char smem_raw[];
  const u32 raw = smem_u32(smem_raw);
  const u32 sb = (raw + 1023u) & ~1023u;  // 1024-byte aligned: the 128B swizzle uses address bits 4-9
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nsplit = (int)nsplit_ll, page = (int)page_ll;
  const int b = blockIdx.x / nsplit, s = blockIdx.x % nsplit;
#if SEQ_FROM_CACHE
  const int seq = seq_lens[b] - LQ;  // serving: cache_seqlens = cached tokens + the block
#else
  const int seq = seq_lens[b];
#endif
  const int kv_hi = seq + LQ;
  const int chunk = ((kv_hi + nsplit - 1) / nsplit + BN - 1) / BN * BN;
  const int start = kv_hi - (nsplit - s) * chunk;
  const int n_tiles = chunk / BN;
  const int it0 = (start < 0 ? -start : 0) / BN;  // tiles wholly before position 0 are skipped
  const int ntiles = n_tiles > it0 ? n_tiles - it0 : 0;
  const bool last = (s == nsplit - 1);
  const u32 full0 = sb + BAR_OFF, empty0 = full0 + 8 * NSTAGE, newkv = full0 + 16 * NSTAGE;
  const float eps = (float)eps_d, qkf = (float)qkf_d, sml2 = (float)sml2_d;
  const float ks = *ks_ptr, vs = *vs_ptr;
  bool dead = false;

  if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) {
      mbar_init(full0 + 8 * i, 128);  // the 4 producer warps' lanes
      mbar_init(empty0 + 8 * i, 8);   // the 8 consumer warps
    }
    mbar_init(newkv, 256);            // every consumer thread, after its new-key/value stores
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp >= 8) {
    // ----------------- producer: 4 warps, loads only; warp pw gathers keys KPW pw .. KPW pw + KPW - 1 -----------------
    const int pw = warp - 8, kl = lane & (KPW - 1);
    const int* ptrow = pt + (long long)b * pt_stride;
    const u32 ptsm = sb + PT_OFF;
    for (int j = 0; j < PF; ++j) {
      if (j < ntiles && lane < KPW) {
        const int kp = start + TILE_AT(j) * BN + KPW * pw + lane;
        cp4(ptsm + ((j & (PTSLOTS - 1)) * BN + KPW * pw + lane) * 4, kp >= 0 ? (const void*)(ptrow + kp / page) : (const void*)pt,
            kp >= 0 ? 4u : 0u);
      }
      cp_commit();
    }
    for (int i = 0; i < ntiles; ++i) {
      cp_wait<PF - 1>();  // groups <= i done: page-table entries of tile i, keys/values of tile i - PF
      __syncwarp();
      if (i >= PF) {  // tile i - PF has landed (this warp's copies): its V^T, then publish
#if NEWKV_SMEM
        if (last && i == PF) mbar_wait(newkv, 0, dead, err, 3);  // tile 0's new rows, written by the consumers
#endif
        transpose_v(sb + ((i - PF) % NSTAGE) * STAGE_BYTES, pw, lane);
        fence_async();
        mbar_arrive(full0 + 8 * ((i - PF) % NSTAGE));
      }
      const int st = i % NSTAGE, use = i / NSTAGE;
      if (use > 0) mbar_wait(empty0 + 8 * st, (use - 1) & 1, dead, err, 1);
#if FA3_ORDER
      // The newest tile comes first: its cached rows are issued before the wait for the block's new-key stores.
      const bool nk = last && i == 0;
#else
      if (last && i == ntiles - 1) mbar_wait(newkv, 0, dead, err, 3);
#endif
      const int key0 = start + TILE_AT(i) * BN;
      // lane kl holds the row of key KPW pw + kl (its own page-table copy; for BN 64 lanes 16-31 mirror lanes 0-15)
      const int kpa = key0 + KPW * pw + kl;
      const int ea = (int)lds32(ptsm + ((i & (PTSLOTS - 1)) * BN + KPW * pw + kl) * 4);
      const int rowa = kpa >= 0 ? ea * page + kpa % page : 0;
      const u32 kst = sb + st * STAGE_BYTES, vst = kst + V_OFF;
      const int c = lane & 7;
#pragma unroll
      for (int ii = 0; ii < KPW / 4; ++ii) {
        const int kk = (lane >> 3) + 4 * ii;  // 0 .. KPW - 1
        const int ki = KPW * pw + kk;
        const int row = __shfl_sync(0xffffffffu, rowa, kk);
        const u32 sz = (key0 + ki) >= 0 ? 16u : 0u;
        const u64 goff = (u64)(unsigned)row * 128ull + (u64)(c * 16);
        const u32 so = ki * 128 + ((c ^ (ki & 7)) << 4);
#if FA3_ORDER
        if (!nk || key0 + ki < seq) {
          cp16(kst + so, kc + goff, sz);
          cp16(vst + so, vc + goff, sz);
        }
#else
        cp16(kst + so, kc + goff, sz);
        cp16(vst + so, vc + goff, sz);
#endif
      }
#if FA3_ORDER && !NEWKV_SMEM
      if (nk) {  // the block's own rows (keys seq .. seq + LQ - 1), once the consumers' stores are released
        mbar_wait(newkv, 0, dead, err, 3);
#pragma unroll
        for (int ii = 0; ii < KPW / 4; ++ii) {
          const int kk = (lane >> 3) + 4 * ii;
          const int ki = KPW * pw + kk;
          const int row = __shfl_sync(0xffffffffu, rowa, kk);
          const u64 goff = (u64)(unsigned)row * 128ull + (u64)(c * 16);
          const u32 so = ki * 128 + ((c ^ (ki & 7)) << 4);
          if (key0 + ki >= seq) {
            cp16(kst + so, kc + goff, 16u);
            cp16(vst + so, vc + goff, 16u);
          }
        }
      }
#endif
      if (i + PF < ntiles && lane < KPW) {
        const int kp = start + TILE_AT(i + PF) * BN + KPW * pw + lane;
        cp4(ptsm + (((i + PF) & (PTSLOTS - 1)) * BN + KPW * pw + lane) * 4,
            kp >= 0 ? (const void*)(ptrow + kp / page) : (const void*)pt, kp >= 0 ? 4u : 0u);
      }
      cp_commit();
    }
    cp_wait<0>();
    __syncwarp();
    for (int i = (ntiles > PF ? ntiles - PF : 0); i < ntiles; ++i) {
#if NEWKV_SMEM
      if (last && i == 0) mbar_wait(newkv, 0, dead, err, 3);
#endif
      transpose_v(sb + (i % NSTAGE) * STAGE_BYTES, pw, lane);
      fence_async();
      mbar_arrive(full0 + 8 * (i % NSTAGE));
    }
    return;
  }

  // --------------------------- consumers: one warpgroup per KV head ---------------------------
  const int h = warp >> 2, w = warp & 3, q4 = lane & 3, g8 = lane >> 2;
  if (last) {
    // The block's new keys (RMSNorm, / k_scale) and values (/ v_scale) for both heads, E4M3, at cache_loc:
    // thread -> token tid / 32, head (tid / 16) % 2, dims 4 * (tid % 16) .. + 3.
    const int j = tid >> 5, hh = (tid >> 4) & 1, d0 = (tid & 15) * 4;
#if LQ == 8
    const long long tok = (long long)b * 8 + j;
#else
    const long long tok = (long long)b;  // decode: warp 0 stores token 0's rows; the others only arrive below
    if (j == 0) {
#endif
    const u16* src = qkv + tok * qkv_stride;
    const u32 k01 = *(const u32*)(src + (16 + hh) * 64 + d0), k23 = *(const u32*)(src + (16 + hh) * 64 + d0 + 2);
    const u32 v01 = *(const u32*)(src + (18 + hh) * 64 + d0), v23 = *(const u32*)(src + (18 + hh) * 64 + d0 + 2);
    float kx[4] = {bflo(k01), bfhi(k01), bflo(k23), bfhi(k23)};
    float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    const float kr = rsqf(ss / 64.0f + eps);
    const long long row = loc[tok];
#if STOCK_ROUND
    // serving: stock's points: the normed key to BF16 (FusedQKNorm), then / k_scale and E4M3 (the KV store)
    const u32 kq = stock_f32x2_e4m3x2(bfr(kx[0] * kr) / ks, bfr(kx[1] * kr) / ks)
                 | (stock_f32x2_e4m3x2(bfr(kx[2] * kr) / ks, bfr(kx[3] * kr) / ks) << 16);
#else
    const u32 kq = stock_f32x2_e4m3x2(kx[0] * kr / ks, kx[1] * kr / ks) | (stock_f32x2_e4m3x2(kx[2] * kr / ks, kx[3] * kr / ks) << 16);
#endif
    const u32 vq = stock_f32x2_e4m3x2(bflo(v01) / vs, bfhi(v01) / vs) | (stock_f32x2_e4m3x2(bflo(v23) / vs, bfhi(v23) / vs) << 16);
    *(u32*)(kc + row * 128 + hh * 64 + d0) = kq;
    *(u32*)(vc + row * 128 + hh * 64 + d0) = vq;
#if NEWKV_SMEM
    {  // the same bytes into stage 0: the newest tile ends at kv_hi, so token j is its row BN - LQ + j
      const int ki = BN - LQ + j, cb = hh * 64 + d0;
      const u32 so = ki * 128 + (((cb >> 4) ^ (ki & 7)) << 4) + (cb & 15);
      sts32(sb + so, kq);
      sts32(sb + V_OFF + so, vq);
    }
#endif
#if LQ != 8
    }
#endif
    __threadfence_block();
#if NEWKV_SMEM
    fence_async();  // the stage-0 rows are read by wgmma (async proxy) after the producer's release of tile 0
#endif
    mbar_arrive(newkv);
  }

  // Queries in the wgmma E4M3 A-fragment layout: rows r0 = 16w + g8 (token 2w) and r1 = r0 + 8 (token 2w + 1),
  // query head 8h + g8; register (k-step ks, half hf) holds dims 32ks + 16hf + 4q4 .. + 3.
  u32 qa[2][4];
  {
    const int qh = 8 * h + g8;
    float x[2][16];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
#if LQ == 8
      const u16* src = qkv + ((long long)b * 8 + 2 * w + rr) * qkv_stride + qh * 64;
#else
      const u16* src = qkv + (long long)b * qkv_stride + qh * 64;  // token 0, in rows r0 of warp h only
      const bool real = w == h && rr == 0;
#endif
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4) {
        const int dd = 16 * c4 + 4 * q4;
#if LQ == 8
        const u32 a01 = *(const u32*)(src + dd), a23 = *(const u32*)(src + dd + 2);
#else
        const u32 a01 = real ? *(const u32*)(src + dd) : 0u, a23 = real ? *(const u32*)(src + dd + 2) : 0u;
#endif
        x[rr][4 * c4 + 0] = bflo(a01); x[rr][4 * c4 + 1] = bfhi(a01);
        x[rr][4 * c4 + 2] = bflo(a23); x[rr][4 * c4 + 3] = bfhi(a23);
      }
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[rr][i] * x[rr][i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqf(ss / 64.0f + eps);
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4) {
        // dims 16 * c4 + 4 * q4: k-step c4 / 2, half c4 % 2
#if STOCK_ROUND
        // serving: stock's points: the normed query to BF16 (FusedQKNorm), then E4M3 (q.to(fp8) before FA3)
        const u32 v = stock_f32x2_e4m3x2(bfr(x[rr][4 * c4] * r), bfr(x[rr][4 * c4 + 1] * r))
                    | (stock_f32x2_e4m3x2(bfr(x[rr][4 * c4 + 2] * r), bfr(x[rr][4 * c4 + 3] * r)) << 16);
#else
        const u32 v = stock_f32x2_e4m3x2(x[rr][4 * c4] * r, x[rr][4 * c4 + 1] * r)
                    | (stock_f32x2_e4m3x2(x[rr][4 * c4 + 2] * r, x[rr][4 * c4 + 3] * r) << 16);
#endif
        qa[c4 >> 1][(c4 & 1) * 2 + rr] = v;
      }
    }
  }
  const float qk_scale = sml2 * ks * qkf;  // logits -> exp2 units, applied in the FMA
  const float NEG_INF = __uint_as_float(0xff800000u);
  float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float sc[BN / 2];
  u32 pa[BN / 32][4];
#if LQ != 8
#pragma unroll
  for (int k = 0; k < BN / 8; ++k) pa[k >> 2][k & 3] = 0u;  // padding warps keep P = 0
#endif
  for (int i = 0; i < ntiles; ++i) {
    const int st = i % NSTAGE, use = i / NSTAGE;
    mbar_wait(full0 + 8 * st, use & 1, dead, err, 2);  // the load warps fenced (proxy) before their release
    const u32 kt = sb + st * STAGE_BYTES;
#if BN == 128
    const u32 vth = kt + VT_OFF + h * VT_HEAD;  // this head's V^T: 64 rows of 128 key bytes
#else
    const u32 vth = kt + VT_OFF + 64 * h;       // both heads in one 128-byte row
#endif
    const int key0 = start + TILE_AT(i) * BN;
    fence_regs_n<BN / 2>(sc);
    wg_fence();
    qk_tile(sc, qa, kt + 64 * h);
    wg_commit();
    wg_wait0();
    fence_regs_n<BN / 2>(sc);
#if LQ != 8
    if (w == h) {  // decode: only warp h holds real rows
#endif
    float al0, al1;
    softmax_tile(sc, key0, seq, w, q4, qk_scale, m0, m1, l0, l1, al0, al1);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      o[4 * g] *= al0; o[4 * g + 1] *= al0;
      o[4 * g + 2] *= al1; o[4 * g + 3] *= al1;
    }
    pack_p8(sc, pa);
#if LQ != 8
    }
#endif
#if PV_PROMOTE
    float t[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) t[k] = 0.f;
    fence_regs(t);
    fence_regs8(&pa[0][0]);
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < BN / 32; ++ks) wgmma_pv8(t, pa[ks], sw128_desc(vth + 32 * ks, 16, 1024));
    wg_commit();
    wg_wait0();
    fence_regs(t);
    fence_regs8(&pa[0][0]);
#pragma unroll
    for (int k = 0; k < 32; ++k) o[k] += t[k];
#else
    fence_regs(o);  // operand registers final before the warpgroup arrive (CUTLASS's warpgroup_fence_operand)
    fence_regs8(&pa[0][0]);
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < BN / 32; ++ks) wgmma_pv8(o, pa[ks], sw128_desc(vth + 32 * ks, 16, 1024));
    wg_commit();
    wg_wait0();
    fence_regs(o);
    fence_regs8(&pa[0][0]);
#endif
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * st);  // keys and V^T read
  }
  if (dead) {  // a bounded wait timed out (protocol fault): poison this thread's partial rows instead of a silent result
    const float nan = __uint_as_float(0x7fc00000u);
    m0 = m1 = l0 = l1 = nan;
#pragma unroll
    for (int k = 0; k < 32; ++k) o[k] = nan;
  }

  // Partials, the layout okc_attn_full_merge reads: row (b * nsplit + s) * 128 + 64h + r; max x qk_scale_factor.
  // A split without tiles writes (-inf, 0, 0).
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
#if LQ == 8
  const long long orow0 = ((long long)b * nsplit + s) * 128 + 64 * h + 16 * w + g8, orow1 = orow0 + 8;
  if (q4 == 0) {
    pml[orow0 * 2] = m0 * qkf;
    pml[orow0 * 2 + 1] = l0;
    pml[orow1 * 2] = m1 * qkf;
    pml[orow1 * 2 + 1] = l1;
  }
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    *(float2*)(pacc + orow0 * 64 + 8 * g + 2 * q4) = make_float2(o[4 * g], o[4 * g + 1]);
    *(float2*)(pacc + orow1 * 64 + 8 * g + 2 * q4) = make_float2(o[4 * g + 2], o[4 * g + 3]);
  }
#else
  // Decode writes only token 0's rows, 64h + g8 (the merge reads rows j * 8 + g for j < 1), from warp h.
  const long long orow0 = ((long long)b * nsplit + s) * 128 + 64 * h + g8;
  if (w == h) {
    if (q4 == 0) {
      pml[orow0 * 2] = m0 * qkf;
      pml[orow0 * 2 + 1] = l0;
    }
#pragma unroll
    for (int g = 0; g < 8; ++g)
      *(float2*)(pacc + orow0 * 64 + 8 * g + 2 * q4) = make_float2(o[4 * g], o[4 * g + 1]);
  }
#endif
}
'''
_CU_SRC = (_CU_SRC.replace("@D64@", ", ".join(f"%{i}" for i in range(64)))
           .replace("@DCON64@", ", ".join(f'"+f"(d[{i}])' for i in range(64)))
           .replace("@D32@", ", ".join(f"%{i}" for i in range(32)))
           .replace("@DCON@", ", ".join(f'"+f"(d[{i}])' for i in range(32))))
CU_VERIFY_THREADS = 384
# SMEM_USED + alignment slack, for both tile sizes (BN 128: 4 x 49,152 + 4 x 512 + 72 + 1,024 = 199,752; BN 64: 199,816)
CU_VERIFY_SMEM = max(4 * 49152 + 4 * 128 * 4 + 8 * 9, 8 * 24576 + 8 * 64 * 4 + 8 * 17) + 1024  # <= 227 KB
CU_VERIFY_BN = 128  # keys per tile (the plan's split chunks are rounded to it)
CU_VERIFY_PER_SM = 1  # 384 threads (12 warps) and ~195 KB of shared memory: one CTA per SM
KERNEL_NAME = "okc_cu_verify_sr"
FA3_ORDER = True   # P2 agreement margin (Claude, 2026-10-30): each split visits its newest tile first, as FA3 does
NEWKV_SMEM = True  # with FA3_ORDER: the new K / V rows also go to ring stage 0 (no wait before the first tile's loads)
_DEFINES = (("STOCK_ROUND", "SEQ_FROM_CACHE", f"KNAME {KERNEL_NAME}") + (("FA3_ORDER",) if FA3_ORDER else ())
            + (("NEWKV_SMEM",) if FA3_ORDER and NEWKV_SMEM else ()))


def _cu_api():
    try:
        from cuda.bindings import driver, nvrtc
    except ImportError:
        from cuda import cuda as driver, nvrtc
    return driver, nvrtc


class _CuVerify:
    """okc_cu_verify: NVRTC (sm_90a) -> cubin -> cuModuleLoadData -> cuLaunchKernel on torch's current stream.
    VENDOR (0c17688 _CuVerify) with serving changes: the NVRTC log and cubin buffers are at least 2 bytes (a 1-byte
    bytes object is an interpreter-wide shared singleton), and a launch from a thread without a current CUDA context
    makes the device's primary context current and launches again."""

    def __init__(self, defines=_DEFINES, name=KERNEL_NAME):
        import numpy as np
        self.name = name
        driver, nvrtc = _cu_api()
        self.driver, self.np = driver, np
        driver.cuInit(0)
        code = "".join(f"#define {d}\n" if " " in d else f"#define {d} 1\n" for d in defines) + _CU_SRC
        err, prog = nvrtc.nvrtcCreateProgram(code.encode(), b"okc_cu_verify.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram {err}")
        opts = [b"--gpu-architecture=sm_90a", b"-std=c++17", b"-default-device", b"--ptxas-options=-v"]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        _, n = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * max(n, 2)  # serving: >= 2 bytes (a 1-byte bytes object is a shared singleton)
        nvrtc.nvrtcGetProgramLog(prog, log)
        self.log = log.decode(errors="replace").strip("\x00 \n")
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtc {err}:\n{self.log[-6000:]}")
        _, n = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b" " * max(n, 2)
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        nvrtc.nvrtcDestroyProgram(prog)
        self._image = np.frombuffer(cubin, dtype=np.uint8).copy()
        err, self.mod = driver.cuModuleLoadData(self._image.ctypes.data)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData {err}")
        err, self.fn = driver.cuModuleGetFunction(self.mod, self.name.encode())
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction {err}")
        attr = driver.CUfunction_attribute
        (err,) = driver.cuFuncSetAttribute(self.fn, attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                           CU_VERIFY_SMEM)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuFuncSetAttribute {err}")
        self.regs = driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn)[1]
        self.lmem = driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.fn)[1]
        try:  # diagnostics: resident CTAs per SM at this block size and shared memory
            self.occ = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(self.fn, CU_VERIFY_THREADS, CU_VERIFY_SMEM)[1]
        except Exception:  # noqa: BLE001
            self.occ = -1
        self.ptxas = " ".join(l.strip() for l in self.log.splitlines()
                              if "Used" in l or "spill" in l or "C75" in l or "error" in l.lower())[:400]

    def __call__(self, grid, args):
        import struct
        np, driver = self.np, self.driver
        words = []
        for a in args:
            if isinstance(a, float):
                words.append(struct.unpack("<Q", struct.pack("<d", a))[0])
            elif isinstance(a, torch.Tensor):
                words.append(a.data_ptr())
            else:
                words.append(int(a) & 0xFFFFFFFFFFFFFFFF)
        vals = np.array(words, dtype=np.uint64)
        base = int(vals.ctypes.data)
        addrs = np.array([base + 8 * i for i in range(len(vals))], dtype=np.uint64)
        stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
        launch = (self.fn, grid, 1, 1, CU_VERIFY_THREADS, 1, 1, CU_VERIFY_SMEM, stream, int(addrs.ctypes.data), 0)
        (err,) = driver.cuLaunchKernel(*launch)
        if err == driver.CUresult.CUDA_ERROR_INVALID_CONTEXT:
            # serving: a thread without a current context: make the device's primary context (the one torch and this
            # module were loaded in) current, then launch again.
            _, dev = driver.cuDeviceGet(torch.cuda.current_device())
            _, ctx = driver.cuDevicePrimaryCtxRetain(dev)
            driver.cuCtxSetCurrent(ctx)
            (err,) = driver.cuLaunchKernel(*launch)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernel {err}")


# =================================================================================================================
# VENDOR: okc_attn_full_merge (muse_attention_decode @ 0c17688). Serving changes: the split count is a runtime
# argument (nsplit, not specialized; NS_P2 = its next power of two is the only shape constexpr, so batch 1-32 compile
# 7 variants instead of one per split count), and STOCK rounds O to BF16 before the norm-gate (FA3 writes BF16 O,
# which stock's rms_norm_gate reads).
# =================================================================================================================
@triton.jit(do_not_specialize=["nsplit"])
def okc_attn_merge(
    pacc_ptr, pml_ptr, qkv_ptr, qkv_stride, out_ptr, ks_ptr, vs_ptr, sm_scale_log2, eps, nsplit,
    L: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, NS_P2: tl.constexpr, STOCK: tl.constexpr,
):
    """One output row (request b, token j, query head qh) of a verify block: merges the row's
    nsplit partials against their common max, then RMSNorm * sigmoid(gate), BF16 out."""
    pid = tl.program_id(0)
    b = pid // (L * HQ)
    rem = pid % (L * HQ)
    j = rem // HQ
    qh = rem % HQ
    row = (qh // G) * BLOCK_M + j * G + qh % G
    sp = tl.arange(0, NS_P2)
    sp_ok = sp < nsplit
    o = (b * nsplit + sp) * (HKV * BLOCK_M) + row
    m = tl.load(pml_ptr + o * 2, mask=sp_ok, other=float("-inf"))
    l = tl.load(pml_ptr + o * 2 + 1, mask=sp_ok, other=0.0)
    qk_scale = sm_scale_log2 * tl.load(ks_ptr)
    m_g = tl.max(m, 0)
    m_u = tl.where(m_g == float("-inf"), 0.0, m_g)
    w = tl.exp2((m - m_u) * qk_scale)
    l_g = tl.sum(l * w, 0)
    d = tl.arange(0, D)
    a = tl.load(pacc_ptr + o[:, None] * D + d[None, :], mask=sp_ok[:, None], other=0.0)
    acc = tl.sum(a * w[:, None], 0)
    out = acc / tl.where(l_g > 0, l_g, 1.0) * tl.load(vs_ptr)
    if STOCK:
        out = out.to(tl.bfloat16).to(tl.float32)  # serving: O in BF16 before the norm-gate, as stock
    out = out * tl.rsqrt(tl.sum(out * out, 0) / D + eps)
    tok = (b * L + j).to(tl.int64)
    gate = tl.load(qkv_ptr + tok * qkv_stride + (HQ + 2 * HKV) * D + qh * D + d).to(tl.float32)
    tl.store(out_ptr + tok * (HQ * D) + qh * D + d, (out * tl.sigmoid(gate)).to(tl.bfloat16))


# =================================================================================================================
# The step path
# =================================================================================================================

def nsplit_for(batch, sms):
    """okc_cu_verify's split count from the batch size and SM count only (0c17688 _cu_verify_plan)."""
    return max(1, min(256, CU_VERIFY_PER_SM * sms // batch))


def fa3_logit_constant(scaling):
    """FA3's softmax_scale_log2: softmax_scale arrives as an FP32 parameter, times log2(e) in double, stored as FP32."""
    s32 = float(torch.tensor(float(scaling), dtype=torch.float32))
    return float(torch.tensor(s32 * LOG2E, dtype=torch.float32))


def _run(plan, qkv, loc, k_cache, v_cache, page_table, cache_seqlens, batch):
    """Our full-attention verify block: [T, HQ * HD] BF16 (the norm-gated output). Writes the block's new keys and
    values into k_cache / v_cache at loc. Launches only: no synchronization, scratch from the current allocator
    (a captured graph's own pool under capture)."""
    dev = qkv.device
    tokens = batch * LQ
    nsplit = nsplit_for(batch, plan["sms"])
    pacc = torch.empty((batch * nsplit * HKV * 64 * HD,), dtype=torch.float32, device=dev)
    pml = torch.empty((batch * nsplit * HKV * 64 * 2,), dtype=torch.float32, device=dev)
    one = plan["one"]
    plan["kern"](batch * nsplit, (qkv, qkv.stride(0), loc, k_cache, v_cache, page_table, page_table.stride(0),
                                  cache_seqlens, pacc, pml, one, one, 1.0, plan["sml2"], plan["eps"], nsplit, 1,
                                  plan["err"]))
    out = torch.empty((tokens, HQ * HD), dtype=torch.bfloat16, device=dev)
    okc_attn_merge[(tokens * HQ,)](
        pacc, pml, qkv, qkv.stride(0), out, one, one, plan["sml2"], plan["eps"], nsplit,
        L=LQ, G=HQ // HKV, HQ=HQ, HKV=HKV, D=HD, BLOCK_M=LQ * (HQ // HKV), NS_P2=max(2, _np2(nsplit)),
        STOCK=True, num_warps=2,
    )
    return out


_PLAN = None      # the process's plan from prepare(): None = not prepared, {"ok": False} = stock everywhere
_NOTED = set()    # (batch, decision) pairs already logged


def _note(batch, what):
    key = (batch, what)
    if key not in _NOTED:
        _NOTED.add(key)
        _log(f"verify batch {batch}: {what}")


def _layer_ok(mod):
    """Full-attention layer of the shape the kernel serves (host attributes only)."""
    attn = mod.attn
    return (mod.rotary_emb is None and attn.sliding_window_size in (-1, None) and mod.use_o_gate and mod.use_o_norm
            and mod._fused_qk_norm is not None
            and (mod.num_heads, mod.num_kv_heads, mod.head_dim) == (HQ, HKV, HD)
            and (attn.tp_q_head_num, attn.tp_k_head_num, attn.head_dim) == (HQ, HKV, HD)
            and not attn.is_cross_attention and not attn.logit_cap)


def _why_not(mod, qkv, forward_batch, batch, backend):
    """'' when this call can take our kernel, else the (first) reason not to. Host-side attributes only."""
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.cp.utils import is_cp_active

    if not isinstance(backend, FlashAttentionBackend):
        return f"backend {type(backend).__name__}"
    if (backend.fa_impl_ver, backend.page_size, backend.speculative_num_draft_tokens) != (3, 1, LQ):
        return f"FA{backend.fa_impl_ver} page {backend.page_size} draft tokens {backend.speculative_num_draft_tokens}"
    from sglang.srt.runtime_context import get_memory

    if get_memory().enable_unified_memory:
        return "unified KV storage"
    if backend.topk > 1 or backend.use_mla or backend.num_splits != 0:
        return f"topk {backend.topk} mla {backend.use_mla} num_splits {backend.num_splits}"
    if backend.kv_cache_dtype != FP8 or backend.kv_cache_is_mxfp8:
        return f"KV cache {backend.kv_cache_dtype}"
    md = backend.forward_metadata
    if backend.fa_skip_kv_cache or (backend.local_attn_builder is not None
                                    and backend.local_attn_builder.applies(mod.attn, md)):
        return "skip-KV-cache or local attention"
    if mod.attn.k_scale is not None or mod.attn.v_scale is not None:
        return "KV scales"
    if is_cp_active(forward_batch) or forward_batch.dcp_kv_mask is not None:
        return "context parallel"
    if getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None:  # as FA3's metadata reads it
        return "ragged verify"
    if (qkv.dim() != 2 or qkv.shape[0] != batch * LQ or qkv.shape[1] != QKV_WIDTH or qkv.dtype != torch.bfloat16
            or qkv.stride(1) != 1 or qkv.stride(0) % 2 or qkv.data_ptr() % 16):
        return f"qkv {tuple(qkv.shape)} {qkv.dtype} strides {qkv.stride()}"
    cs, pt = md.cache_seqlens_int32, md.page_table
    if (cs.dtype != torch.int32 or cs.dim() != 1 or cs.shape[0] != batch or not cs.is_contiguous()
            or pt.dtype != torch.int32 or pt.dim() != 2 or pt.shape[0] != batch or pt.stride(1) != 1
            or md.max_seq_len_q != LQ):
        return "metadata"
    loc = forward_batch.out_cache_loc
    if loc.dtype != torch.int64 or loc.dim() != 1 or loc.shape[0] < batch * LQ or loc.stride(0) != 1:
        return f"out_cache_loc {loc.dtype}"
    return ""


def _cache_ok(t):
    return (t.dtype in (FP8, torch.uint8) and t.is_contiguous() and tuple(t.shape[-2:]) == (HKV, HD)
            and t.data_ptr() % 16 == 0)


def forward(mod, qkv, forward_batch):
    """gated_attention's result for a full-attention layer's DFlash verify block ([T, HQ * HD] BF16), or None: stock
    runs (outside the plan, or a condition in _why_not)."""
    plan = _PLAN
    if not plan or not plan["ok"] or mod.layer_idx not in plan["layers"]:
        return None
    if not forward_batch.forward_mode.is_target_verify():
        return None
    batch = int(forward_batch.batch_size)
    if not ATTN_MIN_BATCH <= batch <= ATTN_MAX_BATCH:
        _note(batch, f"stock FA3 (outside ATTN_MIN_BATCH {ATTN_MIN_BATCH} .. ATTN_MAX_BATCH {ATTN_MAX_BATCH})")
        return None
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    try:
        why = _why_not(mod, qkv, forward_batch, batch, backend)
    except Exception as exc:  # noqa: BLE001 -- an attribute this SGLang does not have: stock
        why = f"check raised {type(exc).__name__}: {str(exc)[-200:]}"
    if not why:
        k_cache, v_cache = backend.token_to_kv_pool.get_kv_buffer(mod.attn.layer_id)  # HiCache's layer wait inside
        if not (_cache_ok(k_cache) and _cache_ok(v_cache)):
            why = f"KV buffer {k_cache.dtype} {tuple(k_cache.shape)} {k_cache.stride()}"
    if why:
        _note(batch, f"stock FA3 ({why})")
        return None
    md = backend.forward_metadata
    args = (plan, qkv, forward_batch.out_cache_loc, k_cache, v_cache, md.page_table, md.cache_seqlens_int32, batch)
    if _capture_started():
        try:
            out = _run(*args)
        except Exception as exc:  # noqa: BLE001
            _warn(f"verify batch {batch} raised after CUDA-graph capture began, re-raising (ATTN_ENABLED = False runs "
                  f"stock FA3): {type(exc).__name__}: {str(exc)[-400:]}")
            raise
    else:
        try:
            out = _run(*args)
        except Exception as exc:  # noqa: BLE001 -- before any capture: this process goes back to stock
            plan["ok"] = False
            _warn(f"FALLBACK verify batch {batch}: {type(exc).__name__}: {str(exc)[-400:]}; this process runs stock "
                  f"FA3 from now on")
            return None
    _note(batch, f"{KERNEL_NAME} nsplit {nsplit_for(batch, plan['sms'])} + okc_attn_merge")
    return out


_CAPTURE_STARTED = False  # sticky, see _capture_started


def _capture_started():
    """True from the first call under SGLang's capture mode (model_capture_mode(), breakable graphs) or on a capturing
    stream (as okc_moe.py)."""
    global _CAPTURE_STARTED
    if not _CAPTURE_STARTED and (torch.cuda.is_current_stream_capturing() or _sglang_capture_mode()):
        _CAPTURE_STARTED = True
    return _CAPTURE_STARTED


def _sglang_capture_mode():
    try:
        from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    except ImportError:
        return True  # cannot tell: no per-process fallback (a loud failure instead)
    return get_is_capture_mode()


# =================================================================================================================
# Load time: compile, self-test, plan
# =================================================================================================================

def prepare(model):
    """Once per process, from MuseSpark1xForCausalLM.post_load_weights: with ATTN_ENABLED, compile okc_cu_verify,
    self-test it against the image's stock path and set the plan. Any failure: stock everywhere (logged)."""
    global _PLAN
    if not ATTN_ENABLED or _PLAN is not None:
        return
    _PLAN = {"ok": False}
    t0 = time.time()
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)  # the loader runs under the model's default dtype (BF16)
    try:
        mods = [m for m in model.modules() if type(m).__name__ == "MuseSpark1xAttention"]
        full = [m for m in mods if m.rotary_emb is None and m.attn.sliding_window_size in (-1, None)]
        ok = [m for m in full if _layer_ok(m)]
        if not ok or len(ok) != len(full):
            _warn(f"kept on stock FA3: {len(ok)} of {len(full)} full-attention layers have the served shape")
            return
        ref = ok[0]
        if any(m.scaling != ref.scaling or m.norm_eps != ref.norm_eps for m in ok):
            _warn("kept on stock FA3: the full-attention layers differ in scaling or eps")
            return
        why = _unsupported_env()
        if why:
            _warn(f"kept on stock FA3: {why}")
            return
        dev = torch.device("cuda", torch.cuda.current_device())
        plan = {"ok": False, "sms": torch.cuda.get_device_properties(dev).multi_processor_count,
                "sml2": fa3_logit_constant(ref.scaling), "eps": float(ref.norm_eps),
                "one": torch.ones((), dtype=torch.float32, device=dev),  # unit KV scales, allocated once
                "err": torch.zeros(1, dtype=torch.int32, device=dev),  # the bounded waits' error flag, allocated once
                "layers": {m.layer_idx for m in ok if ATTN_LAYERS is None or m.layer_idx in ATTN_LAYERS}}
        tc = time.time()
        plan["kern"] = _CuVerify()
        k = plan["kern"]
        _log(f"{KERNEL_NAME}: compiled in {time.time() - tc:.1f} s, regs {k.regs} local {k.lmem} B smem "
             f"{CU_VERIFY_SMEM} ctas/SM {k.occ}; ptxas: {k.ptxas}")
        if "serialized" in k.log:
            _warn(f"kept on stock FA3: ptxas serialized {KERNEL_NAME}'s wgmma")
            return
        passed = selftest(plan, ref)
        if passed:
            plan["ok"] = True
            _PLAN = plan
        batches = list(range(ATTN_MIN_BATCH, ATTN_MAX_BATCH + 1))
        splits = sorted({nsplit_for(b, plan["sms"]) for b in batches}, reverse=True)
        _log(f"plan: {'ours' if passed else 'stock FA3 (self-test did not pass)'}: full-attention verify at batch "
             f"{ATTN_MIN_BATCH}..{ATTN_MAX_BATCH} on {KERNEL_NAME} (nsplit {splits}), {len(plan['layers'])} of "
             f"{len(full)} full layers, stock FA3 below batch {ATTN_MIN_BATCH}; rounding {ROUNDING}; "
             f"{time.time() - t0:.1f} s")
    except Exception as exc:  # noqa: BLE001
        import traceback
        _warn(f"kept on stock FA3: prepare raised {type(exc).__name__}: {str(exc)[-400:]}\n"
              f"{traceback.format_exc()[-2000:]}")
        _PLAN = {"ok": False}
    finally:
        torch.set_default_dtype(dtype)
        gc.collect()
        torch.cuda.empty_cache()  # self-test scratch back before KV-pool sizing


_NVRTC_PROBE = {}


def _unsupported_env():
    """'' if this GPU and its NVRTC / driver can run the kernel, else why not (versions logged once)."""
    if not torch.cuda.is_available():
        return "no CUDA"
    if torch.cuda.get_device_capability() != (9, 0):
        return f"compute capability {torch.cuda.get_device_capability()} (sm_90a only)"
    if "why" not in _NVRTC_PROBE:
        driver, nvrtc = _cu_api()
        err, major, minor = nvrtc.nvrtcVersion()
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _NVRTC_PROBE["why"] = f"nvrtcVersion failed: {err}"
            return _NVRTC_PROBE["why"]
        driver.cuInit(0)
        err, drv = driver.cuDriverGetVersion()
        if err != driver.CUresult.CUDA_SUCCESS:
            _NVRTC_PROBE["why"] = f"cuDriverGetVersion failed: {err}"
            return _NVRTC_PROBE["why"]
        info = f"libnvrtc {major}.{minor}, driver CUDA {drv // 1000}.{drv % 1000 // 10}"
        _log(info)
        if major > drv // 1000:
            _NVRTC_PROBE["why"] = f"{info}: this driver cannot load cubins from a newer major NVRTC"
        elif (major, minor) < (12, 0):
            _NVRTC_PROBE["why"] = f"{info}: NVRTC before 12.0"
        else:
            _NVRTC_PROBE["why"] = ""
    return _NVRTC_PROBE["why"]


# ---- self-test ---------------------------------------------------------------------------------------------------

def selftest_inputs(dev, seqs, pad=None, width_extra=4096, seed=0, rows_extra=64, rows=None, width=None):
    """Synthetic verify inputs laid out as SGLang hands them to FA3 under a CUDA graph (never derived from a call's
    data): qkv [T, 2304] BF16; an NHD FP8 cache [rows, 2, 64] (row 0 reserved, as SGLang's padding slot);
    page_table a [:batch] slice of a [ATTN_MAX_BATCH, W] int32 buffer wider than any request (graph-sized row stride);
    cache_seqlens = seq + 8 (a [:batch] slice); out_cache_loc int64. pad[b]: a CUDA-graph padding row (seq 1, its
    tokens written to slot 0, its table pointing at request 0's rows)."""
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    batch = len(seqs)
    pad = pad or [False] * batch
    seqs = [1 if p else s for s, p in zip(seqs, pad)]
    real_rows = sum(s + LQ for s, p in zip(seqs, pad) if not p)
    rows = rows or 1 + real_rows + rows_extra
    assert rows > real_rows
    perm = (1 + torch.randperm(rows - 1, generator=g, device=dev)).to(torch.int32)  # never row 0
    width = width or max(s + LQ for s in seqs) + width_extra
    pt_buf = torch.zeros((ATTN_MAX_BATCH, width), dtype=torch.int32, device=dev)
    cs_buf = torch.ones((ATTN_MAX_BATCH,), dtype=torch.int32, device=dev)
    loc = torch.zeros((batch * LQ,), dtype=torch.int64, device=dev)
    o = 0
    first = None
    for b, (s, p) in enumerate(zip(seqs, pad)):
        n = s + LQ
        if p:
            pt_buf[b, :n] = first[:n] if first is not None else perm[:n]
        else:
            pt_buf[b, :n] = perm[o:o + n]
            first = first if first is not None else perm[o:o + n]
            loc[b * LQ:(b + 1) * LQ] = perm[o + s:o + n].to(torch.int64)
            o += n
        cs_buf[b] = n
    f32 = torch.float32
    k_cache = torch.randn((rows, HKV, HD), generator=g, device=dev, dtype=f32).to(FP8)
    v_cache = torch.randn((rows, HKV, HD), generator=g, device=dev, dtype=f32).to(FP8)
    qkv = torch.randn((batch * LQ, QKV_WIDTH), generator=g, device=dev, dtype=f32).to(torch.bfloat16)
    cs = cs_buf[:batch]
    cu_q = torch.arange(0, batch * LQ + 1, LQ, dtype=torch.int32, device=dev)
    cu_k = torch.nn.functional.pad(torch.cumsum(cs, 0, dtype=torch.int32), (1, 0))
    real = torch.tensor([not p for p in pad], device=dev).repeat_interleave(LQ)
    return dict(qkv=qkv, k_cache=k_cache, v_cache=v_cache, page_table=pt_buf[:batch], cache_seqlens=cs, loc=loc,
                cu_q=cu_q, cu_k=cu_k, batch=batch, seqs=seqs, pad=pad, real=real, pt_buf=pt_buf, cs_buf=cs_buf)


def stock_reference(mod, a, k_cache, v_cache, num_splits=0):
    """The image's stock path for the block, as SGLang runs it on H200 with FA3: FusedQKNorm (BF16 q, k), the KV
    store (k, v cast to E4M3 at out_cache_loc, set_kv_buffer), q.to(fp8), flash_attn_with_kvcache (the call
    forward_extend makes), rms_norm_gate. Writes the new keys and values into k_cache / v_cache."""
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

    qkv, batch = a["qkv"], a["batch"]
    tokens = batch * LQ
    q, k = _stock_qk_norm(mod, qkv)
    v = qkv[:, (HQ + HKV) * HD:(HQ + 2 * HKV) * HD]
    # set_kv_buffer's cast, stored through a uint8 view as SGLang's pool does (FP8 has no index_put)
    k_cache.view(torch.uint8).view(-1, HKV, HD)[a["loc"]] = k.reshape(tokens, HKV, HD).to(FP8).view(torch.uint8)
    v_cache.view(torch.uint8).view(-1, HKV, HD)[a["loc"]] = v.reshape(tokens, HKV, HD).to(FP8).view(torch.uint8)
    out = flash_attn_with_kvcache(
        q=q.contiguous().view(tokens, HQ, HD).to(FP8), k_cache=k_cache.view(-1, 1, HKV, HD),
        v_cache=v_cache.view(-1, 1, HKV, HD), page_table=a["page_table"], cache_seqlens=a["cache_seqlens"],
        cu_seqlens_q=a["cu_q"], cu_seqlens_k_new=a["cu_k"], max_seqlen_q=LQ, softmax_scale=mod.scaling, causal=True,
        window_size=(-1, -1), softcap=0.0, return_softmax_lse=False, num_splits=num_splits, ver=3)
    if isinstance(out, tuple):
        out = out[0]
    return _stock_norm_gate(mod, out.reshape(tokens, HQ * HD), qkv[:, (HQ + 2 * HKV) * HD:])


def _stock_qk_norm(mod, qkv):
    try:
        return mod._fused_qk_norm(qkv)  # the layer's own op (its backend dispatch: Triton on CUDA)
    except Exception:  # noqa: BLE001 -- outside a server context: the op's Triton implementation directly
        return mod._fused_qk_norm.forward_triton(qkv)


def _stock_norm_gate(mod, x, gate):
    try:
        return mod._fused_o_norm_gate(x, gate)
    except Exception:  # noqa: BLE001 -- the function its JIT backend calls
        from sglang.kernels.ops.layernorm.muse_spark_norm_gate_jit import rms_norm_gate
        return rms_norm_gate(x, gate, None, head_dim=HD, eps=mod.norm_eps, has_norm=True)


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def compare(ours, stock, real):
    """(rel L2, fraction of BF16 elements that differ) over the real (non-padding) tokens."""
    o, s = ours[real], stock[real]
    return _rel(o, s), float((o != s).float().mean())


def launch_partials(plan, a, k_cache, v_cache):
    """The kernel alone: (pml [rows, 2], pacc [rows, 64]) in its partial layout."""
    batch = a["batch"]
    dev = a["qkv"].device
    nsplit = nsplit_for(batch, plan["sms"])
    pacc = torch.empty((batch * nsplit * 128 * 64,), dtype=torch.float32, device=dev)
    pml = torch.empty((batch * nsplit * 128 * 2,), dtype=torch.float32, device=dev)
    plan["kern"](batch * nsplit, (a["qkv"], a["qkv"].stride(0), a["loc"], k_cache, v_cache, a["page_table"],
                                  a["page_table"].stride(0), a["cache_seqlens"], pacc, pml, plan["one"], plan["one"],
                                  1.0, plan["sml2"], plan["eps"], nsplit, 1, plan["err"]))
    return pml.view(-1, 2), pacc.view(-1, 64)


def model_partials(plan, a, k_cache, v_cache):
    """Torch model of the kernel's partials (VENDOR 0c17688 _cu_model_partials, serving: stock's rounding points for q,
    seq from cache_seqlens, unit scales, the logit constant c = sml2): the same end-aligned splits and 128-key tiles,
    q = E4M3(BF16(RMSNorm(x))), FP32 scores, P = exp2(S c - m c + 8), row sums of the unrounded P, E4M3(P) x values.
    Reads the caches after the kernel stored the block's keys."""
    batch = a["batch"]
    qkv = a["qkv"].float()
    dev = qkv.device
    nsplit = nsplit_for(batch, plan["sms"])
    c = plan["sml2"]
    eps = plan["eps"]
    kc = k_cache.view(-1, HKV, HD).float()
    vc = v_cache.view(-1, HKV, HD).float()
    f32 = torch.float32
    pml = torch.full((batch * nsplit * 128, 2), float("nan"), device=dev, dtype=f32)
    pacc = torch.full((batch * nsplit * 128, 64), float("nan"), device=dev, dtype=f32)
    R = 8 * LQ
    jrow = torch.arange(R, device=dev) // 8
    bn = CU_VERIFY_BN
    for b in range(batch):
        seq = a["seqs"][b]
        x = qkv[b * LQ:(b + 1) * LQ, :HQ * HD].view(LQ, HQ, HD)
        q8 = (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)).to(torch.bfloat16).to(FP8).float()
        q8 = q8.view(LQ, 2, 8, HD).permute(1, 0, 2, 3).reshape(2, R, HD)
        kv_hi = seq + LQ
        chunk = _cdiv(_cdiv(kv_hi, nsplit), bn) * bn
        for s in range(nsplit):
            start = kv_hi - (nsplit - s) * chunk
            it0 = max(-start, 0) // bn
            m = torch.full((2, R), float("-inf"), device=dev, dtype=f32)
            l = torch.zeros(2, R, device=dev, dtype=f32)
            acc = torch.zeros(2, R, HD, device=dev, dtype=f32)
            its = range(it0, chunk // bn)
            for it in (reversed(its) if FA3_ORDER else its):  # the kernel's visit order
                kp = start + it * bn + torch.arange(bn, device=dev)
                ok = kp >= 0
                kpc = kp.clamp(min=0)
                rows = a["page_table"][b, kpc].long()
                k = kc[rows] * ok[:, None, None]
                v = vc[rows] * ok[:, None, None]
                sc = torch.einsum("hrd,nhd->hrn", q8, k)
                vis = ok[None, :] & (kp[None, :] <= seq + jrow[:, None])
                sc = torch.where(vis[None], sc, torch.full_like(sc, float("-inf")))
                mx = torch.maximum(m, sc.amax(-1))
                mu = torch.where(mx == float("-inf"), torch.zeros_like(mx), mx)
                al = torch.exp2((m - mu) * c)
                p = torch.exp2(sc * c - (mu * c)[..., None] + 8.0)
                l = l * al + p.sum(-1)
                acc = acc * al[..., None] + torch.einsum("hrn,nhd->hrd", p.to(FP8).float(), v)
                m = mx
            for hh in range(2):
                r0 = (b * nsplit + s) * 128 + 64 * hh
                pml[r0:r0 + R, 0] = m[hh]
                pml[r0:r0 + R, 1] = l[hh]
                pacc[r0:r0 + R] = acc[hh]
    return pml, pacc


def model_check(plan, a, k_cache, v_cache):
    """Kernel partials vs model_partials (VENDOR 0c17688 _cu_model_check): relative L2 of acc / l over rows with keys,
    the largest error of the row maxima in exp2 units, and empty splits written as (-inf, 0, 0)."""
    gm, ga = launch_partials(plan, a, k_cache, v_cache)
    mm, ma = model_partials(plan, a, k_cache, v_cache)
    dev = gm.device
    rows = (torch.arange(gm.shape[0], device=dev) % 64) < 8 * LQ
    has = rows & (mm[:, 1] > 0)
    rel = _rel(ga[has] / gm[has, 1:2], ma[has] / mm[has, 1:2])
    dmax = float(((gm[has, 0] - mm[has, 0]).abs() * plan["sml2"]).max()) if bool(has.any()) else 0.0
    empty_ok = bool((gm[rows & ~has, 1] == 0).all()) and bool(torch.isinf(gm[rows & ~has, 0]).all())
    return rel, dmax, empty_ok


# (batch lengths, padding rows, torch-model check): page 1, the served shapes; empty and partly negative splits
# (short requests at batch 4), splits of 13-17 tiles at batch 8 (the 4-stage ring wraps), CUDA-graph padding rows.
SELFTEST_CASES = (
    ([20000], None, True),
    ([9000, 3001], None, False),
    ([6000, 63, 1, 2500], None, True),
    ([5000, 1, 1, 1], [False, True, True, True], False),
    ([26000 + 1111 * i for i in range(8)], None, False),
    ([3400 + 29 * i for i in range(16)], None, False),
    ([3400 + 29 * i for i in range(32)], None, True),
)
CAPTURE_BATCHES = (4, 8, 32)


def selftest(plan, mod):
    """Every check prints one line; True only if all pass. Covers batch 1-32 whatever ATTN_MIN_BATCH is (the C1 line
    is batch 1)."""
    dev = plan["one"].device
    err = plan["err"]
    passed = True
    t0 = time.time()
    for i, (seqs, pad, with_model) in enumerate(SELFTEST_CASES):
        a = selftest_inputs(dev, seqs, pad, seed=31 + i)
        ks, vs = a["k_cache"].clone(), a["v_cache"].clone()
        stock = stock_reference(mod, a, ks, vs)
        ko, vo = a["k_cache"].clone(), a["v_cache"].clone()
        ours = _run(plan, a["qkv"], a["loc"], ko, vo, a["page_table"], a["cache_seqlens"], a["batch"])
        torch.cuda.synchronize()
        code = int(err.item())
        rel, frac = compare(ours, stock, a["real"])
        locs = a["loc"][a["real"]]
        kdiff = float((ko.view(torch.uint8)[locs] != ks.view(torch.uint8)[locs]).float().mean())
        vdiff = float((vo.view(torch.uint8)[locs] != vs.view(torch.uint8)[locs]).float().mean())
        finite = bool(torch.isfinite(ours.float()).all())
        ok = code == 0 and finite and rel <= SELFTEST_REL_TOL and kdiff <= SELFTEST_K_BYTES_TOL and vdiff == 0.0
        line = (f"selftest batch {a['batch']}{' (padding rows)' if pad else ''}: ours~stock rel {rel:.2e} "
                f"({100 * frac:.1f}% of BF16 elements), new K bytes != stock {kdiff:.5f}, V {vdiff:.5f}, err {code}, "
                f"finite {finite}")
        if a["batch"] == 1:  # C1: stock at a neighbouring split count, the closest stand-in for its own noise
            d = fa3_splits_model(a["seqs"])[0]
            alt = stock_reference(mod, a, a["k_cache"].clone(), a["v_cache"].clone(), num_splits=max(1, d - 1))
            same = stock_reference(mod, a, a["k_cache"].clone(), a["v_cache"].clone(), num_splits=d)
            r_alt, f_alt = compare(alt, stock, a["real"])
            line += (f"; C1 agreement: ours~stock {rel:.2e} vs stock at {max(1, d - 1)} splits~stock {r_alt:.2e} "
                     f"({100 * f_alt:.1f}%) = {rel / max(r_alt, 1e-30):.2f}x; FA3 split model {d} reproduces stock "
                     f"{bool(torch.equal(same, stock))}")
        if with_model:
            mrel, dmax, empty_ok = model_check(plan, a, ko.clone(), vo.clone())
            torch.cuda.synchronize()
            code2 = int(err.item())
            ok = ok and mrel <= SELFTEST_MODEL_TOL and dmax <= SELFTEST_MAX_DM and empty_ok and code2 == 0
            line += f"; vs the FP8-P model: acc/l rel {mrel:.2e}, max dm {dmax:.2e}, empty splits ok {empty_ok}"
        _log(f"{line}: {'PASS' if ok else 'FAIL'}")
        if not ok:
            err.zero_()
            passed = False
        del a, ks, vs, ko, vo, stock, ours
    passed = capture_tests(plan) and passed
    passed = warm(plan) and passed
    _log(f"selftest {'PASS' if passed else 'FAIL: stock FA3 kept'} ({time.time() - t0:.1f} s)")
    return passed


def fa3_splits_model(seqs, sms=132, static=57):
    """FA3's dynamic split count per request as modelled in emu/serving_attn/attn_agree.py ([U]: from FA3's
    flash_prepare_scheduler.cu as recalled); logged only, never used for dispatch."""
    nblk = [_cdiv(s + LQ, CU_VERIFY_BN) for s in seqs]
    bps = -(-int(sum(nblk) * 1.1 * HKV * 1000000) // (sms * 1000000))
    return [max(1, min(_cdiv(n, max(bps, 1)), static)) for n in nblk]


def capture_tests(plan):
    """Our path captured in a CUDA graph at a few batch sizes, replayed on new inputs written into the same buffers
    (lengths, page table, out_cache_loc, qkv, as SGLang's replay updates them), against eager on the same inputs:
    bitwise equal output and cache rows."""
    dev = plan["one"].device
    ok_all = True
    for batch in CAPTURE_BATCHES:
        label = f"capture batch {batch}"
        try:
            shape = dict(rows=3200 * batch + 64, width=8192)  # room for both input sets' rows
            a = selftest_inputs(dev, [2000 + 37 * i for i in range(batch)], seed=71 + batch, **shape)
            b = selftest_inputs(dev, [2900 - 41 * i for i in range(batch)], seed=91 + batch, **shape)
            kc0, vc0 = b["k_cache"].clone(), b["v_cache"].clone()
            kc, vc = a["k_cache"].clone(), a["v_cache"].clone()
            qkv, loc, pt, cs = a["qkv"], a["loc"], a["page_table"], a["cache_seqlens"]

            def run():
                return _run(plan, qkv, loc, kc, vc, pt, cs, batch)

            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                run()
            torch.cuda.current_stream().wait_stream(side)
            graph, out = _graph_capture(run)
            for dst, src in ((qkv, b["qkv"]), (loc, b["loc"]), (cs, b["cache_seqlens"]), (kc, kc0), (vc, vc0)):
                dst.copy_(src)
            a["pt_buf"].copy_(b["pt_buf"])
            graph.replay()
            torch.cuda.synchronize()
            got, kg, vg = out.clone(), kc.clone(), vc.clone()
            kc.copy_(kc0)
            vc.copy_(vc0)
            eager = run()
            torch.cuda.synchronize()
            same = bool(torch.equal(got, eager)) and bool(torch.equal(kg.view(torch.uint8), kc.view(torch.uint8))) \
                and bool(torch.equal(vg.view(torch.uint8), vc.view(torch.uint8)))
            finite = bool(torch.isfinite(got.float()).all())
            ok = same and finite and int(plan["err"].item()) == 0
            _log(f"{label}: {'PASS' if ok else 'FAIL'}: graph replay == eager bitwise {same} (output and cache), "
                 f"finite {finite}")
            del graph, out
        except Exception as exc:  # noqa: BLE001
            ok = False
            _log(f"{label}: FAIL: {type(exc).__name__}: {str(exc)[-300:]}")
        torch.cuda.empty_cache()
        ok_all = ok_all and ok
    return ok_all


def warm(plan):
    """Every batch size in the range once on short inputs, so nothing compiles at capture (the merge has one Triton
    variant per next power of two of the split count)."""
    dev = plan["one"].device
    t0 = time.time()
    ok = True
    variants = set()
    for batch in range(ATTN_MIN_BATCH, ATTN_MAX_BATCH + 1):
        a = selftest_inputs(dev, [300 + 7 * i for i in range(batch)], seed=batch)
        out = _run(plan, a["qkv"], a["loc"], a["k_cache"], a["v_cache"], a["page_table"], a["cache_seqlens"], batch)
        ok = ok and bool(torch.isfinite(out.float()).all())
        variants.add(max(2, _np2(nsplit_for(batch, plan["sms"]))))
    torch.cuda.synchronize()
    ok = ok and int(plan["err"].item()) == 0
    _log(f"warm: batch {ATTN_MIN_BATCH}..{ATTN_MAX_BATCH}, {len(variants)} merge variants, {time.time() - t0:.1f} s: "
         f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---- CUDA-graph capture by hand (as okc_moe.py; a failed capture is cleaned up) ------------------------------------

_ABANDONED_GRAPHS = []  # CUDAGraphs whose capture failed: kept, never destroyed (see _abandon_capture)


def _abandon_capture(graph, stream, device, pool, reset_rng):
    """Clean up after a capture that raised in capture_begin or capture_end (okc_moe.py's steps: end an open stream
    capture with the driver API, end and release the allocator pool, reset the CUDA generator's capture state)."""
    _ABANDONED_GRAPHS.append(graph)
    with torch.cuda.stream(stream):
        open_capture = torch.cuda.is_current_stream_capturing()
    steps = [lambda: _end_stream_capture(stream)] if open_capture else []
    steps += [lambda: torch._C._cuda_endAllocateToPool(device, pool), lambda: torch._C._cuda_releasePool(device, pool)]
    if reset_rng:
        steps.append(_reset_rng_capture)
    for step in steps:
        try:
            step()
        except Exception as exc:  # noqa: BLE001 -- usually torch's own capture_end already did this step
            _warn(f"capture cleanup step {getattr(step, '__name__', 'step')} raised {type(exc).__name__}: {exc}")


def _end_stream_capture(stream):
    driver, _ = _cu_api()
    err, raw = driver.cuStreamEndCapture(driver.CUstream(stream.cuda_stream))
    if int(err) != 0:
        _warn(f"cuStreamEndCapture returned {err}")
    if raw is not None and int(raw):
        driver.cuGraphDestroy(raw)


def _reset_rng_capture():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The CUDA Graph is empty")
        _graph_capture(lambda: None, reset_rng=False)


def _graph_capture(fn, reset_rng=True):
    """(graph, out): fn() captured into a new CUDAGraph on a fresh stream, thread_local capture mode."""
    device = torch.cuda.current_device()
    pool = torch.cuda.graph_pool_handle()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    with torch.cuda.stream(stream):
        ended = False
        try:
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                out = fn()
            finally:
                graph.capture_end()
                ended = True
        finally:
            if not ended:
                _abandon_capture(graph, stream, device, pool, reset_rng)
    torch.cuda.current_stream().wait_stream(stream)
    return graph, out
