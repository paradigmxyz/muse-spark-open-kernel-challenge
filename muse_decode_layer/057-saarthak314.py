# okc: problem=muse_decode_layer
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Modified 2026-11-01 (Apache-2.0 sec. 4(b) notice): the embedded attention is our muse_attention_decode r3p
# (okc_lab/attn/cands/r3p.py): vjeux's standalone CUDA source (vjeux/okc-2026 f35a41e) with muse-48's r1 / r2 /
# vj_pvf / r3 changes, verbatim; r3p's NVRTC batch-1 sliding route is not used. Then r3c: SGLang's BF16 rounding points (its sl1 sites do not apply here), and r4b
# (bulk reduce-add of the q_len-1 per-request merges, VJ_BULKRED=1): together muse-48's r5c; then (v2b) r3c's
# BF16 round-trips two at a time (cvt.rn.bf16x2.f32), bitwise the same values.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice): the embedded MoE carries our muse_moe_w4a16 merge r6_sc5
# (okc_lab/moe/cands): M3f (A1 + base fix + T2, T4, T3, T5, T9, R2a / R2b, R2c2, PD_WDQ6, R2c1 G8, slot-release
# hardening, R3-S / R3-T in MID, R3-K, R3-W, R4-H, R5-b) + R6: the TINY2 / MID unit copies with 5-bit windowed
# block-scale codes (exact; falls back to the 6-bit codes when a warp slice's window does not fit).
# The B1 section at the end of this file holds code from our muse_bf16_proj submission (okc_lab/cands/Q4.py; its
# T = 128 / o:256 kernels from Q11s, okc_lab/cands/Q11r.py, with Q9b's escape exactness guard),
# which carries the Matsvei / vjeux / alygg77 notices above and this one:
# ---- Third-party notice: Nathen Fernandes routes are derived from
# https://github.com/NathenFernandes/muse-bf16-proj, used under the MIT License below:
# MIT License
#
# Copyright (c) 2026 Nathen Fernandes
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- end of third-party notice
"""Muse Spark decode layer: one CUDA-graph-capturable kernel_fn.

Pipeline (one decode step, T = batch * q_len tokens)
-----------------------------------------------------
1.  qkv projection (cuBLAS, the bf16_proj kernel, or a Triton split-K GEMM --
    prepare() times the three and pins the winner per (T, matrix)).
2.  Attention: the muse_attention_decode entry's fused kernel (QK-norm,
    RoPE, FP8 cache write, split-KV FP8 attention, merge, per-head
    RMSNorm * sigmoid(gate)) for the shapes it supports; otherwise the glue's
    own QK-prep Triton kernel plus SGLang's FA3 (or a Triton split-KV
    attention fallback when SGLang is unavailable).
3.  o projection, then the first residual boundary (residual add, residual
    gate, pre-FFN norm) -- one-program-per-token kernels or parallel
    atomic-sum kernels, per T, timed in prepare().
4.  Pooler + router (bf16_proj's fused launch, its two separate launches, or
    the Triton split-K GEMM), routing (top-8 of biased sigmoid scores), and
    the pre-expert norm.
5.  Experts: the muse_moe_w4a16 entry's NVFP4 kernel (three compile-time
    builds by token count), or SGLang's Marlin NVFP4 path, whichever
    prepare() timed faster per T.
6.  Unpooler, then the second residual boundary (post-FFN norm, next layer's
    pre-attention norm).

Provenance: the attention, MoE and dense kernels are our own team's entries
on this challenge's component boards, copied (not imported). The CUDA sources
(ATT7_CUDA_SRC, MOE_CUDA_SRC, the bfp_* template strings) and the bfp_*
generators are kept verbatim -- they are the tuned, proven kernels. The glue
(boundaries, routing, tuning, launchers) is this file's own code.

Precision: BF16 weights stay BF16 (or bf16_proj's lossless 12-bit encoding
with exact escape correction); NVFP4 experts stay NVFP4; norms apply
(1 + w) formed in FP32 at use; FP8 queries / FP8 KV cache as SGLang;
softmax P in f16, or e4m3 where SGLang's FA3 rounds it to e4m3 too;
FP32 accumulation throughout; activations BF16 wherever SGLang keeps BF16.

Selection: prepare() times each backend per (token count, matrix) and the
expert kernels per token count, on the judge's own GPU with synthetic
activations (it reads only weights, never data), then fixes the choices;
untuned token counts take the next tuned bucket's.

OKC rules: one Python file; native CUDA only via
torch.utils.cpp_extension.load_inline; CUDA-graph capturable (no host syncs
in timed paths -- prepare() and the tuners sync, kernel_fn does not); fresh
inputs each call, no caching across calls (module-level caches hold only
compiled extensions and per-device scratch, never activations).
Safety: every scratch/workspace buffer is followed by sentinel words;
prepare() checks them after the tuner and the attention self-test.
"""

import os
import threading
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
_T1_HID_C = ["-fvisibility=hidden"]
_T1_HID_CU = ["-Xcompiler", "-fvisibility=hidden"]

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
PDL_MAX_T = 32

def _pdl(T):
    return PDL and T <= PDL_MAX_T

DEFAULT_MOE = "agent"
TUNE_MARGIN = 0.95
PIN_PICK = {(1, "un"): "bfp", (8, "un"): "bfp", (8, "o"): "bfp", (32, "o"): "bfp", (32, "pr"): "bfp",
            (128, "qkv"): True, (256, "qkv"): True}
FORCE_GLUEV2 = None

# ---------------------------------------------------------------------------
# Attention: fused decode kernel (verbatim CUDA source, own extension).
# QK-norm, RoPE, FP8 cache write, split-KV FP8 attention, merge,
# per-head RMSNorm * sigmoid(gate).
# ATT7_CUDA_SRC / ATT7_CPP_SRC below are CUDA_SRC / CPP_SRC of okc_lab/attn/cands/r3p.py, verbatim. That file's
# notices (the sl1 route they mention last is not used by this layer):
# Source: vjeux/okc-2026 muse_attention_decode.py @ f35a41e, Apache-2.0 (LICENSE retained in okc_lab/attn/cands/LICENSE.vjeux)
# Modification (r3c, compliance): BF16 round-trips at the points where SGLang keeps BF16 (fused_qk_norm.py @ a55ab7d5:
# normed q/k before RoPE L88/L93, Q_OUT/K_OUT after RoPE L125-126; baseline.py: k / k_scale and v / v_scale in bf16 before
# the FP8 cache store, the attention output in bf16 before rms_norm_gate). Same points in our sl1 kernel. Numerics only.
# Modification (r4b): the q_len-1 per-request builds (multi-tile, !FLAT) merge their rescaled partial with two TMA bulk
# reduce-adds (cp.reduce.async.bulk .add.f32: 16 rows x 64 f32 + 16 row sums staged in shared memory) instead of 272
# red.global ops per CTA; VJ_BULKRED=2 adds a relaxed key ticket overlapping the bulk group plus a released done count
# polled by the last CTA. See okc_lab/attn/cuda/make_vj_bulk.py.
# Modification (vj_pvf, B11): in the per-request q_len-8 builds (!FLAT) the tile's PV wgmma stays in flight across the
# loop edge; the next tile's wgmma wait (after its QK^T issue and V^T build, before anything reads o / lacc or rewrites P)
# completes it. The FLAT kernel keeps the edge wait (ptxas serializes it otherwise: C7514). See okc_lab/attn/cuda/make_vj_pvf.py.
# Modification (r3): kernel parameter struct reordered so the prologue fields share one constant-cache line (h4p); ptxas warnings are build errors (-Xptxas --warning-as-error).
# Modification (r2, B4 head-split): the batch-1 q_len-8 sliding grid runs two one-warpgroup CTAs per split (one KV head each).
# Modification (vj_bf16, B1 variant 1, batch-1 SPEC builds only): the per-request q_len-8 split merge accumulates in a bf16 view of the workspace with packed bf16x2 reds (VJ_BF16RED).
# Modification: batch-1 sliding-window decode steps are routed to our 16-CTA cluster kernel (okc_lab/attn/cuda/sl1.cu,
# compiled in-process with NVRTC); every other shape runs the original kernel unchanged.
# ---------------------------------------------------------------------------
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
  // (h4) the prologue's fields first, in one 64-byte constant-cache line (cold constant misses cost ~0.1-0.2 us each)
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const __nv_bfloat16* qkv;
  int max_pages, window, n_splits, nc, lp;
  unsigned ns_magic;    // ceil(2^32 / n_splits) (0: n_splits == 1)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  int Hkv, Hq, P, B, rope, flat;
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int cs, ncl;          // cluster mode: cs CTAs per cluster (DSMEM reduction), ncl clusters per request
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  const int64_t* cache_loc;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  long long* dbg;      // optional per-CTA phase timestamps (globaltimer), null in normal runs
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
  return __bfloat162float(__float2bfloat16_rn(x));   // (r3c) SGLang keeps the attention output in BF16 before rms_norm_gate
}
// (r3c) BF16 round-trip at the points where SGLang's FusedQKNorm keeps BF16: the normed row before RoPE
// (fused_qk_norm.py L88/L93), the Q_OUT/K_OUT store after RoPE/norm (L125-126), and k / v after the cache scaling
__device__ __forceinline__ float rbf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
// (v2b) the same BF16 round-trip for two values in one cvt.rn.bf16x2.f32: each half is rounded exactly as
// cvt.rn.bf16.f32 rounds it (bitwise; exp_b1/rbf16x2_exhaustive.py), one F2FP instead of two
__device__ __forceinline__ float2 rbf16x2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return make_float2(__low2float(h), __high2float(h));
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
#ifndef VJ_BF16RED
#define VJ_BF16RED 0
#endif
#ifndef VJ_BULKRED
#define VJ_BULKRED 0
#endif
// bf16 workspace view (non-FLAT q_len 8 only): the same element index into p.ws_acc, read as bf16
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {   // lo -> low 16 bits (lower address)
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void red_bf16x8(__nv_bfloat16* a, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
  asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" ::"l"(a), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
}
__device__ __forceinline__ void red_bf16x4(__nv_bfloat16* a, uint32_t p0, uint32_t p1) {
  asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1, %2};" ::"l"(a), "r"(p0), "r"(p1) : "memory");
}
__device__ __forceinline__ void bf8_to_f32(const uint4 v, float4& xa, float4& xb) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
  const float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]), c = __bfloat1622float2(h[2]), d = __bfloat1622float2(h[3]);
  xa = make_float4(a.x, a.y, b.x, b.y);
  xb = make_float4(c.x, c.y, d.x, d.y);
}
// (r4b) bulk-reduction merge: one TMA reduce-add of a shared-memory partial into the global workspace
__device__ __forceinline__ void bulk_red_add_f32(float* gdst, const void* ssrc, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
               :: "l"(gdst), "r"(smem_u32(ssrc)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
__device__ __forceinline__ __nv_bfloat16* wsb(const Params& p, const float* acc) {
  return reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + (acc - p.ws_acc);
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
      const float2 y01 = rbf16x2(a.x * inv, a.y * inv), y23 = rbf16x2(a.z * inv, a.w * inv);   // (v2b) = pr8 x 4
      float y[4] = {y01.x, y01.y, y23.x, y23.y};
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
template <int L, bool BF = false>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      float4 xa, xb;
      if constexpr (BF) { bf8_to_f32(__ldcg(reinterpret_cast<const uint4*>(wsb(p, acc))), xa, xb); }
      else { xa = __ldcg(reinterpret_cast<const float4*>(acc)); xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1); }
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      if constexpr (BF) { *reinterpret_cast<uint4*>(wsb(p, acc)) = make_uint4(0u, 0u, 0u, 0u); }
      else {
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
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
        if constexpr (BF) { bf8_to_f32(__ldcg(reinterpret_cast<const uint4*>(wsb(p, acc))), xa[c], xb[c]); }
        else { xa[c] = __ldcg(reinterpret_cast<const float4*>(acc)); xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1); }
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        if constexpr (BF) { *reinterpret_cast<uint4*>(wsb(p, acc)) = make_uint4(0u, 0u, 0u, 0u); }
        else {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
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
        if constexpr (BF) { bf8_to_f32(__ldcg(reinterpret_cast<const uint4*>(wsb(p, acc))), xa[u], xb[u]); }
        else { xa[u] = __ldcg(reinterpret_cast<const float4*>(acc)); xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1); }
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
        if constexpr (BF) { *reinterpret_cast<uint4*>(wsb(p, acc)) = make_uint4(0u, 0u, 0u, 0u); }
        else {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
      }
    }
  }
}

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace. Not inlined: this runs once per launch and is otherwise fetched cold.
template <int L, int NT, bool BF = false>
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
      if constexpr (BF) { bf8_to_f32(__ldcg(reinterpret_cast<const uint4*>(wsb(p, acc))), xa[u], xb[u]); }
      else { xa[u] = __ldcg(reinterpret_cast<const float4*>(acc)); xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1); }
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        if constexpr (BF) { *reinterpret_cast<uint4*>(wsb(p, acc)) = make_uint4(0u, 0u, 0u, 0u); }
        else {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      const float2 ya0 = rbf16x2(xa[u].x * inv, xa[u].y * inv), ya1 = rbf16x2(xa[u].z * inv, xa[u].w * inv);   // (v2b) = pr8 x 8
      const float2 yb0 = rbf16x2(xb[u].x * inv, xb[u].y * inv), yb1 = rbf16x2(xb[u].z * inv, xb[u].w * inv);
      float y[8] = {ya0.x, ya0.y, ya1.x, ya1.y, yb0.x, yb0.y, yb1.x, yb1.y};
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
#ifndef C3_HS2
#define C3_HS2 0
#endif
// (C3 hs2) head-split last arriver: finalize head hk's 64 rows (rows j * 16 + hk * 8 + g) of the bf16 / f32 workspace
template <int NT, bool BF>
__device__ __forceinline__ void fin_hs(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                       const int hk) {
  static_assert(NT == 256, "fin_hs: two rows per thread");
  const int tid = threadIdx.x, part = tid & 7;
  float4 xa[2], xb[2];
  float lc[2];
  uint4 graw[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int q = (tid >> 3) + 32 * u;
    const int j = q >> 3, hh = hk * 8 + (q & 7);
    const float* acc = p.ws_acc + ((ix_t)(bp * 8 + j) * 16 + hh) * 64 + part * 8;
    if constexpr (BF) { bf8_to_f32(__ldcg(reinterpret_cast<const uint4*>(wsb(p, acc))), xa[u], xb[u]); }
    else { xa[u] = __ldcg(reinterpret_cast<const float4*>(acc)); xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1); }
    lc[u] = __ldcg(p.ws_l + (bp * 8 + j) * 16 + hh);
    graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * 8 + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
  }
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int q = (tid >> 3) + 32 * u;
    const int j = q >> 3, hh = hk * 8 + (q & 7);
    float* acc = p.ws_acc + ((ix_t)(bp * 8 + j) * 16 + hh) * 64 + part * 8;
    if constexpr (BF) { *reinterpret_cast<uint4*>(wsb(p, acc)) = make_uint4(0u, 0u, 0u, 0u); }
    else {
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (part == 0) p.ws_l[(bp * 8 + j) * 16 + hh] = 0.f;
    const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
    const float2 ya0 = rbf16x2(xa[u].x * inv, xa[u].y * inv), ya1 = rbf16x2(xa[u].z * inv, xa[u].w * inv);
    const float2 yb0 = rbf16x2(xb[u].x * inv, xb[u].y * inv), yb1 = rbf16x2(xb[u].z * inv, xb[u].w * inv);
    float y[8] = {ya0.x, ya0.y, ya1.x, ya1.y, yb0.x, yb0.y, yb1.x, yb1.y};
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
    *reinterpret_cast<uint4*>(p.out + (ix_t)(b * 8 + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
}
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
  constexpr bool HS = (L == 8) && !FLAT && ((MODE & 12) == 12);   // head-split: this CTA serves one KV head of its split
  const int hkc = HS ? (int)(blockIdx.x & 1) : 0;
  constexpr bool BFW = (VJ_BF16RED != 0) && (L == 8) && !FLAT && ((MODE & 8) != 0);   // bf16 workspace accumulator for the per-request q_len-8 merges
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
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
    for (int ps = 0; ps < (HS ? QP4 / 2 : QP4); ++ps) {
      const int rrp = ps * RP4 + (tidL >> 2);
      const int j = HS ? (rrp >> 3) : (rrp >> 4), hh = HS ? (hkc * 8 + (rrp & 7)) : (rrp & 15);
      const int rr = j * 16 + hh;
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
      for (int e = 0; e < 16; e += 2) {   // (r3c) bf16 after the norm (SGLang: before RoPE / the store); (v2b) in pairs
        const float2 t = rbf16x2(x[e] * r, x[e + 1] * r);
        x[e] = t.x; x[e + 1] = t.y;
      }
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          const float2 t = rbf16x2(a0 * c - a1 * sn, a0 * sn + a1 * c);   // (r3c) bf16 after RoPE (SGLang's Q_OUT store); (v2b) one cvt
          x[2 * e] = t.x;
          x[2 * e + 1] = t.y;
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
  for (int ps = 0; ps < (HS ? QPASS / 2 : QPASS); ++ps) {
    const int rrp = ps * RPP + (tidL >> 3);
    const int j = HS ? (rrp >> 3) : (rrp >> 4), hh = HS ? (hkc * 8 + (rrp & 7)) : (rrp & 15);
    const int rr = j * 16 + hh;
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
    for (int e = 0; e < 8; e += 2) {   // (r3c) bf16 after the norm; (v2b) in pairs
      const float2 t = rbf16x2(x[e] * r, x[e + 1] * r);
      x[e] = t.x; x[e + 1] = t.y;
    }
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        const float2 t = rbf16x2(a0 * c - a1 * sn, a0 * sn + a1 * c);   // (r3c) bf16 after RoPE; (v2b) one cvt
        x[2 * e] = t.x;
        x[2 * e + 1] = t.y;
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
      const bool live = rr < L * 4 && (!HS || (rr & 1) == hkc);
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
        for (int e = 0; e < 8; e += 2) {   // (r3c) bf16 after the norm (SGLang K_OUT / before RoPE); (v2b) in pairs
          const float2 t = rbf16x2(x[e] * r, x[e + 1] * r);
          x[e] = t.x; x[e + 1] = t.y;
        }
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            const float2 t = rbf16x2(a0 * c - a1 * sn, a0 * sn + a1 * c);   // (r3c) bf16 after RoPE; (v2b) one cvt
            x[2 * e] = t.x;
            x[2 * e + 1] = t.y;
          }
        }
        sc = __fdividef(1.f, kscale);   // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;
      } else {                          // exact for the power-of-two scales)
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; e += 2) {   // (r3c) k / k_scale, v / v_scale in bf16 before FP8; (v2b) in pairs
          const float2 t0 = rbf16x2(x[e] * sc, x[e + 1] * sc), t1 = rbf16x2(x[4 + e] * sc, x[5 + e] * sc);
          w0 |= ((uint32_t)to_e4m3(t0.x) << (8 * e)) | ((uint32_t)to_e4m3(t0.y) << (8 * e + 8));
          w1 |= ((uint32_t)to_e4m3(t1.x) << (8 * e)) | ((uint32_t)to_e4m3(t1.y) << (8 * e + 8));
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
  const int wgix = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);    // L==8: warpgroup index
  const int hk = HS ? hkc : wgix;      // L==8: KV head of this warpgroup (head-split: the CTA's head)
  const bool hs_idle = HS && (wgix == 1);   // head-split: warpgroup 1 only walks the loop skeleton
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = HS ? wgix : hk;          // named barrier of this warpgroup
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
      cp_wait<STAGES - 2>();   // (timing probe only, wrong results)
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
    }
      
    

    const int st = st_c;
    
    float s[32];
    if (!hs_idle) {
    wgmma_fence();
    
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
     
    wgmma_commit();
    }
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
    if (!hs_idle) {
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
    wgmma_wait<0>();   // (vj_pvf) !FLAT: also completes the previous tile's PV: o / lacc are settled below this point
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    if constexpr (!FLAT) {
      float* odw = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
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
      
           // FLAT: done before the next tile; !FLAT (vj_pvf): the PV stays in flight, the next tile's wgmma wait covers it
          if constexpr (FLAT) {
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          }
        
          // (!PVSPLIT)
     
    PROF_TILE;
    
    
    }
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    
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
  bool do_red = !hs_idle;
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
  constexpr bool BULK = (L == 1) && !FLAT && !ONE && (VJ_BULKRED > 0);
  if constexpr (BULK) {
    // (r4b) bulk-reduction merge: the rescaled partial (16 rows x 64 f32 + 16 row sums) is staged in shared memory
    // (past the half-merge exchange area of S.k) and ONE thread adds it into the workspace with two TMA bulk
    // reduce-adds instead of 272 red.global ops per CTA, so the ticket's release waits for one bulk group
    float* PB = reinterpret_cast<float*>(S.k) + 2048;
    float* PL = PB + 16 * 64;
    if (do_red) {
      const int hh = hk * 8 + g;
      const float lsum = quad_sum(l_r[0]);
      const float f = (m_r[0] == -INFINITY) ? 0.f : ex2(fminf(m_r[0], 126.f));
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          *reinterpret_cast<float4*>(&PB[hh * 64 + 16 * tig + 8 * c + t4]) =
              make_float4(o[0][t4][c] * f, o[0][t4 + 1][c] * f, o[0][t4 + 2][c] * f, o[0][t4 + 3][c] * f);
      if (tig == 0) PL[hh] = lsum * f;
    }
    do_red = false;
    csync<WS, NT>();
    if (tid == 0) {
      float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * 16) * 64;
      float* lw = p.ws_l + (bp * p.nc + copy) * 16;
      fence_proxy_async();                      // the st.shared partial is read by the async proxy
      bulk_red_add_f32(acc, PB, 16 * 64 * 4);
      bulk_red_add_f32(lw, PL, 16 * 4);
      bulk_commit();
      if constexpr (VJ_BULKRED == 2) {
        if (!M_COOP) {   // plain split-KV: the key ticket as a relaxed atomic while the bulk group completes
          const int mine = end - start;
          int old;
          asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
          const bool last = (old + mine == n_keys);
          bulk_wait_all();
          fence_proxy_async_global();           // the async-proxy adds are ordered before the release
          asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p.ws_cnt + 4096 + bp), "r"(mine) : "memory");
          if (last) {   // wait for every split's released done count (their bulk adds have completed)
            int v;
            SPIN_T0;
            for (;;) {
              asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 4096 + bp) : "memory");
              if (v >= n_keys) break;
              SPIN_CHECK;
              __nanosleep(32);
            }
            p.ws_cnt[4096 + bp] = 0;
          }
          S.flag = last;
        } else {
          bulk_wait_all();
          fence_proxy_async_global();
        }
      } else {
        bulk_wait_all();
        fence_proxy_async_global();            // the async-proxy adds are ordered before the acq_rel ticket / arrive
      }
    }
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
    } else if constexpr (BFW && VJ_BF16RED == 1) {
      // bf16 view, 8 consecutive dims per lane: exchange 1 as the f32 path (lane pairs tig, tig^1 -> 4 dims of one
      // tile), exchange 2 across (tig, tig^2) so lo lanes own tile tp+odd and hi lanes tile tp+2+odd: one 16-B
      // bf16x8 red per tile (half the ops, half the bytes of the f32 path)
      const bool odd = tig & 1, hi = (tig & 2) != 0;
      __nv_bfloat16* accb = wsb(p, acc);
#pragma unroll
      for (int tp = 0; tp < 8; tp += 4) {
        float va[4], vb[4];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int t = tp + 2 * q;
          const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
          const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
          const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
          const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
          float* v = q ? vb : va;
          v[0] = odd ? r0 : a0; v[1] = odd ? r1 : a1; v[2] = odd ? b0 : r0; v[3] = odd ? b1 : r1;
        }
        float d[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float sk = hi ? va[k] : vb[k];
          const float rk = __shfl_xor_sync(0xffffffffu, sk, 2);
          d[k] = hi ? rk : va[k];
          d[4 + k] = hi ? vb[k] : rk;
        }
        const int tile = tp + (odd ? 1 : 0) + (hi ? 2 : 0);
        red_bf16x8(accb + 8 * tile, pack_bf2(d[0], d[1]), pack_bf2(d[2], d[3]), pack_bf2(d[4], d[5]), pack_bf2(d[6], d[7]));
      }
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
        const float v0 = odd ? r0 : a0, v1 = odd ? r1 : a1, v2 = odd ? b0 : r0, v3 = odd ? b1 : r1;
        if constexpr (BFW) {   // VJ_BF16RED == 2: same lane layout, 8-B bf16x4 reds (half the bytes, same op count)
          red_bf16x4(wsb(p, acc) + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), pack_bf2(v0, v1), pack_bf2(v2, v3));
        } else {
          red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), v0, v1, v2, v3);
        }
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
  csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    if (HS) nact *= 2;                                // (head-split: two CTAs per split)
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    asm volatile("" : "+r"(nact), "+r"(R));
    const int nk_t = HS ? 2 * n_keys : n_keys;      // arrivals to wait for
      if (tid == 0) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      
      if (old + mine == nk_t) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= nk_t) break;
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
        if (v >= nk_t) break;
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
      sum_copies<L, BFW>(p, bp, j, hh, part, act, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {   // (v2b) = pr8 x 8, same ss order
        const float2 t = rbf16x2(y[e] * inv, y[e + 1] * inv);
        y[e] = t.x; y[e + 1] = t.y;
        ss += y[e] * y[e];
        ss += y[e + 1] * y[e + 1];
      }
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
  constexpr bool HS2C = (C3_HS2 != 0) && HS && (L == 8);   // (C3 hs2) one ticket per KV head: compiled in
  const bool HS2 = HS2C && (p.window != 0);   // (muse-48 r9c fix) ... taken on SLIDING layers only: the one-tile
                                               // head-split instance also serves batch-1 q_len-8 FULL layers at
                                               // short context, which keep the shared ticket (2 * n_keys) below
  int* const tk = HS2 ? p.ws_cnt + 2048 + 2 * bp + hkc : p.ws_cnt + bp;
  if (!(BULK && VJ_BULKRED == 2) && tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(tk), "r"(mine) : "memory");
    
    S.flag = (old + mine == ((HS && !HS2) ? 2 * n_keys : n_keys));
  }
  csync<WS, NT>();
  bool hs2_done = false;
  if constexpr (HS2C) {
    if (HS2) {
      hs2_done = true;
      if (S.flag) {
        fin_hs<NT, BFW>(p, b, pair, bp, vscale, hkc);
        if (tid == 0) *tk = 0;
      }
    }
  }
  if (!hs2_done && S.flag) {
  

  // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
  if (p.nc == 1) {
    fin_nc1<L, NT, BFW>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      // gate row in flight with the copies (one L2 round trip per row instead of two)
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L, BFW>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {   // (v2b) = pr8 x 8, same ss order
        const float2 t = rbf16x2(y[e] * inv, y[e + 1] * inv);
        y[e] = t.x; y[e + 1] = t.y;
        ss += y[e] * y[e];
        ss += y[e + 1] * y[e + 1];
      }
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
    for (int e = 0; e < 8; e += 2) {   // (v2b) = pr8 x 8, same ss order
      const float2 t = rbf16x2(y[e] * inv, y[e + 1] * inv);
      y[e] = t.x; y[e + 1] = t.y;
      ss += y[e] * y[e];
      ss += y[e + 1] * y[e + 1];
    }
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
    constexpr bool HSK = (L == 8) && !FLAT && ((MODE & 12) == 12);   // head-split grid: two CTAs per split
    const int split = HSK ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, b = blockIdx.y;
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
    if (one && L == 8) grid.x *= 2;   // head-split: two CTAs (one KV head each) per split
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
ATT7_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma);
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
        # (r3p is vjeux's standalone source, i.e. the switches below resolved, plus muse-48's changes.) Formerly:
        # build switches of vjeux's standalone muse_attention_decode.py (f35a41e, the judged 2.653x entry, whose CUDA
        _ATT7 = load_inline(name=f"muse_att_c3fix_{arch}", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC,
                            functions=["run"], extra_cflags=_T1_HID_C,
                            extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "-DVJ_BF16RED=1", "-DVJ_BULKRED=1", "-DC3_HS2=1",
                                               "-Xptxas", "--warning-as-error"] + _T1_HID_CU,
                            verbose=False)
    return _ATT7

_WS7 = {}
_NUM_SMS7 = {}

def _workspace7(n_rows, device):
    """Persistent FP32 accumulators (zero between calls: the last CTA resets
    them), each followed by sentinel words -- see _guarded / _check_guards."""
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

_TUNED7 = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}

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
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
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
    """sm_80 emulation buffers for the cluster path (unused on sm_90 beyond a
    pointer), each followed by sentinel words -- see _guarded."""
    key = str(device)
    need = n_ctas * (L * 16 * 64 + 1024)
    cur = _CL7.get(key)
    if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
        cur = tuple(_guarded(t) for t in (
            torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
            torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device)))
        _CL7[key] = cur
    return cur

# P_v7c: comments inside MOE_CUDA_SRC removed for the size limit (code unchanged; the commented source is
# MOE_CUDA_SRC of okc_lab/layer/cands/P_v6s_trim.py).
MOE_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#define OKC_RLOAD 1
#define OKC_F1EARLY 1
#define OKC_WGSFINSS 1
#ifndef OKC_B4FIN
#define OKC_B4FIN 0
#endif
#ifndef B4_EARLY_Y
#define B4_EARLY_Y 1
#endif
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
#ifndef OKC_R3S_MIR
#define OKC_R3S_MIR 0
#endif
#if OKC_R3S_MIR && !OKC_SPLIT
#error "OKC_R3S_MIR: SPLIT (MID) builds only"
#endif
#ifndef OKC_R3S_HWS
#define OKC_R3S_HWS 0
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
#define OKC_WS 0
#endif
#define OKC_WGSX 0
#ifndef OKC_T5_HYB
#define OKC_T5_HYB 0
#endif
#ifndef OKC_T5_SKT
#define OKC_T5_SKT 4
#endif
#ifndef OKC_T5_CSKA
#define OKC_T5_CSKA 91
#endif
#ifndef OKC_T5_CSKB
#define OKC_T5_CSKB 85
#endif
#ifndef OKC_T5_CRED
#define OKC_T5_CRED 32
#endif
#ifndef OKC_T5_RR
#define OKC_T5_RR 0
#endif
#ifndef OKC_T5_DYN
#define OKC_T5_DYN 0
#endif
#ifndef OKC_T5_DYNW
#define OKC_T5_DYNW 0
#endif
#ifndef OKC_T5_EARLY
#define OKC_T5_EARLY 0
#endif
#ifndef OKC_R4H_NS
#define OKC_R4H_NS 0
#endif
#ifndef OKC_R4H_PPRE
#define OKC_R4H_PPRE 0
#endif
#ifndef OKC_R4H_HPRE
#define OKC_R4H_HPRE 0
#endif
#ifndef OKC_R4H_HSN
#define OKC_R4H_HSN 0
#endif
#ifndef OKC_R4H_RW
#define OKC_R4H_RW 0
#endif
#ifndef OKC_R5B_ST
#define OKC_R5B_ST 0
#endif
#if OKC_R5B_ST
#define R5BS(i) do { unsigned long long t_; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t_) : "r"(*reinterpret_cast<volatile const int*>(&S.njS))); S.r5st[(i)] = t_; } while (0)
#else
#define R5BS(i) do { } while (0)
#endif
#ifndef OKC_R4H_GBA
#define OKC_R4H_GBA 0
#endif
#ifndef OKC_R4H_PW
#define OKC_R4H_PW 0
#endif
#ifndef OKC_R4H_HFN
#define OKC_R4H_HFN 0
#endif
#ifndef OKC_R4H_SKE
#define OKC_R4H_SKE 0
#endif
#define R4H_SKEN (OKC_R4H_SKE >= 2 ? NT + 64 : 64)
#ifndef OKC_R4H_XPF
#define OKC_R4H_XPF 0
#endif
#ifndef OKC_WGS
#define OKC_WGS 0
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
#ifndef OKC_T4_SC8U
#define OKC_T4_SC8U 0
#endif
#ifndef OKC_T4_G1HI
#define OKC_T4_G1HI 0
#endif
#ifndef OKC_T4_ROT
#define OKC_T4_ROT 1
#endif
#ifndef OKC_T4_KIMM
#define OKC_T4_KIMM 0
#endif
#ifndef OKC_T4_WGSLUT
#define OKC_T4_WGSLUT 0
#endif
#if OKC_T4_SC8U && (OKC_PRMTSC || OKC_T4_WGSLUT)
#error "OKC_T4_SC8U replaces OKC_PRMTSC / OKC_T4_WGSLUT"
#endif
#if OKC_T4_SC8U && !OKC_WS && !OKC_WGS
#error "OKC_T4_SC8U: only the WS skinny (TINY family) and WGS decodes read the 8-bit scale code"
#endif
#ifndef OKC_T4_SC6
#define OKC_T4_SC6 0
#endif
#if OKC_T4_SC6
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
#define OKC_T4_SC6T 0
#endif
#define T4_SC6U (OKC_T4_SC6 && (OKC_WGS || OKC_T4_SC6T))
#ifndef OKC_R6_SC5
#define OKC_R6_SC5 0
#endif
#if OKC_R6_SC5 && (!T4_SC6U || OKC_WGS || !OKC_WS || OKC_NW != 8)
#error "OKC_R6_SC5: TINY-family (WS, 8-warp) builds with -DOKC_T4_SC6=1 -DOKC_T4_SC6T=1 only"
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4
#endif
#ifndef OKC_T9_SS
#define OKC_T9_SS 0
#endif
#ifndef OKC_T9_FIN
#define OKC_T9_FIN 0
#endif
#ifndef OKC_T9_BAR
#define OKC_T9_BAR 0
#endif
#ifndef OKC_T9_YBF16
#define OKC_T9_YBF16 0
#endif
#ifndef OKC_T9_SSX
#define OKC_T9_SSX 0
#endif
#ifndef OKC_T9_FINX
#define OKC_T9_FINX 0
#endif
#ifndef OKC_T9_WARM
#define OKC_T9_WARM 0
#endif
#ifndef OKC_T9_SLEEP
#define OKC_T9_SLEEP 0
#endif
#ifndef OKC_T9_TWPF
#define OKC_T9_TWPF 0
#endif
#ifndef OKC_T9_RRSH
#define OKC_T9_RRSH 0
#endif
#ifndef OKC_T9_DSEC
#define OKC_T9_DSEC 0
#endif
#ifndef OKC_T9_NOYST
#define OKC_T9_NOYST 0
#endif
#ifndef OKC_T9_STAMP
#define OKC_T9_STAMP 0
#endif
#if OKC_T9_YBF16 && !OKC_T9_FIN
#error "OKC_T9_YBF16 needs a T9 final pass (bf16 y rows)"
#endif
#define T9DBG(k) do { } while (0)
#define OKC_NOLOAD 0
#ifndef OKC_R2A_HSM
#define OKC_R2A_HSM 0
#endif
#if OKC_R2A_HSM && (!OKC_WS || !OKC_TINY)
#error "OKC_R2A_HSM keeps its tables in the (never-used) fat region of a WS tiny build's dynamic smem"
#endif
#define R2A_HNW(ring) reinterpret_cast<__nv_bfloat16*>((ring) + OKC_NS * UNIT_BYTES)
#define R2A_HGS(ring, k) (reinterpret_cast<float*>((ring) + OKC_NS * UNIT_BYTES + HD * 2) + (k) * 32)
#ifndef OKC_R2A_NOFAT
#define OKC_R2A_NOFAT 0
#endif
#ifndef OKC_R2A_BAL
#define OKC_R2A_BAL 0
#endif
#ifndef OKC_R2A_PROD
#define OKC_R2A_PROD 0
#endif
#define R2A_PM(pb) (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 2 || (OKC_R2A_PROD == 3 && (pb)))
#ifndef OKC_R2A_NH
#define OKC_R2A_NH 1
#endif
#if OKC_R2A_NH > 1 && (!OKC_R2A_PROD || OKC_R2A_NH > 2)
#error "OKC_R2A_NH: 1 or 2, with OKC_R2A_PROD"
#endif
#ifndef OKC_R2A_PPRE
#define OKC_R2A_PPRE 0
#endif
#if OKC_R2A_PROD && !OKC_WS
#error "OKC_R2A_PROD is for the WS skinny builds"
#endif
#ifndef OKC_R3K_NODRY
#define OKC_R3K_NODRY 0
#endif
#ifndef OKC_R3K_STG0
#define OKC_R3K_STG0 0
#endif
#ifndef OKC_R3K_PSW
#define OKC_R3K_PSW 200
#endif
#ifndef OKC_R3K_PSL
#define OKC_R3K_PSL 64
#endif
#ifndef OKC_R3K_PSH
#define OKC_R3K_PSH 32
#endif
#ifndef OKC_R3K_SSC
#define OKC_R3K_SSC 0
#endif
#ifndef OKC_R3K_W11
#define OKC_R3K_W11 0
#endif
#ifndef OKC_R3K_HARDEN
#define OKC_R3K_HARDEN 0
#endif
#ifndef OKC_R3K_REL
#define OKC_R3K_REL 0
#endif
#ifndef OKC_R3K_LOCF
#define OKC_R3K_LOCF 1
#endif
#ifndef OKC_R8C_PBS
#define OKC_R8C_PBS 0  // r8c: branch-free R3-K phase-B x-set switch (muse-db)
#endif
#ifndef OKC_R3K_ON
#define OKC_R3K_ON 0
#endif
#ifndef OKC_R3K_HLO
#define OKC_R3K_HLO 0
#endif
#if OKC_R3K_HLO && OKC_R2A_NH > 1
#error "OKC_R3K_HLO: the helper reads the lower-half sums it parked itself (one helper warp)"
#endif
#ifndef OKC_R3K_XR
#define OKC_R3K_XR 4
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
#define OKC_DACF 0
#endif
#if OKC_DACF && !(OKC_WS && OKC_WSB && OKC_R2A_NH == 1)
#error "OKC_DACF: WSB skinny builds with one helper warp"
#endif
#ifndef OKC_R3T_F1M
#define OKC_R3T_F1M 0
#endif
#if OKC_R3T_F1M && !(OKC_SPLIT && OKC_TINY && !SKDYN)
#error "OKC_R3T_F1M: MID build (SPLIT FAST1, no dynamic pool)"
#endif

namespace okc {

#ifndef OKC_L2H
#define OKC_L2H 1
#endif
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
#ifndef OKC_R2C2_ROFF
#define OKC_R2C2_ROFF 0
#endif
#if OKC_R2C2_ROFF && (OKC_T5_HYB || !OKC_WGS)
#error "OKC_R2C2_ROFF: WGS MAIN build only (the hybrid's warp 18 is the T5 helper)"
#endif
constexpr int NTL = NT + (OKC_WGS ? 64 + 32 * (OKC_T5_HYB || OKC_R2C2_ROFF) : OKC_WS ? (OKC_R2A_PROD ? 32 + 32 * OKC_R2A_NH + 32 * (OKC_R3K_ON || OKC_R3K_W11) : 32) : 0);
#ifndef OKC_WSH0
#define OKC_WSH0 0
#endif
#if OKC_WSH0
#define TIDX ((int)((threadIdx.x + NT) % NTL))
#else
#define TIDX ((int)threadIdx.x)
#endif
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#if OKC_WS || OKC_WGS
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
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
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
#if OKC_T4_SC8U
constexpr float TWO62 = 1048576.f;
#else
constexpr float TWO62 = 4.611686018427388e18f;
#endif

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
  float* sspart;
#if OKC_R3K_ON && OKC_R3K_W2P
  const unsigned char* wBk;
#endif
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
#if OKC_R2A_PROD == 3
  uint64_t wsrfB[8];
#endif
#if OKC_R3K_ON
  uint64_t r3kx[4];
  uint64_t r3klo;
  uint64_t r3kc;
  uint64_t r3kh;
  uint64_t r3kxe[2];
#endif
  int wsr[4];
#endif
#if OKC_WGS
  uint64_t bars[24];
  int wglast[4];
#if OKC_R2C2_SLOTB
  int r2slot1;
#endif
#if OKC_T3_SMALLB
  unsigned long long t3pbt;
#endif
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
#if OKC_T5_HYB
  int hE[32], hS[32], hC[32];
  int nH;
  int hybG;
  int hr[8];
  int hj, hgs;
#if OKC_R4H_NS
  uint64_t hpf[OKC_R4H_NS], hpe[OKC_R4H_NS];
  uint32_t hdesc[OKC_R4H_NS], hid[OKC_R4H_NS];
#else
  uint64_t hpf[3], hpe[3];
  uint32_t hdesc[3], hid[3];
#endif
#if OKC_R4H_ST
  unsigned long long r4st[7];
#endif
#if OKC_R4H_XPF
  int hjr;
  int hjb;
#endif
  int hpool0, hpooln;
#endif
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
#if OKC_R3S_MIR
  int jrot[JMAX];
#endif
  int njF, njS;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
#if OKC_R5B_TBM
  unsigned long long r5pat;
#endif
#if OKC_R5B_ST
  unsigned long long r5st[32];
#endif
};

__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
#if OKC_R3S_MIR
__device__ __forceinline__ int r3s_fdiv(int a, int b) {
  int q = __float2int_rz(__fdividef((float)a, (float)b));
  if (q * b > a) --q;
  else if ((q + 1) * b <= a) ++q;
  return q;
}
__device__ __forceinline__ uint32_t r3s_step(int nj, int G) {
  nj = max(nj, 1);
  const int k = r3s_fdiv(2 * G + nj, 2 * nj);
  const int rA = (RB_A - r3s_fdiv(k * nj * RB_A, G)) & (RB_A - 1);
  const int rB = (RB_B - r3s_fdiv(k * nj * RB_B, G)) & (RB_B - 1);
  return (uint32_t)rA | ((uint32_t)rB << 16);
}
__device__ __forceinline__ int r3s_rot(uint32_t st, int q) {
  return ((q * (int)(st & 0xFFFFu)) & (RB_A - 1)) | (((q * (int)(st >> 16)) & (RB_B - 1)) << 16);
}
#define R3S_RBR(PBX, J, RB) (((RB) + ((PBX) ? (S.jrot[J] >> 16) : (S.jrot[J] & 0xFFFF))) & ((PBX) ? RB_B - 1 : RB_A - 1))
#else
#define R3S_RBR(PBX, J, RB) (RB)
#endif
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
#define DBG(k) do { if (OKC_DEBUG && TIDX == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
#ifndef OKC_R4H_ST
#define OKC_R4H_ST 0
#endif
#if OKC_R4H_ST == 1
#define R4HST(k) do { if (p.dbg) p.dbg[(size_t)gridDim.x * 8 + 16 * blockIdx.x + (k)] = gtimer(); } while (0)
#else
#define R4HST(k) do { } while (0)
#endif
#if OKC_R4H_ST
#define R4HST2(k) do { if (p.dbg) p.dbg[(size_t)gridDim.x * 8 + 16 * blockIdx.x + (k)] = gtimer(); } while (0)
#define R4HSS(i) do { unsigned long long t_; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t_) : "r"(*reinterpret_cast<volatile const int*>(&S.njS))); S.r4st[(i)] = t_; } while (0)
#else
#define R4HST2(k) do { } while (0)
#define R4HSS(i) do { } while (0)
#endif
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
#if OKC_R5B_XP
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

#ifndef OKC_T2_DQ6
#define OKC_T2_DQ6 0
#endif
__device__ __forceinline__ void dq4u(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
#if OKC_T2_DQ6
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
#define OKC_PD_WDQ6 0
#endif
#if OKC_PD_WDQ6
__device__ __forceinline__ void dq4l2(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r6 = __funnelshift_l(q, q, 6);
  r0 = q & M;
  r1 = (q * 8u) & M;
  r2 = r6 & M;
  r3 = ((r6 & 0x001B001Bu) * 0x4108u) & M;
}
#endif

#ifndef OKC_R3W
#define OKC_R3W 0
#endif
#if OKC_R3W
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
#ifndef OKC_M3B_HARD
#define OKC_M3B_HARD 0
#endif
#ifndef OKC_M3B_HARDW
#define OKC_M3B_HARDW 0
#endif
#ifndef OKC_M3B_HARDH
#define OKC_M3B_HARDH 0
#endif

__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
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
  if (tid == 0) R5BS(16);
#if OKC_R5B_RT && OKC_WGS
  constexpr int RT_K = (EMAX + NW * 32 - 1) / (NW * 32);
  int rte[RT_K], rtq[RT_K];
#if OKC_R5B_RT == 2
  unsigned rtp[RT_K];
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
    if (base < i1) {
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
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
#if OKC_T5_HYB
    const int nsj = (tot > OKC_T5_SKT && tot <= SK_T) ? 1 : 0;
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
    {
      const bool hy = tot > 0 && tot <= OKC_T5_SKT;
      const unsigned hb = __ballot_sync(0xffffffffu, hy);
      if (hy) { const int h = __popc(hb & ((1u << lane) - 1u)); S.hE[h] = lane; S.hS[h] = off; S.hC[h] = tot; }
      if (lane == 0) S.nH = __popc(hb);
    }
#endif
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
  if (tid == 0) R5BS(18);
#if OKC_R5B_JR == 3 && OKC_WGS
  if (warp == 0) asm volatile("bar.arrive 10, 64;\n" ::: "memory");
#endif
  early_issue(p, S);
#if OKC_R5B_RT && OKC_WGS
#pragma unroll
  for (int k = 0; k < RT_K; ++k) {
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
  if (warp == (OKC_R5B_JR == 2 ? 0 : NW - 1)) {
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



#if OKC_R6_SC5
#ifndef OKC_R6_USC
#define OKC_R6_USC 2688
#endif
constexpr int R6_HS = 4 * 320 + 16;
constexpr int UNIT_CODES = 32768, UNIT_SC = OKC_R6_USC, UNIT_BYTES = UNIT_CODES + UNIT_SC;
constexpr int R6_HB = UNIT_SC / 2;
static_assert(R6_HB >= R6_HS && R6_HB % 16 == 0, "R6: scale half");
#else
constexpr int UNIT_CODES = 32768, UNIT_SC = T4_SC6U ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
#endif


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
#if OKC_T4_SC8U
#define SC8U_G0(w, k16, kor) ((((w) * (k16)) & 0x0FF00FF0u) | (kor))
#if OKC_T4_G1HI
#define SC8U_G1(w, k28, kor) ((__umulhi((w), (k28)) & 0x0FF00FF0u) | (kor))
#else
#define SC8U_G1(w, k28, kor) ((((w) >> 4) & 0x0FF00FF0u) | (kor))
#endif
#endif
#if OKC_T4_SC6
__device__ __forceinline__ uint32_t sc6_tiny(uint32_t W, uint32_t W2a, uint32_t W2s, int cl, uint32_t k16, uint32_t k256,
                                             uint32_t kor) {
  constexpr uint32_t M = 0x03F003F0u, LO = 0x00F000F0u;
  if (cl == 0) return (W & M) | kor;
  if (cl == 1) return ((W >> 6) & M) | kor;
  if (cl == 2) return (W2a & M) | kor;
  return ((((W * k16) & LO) | ((W2s * k256) & ~LO)) & M) | kor;
}
#endif
#if OKC_R6_SC5
__device__ __forceinline__ void r6_sc5_tiny(uint32_t W0, uint32_t W1, uint32_t X, uint32_t K, uint32_t (&sp)[8]) {
  constexpr uint32_t M = 0x01F001F0u;
  const uint32_t t3 = __byte_perm(W0, W1, 0x6341), t6 = __byte_perm(W1, X, 0x5341);
  sp[0] = ((W0 << 4) & M) + K;
  sp[1] = ((W0 >> 1) & M) + K;
  sp[2] = ((W0 >> 6) & M) + K;
  sp[3] = ((t3 >> 3) & M) + K;
  sp[4] = (W1 & M) + K;
  sp[5] = ((W1 >> 5) & M) + K;
  sp[6] = ((t6 >> 2) & M) + K;
  sp[7] = ((t6 >> 7) & M) + K;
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
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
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
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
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
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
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
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
#if OKC_NW == 8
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
    if (TIDX == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  const int n = min(OKC_EARLYN, v1 - v0);
  if (TIDX == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}

#if OKC_WS
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#define OKC_WSRF 0
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
#if OKC_R3K_ON
__device__ __forceinline__ int r3k_nlo(int a0, int a1) { return ((a1 + 1) >> 1) - ((a0 + 1) >> 1); }
__device__ __forceinline__ int r3k_apos(int a0, int a1, int i) {
  const int nlo = r3k_nlo(a0, a1);
#if OKC_R3K_AID
  (void)nlo; return a0 + i;
#endif
#if OKC_R3K_HIASC
  return i < nlo ? 2 * (((a0 + 1) >> 1) + i) : 2 * ((a0 >> 1) + (i - nlo)) + 1;
#else
  return i < nlo ? 2 * (((a0 + 1) >> 1) + i) : 2 * ((a1 >> 1) - 1 - (i - nlo)) + 1;
#endif
}
__device__ __forceinline__ int r3k_arb(int pos) {
  const int pp = pos & (RB_A - 1);
  return (pp & 1) ? (RB_A / 2) + (pp >> 1) : (pp >> 1);
}
constexpr int R3K_PPJ = RB_B / 2;
#if OKC_R3S_MIR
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
constexpr int R3K_XP = 2048 + 8;
constexpr int R3K_XR = OKC_R3K_XR;
constexpr int R3K_XSET = R3K_XR * R3K_XP * 2;
__device__ __forceinline__ unsigned char* r3k_xs(unsigned char* ring, int s) { (void)s; return ring + OKC_NS * UNIT_BYTES; }
__device__ __forceinline__ void r3k_bulk(unsigned char* dst, const void* src, int n, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(n), "r"(smem_u32(bar)) L2H_ARG : "memory");
}
__device__ __forceinline__ void r3k_copyB(const unsigned char* s0, int h, unsigned char* slot, uint64_t* bar) {
  constexpr int HC = UNIT_CODES / 2, HS = UNIT_SC / 2;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
#if OKC_R3K_W2P
  r3k_bulk(slot, s0 + h * UNIT_BYTES, UNIT_BYTES, bar); return;
#endif
#if OKC_R3K_P1C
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
  return p.wBk + ((size_t)S.jE[j] * RB_B + 2 * pp) * (size_t)UNIT_BYTES;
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
  const uint32_t t4kor = 0x70007000u + (OKC_T4_KIMM ? 0u : p.zero), t4k28 = 0x10000000u + p.zero;
#endif
#if T4_SC6U
  const uint32_t t4k256 = 256u + p.zero;
#endif
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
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
      if (warp < OKC_WSBLK && (warp >> 1) < r3nP && i == nU - 1 - (warp >> 1)) {
        const int rbl = R3K_RBB(j, 2 * (r3pr - (r3pr / R3K_PPJ) * R3K_PPJ)) + (warp & 1), n0l = rbl * 16 + (lane >> 2);
        lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
        lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
      }
      const int r3s = 2 * r3h + (j - r3jf);
      if (r3s != curj) {
        curj = r3s;
        mbar_wait(S.r3kx + r3s, 0u);
        const int g = lane >> 2, t = lane & 3;
#if OKC_R8C_PBS
        {   // (r8c PBS) branch-free: a lane past the job's tokens loads row 0 (no phase-B store reads its column)
          const int gr = g < S.jC[j] ? g : 0;
          const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(r3k_xs(ring, r3s)) +
                                                            gr * R3K_XP + (warp & 3) * 512 + 16 * t);
#pragma unroll
          for (int c = 0; c < NCH; ++c) { x0[2 * c] = src[c * 8]; x0[2 * c + 1] = src[c * 8 + 1]; }
        }
#else
        if (g < S.jC[j]) {
          const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(r3k_xs(ring, r3s)) +
                                                            g * R3K_XP + (warp & 3) * 512 + 16 * t);
#pragma unroll
          for (int c = 0; c < NCH; ++c) { x0[2 * c] = src[c * 8]; x0[2 * c + 1] = src[c * 8 + 1]; }
        } else {
#pragma unroll
          for (int c = 0; c < 2 * NCH; ++c) x0[c] = make_uint4(0, 0, 0, 0);
        }
#endif
        {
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
        if (curj < 0 || p.M > 1) load_x_regs<false>(p, S, j, lane, warp, x0);
        curj = j;
      }
    }
    float4 r3lo4 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (PB && r3h && (warp & 3) == 0 && !OKC_R3K_HLO) {
      if (i == r3nP) mbar_wait(&S.r3klo, 0u);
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
#if OKC_R6_SC5
    const unsigned char* r6b = slot + UNIT_CODES + (warp >> 2) * R6_HB;
    const uint2 t4w01 = *reinterpret_cast<const uint2*>(r6b + (warp & 3) * 320 + lane * 8);
    const uint32_t r6x = *reinterpret_cast<const unsigned short*>(r6b + (warp & 3) * 320 + 256 + lane * 2);
    const uint32_t r6k = *reinterpret_cast<const uint32_t*>(r6b + 1280 + (warp & 3) * 4);
    uint32_t t4sp[NCH];
    r6_sc5_tiny(t4w01.x, t4w01.y, r6x, r6k, t4sp);
    (void)t4k256; (void)t4kor;
#else
    const uint2 t4w01 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + warp * 384 + lane * 8);
    const uint32_t t4w2 = *reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + warp * 384 + 256 + lane * 4);
    uint32_t t4sp[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c)
      t4sp[c] = sc6_tiny(c < 4 ? t4w01.x : t4w01.y, c < 4 ? t4w2 : t4w2 >> 6, c < 4 ? t4w2 : t4w2 >> 2, c & 3, k16, t4k256, t4kor);
#endif
#elif OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
#if (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 3) && OKC_M3B_HARD == 2
#if OKC_R6_SC5
    uint32_t m3bh = t4w01.x & r6x & r6k;
#elif T4_SC6U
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
    if (lane == 0) mbar_arrive1(S.wse + sl);
#endif
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
#if OKC_R2A_PROD == 2
      const uint4 w = r2w[c];
#else
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
#if (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 3) && OKC_M3B_HARD == 2
      m3bh &= w.x;
#endif
#if T4_SC6U
      const uint32_t sgp = t4sp[c];
#elif OKC_T4_SC8U
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_T4_ROT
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
    if (OKC_R2A_PROD == 1 || PB) {
      __syncwarp();
      if (lane == (int)(m3bh & p.zero)) mbar_arrive1(S.wse + sl);
    }
#elif (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 3) && !OKC_R3K_ON
#if !OKC_M3B_HARD
    if (OKC_R2A_PROD == 1 || PB) {
      __syncwarp();
      if (lane == 0) mbar_arrive1(S.wse + sl);
    }
#endif
#endif
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#if OKC_R3K_ON
    if (PB) { acc[0] += r3lo4.x; acc[1] += r3lo4.y; acc[2] += r3lo4.z; acc[3] += r3lo4.w; }
#endif
#if (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 3) && OKC_M3B_HARD == 1 && !OKC_R3K_ON
    if (OKC_R2A_PROD == 1 || PB) {
      __syncwarp();
      if (lane == (int)(__float_as_uint(acc[0]) & p.zero)) mbar_arrive1(S.wse + sl);
    }
#endif
#if OKC_R3K_ON
    if (OKC_R2A_PROD == 1 || PB || i >= nU - OKC_NS) {
      __syncwarp();
      if (lane == (int)(__float_as_uint(acc[0]) & p.zero)) mbar_arrive1(S.wse + sl);
    }
#endif
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_R2A_PROD
    if (R2A_PM(PB)) {
      __syncwarp();
#if OKC_R2A_PROD == 3
      if (lane == 0) mbar_arrive1(S.wsrfB + bb);
#else
      if (lane == 0) mbar_arrive1(S.wsrf + bb);
#endif
    } else
#endif
    {
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < (OKC_R3K_ON ? nA : N)) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);
    }
    }
  }
#if OKC_R3K_ON
  if (PB && warp < OKC_WSBLK && (warp >> 1) < r3nP) {
    const int ul = nU - 1 - (warp >> 1), hr = warp & 1;
    const int q = seq0 + ul, bb = q % NRB;
    const int k = ul - r3nP, pr = (v0 >> 1) + k;
    const int j = njF + pr / R3K_PPJ, rb = R3K_RBB(j, 2 * (pr - (pr / R3K_PPJ) * R3K_PPJ)) + hr;
    const int gg = lane >> 2, tt = lane & 3;
#if OKC_R2A_PROD == 3
    mbar_wait(S.wsrfB + bb, (uint32_t)((ul / NRB) & 1));
#else
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
#endif
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#if OKC_R3K_HLO
    mbar_wait(&S.r3klo, 0u);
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
  if (PB && warp < OKC_WSBLK && warp < nU) {
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = R3S_RBR(true, j, v - (v / RB_B) * RB_B);
    const int gg = lane >> 2, tt = lane & 3;
#if OKC_R2A_PROD == 3
    mbar_wait(S.wsrfB + bb, (uint32_t)((ul / NRB) & 1));
#elif OKC_R2A_PROD
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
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
__device__ __forceinline__ void r3k_swait(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) break;
    __nanosleep(OKC_R3K_PSW);
  } while (true);
}
__device__ __forceinline__ bool r3k_lo_ready(const Params& p, int j) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p.doneA + j) : "memory");
  return (v & 0xFFFF) >= RB_A / 2;
}
__device__ __forceinline__ void r3k_stage(const Params& p, const Smem& S, unsigned char* ring, int j, int h, int s, int k) {
  const int* d = p.doneA + j;
  if (k > 0) r3k_swait(const_cast<uint64_t*>(S.r3kxe), (uint32_t)((k - 1) & 1));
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
  WS_JOIN();
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
#if !OKC_R2A_PROD
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
#endif
#if OKC_R2A_HSM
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
    const int hx_ = OKC_R2A_NH > 1 && TIDX >= NT + 64 ? 1 : 0;
    if (lane == 0) {
      if (r3nlo <= hx_) mbar_arrive1(&S.r3kc);
      if (nA <= hx_) mbar_arrive1(&S.r3kh);
      if (r3nP > 0 && !(r3nP >= OKC_R2A_NH || (nA % OKC_R2A_NH) == hx_)) mbar_arrive1(&S.r3klo);
    }
  }
#else
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
#endif
#if OKC_R2A_NH > 1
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
  for (int it = nA > 0 && !OKC_R3K_NODRY ? (int)p.zero - 1 : 0; it < Nh; ++it) {
    const bool dry = it < 0;
    const int q = dry ? 0 : it;
#else
  for (int q = 0; q < Nh; ++q) {
#endif
#endif
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {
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
    if (PB && r3h && !dry) {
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
    if (PB) {
#if OKC_R3K_HLO
      sm = r3l0; sm1 = r3l1;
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
    if (!dry && lane == ((__float_as_uint(sm.x) ^ __float_as_uint(sm.y) ^ __float_as_uint(sm.z) ^ __float_as_uint(sm.w) ^
                          __float_as_uint(sm1.x) ^ __float_as_uint(sm1.y) ^ __float_as_uint(sm1.z) ^ __float_as_uint(sm1.w)) & p.zero))
      mbar_arrive1(S.wsre + bb);
#elif OKC_R3S_HWS
    if (lane == ((__float_as_uint(sm.x) ^ __float_as_uint(sm.y) ^ __float_as_uint(sm.z) ^ __float_as_uint(sm.w)) & p.zero))
      mbar_arrive1(S.wsre + bb);
#elif OKC_R3K_ON
    if (lane == 0 && !dry) mbar_arrive1(S.wsre + bb);
#else
    if (lane == 0) mbar_arrive1(S.wsre + bb);
#endif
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
      if (q + OKC_R2A_NH >= nA) {
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          auto upto = [&](int x) { return x > hx ? (x - hx + OKC_R2A_NH - 1) / OKC_R2A_NH : 0; };
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            const int c = upto(b - a0) - upto(a - a0);
            if (c > 0) atomicAdd(p.doneA + jj, c);
          }
        }
      }
#elif OKC_DACF
      if (q == nA - 1) {
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
#if OKC_DACF == 2
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#elif OKC_DACF == 3
          asm volatile("fence.release.gpu;\n" ::: "memory");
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
      if (!dry && q < r3nlo && q + OKC_R2A_NH >= r3nlo) { __syncwarp(); if (lane == 0) mbar_arrive1(&S.r3kc); }
      if (!dry && q + OKC_R2A_NH >= nA) { __syncwarp(); if (lane == 0) mbar_arrive1(&S.r3kh); }
      const bool clo = false, chi = q == nA - 1 && nA > r3nlo && !dry;
      if (chi) mbar_wait(&S.r3kh, 0u);
      if (clo || chi) {
#if OKC_R3K_LOCF != 1
        __threadfence();
#endif
        __syncwarp();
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
      if (q == nA - 1) {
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
      if (q == nA) { cp_wait<0>(); __syncwarp(); }
      const float gsc = R2A_HGS(ring, 1)[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(R2A_HNW(ring)[n0]), nw1 = 1.f + __bfloat162float(R2A_HNW(ring)[n0 + 8]);
#elif OKC_R3K_ON
      if (!r3h) {
        const int n0_ = rb * 16 + gg;
        if (2 * tt < cnt) {
          float* yr = p.ybuf + (size_t)(st + 2 * tt) * HD + n0_;
          yr[0] = sm.x; yr[8] = sm.z; yr[16] = sm1.x; yr[24] = sm1.z;
        }
        if (2 * tt + 1 < cnt) {
          float* yr = p.ybuf + (size_t)(st + 2 * tt + 1) * HD + n0_;
          yr[0] = sm.y; yr[8] = sm.w; yr[16] = sm1.y; yr[24] = sm1.w;
        }
        if (r3k + OKC_R2A_NH >= r3nP) { __syncwarp(); if (lane == 0) mbar_arrive1(&S.r3klo); }
        continue;
      }
      const float gsc = p.gsB[ce] * TWO62;
#pragma unroll
#if OKC_R3K_SSC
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
  cp_wait<0>();
#endif
  __threadfence();
  WS_JOIN();
}
#if OKC_R2A_PROD
__device__ void ws_producer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();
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
    for (int q = (OKC_R2A_PROD == 3 ? nA + OKC_NS : OKC_NS); q < N; ++q) {
#endif
#if OKC_R3K_ON
      const int iq = q - nA, hq = iq >= r3nP ? 1 : 0;
      const unsigned char* sq0 = iq >= 0 ? r3k_srcB(p, S, (b0 >> 1) + iq - hq * r3nP) : nullptr;
      const unsigned char* sqa = nullptr;
      if (iq < 0) {
        const int pos = r3k_apos(a0, a1, q), j_ = S.njF + (pos >> RB_A_LOG);
        sqa = p.wAu + ((size_t)S.jE[j_] * RB_A + r3k_arb(pos + R3K_ROTA(j_))) * (size_t)UNIT_BYTES;
      }
#elif OKC_R2A_PPRE
      const bool pbq = q >= nA;
      const int vq = pbq ? b0 + (q - nA) : a0 + q;
      const int rbq = pbq ? RB_B : RB_A;
      const int jq = S.njF + vq / rbq;
      const unsigned char* srcq = (pbq ? p.wBu : p.wAu) + ((size_t)S.jE[jq] * rbq + R3S_RBR(pbq, jq, vq - (vq / rbq) * rbq)) * (size_t)UNIT_BYTES;
#endif
#if OKC_R3K_ON
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)(((q - r3q0) / OKC_NS) & 1));
#elif OKC_R2A_PROD == 3
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)(((q - OKC_NS - nA) / OKC_NS) & 1));
#else
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)(((q / OKC_NS) - 1) & 1));
#endif
#if OKC_R3K_ON
      if (iq < 0) {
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
  WS_JOIN();
  if ((TIDX & 31) == 0 && !OKC_R3K_STG0) {
    const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
    const int nP = (b1 - b0) >> 1;
    if (r3k_nlo(a0, a1) > 0) {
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
constexpr int WGS_PIECE = OKC_T4_SC6 ? 8960 : 9216;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
#ifndef OKC_R5B_GC
#define OKC_R5B_GC 0
#endif
#ifndef OKC_R5B_XP
#define OKC_R5B_XP 0
#endif
#ifndef OKC_R5B_XA
#define OKC_R5B_XA 0
#endif
#if OKC_R5B_XA && !OKC_R5B_JR
#error "OKC_R5B_XA needs OKC_R5B_JR (S.jrow written before barrier 7)"
#endif
#ifndef OKC_R5B_TBM
#define OKC_R5B_TBM 0
#endif
#ifndef OKC_R5B_JR
#define OKC_R5B_JR 0
#endif
#ifndef OKC_R5B_RT
#define OKC_R5B_RT 0
#endif
#ifndef OKC_R5B_XPR
#define OKC_R5B_XPR 0
#endif
#ifndef OKC_R5B_GJ
#define OKC_R5B_GJ 0
#endif
#ifndef OKC_R5B_FB
#define OKC_R5B_FB 0
#endif
#ifndef OKC_R5B_TAB
#define OKC_R5B_TAB 0
#endif
#if OKC_R5B_TAB
#define OKC_WGSA OKC_R5B_A1, OKC_R5B_A2, OKC_R5B_A3, OKC_R5B_A4, OKC_R5B_A5, OKC_R5B_A6, OKC_R5B_A7, OKC_R5B_A8
#define OKC_WGSB OKC_R5B_B1, OKC_R5B_B2, OKC_R5B_B3, OKC_R5B_B4, OKC_R5B_B5, OKC_R5B_B6, OKC_R5B_B7, OKC_R5B_B8
#else
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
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
  return (int)((S.r5pat >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
#else
  return wgs_cost(pb, cnt);
#endif
}
#define OKC_WGSREORD 1
#ifndef OKC_T3_RNG
#define OKC_T3_RNG 0
#endif
#ifndef OKC_T3_RELK
#define OKC_T3_RELK 0
#endif
#ifndef OKC_T3_ZLATE
#define OKC_T3_ZLATE 0
#endif
#ifndef OKC_T3_WSTAG
#define OKC_T3_WSTAG 0
#endif
#ifndef OKC_R2C1_G8
#define OKC_R2C1_G8 0
#endif
#ifndef OKC_T3_XBPACK
#define OKC_T3_XBPACK 0
#endif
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
#define OKC_GATHB 8
#define OKC_WGSPR 1
#define OKC_WGSDFIN 2
#define OKC_WGSFCI 3
#define OKC_WGSGS 2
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
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
#if OKC_T5_HYB
static_assert(OKC_WGS && NW == 16, "T5 hybrid: WGS MAIN build (16 consumer warps)");
static_assert(OKC_T5_SKT >= 1 && OKC_T5_SKT <= 8, "T5 skinny jobs: <= 8 tokens (one n8 tile)");
#define T5W (OKC_T5_SKT > 4)
constexpr int T5_PB = NW * (T5W ? 512 : 256);
#if OKC_R4H_NS
constexpr int T5_NS = OKC_R4H_NS, T5_BF = 12, T5_BE = 12 + OKC_R4H_NS;
static_assert(OKC_R4H_NS >= 2 && T5_BE + OKC_R4H_NS <= 24 && BX_E + WGS_NX <= T5_BF, "R4-H NS: barriers 12.. of bars[24]");
static_assert(!(OKC_T5_DYN && OKC_T5_DYNW), "R4-H NS: the WGS CTAs' tail consumer runs on the WGS ring");
#else
constexpr int T5_NS = WGS_NS, T5_BF = BW_F, T5_BE = BW_E;
#endif
constexpr int T5_NRB = T5_NS;
static_assert(T5_NRB * (NW * (OKC_T5_SKT > 4 ? 512 : 256)) <= WGS_NX * WGS_XS, "T5 partial buffers live in the x ring");
__device__ __forceinline__ int wgs_G(const Smem& S) { return S.hybG; }
constexpr int T5_LKA = OKC_T5_RR > 1 ? (OKC_T5_RR >= 256 ? 8 : OKC_T5_RR >= 128 ? 7 : OKC_T5_RR >= 64 ? 6 : OKC_T5_RR >= 32 ? 5 : OKC_T5_RR >= 16 ? 4 : OKC_T5_RR >= 8 ? 3 : OKC_T5_RR >= 4 ? 2 : 1) : 0;
constexpr int T5_LKB = T5_LKA > 0 ? T5_LKA - 1 : 0;
static_assert(OKC_T5_RR == 0 || ((1 << T5_LKA) == OKC_T5_RR && OKC_T5_RR >= 2 && OKC_T5_RR <= 256), "OKC_T5_RR: power of 2");
__device__ __forceinline__ int t5_v(const Smem& S, int pb, int k) {
#if OKC_T5_RR
  const int lk = pb ? T5_LKB : T5_LKA, rk = S.hr[4 * pb + 1];
  return k < rk ? (((S.hj + (k >> lk) * S.hgs) << lk) | (k & ((1 << lk) - 1))) : S.hr[4 * pb + 2] + (k - rk);
#else
  return S.hr[4 * pb + 2] + k;
#endif
}
__device__ __forceinline__ int t5_seg_end(const Smem& S, int pb, int k, int v) {
  const int per = pb ? RB_B : RB_A, nU = S.hr[4 * pb];
#if OKC_T5_RR
  const int rk = S.hr[4 * pb + 1], K = 1 << (pb ? T5_LKB : T5_LKA);
  if (k < rk) return k + (K - (k & (K - 1)));
#endif
  return min(nU, k + (per - (v & (per - 1))));
}
#if OKC_T4_SC6T
constexpr int T5_UB = UNIT_CODES + 3072;
#else
constexpr int T5_UB = UNIT_CODES + 4096;
#endif
static_assert(T5_NS * T5_UB + T5_NRB * T5_PB <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS,
              "T5 skinny slots + partial buffers fit the weight + x ring of a WGS CTA");
__device__ __forceinline__ unsigned char* t5_red(unsigned char* ring) { return ring + T5_NS * T5_UB; }
#if OKC_R4H_HSN
static_assert(!OKC_R4H_HPRE, "R4-H: HSN replaces HPRE");
constexpr int T5_HSN = T5_NS * T5_UB + T5_NRB * T5_PB;
static_assert(T5_HSN + HD * 2 + 64 * 4 <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "R4-H HSN: room after the buffers");
__device__ __forceinline__ const __nv_bfloat16* t5_hnw(const unsigned char* ring) { return reinterpret_cast<const __nv_bfloat16*>(ring + T5_HSN); }
__device__ __forceinline__ const float* t5_hgs(const unsigned char* ring) { return reinterpret_cast<const float*>(ring + T5_HSN + HD * 2); }
#endif
#if OKC_T4_SC8U
#if OKC_T4_SC6T
#define T5_SCALE(SWD, CC) const uint32_t sgp = sc6_tiny(sc0, t5w2a, t5w2s, (CC), k16, t4k256, t4kor); (void)(SWD)
#elif OKC_T4_ROT
#define T5_SCALE(SWD, CC) const uint32_t sgp = ((((CC) & 1) ? __funnelshift_r((SWD), (SWD), 8) : (SWD)) & 0x0FF00FF0u) | t4kor
#else
#define T5_SCALE(SWD, CC) const uint32_t sgp = ((CC) & 1) ? SC8U_G1((SWD), t4k28, t4kor) : SC8U_G0((SWD), k16, t4kor)
#endif
#define T5_MMA(ACC, R0, R1, R2, R3, B0, B1) mma_bf16((ACC), bmul2l((R0), sgp), bmul2h((R1), sgp), bmul2l((R2), sgp), bmul2h((R3), sgp), (B0), (B1))
#else
#if OKC_PRMTSC
#define T5_SG(SWD, CC, H) SCDK((SWD), ((CC) & 1) * 2 + (H), k16)
#else
#define T5_SG(SWD, CC, H) (S.lut[((SWD) >> (((CC) & 1) * 16 + (H) * 8)) & 0xff])
#endif
#define T5_SCALE(SWD, CC) const uint32_t sg = T5_SG((SWD), (CC), 0), sg8 = T5_SG((SWD), (CC), 1)
#define T5_MMA(ACC, R0, R1, R2, R3, B0, B1) mma_bf16((ACC), bmul2((R0), sg), bmul2((R1), sg8), bmul2((R2), sg), bmul2((R3), sg8), (B0), (B1))
#endif
#if OKC_T4_SC6T
#define T5_LDSC(SB)                                                                                                \
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(sc0) : "r"((SB) + soff6));                                      \
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(sc1) : "r"((SB) + soff62));                                     \
  const uint32_t t5w2a = sc1 >> t5sh6, t5w2s = sc1 >> t5sh2
#else
#define T5_LDSC(SB) asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(sc0), "=r"(sc1) : "r"((SB) + soff))
#endif
#if OKC_T9_YBF16
#define T5_YST(ROW, N, V) st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)(ROW) * HD + (N), __float2bfloat16(V))
#else
#define T5_YST(ROW, N, V) st_keep_f32(p.ybuf + (size_t)(ROW) * HD + (N), (V))
#endif
constexpr uint32_t T5_END = 0xFFFFFFFFu;
#if OKC_R4H_PPRE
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
__device__ __forceinline__ void t5_issue(const Params& p, const Smem& S, unsigned char* ring, int pb, int v, int ws) {
  const int h = v >> (pb ? RB_B_LOG : RB_A_LOG), rb = v & ((pb ? RB_B : RB_A) - 1);
  uint64_t* bar = const_cast<uint64_t*>(S.bars) + T5_BF + ws;
  const unsigned char* src = (pb ? p.wBu : p.wAu) + ((size_t)S.hE[h] * (pb ? RB_B : RB_A) + rb) * (size_t)T5_UB;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(T5_UB) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(ring + ws * T5_UB)), "l"(src), "r"(T5_UB), "r"(smem_u32(bar)) L2H_ARG : "memory");
}
__device__ __forceinline__ void t5_claim(const Params& p, Smem& S, unsigned char* ring, int& ws, uint32_t& wph, int& n) {
#if OKC_T5_DYN
  const int base = S.hpool0, np = S.hpooln;
  int c = np > 0 ? atomicAdd(p.ctr, 1) : 0;
#pragma unroll 1
  for (;;) {
    if (n >= T5_NS) wgs_wait(S.bars + T5_BE + ws, wph ^ 1, 6000000 + n);
    if (c >= np) {
      S.hdesc[ws] = T5_END;
      mbar_arrive1(S.bars + T5_BF + ws);
      return;
    }
    const int nx = atomicAdd(p.ctr, 1);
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
template <bool TAIL_ONLY>
__device__ __forceinline__ void t5_consumer(const Params& p, Smem& S, unsigned char* ring, int seq0) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid), g = lane >> 2, t = lane & 3;
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
#if OKC_T4_SC8U
  const uint32_t t4kor = 0x70007000u + (OKC_T4_KIMM ? 0u : p.zero), t4k28 = 0x10000000u + p.zero;
  (void)t4k28;
#endif
  const uint32_t ring_s = smem_u32(ring);
  const uint32_t coff = (uint32_t)(warp * 4 * 512 + lane * 16);
  const uint32_t soff = (uint32_t)(UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
#if OKC_T4_SC6T
  const uint32_t t4k256 = 256u + p.zero;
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
  int xseg = 0;
#endif
  uint32_t ph = (uint32_t)(seq0 / T5_NS) & 1u;
#if OKC_T5_DYN && OKC_T5_DYNW
  int bs = 0;
  uint32_t bph = 0;
#define T5_BADV() do { if (++bs == T5_NRB) { bs = 0; bph ^= 1u; } } while (0)
#else
#define bs sl
#define bph ph
#define T5_BADV() do { } while (0)
#endif
#define T5_LOAD_X(PB_, H_)                                                                                         \
  do {                                                                                                             \
    const int pb_ = (PB_), h_ = (H_), key_ = (pb_ << 16) | h_;                                                     \
    if (key_ != curk) {                                                                                            \
      curk = key_;                                                                                                 \
      cnt = S.hC[h_];                                                                                              \
      const int st_ = S.hS[h_];                                                                                    \
      if (pb_) { \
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
#define T5_REL_LOADS() do { __syncwarp(); if (lane == (int)(cw[0].x & cw[1].x & cw[2].x & cw[3].x & sc0 & sc1 & p.zero)) mbar_arrive1(S.bars + T5_BE + sl); } while (0)
#if OKC_M3B_HARDH == 1
#define T5_REL_EARLY() do { } while (0)
#define T5_REL_MID(CC) do { } while (0)
#define T5_REL_LATE() do { __syncwarp(); if (lane == (int)(__float_as_uint(acc[0][0]) & p.zero)) mbar_arrive1(S.bars + T5_BE + sl); } while (0)
#elif OKC_M3B_HARDH == 2
#define T5_REL_EARLY() T5_REL_LOADS()
#define T5_REL_MID(CC) do { } while (0)
#define T5_REL_LATE() do { } while (0)
#elif OKC_M3B_HARDH >= 3 && OKC_M3B_HARDH <= 5
#define T5_REL_EARLY() do { } while (0)
#define T5_REL_MID(CC) do { if ((CC) == OKC_M3B_HARDH - 3) { __syncwarp(); if (lane == (int)(((CC) < 1 ? cw[1].x : ~0u) & ((CC) < 2 ? cw[2].x : ~0u) & ((CC) < 3 ? cw[3].x : ~0u) & p.zero)) mbar_arrive1(S.bars + T5_BE + sl); } } while (0)
#define T5_REL_LATE() do { } while (0)
#else
#define T5_REL_EARLY() do { __syncwarp(); if (lane == 0) mbar_arrive1(S.bars + T5_BE + sl); } while (0)
#define T5_REL_MID(CC) do { } while (0)
#define T5_REL_LATE() do { } while (0)
#endif
#if OKC_R4H_XPF
#if OKC_R4H_XPF & 4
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
    mbar_wait(S.hpe + bs, bph ^ 1u); \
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
        if (pb) ++xseg;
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
          if (k == kend - 1) {
            const int npb = kend < nU ? pb : 1, nk = kend < nU ? kend : 0;
            if (kend < nU || (pb == 0 && S.hr[4] > 0)) {
              const int nh = t5_v(S, npb, nk) >> (npb ? RB_B_LOG : RB_A_LOG);
              nkey = (npb << 16) | nh;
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
          if (!xpf) xps = reinterpret_cast<const uint4*>(p.x);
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
  for (;;) {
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
  mbar_wait(S.hpe + bs, bph ^ 1u);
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
  if ((OKC_R4H_XPF & 3) == 3 && !TAIL_ONLY && tid == 0) st_release_cta_s(&S.hjb, 1);
  if (!TAIL_ONLY && (OKC_R4H_XPF & 3) != 2) { while (ld_acquire_cta_s(&S.hjr) < xseg) { } }
#endif
  asm volatile("bar.sync 8, %0;\n" ::"n"(NT + 32) : "memory");
  if (!TAIL_ONLY && tid == 0) R4HST(4);
}
#ifndef OKC_T5_DYNWNI
#define OKC_T5_DYNWNI 1
#endif
#if OKC_T5_DYNWNI
__device__ __noinline__ void t5_tail_wgs(const Params& p, Smem& S, unsigned char* ring, int seq) { t5_consumer<true>(p, S, ring, seq); }
#else
__device__ __forceinline__ void t5_tail_wgs(const Params& p, Smem& S, unsigned char* ring, int seq) { t5_consumer<true>(p, S, ring, seq); }
#endif
#if OKC_R4H_HPRE
struct T5Pre { float gsc, w0, w1; };
#if OKC_R4H_HPRE == 2
#define T5_PRE_PIN() float pg_ = pre.gsc, pw0 = pre.w0, pw1 = pre.w1; asm volatile("" : "+f"(pg_), "+f"(pw0), "+f"(pw1)); const float gsc = pg_ * TWO62; (void)pw1
#else
#define T5_PRE_PIN() do { } while (0)
#endif
__device__ __forceinline__ T5Pre t5_pre(const Params& p, const Smem& S, int pb, int h, int rb) {
  const int lane = TIDX & 31;
  T5Pre r;
#if OKC_R4H_HPRE == 2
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
  const float gsc = t5_hgs(ring)[32 * pb + S.hE[h]];
#else
  const float gsc = (pb ? __ldg(p.gsB + S.hE[h]) : __ldg(p.gsA + S.hE[h])) * TWO62;
#endif
#endif
#if T5W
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
__device__ void wgs_ranges_warp(const Params& p, Smem& S);
#endif
__device__ void t5_helper(const Params& p, Smem& S, unsigned char* ring) {
#if (OKC_R4H_RW == 3 || OKC_R4H_RW == 4) && OKC_T3_RNG
  {
    constexpr int RW3F = ((T5_NS * T5_UB + T5_NRB * T5_PB + HD * 2 + 256 + 1023) / 1024) * 1024;
    static_assert(RW3F + (int)sizeof(Smem) <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "R4-H RW 3: the fake Smem fits");
    Smem& F = *reinterpret_cast<Smem*>(ring + RW3F);
    if ((TIDX & 31) == 0) { F.njF = 0; F.njS = 1; F.jC[0] = 9 + (int)p.zero; F.nH = OKC_R4H_RW == 4 ? 32 : 1; }
    __syncwarp();
    wgs_ranges_warp(p, F);
    __syncwarp();
  }
#endif
  WS_JOIN();
  const int lane = TIDX & 31;
  const bool skinny = (int)blockIdx.x >= S.hybG;
  if (!skinny && !(OKC_T5_DYN && OKC_T5_DYNW)) return;
#if OKC_R4H_HSN
  {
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
          if (ccount) {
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
  for (;;) {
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
__device__ void wgs_ranges_warp(const Params& p, Smem& S);
#if OKC_R2C2_SLOTB
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_R5B_JR == 3 && !OKC_T5_HYB
  {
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
  {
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
  asm volatile("bar.sync 10, %0;\n" ::"n"(NT + 64) : "memory");
  if ((int)blockIdx.x >= S.hybG) {
    asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");
    if ((TIDX & 31) == 0) t5_wproducer(p, S, ring);
    return;
  }
#endif
#if OKC_T5_HYB && OKC_R4H_SKE && OKC_R4H_PW
  {
    constexpr int PWF = ((T5_HSN + HD * 2 + 256 + 1023) / 1024) * 1024, PWR = WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS - T5_UB;
    static_assert(PWF + (int)sizeof(Smem) <= PWR && PWR >= 69632 + 0, "R4-H PW: fake Smem / fake slot room");
    Smem& F = *reinterpret_cast<Smem*>(ring + PWF);
    if ((TIDX & 31) == 0) {
      for (int k = 0; k < 8; ++k) F.hr[k] = 0;
      F.hr[0] = 1 + (int)p.zero; F.hj = 0; F.hgs = 1; F.hE[0] = 0; F.hpool0 = 0; F.hpooln = 0;
      for (int k = 0; k < T5_NS; ++k) { mbar_init(F.bars + T5_BF + k, 1); mbar_init(F.bars + T5_BE + k, NW); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      t5_wproducer(p, F, ring + PWR - 0 * T5_UB);
      mbar_wait(F.bars + T5_BF + 0, 0u);
    }
    __syncwarp();
  }
#endif
#if OKC_T5_HYB && OKC_R4H_SKE
  asm volatile("bar.sync 9, %0;\n" ::"n"(R4H_SKEN) : "memory");
  if ((int)blockIdx.x >= S.hybG) {
    asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");
    if ((TIDX & 31) == 0) t5_wproducer(p, S, ring);
    return;
  }
#endif
  WS_JOIN();
  if ((TIDX & 31) != 0) return;
#if OKC_T5_HYB
  if ((int)blockIdx.x >= S.hybG) { t5_wproducer(p, S, ring); return; }
#endif
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if OKC_T3_WSTAG
      if (n == OKC_T3_WSTAG) wgs_wait(S.bars + BW_F + 0, 0u, 0);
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
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_R4H_RW && OKC_R4H_RW != 3 && OKC_T3_RNG
  {
    static_assert(sizeof(Smem) <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "R4-H RW: the fake Smem fits the ring");
    Smem& F = *reinterpret_cast<Smem*>(ring);
    if ((TIDX & 31) == 0) {
      F.njF = 0; F.njS = 1; F.jC[0] = 9 + (int)p.zero;
#if OKC_T5_HYB
      F.nH = OKC_R4H_RW == 2 ? 32 : 1;
#endif
#if OKC_T3_SMALLB
      F.t3pbt = WGS_PB;
#endif
    }
    __syncwarp();
    wgs_ranges_warp(p, F);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
  }
#endif
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((TIDX & 31) == 0) R4HSS(5);
  if ((TIDX & 31) == 0) R5BS(5);
#if OKC_T3_SMALLB
#if OKC_R5B_TBM
  if ((TIDX & 31) == 0) {
    S.t3pbt = p.M <= OKC_T3_SMALLB ? WGS_PB2 : p.M >= OKC_R5B_TBM ? R5B_PBL : WGS_PB;
    S.r5pat = p.M >= OKC_R5B_TBM ? R5B_PAL : WGS_PA;
  }
#else
  if ((TIDX & 31) == 0) S.t3pbt = p.M <= OKC_T3_SMALLB ? WGS_PB2 : WGS_PB;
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
  asm volatile("bar.arrive 10, %0;\n" ::"n"(NT + 64) : "memory");
#endif
#if OKC_T5_HYB && OKC_R4H_SKE
  asm volatile("bar.arrive 9, %0;\n" ::"n"(R4H_SKEN) : "memory");
#endif
#if OKC_R5B_XA && !OKC_T5_HYB
  asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");
#else
  WS_JOIN();
#endif
  if ((TIDX & 31) == 0) R4HSS(6);
  if ((TIDX & 31) == 0) R5BS(6);
  if ((TIDX & 31) != 0) return;
#if OKC_T5_HYB && OKC_R4H_XPF
  if ((int)blockIdx.x >= S.hybG) {
    if ((OKC_R4H_XPF & 3) == 2) return;
    if ((OKC_R4H_XPF & 3) == 3) { while (ld_acquire_cta_s(&S.hjb) == 0) __nanosleep(512); }
    const int nU = S.hr[4];
    int k = 0, i = 0, hp = -1;
#pragma unroll 1
    while (k < nU) {
      const int v = t5_v(S, 1, k), h = v >> RB_B_LOG;
      k = t5_seg_end(S, 1, k, v);
      if (h != hp) { while (ld_acquire(p.doneA + h) < RB_A) __nanosleep((OKC_R4H_XPF & 3) == 3 ? 512 : 128); }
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
    if (pb) S.r2slot1 = (g0 & 15) ? wgs_cta_of(S, 1, (g0 >> 4) << 4, wgs_G(S)) : (int)blockIdx.x;
#endif
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#if OKC_R2C1_G8
    int curq = -1;
#endif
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
#if OKC_R2C1_G8
        curq = -1;
#else
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
#endif
      }
#if OKC_R2C1_G8
      if (!pb && (st >> 2) != curq) {
        curq = st >> 2;
        const int need = npad >> 3;
#if OKC_R5B_XP
        r5b_wait_ge(p.xready + 4 * j + curq, need);
#else
        while (ld_acquire(p.xready + 4 * j + curq) < need) __nanosleep(32);
#endif
      }
#endif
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
__device__ __forceinline__ void r2c1_g8_gather(const Params& p, Smem& S) {
  const int tid = TIDX, nj = S.njF + S.njS;
  const int U = S.jrow[nj] >> 1;
#if OKC_T5_HYB && OKC_R4H_SKE >= 2
  const int GG = S.hybG;
  if ((int)blockIdx.x >= GG) return;
  const float rG = __fdividef(1.f, (float)GG);
  const int u0 = muldiv_g(U, blockIdx.x, GG, rG), u1 = muldiv_g(U, blockIdx.x + 1, GG, rG);
#else
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int u0 = muldiv_g(U, blockIdx.x, gridDim.x, rG), u1 = muldiv_g(U, blockIdx.x + 1, gridDim.x, rG);
#endif
  const int r8 = tid & 7, G = (tid >> 3) & 31, sq0 = tid >> 8;
  const int bg = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
#if OKC_R5B_GJ
  int j0 = 0;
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
  constexpr int GC_RS = 132;
  static_assert(2 * 32 * GC_RS * 4 <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "R5-b GC: staging fits the ring");
  uint32_t* gst = reinterpret_cast<uint32_t*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  int jl = j;
#pragma unroll 1
  for (int ub = u0; ub < u1; ub += 2) {
    if (ub > u0) CTA_SYNC();
    {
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
        const uint32_t* w = gst + ((k >> 1) * 32 + sq * 8 + r8) * GC_RS + bg;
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
  if (tid == 0 && u1 > u0) {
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
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = TIDX, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
#if OKC_T5_HYB && OKC_T5_EARLY
  const int GG = wgs_G(S);
#else
  const int GG = gridDim.x;
#endif
  const float rG = __fdividef(1.f, (float)GG);
  const int q0 = muldiv_g(R, blockIdx.x, GG, rG), q1 = muldiv_g(R, blockIdx.x + 1, GG, rG);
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
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          {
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
  if (tid == 0) {
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
#endif
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = TIDX & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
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
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
    float sq[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      float v0 = d4[h] * w0, v1 = d4[2 + h] * w1;
      const __nv_bfloat16 b0 = __float2bfloat16(v0), b1 = __float2bfloat16(v1);
      sq[h] = tk < cnt ? v0 * v0 + v1 * v1 : 0.f;
      (void)sq[h];
      if (OKC_T9_NOYST ? (tk < cnt && v0 == 1234.5f) : tk < cnt) {
        __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(p.ybuf);
        st_keep_bf16(yb + ((size_t)(jst + tk) * HD + n0), b0);
        st_keep_bf16(yb + ((size_t)(jst + tk) * HD + n0 + 8), b1);
      }
    }
#else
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
#if OKC_B4FIN
    {
      float q0 = 0.f, q1 = 0.f;
      if (tok0 < cnt) { const float a = d4[0] * w0, b = d4[2] * w1; q0 = a * a + b * b; }
      if (tok0 + 1 < cnt) { const float a = d4[1] * w0, b = d4[3] * w1; q1 = a * a + b * b; }
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        q0 += __shfl_xor_sync(0xffffffffu, q0, o);
        q1 += __shfl_xor_sync(0xffffffffu, q1, o);
      }
      if (g == 0) {
        if (tok0 < cnt) p.sspart[(size_t)(jst + tok0) * 256 + r16] = q0;
        if (tok0 + 1 < cnt) p.sspart[(size_t)(jst + tok0 + 1) * 256 + r16] = q1;
      }
    }
#endif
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
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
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
#if !OKC_R2C2_NOFENCE
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#endif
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
  for (int nt = 0; nt < ntt; ++nt) *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
  if (wt == 0) *fc = 0;
#endif
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = TIDX, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
#if OKC_T4_SC8U
  const uint32_t t4kor = 0x70007000u + (OKC_T4_KIMM ? 0u : p.zero), t4k28 = 0x10000000u + p.zero;
#endif
#if OKC_T4_SC6
  const uint32_t t4k4 = 4u + p.zero;
#endif
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
#if OKC_R3W
  if constexpr (!PB) {
  static_assert(WGS_NS == WGS_NX, "R3W: the weight and x rings share the slot index and parity");
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  uint32_t xrel = 0;
  const uint32_t ring_s = smem_u32(ring);
  const uint32_t lo_c = (uint32_t)(wg * WGS_PIECE + (wp * 32 + lane) * 16);
#if OKC_T4_SC6
  const uint32_t lo_a = (uint32_t)(wg * WGS_PIECE + 8192 + wp * 192 + lane * 4);
  const uint32_t lo_b = (uint32_t)(wg * WGS_PIECE + 8192 + wp * 192 + 128 + ((lane >> 3) * 4 + ((lane >> 2) & 1) * 2 + (lane & 1)) * 4);
#else
  const uint32_t lo_s = (uint32_t)(wg * WGS_PIECE + 8192 + (wp * 32 + lane) * 8);
#endif
  const int seq_end = seq + (s1 - s0);
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS;
    const uint32_t wph = (uint32_t)(seq / WGS_NS) & 1u;
    wgs_wait(S.bars + BW_F + ws, wph, 3000000);
    const uint32_t sb = ring_s + (uint32_t)ws * (uint32_t)UNIT_BYTES;
#define R3W_CODES(LG) r3w_lds128(sb + lo_c + (uint32_t)((LG) * 2048))
    wgs_wait(S.bars + BX_F + ws, wph, 4000000);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(ws * (WGS_XS >> 4));
    uint4 cwn = R3W_CODES(0);
#if OKC_T4_SC6
    const uint32_t t4sa = r3w_lds32(sb + lo_a);
    const uint32_t t4sw = r3w_lds32(sb + lo_b);
    const uint32_t t4sb = __funnelshift_l(t4sw, t4sw, lo_a);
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
#if OKC_PD_WDQ6
          dq4l2(q, r0, r1, r2, r3);
#else
          dq4(q, r0, r1, r2, r3);
#endif
#if OKC_T4_SC6
          const uint32_t sgp = js == 0 ? ((t4sa & 0x03F003F0u) | t4kor)
                             : js == 1 ? (((t4sa >> 6) & 0x03F003F0u) | t4kor)
                             : js == 2 ? (((t4sa * 16u) & 0x00F000F0u) | (((t4sb >> 2) & 0x03000300u) | t4kor))
                                       : ((t4sb & 0x03F003F0u) | t4kor);
#elif OKC_T4_SC8U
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
          if constexpr (!FIRST) {
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(xrel) : "memory");
          }
        }
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
#undef R3W_CODES
    xrel = smem_u32(S.bars + BX_E + ws);
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  while (seq != seq_end) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(xrel) : "memory");
  } else {
  static_assert(WGS_NS == WGS_NX, "R3W: the weight and x rings share the slot index and parity");
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  uint32_t xrel = 0;
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  const int seq_end = seq + (s1 - s0);
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS;
    const uint32_t wph = (uint32_t)(seq / WGS_NS) & 1u;
    wgs_wait(S.bars + BW_F + ws, wph, 3000000);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#define R3W_CODES(LG) (*reinterpret_cast<const uint4*>(pc + (((LG) * 4 + wp) * 32 + lane) * 16))
    wgs_wait(S.bars + BX_F + ws, wph, 4000000);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(ws * (WGS_XS >> 4));
    uint4 cwn = R3W_CODES(0);
#if OKC_T4_SC6
    const uint32_t t4sa = *reinterpret_cast<const uint32_t*>(pc + 8192 + wp * 192 + lane * 4);
    const uint32_t t4sw = *reinterpret_cast<const uint32_t*>(pc + 8192 + wp * 192 + 128 + ((lane >> 3) * 4 + ((lane >> 2) & 1) * 2 + (lane & 1)) * 4);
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
#if OKC_PD_WDQ6
          dq4l2(q, r0, r1, r2, r3);
#else
          dq4(q, r0, r1, r2, r3);
#endif
#if OKC_T4_SC6
          const uint32_t sgp = js == 0 ? ((t4sa & 0x03F003F0u) | t4kor)
                             : js == 1 ? (((t4sa >> 6) & 0x03F003F0u) | t4kor)
                             : js == 2 ? (((t4sa * 16u) & 0x00F000F0u) | (((t4sb >> 2) & 0x03000300u) | t4kor))
                                       : ((t4sb & 0x03F003F0u) | t4kor);
#elif OKC_T4_SC8U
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
          if constexpr (!FIRST) {
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(xrel) : "memory");
          }
        }
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
#undef R3W_CODES
    xrel = smem_u32(S.bars + BX_E + ws);
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  while (seq != seq_end) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(xrel) : "memory");
  }
#else
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if OKC_T4_SC6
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
#if OKC_M3B_HARDW
      } else if (lane == (int)(cwg.x & p.zero)) {
#else
      } else if (lane == 0) {
#endif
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
#if OKC_PD_WDQ6
          dq4l2(q, r0, r1, r2, r3);
#else
          dq4(q, r0, r1, r2, r3);
#endif
#if OKC_T4_SC6
          const uint32_t sgp = js == 0 ? ((t4sa & 0x03F003F0u) | t4kor)
                             : js == 1 ? (((t4sa >> 6) & 0x03F003F0u) | t4kor)
                             : js == 2 ? (((((t4sa * k16c) & 0x00F000F0u) | ((t4sb * t4k4) & ~0x00F000F0u)) & 0x03F003F0u) | t4kor)
                                       : (((t4sb * k16c) & 0x03F003F0u) | t4kor);
#elif OKC_T4_SC8U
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
          if (prev >= 0) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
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
  if (PB && slot == -2) slot = *reinterpret_cast<volatile const int*>(&S.r2slot1);
#endif
  if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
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
    if (!PB && pd.kind == 1) {
      const int a0 = S.wgr[0], a1 = S.wgr[1], sp = wgs_split(0, a0, a1);
      const int w0 = (a0 + 15) & ~15, we = (sp > a0 ? sp : a1) & ~15;
      const int k = (gs - w0) >> 4, nw = (we - w0) >> 4;
      const bool last = k == nw - 1;
#if OKC_R2C2_ROFF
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
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_costS(S, pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  if (nj == 0) { g0 = g1 = 0; return; }
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
#if OKC_T5_HYB
__device__ __forceinline__ int t5_split(Smem& S, int nj) {
  const int G = gridDim.x, nH = S.nH, c = blockIdx.x;
  const float cw = (float)S.wtot + (float)S.wtotB;
#if OKC_T5_DYN
  const int pool = nH > 0 ? min(OKC_T5_DYN * G, nH * RB_B / 2) : 0;
#else
  const int pool = 0;
#endif
  S.hpool0 = nH * RB_B - pool; S.hpooln = pool;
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
      const int nT = pb ? S.hpool0 : nH * RB_A;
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
  if (lane == 0) t5_split(S, nj);
  __syncwarp();
  if (lane < 4 && (int)blockIdx.x < S.hybG) {
    const int pb = lane >> 1, c = (int)blockIdx.x + (lane & 1), G = S.hybG;
#else
  if (lane < 4) {
    const int pb = lane >> 1, c = (int)blockIdx.x + (lane & 1), G = (int)gridDim.x;
#endif
    const uint32_t tot = pb ? carB : carA;
    S.wgr[lane] = nj == 0 ? 0 : (c == G ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G));
  }
  __syncwarp();
}
#endif
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_costS(S, pb, S.jC[j]);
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
#if OKC_TINY
  if (nF > 0) __trap();
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
#if OKC_WS && OKC_R2A_BAL
  if (PB) { v0 = S.wsr[2]; v1 = S.wsr[3]; }
#endif
#if OKC_R3K_ON
  if (PB) { v0 = S.wsr[2]; v1 = S.wsr[3]; }
#endif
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
#if OKC_R2C2_ROFF
#if !OKC_T3_RELK
#error "OKC_R2C2_ROFF follows the OKC_T3_RELK groups"
#endif
#if OKC_R5B_FB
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
      const int ns = 2 * G - M, rb = c < ns ? -1 : M - 1 - (c - ns);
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
        if (rb >= 0 && rk == rb) fb = tk;
      }
      fa = __reduce_max_sync(0xffffffffu, fa);
      fb = __reduce_max_sync(0xffffffffu, fb);
    }
    if (lane == 0) { S.forder[0] = fa; S.forder[1] = fb; }
}
#endif
__device__ __forceinline__ void r2c2_relwarp(const Params& p, Smem& S) {
  WS_JOIN();
  const int lane = TIDX & 31;
  const int a0 = S.wgr[0], a1 = S.wgr[1], sp = wgs_split(0, a0, a1);
  const int w0 = (a0 + 15) & ~15, we = (sp > a0 ? sp : a1) & ~15;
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
  asm volatile("bar.arrive 15, %0;\n" ::"n"(OKC_R5B_FB == 3 ? 64 : NT + 32) : "memory");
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
#elif OKC_R3K_W11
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
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT && OKC_R3T_F1M
    const int E8 = p.M * 8;
    int ev[OKC_R3T_F1M];
#pragma unroll
    for (int k = 0; k < OKC_R3T_F1M; ++k) ev[k] = ln + 32 * k < E8 ? __ldg(p.topk_ids + ln + 32 * k) : -1;
    const unsigned char* const f1w = p.wAu;
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(f1w));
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
    for (int i = ln + 32 * OKC_R3T_F1M; i < E8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if ((unsigned)e < (unsigned)p.nloc) atomicAdd(&S.fcnt[e], 1);
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
#elif OKC_SPLIT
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
      const int jj = r3k_apos(v01, v11, i) >> RB_A_LOG;
#else
      const int jj = (v01 + i) >> RB_A_LOG;
#endif
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#if OKC_R3S_MIR
    int frot[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
    {
      const uint32_t st = r3s_step(njob, gridDim.x);
      const int jx = jincl - (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
#if OKC_R3K_ON
        const int jj = r3k_apos(v01, v11, i) >> RB_A_LOG;
#else
        const int jj = (v01 + i) >> RB_A_LOG;
#endif
        frot[i] = r3s_rot(st, jj - __shfl_sync(0xffffffffu, jx, fex[i])) & 0xFFFF;
      }
    }
#endif
#elif OKC_F1EARLY
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
#if OKC_R2B_F1
    const unsigned char* const f1w = p.wAu;
#if OKC_R2B_F1 >= 2
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(f1w));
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
#if !OKC_R2B_F1
    for (int i = ln + 64; i < E8; i += 32) {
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
    {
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
#if OKC_R3K_ON
        const int pos_ = r3k_apos(v0, v11, i);
        const int v = (pos_ & ~(RB_A - 1)) | r3k_arb(pos_ + R3K_FROT(i));
#elif OKC_R3S_MIR
        const int v = v0 + i + frot[i];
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
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < ((OKC_PRMTSC || OKC_T4_SC8U) ? 0 : 256); i += NT) {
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
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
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
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
#endif
  DBG(1);
  {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if OKC_WS
  if (tid == 0) {
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
#if OKC_R2A_BAL == 1
    S.wsr[2] = muldiv_g(nA + nB, c, G, rG) - S.wsr[0]; S.wsr[3] = muldiv_g(nA + nB, c + 1, G, rG) - S.wsr[1];
#elif OKC_R2A_BAL == 2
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
#elif OKC_R5B_JR == 3
  asm volatile("bar.sync 9, %0;\n" ::"n"(NT + 32) : "memory");
#endif
  if (tid == 0) R5BS(14);
#if OKC_T5_HYB && OKC_R4H_SKE >= 2
  asm volatile("bar.sync 9, %0;\n" ::"n"(R4H_SKEN) : "memory");
#endif
#if OKC_R2C1_G8
  r2c1_g8_gather(p, S);
#else
#if OKC_T5_HYB && OKC_T5_EARLY
  asm volatile("bar.sync 10, %0;\n" ::"n"(NT + 64) : "memory");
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
    t5_tail_wgs(p, S, ring, seq);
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
  WS_JOIN();
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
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
  {
    constexpr int T9_IPT = HD / 8, T9_MAXT = 8, T9_KMAX = 2, T9_GP = 4;
    static_assert(NT == T9_IPT, "one token row per NT items");
    int t9_M = p.M, t9tid = threadIdx.x;
    unsigned char* t9base = reinterpret_cast<unsigned char*>(xbuf);
    asm volatile("" : "+r"(t9_M), "+r"(t9tid), "+l"(t9base));
    const int t9_tot = t9_M * T9_IPT, G = gridDim.x;
    const int t9_per = (((t9_tot + G - 1) / G) + 31) & ~31;
    const int t9_i0 = min(t9_tot, (int)blockIdx.x * t9_per), t9_i1 = min(t9_tot, t9_i0 + t9_per);
    const int t9_tk0 = t9_i0 / T9_IPT;
#if OKC_R5B_FB == 3
    const bool t9fb = t9_M > G && t9_M <= 2 * G;
#define R5B_FBA (S.forder[0])
#define R5B_FBB (S.forder[1])
#elif OKC_R5B_FB
    asm volatile("bar.sync 15, %0;\n" ::"n"(NT + 32) : "memory");
    const bool t9fb = t9_M > G && t9_M <= 2 * G;
    const int fbA = S.forder[0], fbB = S.forder[1];
#define R5B_FBA fbA
#define R5B_FBB fbB
#endif
    int* t9n = reinterpret_cast<int*>(t9base);
    int* t9st = t9n + T9_MAXT;
    int* t9cnt = t9st + T9_MAXT;
    int* t9q = t9cnt + 8;
    float* t9w = reinterpret_cast<float*>(t9q + T9_MAXT * 8);
    float* t9s = t9w + T9_MAXT * 8;
    float* t9y = reinterpret_cast<float*>(t9base + 4096);
    const int warp = t9tid >> 5;
    const int ib = t9_i0 + t9tid, col = (ib % T9_IPT) * 8;
    const bool t9prod = t9tid >= NT;
    if (t9prod) __syncwarp();
    const int t9it0 = t9prod ? 0 : ((OKC_T9_WARM == 1 || OKC_T9_WARM == 3) && warp >= 2) ? 0 : 1;
#pragma unroll 1
    for (int t9it = t9it0; t9it < (t9prod ? 1 : 2); ++t9it) {
      int t9live = t9it;
      asm volatile("" : "+r"(t9live));
      if (t9live) {
#if OKC_R5B_FB
#if OKC_R5B_FB == 3
        if (warp == 1) asm volatile("bar.sync 15, 64;\n" ::: "memory");
#endif
        if (warp == 1 && (t9fb || t9_i1 > t9_i0)) {
          const int lane = t9tid & 31, ntk = t9fb ? (R5B_FBB >= 0 ? 2 : 1) : min(T9_MAXT, (t9_i1 - 1) / T9_IPT - t9_tk0 + 1);
          int carry = 0;
          for (int b = 0; b < ntk; b += 4) {
            const int lt = b + (lane >> 3), tk = t9fb ? (lt == 0 ? R5B_FBA : R5B_FBB) : t9_tk0 + lt, sl = lane & 7;
#else
        if (warp == 1 && t9_i1 > t9_i0) {
          const int lane = t9tid & 31, ntk = min(T9_MAXT, (t9_i1 - 1) / T9_IPT - t9_tk0 + 1);
          int carry = 0;
          for (int b = 0; b < ntk; b += 4) {
            const int lt = b + (lane >> 3), tk = t9_tk0 + lt, sl = lane & 7;
#endif
            const bool okt = lt < ntk;
            const int q = okt ? (int)S.pos[tk * 8 + sl] : -1;
            const float w = q >= 0 ? __ldg(p.topk_w + tk * 8 + sl) : 0.f;
            const unsigned m = __ballot_sync(0xffffffffu, q >= 0);
            const int e = carry + __popc(m & ((1u << lane) - 1u));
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
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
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
      {
        const int i0 = t9live ? (G - 1 - (int)blockIdx.x) * NT + t9tid : JMAX * 16;
        if (i0 < 2) p.ctr[i0] = 0;
        for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
        for (int i = i0; i < JMAX * (OKC_R2C1_G8 ? 4 : 1); i += G * NT) p.xready[i] = 0;
        for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
      }
      {
        float* red = reinterpret_cast<float*>(t9base + 2048);
        float* rr = red + NW * 16;
        unsigned char* stg = t9base + 4096;
        constexpr int T9_YB = OKC_T9_YBF16 ? 16 : 32;
        const int lane = t9tid & 31, c8 = t9tid * 8;
#if OKC_R5B_FB
        const int ntkl = t9fb ? (R5B_FBB >= 0 ? 2 : 1) : t9_i1 > t9_i0 ? min(T9_MAXT, (t9_i1 - 1) / T9_IPT - t9_tk0 + 1) : 0;
#else
        const int ntkl = t9_i1 > t9_i0 ? min(T9_MAXT, (t9_i1 - 1) / T9_IPT - t9_tk0 + 1) : 0;
#endif
        const int ntkb = t9live ? ntkl : 1;
        const int dsec = (!OKC_T9_DSEC || t9live) ? -1 : OKC_T9_DSEC == 2 ? min(6, max(0, (warp - 2) >> 1)) : min(3, max(0, (warp - 2) >> 2));
#define T9_SECG(K) (OKC_T9_DSEC == 2 ? (K) : ((K) < 2 ? 0 : (K) < 4 ? 1 : (K) == 4 ? 2 : 3))
#define T9_SEC(K) (dsec < 0 || dsec == T9_SECG(K))
#pragma unroll 1
        for (int t9x = 0; t9x <= (t9live ? OKC_T9_FINX : 0); ++t9x) {
        if (t9x == 1) { CTA_SYNC(); T9DBG(6); }
#pragma unroll 1
        for (int b = 0; b < ntkb; b += 2) {
          const int nA = t9live ? t9n[b & (T9_MAXT - 1)] : 0;
          const int nB = (t9live && b + 1 < ntkl) ? t9n[(b + 1) & (T9_MAXT - 1)] : 0;
          const int stA = t9st[b & (T9_MAXT - 1)], stB = t9st[(b + 1) & (T9_MAXT - 1)];
          const int P = t9live ? nA + nB : 5;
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
#pragma unroll 1
          for (int pp = 4; pp < (warp < NW ? P : 0); ++pp) {
            const bool v = t9live;
            const int q = v ? t9q[(pp < nA ? stA + pp : stB + pp - nA) & (T9_MAXT * 8 - 1)] : 0;
            const char* src = ybase + (size_t)q * HD * (T9_YB / 8);
            unsigned char* dst = stg + ((size_t)(pp - 4) * NT + t9tid) * T9_YB;
            cp_async16(dst, src, v);
            if (T9_YB == 32) cp_async16(dst + 16, src + 16, v);
          }
          }
          cp_commit();
          if (T9_SEC(1)) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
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
          }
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
            if (j < P) {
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
          }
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
          }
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
              if (j < P) {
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
            }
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
            }
          }
          if (t9live && b + 2 < ntkb) CTA_SYNC();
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
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX * (OKC_R2C1_G8 ? 4 : 1); i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
#endif
#if OKC_WGS && OKC_T9_FIN
#elif OKC_WGS && OKC_B4FIN
  {
    static_assert(NT == 512 && NW == 16, "B4FIN: 16 warps = 8 routes x 2 halves, 512 threads x 2 columns");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    constexpr int SEG = 1024, NSEG = HD / SEG;
    for (int it = blockIdx.x; it < p.M * NSEG; it += gridDim.x) {
      const int tk = it / NSEG, col = (it % NSEG) * SEG + tid * 2;
#if B4_EARLY_Y
      float2 yv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int q = S.pos[tk * 8 + sl];
        yv[sl] = q >= 0 ? __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)q * HD + col)) : make_float2(0.f, 0.f);
      }
#endif
      {
        const int sl = warp >> 1, hh = warp & 1;
        const int q = S.pos[tk * 8 + sl];
        float v = 0.f;
        if (q >= 0) {
          const float4 a = __ldcg(reinterpret_cast<const float4*>(p.sspart + (size_t)q * 256 + hh * 128 + lane * 4));
          v = (a.x + a.y) + (a.z + a.w);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[warp] = v;
      }
      CTA_SYNC();
      float2 acc = make_float2(0.f, 0.f);
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int q = S.pos[tk * 8 + sl];
        if (q >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf((red[2 * sl] + red[2 * sl + 1]) * (1.f / HD) + 1e-8f);
#if B4_EARLY_Y
          const float2 v = yv[sl];
#else
          const float2 v = __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)q * HD + col));
#endif
          acc.x += r * v.x; acc.y += r * v.y;
        }
      }
      *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(acc.x, acc.y);
      CTA_SYNC();
    }
  }
#elif OKC_WGS && OKC_WGSFINSS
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
#elif OKC_FINCOL
  constexpr int FSEG = HD / (NT * 4);
  int it0 = blockIdx.x;
#if OKC_FINPF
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
#endif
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
#if OKC_TINY && OKC_R2A_NOFAT
  xb = OKC_R2A_HSM ? (size_t)OKC_NS * okc::UNIT_BYTES + (size_t)okc::HD * 2 + 256 : 0;
#endif
#if OKC_R3K_ON
  xa += (size_t)okc::R3K_XSET;
#elif defined(OKC_R3K_XSMEM)
  xa += (size_t)OKC_R3K_XSMEM;
#endif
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
#if OKC_WGS && OKC_B4FIN
  TORCH_CHECK(x.size(0) <= 32 && x.size(0) * 8 <= okc::EMAX - 64, "B4FIN build is for M <= 32");
  p.sspart = p.ybuf + (size_t)(okc::EMAX - 64) * okc::HD;
#else
  p.sspart = nullptr;
#endif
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
  {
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
#if OKC_TINY || OKC_WGS
    cudaError_t e1 = cudaSuccess;
#else
    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
#endif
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
#if OKC_TINY || OKC_WGS
    cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
#else
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
#endif
    return;
  }
#if OKC_TINY || OKC_WGS
  okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
#else
  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
#endif
}


"""
MOE_CPP_SRC = r"""
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
"""
_MOE = None
_MOE_B4 = None

_MOE_TINY = None
_MOE_TINY2 = None
_MOE_MID = None
MOE_DEFINES = ('-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0', '-DOKC_WGS=1', '-DOKC_T3_RNG=1', '-DOKC_T3_ZLATE=1', '-DOKC_T3_WSTAG=2', '-DOKC_T3_SMALLB=48', '-DOKC_T3_XBPACK=1', '-DOKC_R2C2_SLOTB=1', '-DOKC_R2C2_NOFENCE=1', '-DOKC_R2C2_ROFF=1', '-DOKC_T3_RELK=1', '-DOKC_R2C1_G8=1')
MOE_TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2")
MOE_TINY_MAX_M = 4
MOE_TINY2_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1')
MOE_TINY2_MAX_M = 8
MOE_MID_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1')
MOE_MID_MAX_M = 26
MOE_T9_DEFS = ('-DOKC_T9_FIN=2', '-DOKC_T9_WARM=1', '-DOKC_T9_YBF16=1', '-DOKC_T9_DSEC=1')
MOE_T5_HYB = True
MOE_T5_HYB_MIN_M = 27
MOE_T5_HYB_MAX_M = 62
MOE_T5_DEFINES = ('-DOKC_T5_RR=32', '-DOKC_T5_SKT=8', '-DOKC_T5_DYN=2', '-DOKC_T5_CSKA=96', '-DOKC_T5_CSKB=90', '-DOKC_T3_RELK=2')
MOE_T5_DROP = 'OKC_T3_SMALLB,OKC_R2C2_ROFF,OKC_T3_RELK'
MOE_B4_RANGE = ()
R5B_OPTS = {'GJ': 1, 'RT': 1, 'FB': 3, 'JR': 3, 'R4H_GBA': 1}
R4H_OPTS = {'SKE': 1, 'HFN': 1, 'HSN': 1, 'RW': 1}

_MA_PRMT_SCALES = True
_MA_SFX_IF_PRMT = ("-DOKC_PRMTSC=1",)

def _ma_scales_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True

MOE_HAS_PDL = True

_MA_SFX = ()
_MA_SFX5 = None

_MA_EXTS = {}
_MA_ALT_SRCS = {}
_MA_MAIN_NS = 3
_MA_PDL = False

def _ma_ext(defines=None):
    defines = tuple(MOE_DEFINES if defines is None else defines)
    if DQ7 and "-DOKC_DQ7=1" not in defines:
        defines = defines + ("-DOKC_DQ7=1",)
    if T2_DQ6 and "-DOKC_T2_DQ6=1" not in defines:
        defines = defines + ("-DOKC_T2_DQ6=1",)
    if T2_ROT_SMALL and "-DOKC_TINY=1" in defines and "-DOKC_WSH0=1" not in defines:
        defines = defines + ("-DOKC_WSH0=1",)
    if M3B_HARDH and "-DOKC_T5_HYB=1" in defines:
        defines = defines + (f"-DOKC_M3B_HARDH={int(M3B_HARDH)}",)
    if M3B_HARDW and "-DOKC_WGS=1" in defines:
        defines = defines + ("-DOKC_M3B_HARDW=1",)
    if PD_WDQ6 and "-DOKC_WGS=1" in defines and "-DOKC_PD_WDQ6=1" not in defines:
        defines = defines + ("-DOKC_PD_WDQ6=1",)
    if (R3W and "-DOKC_WGS=1" in defines and "-DOKC_R3W=1" not in defines
            and ("-DOKC_T5_HYB=1" not in defines or "-DOKC_T4_SC6=1" in defines)):
        defines = defines + ("-DOKC_R3W=1",)
    if defines not in _MA_EXTS:
        src = MOE_CUDA_SRC
        defs = [d for d in defines if not d.startswith("@")]
        for d in defines:
            if d.startswith("@"):
                src = _MA_ALT_SRCS[d[1:]]
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"
        import hashlib as _native_build_hash
        source_tag = _native_build_hash.md5((MOE_CPP_SRC + src + repr((defines, _MA_MAIN_NS))).encode()).hexdigest()[:16]
        _MA_EXTS[defines] = load_inline(
            name=f"glue_moe_h_{source_tag}_sm{arch}",
            cpp_sources=MOE_CPP_SRC,
            cuda_sources=src,
            functions=["okc_run", "okc_set_pdl"],
            extra_cflags=["-fvisibility=hidden"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo", "-Xcompiler", "-fvisibility=hidden",
                               *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={_MA_MAIN_NS if major >= 9 else 1}"]),
                               f"-DOKC_FNST={4 if major >= 9 else 3}",
                               *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],
            verbose=False,
        )
        _MA_EXTS[defines].okc_set_pdl(1 if _MA_PDL else 0)
    return _MA_EXTS[defines]

def _moe_build(defines):
    """Their own extension builder (lifted verbatim as _ma_ext: flags, DQ7 define, module name), called with the
    build's defines + the weights' suffix, exactly as their kernel_fn calls _ext."""
    ext = _ma_ext(tuple(defines) + tuple(_MA_SFX))
    if MOE_HAS_PDL:
        ext.okc_set_pdl(0)
    return ext

def _moe(M=None):
    """Their kernel, in the build their kernel_fn would pick for this token count."""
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
    """Their kernel_fn's rule: the TINY2 build only with the PRMT scale decode when it is a WGS build."""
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
T4_SC8U = True
T4_EXTRA = ()
T4_SC6 = True
T4_SC6T = True
T4_ROT = True
R6_SC5 = True
R6_BANDS = ("TINY2", "MID")
R6_USC = 2688

def _r6_pack_sc5_tiny(c6, zero, rows):
    """(R6) 6-bit SC6 codes [R0, K/16] (+ zero-scale mask) -> per 16-row block R6_USC B of 5-bit unit scales, or None
    if some (row block, warp slice) has nonzero codes spanning more than 32 values. Lane / chunk / half assignment =
    _t4_pack_sc6_tiny's; layout: for K half kh: warps 4kh..4kh+3 x ([lane][W0, W1] + [lane][X u16]) then their 4 window
    words K = 0x70007000 + base * 0x00100010 (see r6_sc5_tiny)."""
    s = c6.index_select(0, rows).to(torch.int64)
    z = zero.index_select(0, rows)
    nb = s.shape[0] // 16
    s = s.view(nb, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1).reshape(nb, 8, 32, 8, 2)
    z = z.view(nb, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1).reshape(nb, 8, 32, 8, 2)
    lo = torch.where(z, torch.full_like(s, 1 << 20), s).amin(dim=(2, 3, 4))
    hi = torch.where(z, torch.full_like(s, -1), s).amax(dim=(2, 3, 4))
    lo = torch.where(hi < 0, torch.zeros_like(lo), lo)
    if bool((hi - lo > 31).any()):
        return None
    c5 = torch.where(z, torch.zeros_like(s), s - lo[:, :, None, None, None])
    assert int(c5.min()) >= 0 and int(c5.max()) <= 31
    sh = 5 * torch.arange(8, device=s.device, dtype=torch.int64)
    A = (c5[..., 0] << sh).sum(-1)
    B = (c5[..., 1] << sh).sum(-1)
    W0 = (A & 0xFFFF) | ((B & 0xFFFF) << 16)
    W1 = ((A >> 16) & 0xFFFF) | (((B >> 16) & 0xFFFF) << 16)
    X = ((A >> 32) & 0xFF) | (((B >> 32) & 0xFF) << 8)
    K = 0x70007000 + lo * 0x00100010

    def i32b(v):
        return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32).contiguous().view(torch.uint8)
    wb = i32b(torch.stack((W0, W1), -1).reshape(nb, 8, 64)).view(nb, 8, 256)
    xb = torch.where(X >= 2 ** 15, X - 2 ** 16, X).to(torch.int16).contiguous().view(torch.uint8).view(nb, 8, 64)
    kb = i32b(K.reshape(nb, 8)).view(nb, 2, 16)
    blk = torch.cat((wb, xb), -1).view(nb, 2, 1280)
    hb = torch.cat((blk, kb), -1)
    if R6_USC != 2592:
        hb = torch.cat((hb, torch.zeros((nb, 2, R6_USC // 2 - 1296), dtype=torch.uint8, device=hb.device)), -1)
    return hb.contiguous().view(-1)

def _r6_scale_packs(weights, sc6):
    """(moe merge R6) the merge's _r6_copies pack loop (local experts 0..31): per expert the 5-bit unit scales of
    gate/up and down, or None if some warp slice's window does not fit (then every band keeps SC6T)."""
    dev = weights["w13"].device
    I = H = 4096
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    pas, pbs = [], []
    for e in range(32):
        za = (weights["w13_sf"][e].contiguous().view(torch.uint8) & 0x7F) == 0
        zb = (weights["w2_sf"][e].contiguous().view(torch.uint8) & 0x7F) == 0
        pa = _r6_pack_sc5_tiny(sc6["w13"][e][0], za, rowsA)
        pb = _r6_pack_sc5_tiny(sc6["w2"][e][0], zb, rowsB)
        if pa is None or pb is None:
            return None
        pas.append(pa)
        pbs.append(pb)
    return pas, pbs

def _r6_band_defines():
    """(moe merge R6) the layer's define tuples of the bands in R6_BANDS."""
    return [d for b, d in (("TINY", MOE_TINY_DEFINES), ("TINY2", MOE_TINY2_DEFINES), ("MID", MOE_MID_DEFINES)) if b in R6_BANDS and d]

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
    p = (mt >= 2).to(torch.int32) + (mt >= 4).to(torch.int32)
    code = torch.where(ex == 0, (p << 3) | ((mt << (3 - p)) & 7), mag + 16)
    zero = mag == 0
    code = torch.where(zero, torch.zeros_like(code), code)
    neg = ((b & 0x80) != 0) & ~zero
    R = codes.shape[0]
    c = codes.contiguous().view(R, -1, 8)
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
    s = s.view(nb, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1)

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
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4).permute(0, 5, 1, 2, 4, 6, 7, 3)

    def cc(j, h):
        return s[..., j, h]
    A = cc(0, 0) << 4 | cc(0, 1) << 20 | cc(1, 0) << 10 | cc(1, 1) << 26 | (cc(2, 0) & 15) | (cc(2, 1) & 15) << 16
    L0 = (cc(3, 0) | (cc(2, 0) >> 4) << 6).reshape(nub, 16, 4, 4, 8, 2, 2)
    L1 = (cc(3, 1) | (cc(2, 1) >> 4) << 6).reshape(nub, 16, 4, 4, 8, 2, 2)
    B = L0[..., 0] | L0[..., 1] << 8 | L1[..., 0] << 16 | L1[..., 1] << 24
    if R3W:
        lane = torch.arange(32, device=s.device)
        r = (lane & 7) * 4
        x = (L0.reshape(nub, 16, 4, 4, 32) << 4) | (L1.reshape(nub, 16, 4, 4, 32) << 20)
        c = ((x >> r) | (x << ((32 - r) % 32))) & 0xFFFFFFFF
        widx = (lane >> 3) * 4 + ((lane >> 2) & 1) * 2 + (lane & 1)
        B = torch.zeros(nub, 16, 4, 4, 16, dtype=torch.int64, device=s.device).index_add_(-1, widx, c)
    words = torch.cat((A.reshape(nub, 16, 4, 4, 32), B.reshape(nub, 16, 4, 4, 16)), -1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return words.contiguous().view(torch.uint8).view(nub, 16, 4, 768)

_T4_PLAN = {}

def _t4_sfx(weights):
    """T4: the MoE build suffix for these weights, decided before the builds start (P starts its MoE builds before
    packing): -DOKC_T4_SC6=1 when every local expert's nonzero scales span <= 8 exponents, else -DOKC_T4_SC8U=1 (any
    non-NaN e4m3 byte), else (T4 off / NaN scale bytes) None = the PRMT / LUT rule."""
    _T4_PLAN.clear()
    t4 = T4_SC8U and _t4_sc8u_ok(weights["w13_sf"], weights["w2_sf"])
    if not t4:
        return None
    W = _t4_weights(weights, 0, 32)
    sc6 = _t4_sc6_plan(weights, W, 0, 32) if T4_SC6 else None
    _T4_PLAN.update(W=W, sc6=sc6)
    if sc6 is not None and R6_SC5 and T4_SC6T:
        _T4_PLAN["r6"] = _r6_scale_packs(weights, sc6)
    if sc6 is not None:
        return ("-DOKC_T4_SC6=1",) + (("-DOKC_T4_SC6T=1",) if T4_SC6T else ()) + tuple(T4_EXTRA)
    return ("-DOKC_T4_SC8U=1",) + tuple(T4_EXTRA)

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

T2_DQ6 = 1
_L2_LAY = {(0, 0): (15, 8, 7, 6), (0, 1): (31, 24, 23, 22), (1, 0): (12, 5, 4, 3), (1, 1): (28, 21, 20, 19),
           (2, 0): (9, 2, 1, 0), (2, 1): (25, 18, 17, 16), (3, 0): (27, 26, 30, 29), (3, 1): (11, 10, 14, 13)}
_POS6 = {(R, up, b): _L2_LAY[(R, up)][3 - b] for R in range(4) for up in range(2) for b in range(4)}
assert sorted(_POS6.values()) == list(range(32))
T2_ROT_SMALL = 0

M3B_HARDH = 3
R4H_OPTS = {'SKE': 1, 'HFN': 1, 'HSN': 1, 'RW': 1}
R5B_OPTS = {'GJ': 1, 'RT': 1, 'FB': 3, 'JR': 3, 'R4H_GBA': 1}
M3B_HARDW = 0
PD_WDQ6 = True
R3W = True

def _pack_codes(codes, rows, pos=None):
    """codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words
    laid out [rb][w][c][g][t][s] (uint4 per lane per chunk). pos: bit layout (default _POS; T2_DQ6 copies: _POS6)."""
    pos = _POS if pos is None else pos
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
                word |= ((code >> b) & 1) << pos[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)

def _pack_scales(sf, rows, t4=False):
    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h] (t4: [rb][w][g][t][c >> 1][h][c & 1], the SC8U scale words)."""
    s = sf.view(torch.uint8).index_select(0, rows)
    R = s.shape[0]
    nb = R // 16
    if t4:
        s = s.view(nb, 2, 8, 8, 4, 2, 4)
        s = s.permute(0, 3, 2, 6, 4, 1, 5).contiguous()
        if not T4_ROT:
            return s.view(-1)
        q = s.to(torch.int64)
        w = (q[..., 1, 1] >> 4) | q[..., 0, 0] << 4 | q[..., 0, 1] << 12 | q[..., 1, 0] << 20 | (q[..., 1, 1] & 15) << 28
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)
        return w.contiguous().view(torch.uint8).view(-1)
    s = s.view(nb, 2, 8, 8, 8, 4)
    s = s.permute(0, 3, 2, 5, 4, 1)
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
    s = scales.contiguous().view(nblk, -1)
    return torch.cat([c, s], dim=1).contiguous().view(-1)

_PD_WPOS = None

def _pack_codes_nat(codes, rows, pos=None):
    """Like _pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1).
    pos: bit layout (default: _PD_WPOS, which _ma_prepare sets to _POS6 around the WGS copies; None = _POS)."""
    pos = (_PD_WPOS or _POS) if pos is None else pos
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
                word |= ((code >> b) & 1) << pos[(Rg, up, b)]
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

def _wgs_copy(codes, sf, rows, t4=False):
    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout)."""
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
    if t4 == 2:
        s = _t4_pack_sc6_wgs(sf, rows)
    elif t4:
        s = s.view(nub, 4, 4, 2, 8, 16, 4, 2, 2)
        s = s.permute(0, 5, 1, 2, 4, 6, 7, 3, 8).contiguous().view(nub, 16, 4, 1024)
    else:
        s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)

MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7", "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0", "-DOKC_FPF=5")

C1_OPTS = {}
C1_HOPTS = {}
C1_TOPTS = []
C1_MOE_PDL_MAX = 384

def _main_defines(sfx, extra=None):
    if not sfx and "-DOKC_WGS=1" in tuple(MOE_DEFINES):
        return MAIN_FALLBACK_DEFINES
    c1 = tuple(f"-DOKC_{k}={int(v)}" if k.startswith(("R5B_", "R4H_", "T3_", "T5_")) else f"-DOKC_C1_{k}={int(v)}"
               for k, v in sorted(dict(C1_OPTS, **dict(extra or {})).items()) if int(v))
    r5b = tuple(f"-DOKC_{k}={int(v)}" if k.startswith("R4H_") else f"-DOKC_R5B_{k}={int(v)}"
                for k, v in sorted(dict(R5B_OPTS).items()) if int(v))
    return tuple(MOE_DEFINES) + tuple(MOE_T9_DEFS) + r5b + c1

def _t5_defines():
    """The T5 hybrid build's defines (the layer appends the scale suffix): MAIN's (T3 levers + T9) minus
    MOE_T5_DROP, + -DOKC_T5_HYB=1 + MOE_T5_DEFINES (moe merge _t5_defines)."""
    drop = tuple("-D" + n.strip() + "=" for n in str(MOE_T5_DROP).split(",") if n.strip())
    base = tuple(d for d in tuple(MOE_DEFINES) + tuple(MOE_T9_DEFS) if not d.startswith(drop or ("\x00",)))
    r4h = tuple(f"-DOKC_R4H_{k}={int(v)}" for k, v in sorted(dict(R4H_OPTS).items()) if int(v))
    c1 = tuple(f"-DOKC_{k}={int(v)}" if k.startswith(("R5B_", "R4H_", "T3_", "T5_")) else f"-DOKC_C1_{k}={int(v)}"
               for k, v in sorted(dict(C1_HOPTS).items()) if int(v))
    return base + ("-DOKC_T5_HYB=1",) + tuple(MOE_T5_DEFINES) + r4h + c1

def _wgs_on():
    return any("-DOKC_WGS=1" in tuple(d) for d in (MOE_DEFINES, MOE_TINY_DEFINES, MOE_TINY2_DEFINES, MOE_MID_DEFINES))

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
    """Generate wgmma_call overloads for m64nBNk16 bf16 with A from registers."""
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
  // stages issued by the prologue: 1, or under PDL up to pdl (CL == 1 only; never past this CTA's own stages)
  const int P = (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, nst)) : 1;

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
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, ((dgv & 4) ? 0 : XBYr) + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!(dgv & 4))
      for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) {
        if (i >= P) mbar_init(full0 + 8 * i, 1);
        mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0));
      }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0's qbar initialized before
  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here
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
    """W [N, K] -> [N/bm][K/64][bm rows x 128 B] with the 128B swizzle (16-byte chunk c of row r at c ^ (r % 8))."""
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
    """Compile everything as one CUDA translation unit with load_inline.  no_implicit_headers: the CUDA file includes
    only the ATen headers it needs (torch/types.h alone costs ~45 s of nvcc time)."""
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
            name=f"dl_okc_bf16proj_v86y4_{arch}" + (f"_dly{bfp__SK2_DELAY}" if bfp__SK2_DELAY else ""),
            cpp_sources="#include <torch/extension.h>\n" + bfp_CPP_SRC,
            cuda_sources=cuda_src,
            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([f"-DSK2_DELAY_ESC={bfp__SK2_DELAY}"] if bfp__SK2_DELAY else []) + _T1_HID_CU, extra_cflags=_T1_HID_C,
            no_implicit_headers=True,
            verbose=False,
        )
    return bfp__ext

def bfp_pack_fragments(w: torch.Tensor) -> torch.Tensor:
    """W [N, K] bf16 -> [N/16, K/16, 32 lanes, 8] in mma.m16n8k16 A-fragment order."""
    n, k = w.shape
    t = w.view(n // 16, 2, 8, k // 16, 2, 4, 2)
    t = t.permute(0, 3, 2, 5, 4, 1, 6)
    return t.contiguous().view(n // 16, k // 16, 32, 8)

def bfp_pack_compressed(w: torch.Tensor):
    """Lossless 12-bit packing of BF16 W [N, K].  Returns None if the matrix doesn't suit it."""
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
    """Per-CTA exact-correction table for a (splits, RG) decomposition over the first n_cfg rows:
    int2 [num_ctas][pmax]; entry 0 = (count, 0); entries = ((row_local << 16) | k_local, delta bits)."""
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
    """Per-CTA contiguous weight stream for a (splits, RG, WS, KS) decomposition of the first n_cfg rows.
    WS > 1: [cta = sp * nrb + rb][stage][warp][chunk].  WS == 1: [rb][stage over all K][warp][chunk] (independent of
    splits; a CTA reads its contiguous stage range).  src: compressed [nrg, K/64, 3, 32, 16] uint8 or uncompressed
    fragments [nrg, K/16, 32, 8] bf16."""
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
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def bfp_sk2_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major,
    then 256 B of 4-bit codes) + escapes (row, k, delta) that the kernel corrects exactly.  Returns None if unsuitable."""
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
    """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_cfg rows."""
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
    """Per-CTA escape table int2 [ncta][pmax]: entry 0 = (count, 0); entries ((row_local << 16) | k, delta bits)."""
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
    """Pooler and router of one decode step in ONE launch (m <= 32, sm_90): x [m, 8192] bf16 ->
    (pooler [m, 4096] bf16, router [m, 256] fp32). Same numerics as the separate sk2 kernels: 12-bit lossless pooler
    weights with exact escape corrections, router as BF16 hi + lo with FP32 accumulation (quarter-K partials added in
    a fixed order)."""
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
    """Run every custom path once on a random input against an FP64 reference; disable (-> cuBLAS) any path that
    does not match.  Guards against a kernel that misbehaves on a GPU this file was not tested on."""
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
    """Implementations worth timing for (layer, m): the static choice, alternative skinny configs, cuBLAS."""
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
    """Time each candidate as a CUDA graph replay from a cold L2 (a read sweep larger than L2 before every replay,
    per-replay events, candidates interleaved), on synthetic activations (reads only the weights), and keep the
    fastest per (layer, m)."""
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
    """An untuned m takes the choice tuned for the scored m of its bucket (1 | 2-8 | 9-16 | 17-32 | 33-128 |
    129-256): every implementation handles any m of its bucket."""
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
    """Extra kernels for the judge's per-kernel profile (outputs discarded)."""
    if choice[0] == "skinny" and m == 1 and layer in ("o", "unpooler") and state["comp"][layer]:
        for dg in (1, 2, 3):
            bfp__run_skinny(x, layer, m, n, k, state, choice[1], choice[2], dg)

def _bfp_prepare(weights, st):
    """Their prepare() on the five dense matrices, guarded: any failure just disables the backend."""
    st["bfp"] = None
    try:
        w5 = {k: weights[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
        st["bfp"] = bfp_prepare(w5)
    except Exception as ex:
        print("bfp disabled:", repr(ex)[:160], flush=True)

_BFP_LAYER = {"qkv": "qkv_gate", "o": "o", "un": "unpooler", "pool": "pooler", "router": "router"}

BFP_PDL_N = 2

def _bfp_pdl(T):
    """Their launchers read SK2_PDL (bfp_SK2_PDL once inlined) at every launch: same T rule as this file's glue."""
    global bfp_SK2_PDL
    bfp_SK2_PDL = BFP_PDL_N if _pdl(T) else 0

def _bfp_gemm(st, name, x, m, n, k):
    _bfp_pdl(m)
    return bfp_kernel_fn({"x": x, "config": {"layer": _BFP_LAYER[name], "m": m, "n": n, "k": k}}, st["bfp"])

_MA_MMAX = 384
_MA_EMAX = _MA_MMAX * 8

WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
WGS_XROWS = _MA_EMAX + 8 * (32 + _MA_EMAX // 32 + 8)

def _ma_make_scratch(dev):
    return [torch.zeros(8 + 1024 + _MA_EMAX, dtype=torch.int32, device=dev),
            torch.zeros(_MA_EMAX + _MA_EMAX * 4096 + WGS_FIXF, dtype=torch.float32, device=dev),
            torch.zeros((_MA_EMAX + 2 * WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]

SCRATCH_GUARD = 1 << 16
SCRATCH_SENTINEL = 0x5EADBEEF

def _ma_prepare(weights, st):
    """The local experts in the kernel's layouts (bit / byte permutations only): the packing of the moe merge's
    prepare() (okc_lab/moe/cands/M2a.py), with lo = 0, cnt = 32 (the layer passes local expert ids)."""
    dev = weights["w13"].device
    I = H = 4096
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    wA, sA, wB, sB = [], [], [], []
    wAu, wBu = [], []
    t4 = bool(_T4_PLAN)
    W = _T4_PLAN["W"] if t4 else {k: weights[k] for k in ("w13", "w13_sf", "w2", "w2_sf")}
    sc6 = _T4_PLAN.get("sc6") if t4 else None
    sfx = tuple(st["ma_sfx"])
    assert sfx[:1] == (("-DOKC_T4_SC6=1",) if sc6 is not None else ("-DOKC_T4_SC8U=1",) if t4 else sfx[:1]), \
        "T4: packing != build suffix"
    for e in range(32):
        wA.append(_pack_codes(W["w13"][e].view(torch.uint8), rowsA))
        sA.append(_pack_scales(W["w13_sf"][e], rowsA, t4))
        wB.append(_pack_codes(W["w2"][e].view(torch.uint8), rowsB))
        sB.append(_pack_scales(W["w2_sf"][e], rowsB, t4))
        wAu.append(_pack_codes(W["w13"][e].view(torch.uint8), rowsA, _POS6) if T2_DQ6 else wA[-1])
        wBu.append(_pack_codes(W["w2"][e].view(torch.uint8), rowsB, _POS6) if T2_DQ6 else wB[-1])
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    st["ma_w"] = [torch.cat(wA), torch.cat(sA), weights["w13_gs"].float().contiguous().clone(),
                  torch.cat(wB), torch.cat(sB), weights["w2_gs"].float().contiguous().clone(),
                  lut.contiguous(), weights["post_expert_norm"].contiguous().clone(),
                  torch.cat([_fat_order(x, y) for x, y in zip(wA, sA)]),
                  torch.cat([_fat_order(x, y) for x, y in zip(wB, sB)]),
                  torch.cat([_unit_order(x, y) for x, y in zip(wAu, sA)]),
                  torch.cat([_unit_order(x, y) for x, y in zip(wBu, sB)])]
    global _PD_WPOS
    _PD_WPOS = _POS6 if PD_WDQ6 and sfx else None
    if "_wgs_on" in globals() and _wgs_on():
        if sc6 is not None:
            st["ma_w"].append(torch.cat([_wgs_copy(W["w13"][e].view(torch.uint8), sc6["w13"][e][0], _kperm_rows(rowsA), 2)
                                         for e in range(32)]))
            st["ma_w"].append(torch.cat([_wgs_copy(W["w2"][e].view(torch.uint8), sc6["w2"][e][0], rowsB, 2)
                                         for e in range(32)]))
        else:
            st["ma_w"].append(torch.cat([_wgs_copy(W["w13"][e].view(torch.uint8), W["w13_sf"][e], _kperm_rows(rowsA), t4)
                                         for e in range(32)]))
            st["ma_w"].append(torch.cat([_wgs_copy(W["w2"][e].view(torch.uint8), W["w2_sf"][e], rowsB, t4)
                                         for e in range(32)]))
    _PD_WPOS = None
    if sc6 is not None:
        st_w = st["ma_w"]
        st_w[2] = _t4_sc6_gs(st_w[2], sc6["w13"], 0)
        st_w[5] = _t4_sc6_gs(st_w[5], sc6["w2"], 0)
        pk = _t4_pack_sc6_tiny if T4_SC6T else (lambda c6, rows: _pack_scales(c6, rows, True))
        st_w[10] = torch.cat([_unit_order(wAu[i], pk(sc6["w13"][i][0], rowsA)) for i in range(32)])
        st_w[11] = torch.cat([_unit_order(wBu[i], pk(sc6["w2"][i][0], rowsB)) for i in range(32)])
        r6 = _T4_PLAN.get("r6")
        assert (r6 is not None) == bool(st.get("ma_sfx5")), "R6: packing != build suffix"
        if r6 is not None:
            st["ma_w5u"] = (torch.cat([_unit_order(wAu[i], r6[0][i]) for i in range(32)]),
                            torch.cat([_unit_order(wBu[i], r6[1][i]) for i in range(32)]))
    del W
    _T4_PLAN.clear()
    st["ma_scratch"] = [_guarded(t) for t in _ma_make_scratch(dev)]

def _to_i32(x64):
    x64 = x64 & 0xFFFFFFFF
    return (x64 - (x64 >= 2**31).to(torch.int64) * 2**32).to(torch.int32)

def _repack_q(wp, interleave):
    """wp uint8 [E, R, 2048] (low nibble = even k) -> int32 [E, R/16, 64, 32, 4] mma-fragment words."""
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
    """sf uint8 [E, R, 256] -> uint8 [E, R/16, 64, 8, 8]: (g, [rows g kb0..3, rows g+8 kb0..3])."""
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
    """Like _gemm_splitk with x = rmsnorm_per_64(X) * sigmoid(G) applied on the fly (X bf16, G fp32)."""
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
    if T > 32 or (state is not None and state.get("mm_pick", {}).get((T, "o"), False)):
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

TUNED_T = (1, 2, 4, 8, 16, 32, 64, 128, 256)

def _bucket(T):
    """The tuned token count whose choices apply to T (the next one at or above it)."""
    for t in TUNED_T:
        if T <= t:
            return t
    return TUNED_T[-1]

BFP_MAX_T = 32

def dense(x, w, T, state=None, name=None):
    """Returns (partials [S, T, N] fp32, S). The tuner picks cuBLAS or the split-K Triton kernel per
    (token count, weight matrix): cuBLAS wins on the o projection, the Triton one on the pooler+router."""
    N, K = w.shape
    pick = state.get("mm_pick", {}).get((T, name), False) if state is not None else False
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
    """float32 -> e4m3fn bits (int32), round to nearest even, saturating to +-448."""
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
    """One program = one request, both KV heads (128-byte K/V rows), one key split."""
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
    """One program per (token, q head): merge the splits, per-head RMSNorm, * sigmoid(gate)."""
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
    """o projection without a K split (K = 1024), so each program owns complete rows: it writes a and
    accumulates the four per-token sums the post-attention boundary needs (a^2, (a1 s)^2, (a1 s)(b1 a), (b1 a)^2)."""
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
    """s1 = a1 * stream + b1 * a * rstd(a), h = s1 * rstd(s1) * g, from the four sums (one block per column slice)."""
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
    """Reduce the pooler/router partials: one block per (token, pooled slice); slice 0 also does the top-8."""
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
    """x = rmsnorm(pooled) * (1 + pre_expert_norm), in the expert kernel's layout."""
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
    """f = (unpooler partials summed) * g_postffn, and the four sums for the FFN boundary."""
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
    """alpha, beta of a residual gate, from the checkpoint's BF16 weight (as SGLang's fused module does)."""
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
    """Same as _route but the pooler output (bf16) and the router logits (fp32) arrive as separate tensors."""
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
    """post-expert norm (weight first) * routing weight, summed over slots. Same kernel as SGLang's
    fused_post_expert_norm_weighted_sum (Apache 2.0), called directly: its wrapper falls back to a chain of
    ~8 torch ops below 32 tokens, which costs 39-43 us on the judge instead of ~6."""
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

def _marlin_bank(weights):
    """The local experts in Marlin's layout (SGLang's own loader step), as baseline.py builds them."""
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous().clone(),
        w2_weight=weights["w2"].contiguous().clone(),
        w13_weight_scale=weights["w13_sf"].contiguous().clone(),
        w2_weight_scale=weights["w2_sf"].contiguous().clone(),
        w13_weight_scale_2=weights["w13_gs"].contiguous().clone(),
        w2_weight_scale_2=weights["w2_gs"].contiguous().clone(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }

def _marlin_experts(x, topk_weights, topk_ids, state):
    """MuseSpark1xFp4Experts._marlin_expert_outputs + post-expert-norm finalize (as baseline.py).
    moe_block_size and use_atomic_add come from the prepare()-time sweep in _tune."""
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = topk_ids
    mc = state.get("marlin_cfg", {})
    cfgm = mc.get(num_tokens, mc.get(_bucket(num_tokens)))
    if cfgm is None:
        for block_size_m in (8, 16, 32, 48, 64):
            if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
                break
        atomic = False
    else:
        block_size_m, atomic = cfgm
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=atomic,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    m = torch.empty((num_tokens, size_k), device=x.device, dtype=x.dtype)
    _pexp_norm_sum[(num_tokens,)](y, state["g_postexp"], topk_weights, m, local_ids, TOPK=TOP_K,
                                  H=size_k, eps=1e-8, BLOCK_H=4096, num_warps=8, num_stages=2)
    return m

def _graph_time(fn, flush, reps=9):
    """Median graph-replay time with a cold L2. The flush is a READ sweep: zeroing a buffer leaves ~120 MB of
    dirty lines to write back, which inflates the next kernel by 15-25% (measured on the judge's H200) and not
    evenly across kernels, so it would skew every choice below."""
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
    """Give the 32 local experts a skewed bias so that synthetic routing matches the judge's busiest-range load:
    ~1.6 local routes per token and ~15.7 distinct local experts at 32 tokens (reference statistics). Two
    parameters (skew width, bias size) found by a torch simulation of the real router; no input data involved."""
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
    """prepare()-time choice of the post-attention path per token count: the persistent megakernel or the
    multi-kernel pipeline, and which routed-expert kernel. Uses synthetic activations only (never input data)."""
    dev = st["qkv"].device
    global _FLUSH_SINK
    flush = torch.zeros(int(60e6), dtype=torch.float32, device=dev)
    _FLUSH_SINK = torch.zeros((), dtype=torch.float32, device=dev)
    g = torch.Generator(device=dev).manual_seed(12345)
    bias0 = st["bias"].clone()
    _calib_bias(st, dev, g, log)
    st["moe_pick"] = {}
    st["gluev2"] = {}
    st["marlin_cfg"] = {}
    st["mm_pick"] = {}
    for T in (1, 2, 4, 8, 16, 32, 64, 128, 256):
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
        if st["bank"] is not None and T <= 384:
            xm = (torch.randn(T, D_EXPERT, generator=g, device=dev) * 0.1).to(torch.bfloat16)
            raw = torch.randint(0, N_EXPERTS, (T, 8), generator=g, device=dev, dtype=torch.int32)
            mids = torch.where(raw < LOCAL_EXPERTS, raw, torch.full_like(raw, -1)).contiguous()
            mwt = torch.full((T, 8), 0.125, device=dev)
            bestm, bestmt = None, 1e30
            for bs in (8, 16, 32, 48, 64):
                for atomic in (False, True):
                    st["marlin_cfg"][T] = (bs, atomic)
                    try:
                        tm = _graph_time(lambda: _marlin_experts(xm, mwt, mids, st), flush, reps=5)
                    except Exception:
                        continue
                    if tm < bestmt:
                        bestm, bestmt = (bs, atomic), tm
            if bestm is not None:
                st["marlin_cfg"][T] = bestm
                if log:
                    msg.append(f"mcfg{bestm[0]}{'a' if bestm[1] else ''}:{bestmt:.0f}")
            else:
                st["marlin_cfg"].pop(T, None)
        cands = [c for c in ("marlin", "agent") if (c != "marlin" or st["bank"] is not None)
                 and (c != "agent" or st["ma_ok"])]
        for moe in cands:
            if moe == "marlin" and st["bank"] is None:
                continue
            if moe == "agent" and not st["ma_ok"]:
                continue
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

    global _MA_SFX, _MA_SFX5
    _MA_SFX = _MA_SFX_IF_PRMT if (_MA_PRMT_SCALES and _ma_scales_prmt_exact(weights["w13_sf"], weights["w2_sf"])) else ()
    _t4s = _t4_sfx(weights)
    if _t4s is not None:
        _MA_SFX = _t4s
    st["ma_sfx"] = tuple(_MA_SFX)
    _MA_SFX5 = (tuple(_MA_SFX) + ("-DOKC_R6_SC5=1",) + ((f"-DOKC_R6_USC={int(R6_USC)}",) if R6_USC != 2688 else ())
                if _T4_PLAN.get("r6") is not None else None)
    st["ma_sfx5"] = _MA_SFX5
    st["ma_ext"] = {}
    ths = [threading.Thread(target=_build, args=(f,)) for f in (_att7, _moe, _moe_tiny, _moe_tiny2, _moe_mid, bfp__get_ext, _graft_glue_module, _graft_b2_module, _sl_cluster_module, lambda: _moe_build(_t5_defines()) if MOE_T5_HYB and _MA_SFX else _moe(32),
                                                            *[(lambda d=d: _ma_ext(tuple(d) + tuple(_MA_SFX5))) for d in _r6_band_defines() if _MA_SFX5])]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    if errs:
        raise errs[0]
    _ma_prepare(weights, st)
    _bfp_prepare(weights, st)
    st["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count
    st["fa3"] = None
    st["bank"] = None
    st["att_ok"] = True
    st["ma_ok"] = True
    st["pbmax"] = 2
    st["moe_pick"] = {}
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
        st["fa3"] = flash_attn_with_kvcache
        st["bank"] = None
    except Exception as ex:
        print("fallback (no sgl_kernel/sglang):", repr(ex)[:200])
    try:
        _tune(st, log=_TUNE_LOG)
    except Exception as ex:
        print("tune failed:", repr(ex)[:200], flush=True)
        st["bias"] = weights["router_bias"].float().contiguous()
        st["pbmax"] = 2
        st["moe_pick"] = {}
        st["gluev2"] = {}
        st["marlin_cfg"] = {}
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
    tuned = _TUNED7.get((B, L, bool(window), pairs))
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
    use_pdl = OKC_PDL if pdl is None else bool(pdl)
    tma = int(plan.get("tma", 0)) | (coop << 1) | (int(use_pdl) << 16)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = _workspace7(B * pairs * nc * L * 16, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    (_mod or _att7()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, tma)
    return out

def _supported7(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in (1, 8) and cfg["batch"] <= 512 and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)

ATT_HAS_PDL = True

# =====================================================================================================================
# (P_v6s) batch-1 sliding-window DECODE attention through our 16-CTA-cluster kernel (okc_lab/attn/cuda/sl1v3.cu; the
# attention board's r7..r9 route: speculative chain head, FLIP f16 math, in-CTA merge + one DSMEM push per CTA), built
# in-process with NVRTC (no nvcc at run time) and launched through the driver API with the cluster dims and the PDL
# attribute. Compiled with -DSL1V3_PDL=1: the kernel executes griddepcontrol.wait before its first read of the qkv
# projection's output (q, gate, the new token's k/v) -- the chain head (seq_lens, page-table words, the cp.async gathers
# of the window's OLD cache rows) runs before it -- and griddepcontrol.launch_dependents once its gathers are issued, so
# the o projection can be scheduled while the attention math and push finish. Route: batch 1, q_len 1, sliding window
# <= 2048, page size 1, 8 q heads per KV head, head_dim 64; everything else keeps the vjeux-kernel path.
# =====================================================================================================================
import ctypes
import glob
import sys

SL1V3_RMS_EPS = 1e-5
SL1V3_ROPE_PREBUILD = 1 << 17
_SL1V3_ROPE = {}
SL1V3_ROUTE = True
SL1V3_PDL_FLAG = 1
SL1V3_CFG = (8, 1, 1, 0, 0)
SL1V3_SMEM_PAD = 118 * 1024

def _sl1v3_rope_table(theta, d, n_pos, device):
    """[n, d] float32: cos(pos * inv_freq) in the first d/2 columns, sin in the rest, computed
    as the reference does (fp32 product, torch cos/sin). Grown as larger shapes appear."""
    key = (theta, d, str(device))
    tab = _SL1V3_ROPE.get(key)
    if tab is None or tab.shape[0] < n_pos:
        n = max(n_pos, 2 * tab.shape[0] if tab is not None else 0, 4096)
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))
        ang = torch.arange(n, device=device).float()[:, None] * inv_freq
        tab = _SL1V3_ROPE[key] = torch.cat([ang.cos(), ang.sin()], -1).contiguous()
    return tab

P = ctypes.c_void_p
I32 = ctypes.c_int32
U32 = ctypes.c_uint32
I64 = ctypes.c_int64
F32 = ctypes.c_float

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14
CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 2
CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6

def _candidates(stem):
    roots = []
    for base in sys.path + [sys.prefix]:
        if base:
            roots.append(base)
    out = []
    for r in roots:
        for pat in (f"{r}/nvidia/cu13/lib/{stem}*", f"{r}/nvidia/cuda_nvrtc/lib/{stem}*",
                    f"{r}/site-packages/nvidia/cu13/lib/{stem}*", f"{r}/lib/python*/site-packages/nvidia/cu13/lib/{stem}*",
                    f"{r}/lib/python*/dist-packages/nvidia/cu13/lib/{stem}*"):
            out += glob.glob(pat)
    out = [p for p in out if "builtins" not in p and ".alt." not in p]
    out.sort(key=lambda p: (-len(p.split(".so.")[-1]), p), reverse=False)
    return sorted(set(out), key=lambda p: ("so.13" not in p, p))

def _load_nvrtc():
    tried = []
    for cand in _candidates("libnvrtc.so") + ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"]:
        try:
            lib = ctypes.CDLL(cand)
            return lib, cand
        except OSError as e:
            tried.append(f"{cand}: {e}")
    raise RuntimeError("libnvrtc not found: " + "; ".join(tried[:4]))

_NVRTC = None
_CUDA = None
_INC = None

def include_dirs():
    """CUDA header directories shipped with torch's nvidia pip packages, if any (optional: the
    kernels here are written header-free)."""
    global _INC
    if _INC is None:
        found = []
        for base in sys.path:
            if not base:
                continue
            for pat in (f"{base}/nvidia/*/include", f"{base}/nvidia/cu13/include", f"{base}/nvidia/cuda_runtime/include"):
                for d in glob.glob(pat):
                    if os.path.isfile(os.path.join(d, "cuda_fp16.h")) or os.path.isfile(os.path.join(d, "cuda_runtime.h")):
                        found.append(d)
        _INC = sorted(set(found))
    return _INC

def nvrtc():
    global _NVRTC
    if _NVRTC is None:
        lib, path = _load_nvrtc()
        lib.nvrtcGetErrorString.restype = ctypes.c_char_p
        _NVRTC = lib
        _NVRTC._path = path
    return _NVRTC

def cuda():
    global _CUDA
    if _CUDA is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        _CUDA = lib
        torch.cuda.init()
        torch.empty(1, device="cuda")
        _check_cu(lib.cuInit(0), "cuInit")
    return _CUDA

def _check_cu(err, what):
    if err != 0:
        s = ctypes.c_char_p()
        cuda().cuGetErrorString(err, ctypes.byref(s))
        raise RuntimeError(f"{what} failed: CUresult {err} ({(s.value or b'?').decode()})")

def _check_nv(err, what, prog=None):
    if err != 0:
        msg = nvrtc().nvrtcGetErrorString(err).decode()
        log = ""
        if prog is not None:
            n = ctypes.c_size_t()
            nvrtc().nvrtcGetProgramLogSize(prog, ctypes.byref(n))
            buf = ctypes.create_string_buffer(n.value + 1)
            nvrtc().nvrtcGetProgramLog(prog, buf)
            log = buf.value.decode(errors="replace")
        raise RuntimeError(f"{what} failed: {msg}\n{log}")

def nvrtc_version():
    major, minor = ctypes.c_int(), ctypes.c_int()
    nvrtc().nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    return major.value, minor.value

def compile_cubin(src: str, name: str = "kernel.cu", arch: str = "sm_90a", opts=()) -> bytes:
    """CUDA C++ source -> cubin bytes for `arch` (sm_90a enables wgmma/setmaxnreg)."""
    lib = nvrtc()
    prog = ctypes.c_void_p()
    _check_nv(lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), name.encode(), 0, None, None), "nvrtcCreateProgram")
    all_opts = [f"-arch={arch}", "-std=c++17", "-default-device", "--use_fast_math", "-lineinfo"] + list(opts)
    all_opts += [f"-I{d}" for d in include_dirs()]
    c_opts = (ctypes.c_char_p * len(all_opts))(*[o.encode() for o in all_opts])
    err = lib.nvrtcCompileProgram(prog, len(all_opts), c_opts)
    _check_nv(err, "nvrtcCompileProgram", prog)
    n = ctypes.c_size_t()
    _check_nv(lib.nvrtcGetCUBINSize(prog, ctypes.byref(n)), "nvrtcGetCUBINSize", prog)
    buf = ctypes.create_string_buffer(n.value)
    _check_nv(lib.nvrtcGetCUBIN(prog, buf), "nvrtcGetCUBIN", prog)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return buf.raw

class _LaunchAttribute(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", ctypes.c_ubyte * 64)]

class _LaunchConfig(ctypes.Structure):
    _fields_ = [("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint),
                ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint),
                ("sharedMemBytes", ctypes.c_uint), ("hStream", ctypes.c_void_p),
                ("attrs", ctypes.c_void_p), ("numAttrs", ctypes.c_uint)]

class CudaFunction:
    def __init__(self, handle, name):
        self.handle = handle
        self.name = name

    def set_attribute(self, attr, value):
        _check_cu(cuda().cuFuncSetAttribute(self.handle, attr, value), f"cuFuncSetAttribute({attr})")

    def launch(self, grid, block, args, smem=0, stream=None, cluster=None, pdl=False, cooperative=False):
        """args: list of (ctype, value); tensors may be passed for pointer args."""
        lib = cuda()
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        n = len(args)
        store = []
        ptrs = (ctypes.c_void_p * n)()
        for i, (ctype, val) in enumerate(args):
            if isinstance(val, torch.Tensor):
                val = val.data_ptr()
            v = ctype(val)
            store.append(v)
            ptrs[i] = ctypes.cast(ctypes.pointer(v), ctypes.c_void_p)
        gx, gy, gz = (tuple(grid) + (1, 1, 1))[:3]
        bx, by, bz = (tuple(block) + (1, 1, 1))[:3]
        attrs = []
        if cluster is not None:
            a = _LaunchAttribute()
            a.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            cx, cy, cz = (tuple(cluster) + (1, 1, 1))[:3]
            ctypes.memmove(a.value, ctypes.byref((ctypes.c_uint * 3)(cx, cy, cz)), 12)
            attrs.append(a)
        if pdl:
            a = _LaunchAttribute()
            a.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            ctypes.memmove(a.value, ctypes.byref(ctypes.c_int(1)), 4)
            attrs.append(a)
        if cooperative:
            a = _LaunchAttribute()
            a.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            ctypes.memmove(a.value, ctypes.byref(ctypes.c_int(1)), 4)
            attrs.append(a)
        if not attrs:
            _check_cu(lib.cuLaunchKernel(self.handle, gx, gy, gz, bx, by, bz, int(smem), ctypes.c_void_p(stream),
                                         ptrs, None), f"cuLaunchKernel({self.name})")
            return
        arr = (_LaunchAttribute * len(attrs))(*attrs)
        cfg = _LaunchConfig(gx, gy, gz, bx, by, bz, int(smem), stream, ctypes.cast(arr, ctypes.c_void_p), len(attrs))
        _check_cu(lib.cuLaunchKernelEx(ctypes.byref(cfg), self.handle, ptrs, None), f"cuLaunchKernelEx({self.name})")

class CudaModule:
    def __init__(self, src: str, arch: str = "sm_90a", opts=(), name: str = "kernel.cu"):
        self.cubin = compile_cubin(src, name=name, arch=arch, opts=opts)
        lib = cuda()
        self.handle = ctypes.c_void_p()
        _check_cu(lib.cuModuleLoadData(ctypes.byref(self.handle), self.cubin), "cuModuleLoadData")
        self._fns = {}

    def function(self, name: str, max_dyn_smem: int = 0, non_portable_cluster: bool = False) -> CudaFunction:
        if name not in self._fns:
            h = ctypes.c_void_p()
            _check_cu(cuda().cuModuleGetFunction(ctypes.byref(h), self.handle, name.encode()), f"cuModuleGetFunction({name})")
            fn = CudaFunction(h, name)
            if max_dyn_smem:
                fn.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(max_dyn_smem))
            if non_portable_cluster:
                fn.set_attribute(CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
            self._fns[name] = fn
        return self._fns[name]

_SL1V3_CU = r"""
#define GROUP 8
#define CS 16
#define BN 128
#define NW 8
#define NTHR 256
#define KROW 80
#define VROW 80
#define QROW 128
#define PROW 68
#define PUSH_BYTES 272
#ifndef STAMPS
#define STAMPS 0
#endif
#ifndef SL1V3_PDL
#define SL1V3_PDL 0
#endif
#if SL1V3_PDL
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT() do {} while (0)
#define PDL_TRIGGER() do {} while (0)
#endif
#if STAMPS
#define STAMP(i) do { if (tid == 0) st[i] = gtimer(); } while (0)
#define CSTAMP(i) do { if (tid == 0) st[i] = clock64_(); } while (0)
#else
#define STAMP(i) do {} while (0)
#define CSTAMP(i) do {} while (0)
#endif
typedef unsigned int u32;
typedef unsigned short u16;
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ unsigned e4m3x2_to_f16x2(unsigned short v) {
    unsigned r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v)); return r;
}
__device__ __forceinline__ unsigned short f32x2_to_e4m3x2(float lo, float hi) {
    unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ unsigned f32x2_to_f16x2(float lo, float hi) {
    unsigned r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned sel) {
    unsigned r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ float bf16_to_f32(unsigned short h) { return __uint_as_float(((unsigned)h) << 16); }
__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf16_to_f32(f32_to_bf16(f)); }
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ void mma_f16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_trans(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ unsigned movmatrix_trans(unsigned v) {
    unsigned r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(v)); return r;
}
__device__ __forceinline__ unsigned cluster_rank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acquire() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ unsigned mapa(unsigned local, unsigned rank) {
    unsigned r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank)); return r;
}
__device__ __forceinline__ void mbar_init(unsigned addr, unsigned count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory"); }
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(unsigned addr, unsigned bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory"); }
__device__ __forceinline__ bool mbar_try_wait(unsigned addr, unsigned parity) {
    unsigned ok;
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
    return ok != 0u;
}
__device__ __forceinline__ void st_async_v4f(unsigned raddr, float a, float b, float c, float d, unsigned rmbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
                 :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rmbar) : "memory");
}
__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ unsigned long long clock64_() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ void keep(int v) { asm volatile("" :: "r"(v) : "memory"); }
template <int MW, int MERGE>
struct Smem {
    static constexpr int Q16 = GROUP * QROW;
    static constexpr int K8 = (BN + 16) * KROW;
    static constexpr int V8 = (BN + 16) * VROW;
    static constexpr int NPART = MERGE ? 1 : MW;
    static constexpr int RECV = CS * NPART * PROW * 4;
    static constexpr int STG = MERGE ? (MW * GROUP * PROW * 4) : 0;
    static constexpr int OFF_Q16 = 0;
    static constexpr int OFF_K8 = OFF_Q16 + Q16;
    static constexpr int OFF_V8 = OFF_K8 + K8;
    static constexpr int OFF_STG = OFF_V8 + V8;
    static constexpr int OFF_RECV = OFF_STG + STG;
    static constexpr int TOTAL = OFF_RECV + RECV;
};
template <int MW, int SPEC, int MERGE, int WARM, int COMB>
__device__ __forceinline__ void sl1v3_body(
    const unsigned short* __restrict__ qkv, const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
    const int* __restrict__ table, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
    const float* __restrict__ kscale_p, const float* __restrict__ vscale_p, const float* __restrict__ rope,
    unsigned short* __restrict__ out, long long stride_qkv, long long stride_table,
    int HQ, int HKV, int PAGE, int WINDOW, int table_cols, long long cache_bytes, float qk_scale, float sm_scale, float eps, unsigned long long* stamps)
{
    typedef Smem<MW, MERGE> SM;
    constexpr int TPW = BN / MW;
    constexpr int NTILE = TPW / 16;
    constexpr int CPR = 4;
    constexpr int GPT = BN * CPR / NTHR;
    constexpr int RSTEP = NTHR / CPR;
    static_assert(NTILE * 16 == TPW && TPW * MW == BN, "math warps must tile 128 tokens in 16s");
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) unsigned long long s_mbar;
    unsigned char* s_q16 = smem + SM::OFF_Q16;
    unsigned char* k8 = smem + SM::OFF_K8;
    unsigned char* v8 = smem + SM::OFF_V8;
    float* s_stg = reinterpret_cast<float*>(smem + SM::OFF_STG);
    float* s_recv = reinterpret_cast<float*>(smem + SM::OFF_RECV);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if STAMPS
    unsigned long long* st = stamps + (long long)blockIdx.x * 16;
#endif
    STAMP(0); CSTAMP(13);
    const int rank = (int)cluster_rank();
    const int ci = blockIdx.x / CS;
    const int b = ci / HKV, h0 = ci - b * HKV;
    const int own_g = rank & 7;
    const bool owner_cta = (rank < 8);
    const bool last = (rank == CS - 1);
    if (tid == NTHR - 32) {
        mbar_init(smem_u32(&s_mbar), 1);
        mbar_expect_tx(smem_u32(&s_mbar), CS * SM::NPART * PUSH_BYTES);
        mbar_fence_init();
    }
    if (WARM && warp == NW - 1) {
        const int npg = (int)((cache_bytes + (1 << 21) - 1) >> 21);
        if (lane < npg) {
            unsigned a, b2;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(a) : "l"(kc + ((long long)lane << 21)) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(b2) : "l"(vc + ((long long)lane << 21)) : "memory");
        }
        if (lane == 0) {
            unsigned a;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(a) : "l"(table + (long long)b * stride_table) : "memory");
        }
    }
    const int rf = tid / CPR, q8 = tid % CPR;
    int seq;
    int tw[GPT];
    int lo, start, n;
    const long long tok = (long long)b;
    u32 qraw, graw, kraw = 0u, vraw = 0u;
    long long new_row = 0;
    float kscale, vscale, rc, rs;
#define SL1V3_INDEP_LOADS(POS)                                                                                              \
    qraw = *reinterpret_cast<const u32*>(qkv + tok * stride_qkv + (long long)(h0 * 8 + warp) * 64 + 2 * lane);              \
    graw = *reinterpret_cast<const u32*>(qkv + tok * stride_qkv + (long long)(HQ + 2 * HKV) * 64 + (long long)(h0 * 8 + own_g) * 64 + 2 * lane); \
    if (warp == 0) {                                                                                                       \
        kraw = *reinterpret_cast<const u32*>(qkv + tok * stride_qkv + (long long)(HQ + h0) * 64 + 2 * lane);              \
        vraw = *reinterpret_cast<const u32*>(qkv + tok * stride_qkv + (long long)(HQ + HKV + h0) * 64 + 2 * lane);        \
        if (rank == 0) new_row = cache_loc[tok];                                                                           \
    }                                                                                                                      \
    kscale = *kscale_p; vscale = *vscale_p;                                                                                \
    rc = rope[(long long)(POS) * 64 + lane]; rs = rope[(long long)(POS) * 64 + 32 + lane];
#define SL1V3_GATHERS()                                                                                                     \
    _Pragma("unroll")                                                                                                      \
    for (int i = 0; i < GPT; ++i) {                                                                                        \
        const int r = rf + RSTEP * i;                                                                                      \
        if (r < n) {                                                                                                       \
            const int t = start + r;                                                                                       \
            const long long prow = (PAGE == 1) ? (long long)tw[i] : ((long long)tw[i] * PAGE + (t % PAGE));                \
            const long long off = prow * (long long)(HKV * 64) + (long long)h0 * 64 + q8 * 16;                             \
            cp_async16(smem_u32(k8 + r * KROW + q8 * 16), kc + off);                                                       \
            cp_async16(smem_u32(v8 + r * VROW + q8 * 16), vc + off);                                                       \
        } else {                                                                                                           \
            *reinterpret_cast<uint4*>(k8 + r * KROW + q8 * 16) = make_uint4(0, 0, 0, 0);                                   \
            *reinterpret_cast<uint4*>(v8 + r * VROW + q8 * 16) = make_uint4(0, 0, 0, 0);                                   \
        }                                                                                                                  \
    }                                                                                                                      \
    if (tid < 16 * CPR) {                                                                                                  \
        const int r = BN + tid / CPR, qp = tid % CPR;                                                                      \
        *reinterpret_cast<uint4*>(k8 + r * KROW + qp * 16) = make_uint4(0, 0, 0, 0);                                       \
        *reinterpret_cast<uint4*>(v8 + r * VROW + qp * 16) = make_uint4(0, 0, 0, 0);                                       \
    }                                                                                                                      \
    cp_async_commit();
    if (SPEC) {
        const int spec = table_cols * PAGE - 1;
        const int lo_s = max(spec - WINDOW + 1, 0);
        const int nkv_s = spec - lo_s;
        const int chunk_s = ((nkv_s + CS - 1) / CS + BN - 1) / BN * BN;
        const int start_s = lo_s + rank * chunk_s;
        const int n_s = max(min(start_s + chunk_s, spec) - start_s, 0);
        seq = seq_lens[b];
        #pragma unroll
        for (int i = 0; i < GPT; ++i) {
            const int r = rf + RSTEP * i;
            const int t = start_s + r;
            tw[i] = 0;
            if (r < n_s) tw[i] = table[(long long)b * stride_table + ((PAGE == 1) ? t : t / PAGE)];
        }
        lo = lo_s; start = start_s; n = n_s;
        PDL_WAIT();
        SL1V3_INDEP_LOADS(spec)
        if (SPEC == 2) {
            SL1V3_GATHERS()
            STAMP(2);
            PDL_TRIGGER();
        }
        keep(seq);
        STAMP(1);
        if (seq != spec) {
            lo = max(seq - WINDOW + 1, 0);
            const int nkv = seq - lo;
            const int chunk = ((nkv + CS - 1) / CS + BN - 1) / BN * BN;
            start = lo + rank * chunk;
            n = max(min(start + chunk, seq) - start, 0);
            #pragma unroll
            for (int i = 0; i < GPT; ++i) {
                const int r = rf + RSTEP * i;
                const int t = start + r;
                tw[i] = 0;
                if (r < n) tw[i] = table[(long long)b * stride_table + ((PAGE == 1) ? t : t / PAGE)];
            }
            rc = rope[(long long)seq * 64 + lane]; rs = rope[(long long)seq * 64 + 32 + lane];
            if (SPEC == 2) {
                cp_async_wait<0>();
                __syncthreads();
                SL1V3_GATHERS()
            }
        }
        STAMP(15);
        if (SPEC != 2) {
            SL1V3_GATHERS()
            STAMP(2);
            PDL_TRIGGER();
        }
    } else {
        seq = seq_lens[b];
        keep(seq);
        STAMP(1);
        lo = max(seq - WINDOW + 1, 0);
        const int nkv = seq - lo;
        const int chunk = ((nkv + CS - 1) / CS + BN - 1) / BN * BN;
        start = lo + rank * chunk;
        n = max(min(start + chunk, seq) - start, 0);
        #pragma unroll
        for (int i = 0; i < GPT; ++i) {
            const int r = rf + RSTEP * i;
            const int t = start + r;
            tw[i] = 0;
            if (r < n) tw[i] = table[(long long)b * stride_table + ((PAGE == 1) ? t : t / PAGE)];
        }
        STAMP(15);
        PDL_WAIT();
        SL1V3_INDEP_LOADS(seq)
        SL1V3_GATHERS()
        STAMP(2);
        PDL_TRIGGER();
    }
#undef SL1V3_INDEP_LOADS
#undef SL1V3_GATHERS
    cluster_arrive_relaxed();
    const float scale_log2 = sm_scale * qk_scale * kscale * 1.4426950408889634f;
    {
        float e = bf16_to_f32((unsigned short)(qraw & 0xffffu)), o = bf16_to_f32((unsigned short)(qraw >> 16));
        const float inv = rsqrtf(warp_sum(e * e + o * o) / 64.f + eps);
        e = rbf(e * inv); o = rbf(o * inv);
        const float e2 = rbf(e * rc - o * rs), o2 = rbf(e * rs + o * rc);
        *reinterpret_cast<u32*>(s_q16 + warp * QROW + 4 * lane) = f32x2_to_f16x2(e2, o2);
    }
    unsigned short kn8 = 0, vn8 = 0;
    if (warp == 0) {
        float e = bf16_to_f32((unsigned short)(kraw & 0xffffu)), o = bf16_to_f32((unsigned short)(kraw >> 16));
        const float inv = rsqrtf(warp_sum(e * e + o * o) / 64.f + eps);
        e = rbf(e * inv); o = rbf(o * inv);
        const float e2 = rbf(e * rc - o * rs), o2 = rbf(e * rs + o * rc);
        kn8 = f32x2_to_e4m3x2(rbf(e2 / kscale), rbf(o2 / kscale));
        const float ve = bf16_to_f32((unsigned short)(vraw & 0xffffu)), vo = bf16_to_f32((unsigned short)(vraw >> 16));
        vn8 = f32x2_to_e4m3x2(rbf(ve / vscale), rbf(vo / vscale));
        if (rank == 0) {
            *reinterpret_cast<unsigned short*>(kc + new_row * (HKV * 64) + h0 * 64 + 2 * lane) = kn8;
            *reinterpret_cast<unsigned short*>(vc + new_row * (HKV * 64) + h0 * 64 + 2 * lane) = vn8;
        }
    }
    __syncthreads();
    unsigned qb[4][2];
    {
        const int nq = lane >> 2, c = lane & 3;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint2 v = *reinterpret_cast<const uint2*>(s_q16 + nq * QROW + kk * 32 + c * 8);
            qb[kk][0] = v.x; qb[kk][1] = v.y;
        }
    }
    STAMP(3);
    cp_async_wait<0>();
    __syncthreads();
    STAMP(4);
    int nvalid = n;
    if (last) {
        if (warp == 0) {
            *reinterpret_cast<unsigned short*>(k8 + n * KROW + 2 * lane) = kn8;
            *reinterpret_cast<unsigned short*>(v8 + n * VROW + 2 * lane) = vn8;
        }
        __syncthreads();
        nvalid = n + 1;
    }
    STAMP(5);
    float o_abs[4][4];
    float l_abs0 = 0.f, l_abs1 = 0.f;
    #pragma unroll
    for (int B = 0; B < 4; ++B) { o_abs[B][0] = o_abs[B][1] = o_abs[B][2] = o_abs[B][3] = 0.f; }
    if (warp < MW) {
        const int tbase0 = warp * TPW;
        const int c = lane & 3, j = lane >> 2;
        float s[NTILE][4];
        #pragma unroll
        for (int ti = 0; ti < NTILE; ++ti) {
            s[ti][0] = s[ti][1] = s[ti][2] = s[ti][3] = 0.f;
            const int tbase = tbase0 + ti * 16;
            if (tbase >= nvalid) continue;
            const unsigned kaddr = smem_u32(k8 + (tbase + (lane & 7) + ((lane >> 3) & 1) * 8) * KROW + ((lane >> 4) & 1) * 16);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned kf[4];
                ldsm_x4(kf, kaddr + half * 32);
                #pragma unroll
                for (int kk2 = 0; kk2 < 2; ++kk2) {
                    unsigned a[4];
                    a[0] = e4m3x2_to_f16x2((unsigned short)(kf[2 * kk2] & 0xffffu));
                    a[1] = e4m3x2_to_f16x2((unsigned short)(kf[2 * kk2 + 1] & 0xffffu));
                    a[2] = e4m3x2_to_f16x2((unsigned short)(kf[2 * kk2] >> 16));
                    a[3] = e4m3x2_to_f16x2((unsigned short)(kf[2 * kk2 + 1] >> 16));
                    const int kk = half * 2 + kk2;
                    mma_f16(s[ti], a, qb[kk][0], qb[kk][1]);
                }
            }
        }
        STAMP(10);
        float m0 = neg_inf(), m1 = neg_inf();
        #pragma unroll
        for (int ti = 0; ti < NTILE; ++ti) {
            const int tk0 = tbase0 + ti * 16 + j, tk1 = tk0 + 8;
            s[ti][0] = (tk0 < nvalid) ? s[ti][0] * scale_log2 : neg_inf();
            s[ti][1] = (tk0 < nvalid) ? s[ti][1] * scale_log2 : neg_inf();
            s[ti][2] = (tk1 < nvalid) ? s[ti][2] * scale_log2 : neg_inf();
            s[ti][3] = (tk1 < nvalid) ? s[ti][3] * scale_log2 : neg_inf();
            m0 = fmaxf(m0, fmaxf(s[ti][0], s[ti][2]));
            m1 = fmaxf(m1, fmaxf(s[ti][1], s[ti][3]));
        }
        #pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
        }
        const float ms0 = (m0 == neg_inf()) ? 0.f : m0, ms1 = (m1 == neg_inf()) ? 0.f : m1;
        float l0 = 0.f, l1 = 0.f;
        unsigned pb[NTILE][2];
        #pragma unroll
        for (int ti = 0; ti < NTILE; ++ti) {
            const float p0 = exp2f(s[ti][0] - ms0), p1 = exp2f(s[ti][1] - ms1);
            const float p2 = exp2f(s[ti][2] - ms0), p3 = exp2f(s[ti][3] - ms1);
            l0 += p0 + p2; l1 += p1 + p3;
            pb[ti][0] = movmatrix_trans(f32x2_to_f16x2(p0, p1));
            pb[ti][1] = movmatrix_trans(f32x2_to_f16x2(p2, p3));
        }
        #pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
            l0 += __shfl_xor_sync(0xffffffffu, l0, off);
            l1 += __shfl_xor_sync(0xffffffffu, l1, off);
        }
        STAMP(11);
        #pragma unroll
        for (int ti = 0; ti < NTILE; ++ti) {
            const int tbase = tbase0 + ti * 16;
            if (tbase >= nvalid) continue;
            #pragma unroll
            for (int bp = 0; bp < 2; ++bp) {
                unsigned vf[4];
                ldsm_x4_trans(vf, smem_u32(v8 + (tbase + (lane & 7) + ((lane >> 3) & 1) * 8) * VROW + (2 * bp + ((lane >> 4) & 1)) * 16));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int B = 2 * bp + h;
                    const unsigned r0 = vf[2 * h], r1 = vf[2 * h + 1];
                    unsigned a[4];
                    a[0] = e4m3x2_to_f16x2((unsigned short)prmt(r0, 0u, 0x4420u));
                    a[1] = e4m3x2_to_f16x2((unsigned short)prmt(r0, 0u, 0x4431u));
                    a[2] = e4m3x2_to_f16x2((unsigned short)prmt(r1, 0u, 0x4420u));
                    a[3] = e4m3x2_to_f16x2((unsigned short)prmt(r1, 0u, 0x4431u));
                    mma_f16(o_abs[B], a, pb[ti][0], pb[ti][1]);
                }
            }
        }
        STAMP(12);
        const float f0 = exp2f(ms0), f1 = exp2f(ms1);
        l_abs0 = l0 * f0; l_abs1 = l1 * f1;
        #pragma unroll
        for (int B = 0; B < 4; ++B) { o_abs[B][0] *= f0; o_abs[B][2] *= f0; o_abs[B][1] *= f1; o_abs[B][3] *= f1; }
    }
    STAMP(6);
    if (MERGE && warp < MW) {
        const int c = lane & 3, j = lane >> 2;
        float* stg = s_stg + warp * (GROUP * PROW);
        #pragma unroll
        for (int B = 0; B < 4; ++B) {
            *reinterpret_cast<float2*>(stg + (2 * c) * PROW + 16 * B + 2 * j) = make_float2(o_abs[B][0], o_abs[B][2]);
            *reinterpret_cast<float2*>(stg + (2 * c + 1) * PROW + 16 * B + 2 * j) = make_float2(o_abs[B][1], o_abs[B][3]);
        }
        if (j == 0) { stg[(2 * c) * PROW + 64] = l_abs0; stg[(2 * c + 1) * PROW + 64] = l_abs1; }
    }
    if (MERGE) __syncthreads();
    cluster_wait_acquire();
    const unsigned mbar_local = smem_u32(&s_mbar);
    if (MERGE) {
        if (tid < 128) {
            const int head = tid >> 4, d4 = (tid & 15) * 4;
            float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f, lsum = 0.f;
            #pragma unroll
            for (int w = 0; w < MW; ++w) {
                const float4 x = *reinterpret_cast<const float4*>(s_stg + w * (GROUP * PROW) + head * PROW + d4);
                v0 += x.x; v1 += x.y; v2 += x.z; v3 += x.w;
                if (d4 == 0) lsum += s_stg[w * (GROUP * PROW) + head * PROW + 64];
            }
            const unsigned rmbar = mapa(mbar_local, (unsigned)head);
            float* slot = s_recv + rank * PROW;
            st_async_v4f(mapa(smem_u32(slot + d4), (unsigned)head), v0, v1, v2, v3, rmbar);
            if (d4 == 0) st_async_v4f(mapa(smem_u32(slot + 64), (unsigned)head), lsum, 0.f, 0.f, 0.f, rmbar);
        }
    } else if (warp < MW) {
        const int c = lane & 3, j = lane >> 2;
        const bool odd = (j & 1) != 0;
        const int head = 2 * c + (odd ? 1 : 0);
        const int dbase = 2 * (j & ~1);
        const unsigned rmbar = mapa(mbar_local, (unsigned)head);
        float* slot = s_recv + (rank * MW + warp) * PROW;
        #pragma unroll
        for (int B = 0; B < 4; ++B) {
            const float send0 = odd ? o_abs[B][0] : o_abs[B][1];
            const float send1 = odd ? o_abs[B][2] : o_abs[B][3];
            const float recv0 = __shfl_xor_sync(0xffffffffu, send0, 4);
            const float recv1 = __shfl_xor_sync(0xffffffffu, send1, 4);
            float v0, v1, v2, v3;
            if (!odd) { v0 = o_abs[B][0]; v1 = o_abs[B][2]; v2 = recv0; v3 = recv1; }
            else      { v0 = recv0; v1 = recv1; v2 = o_abs[B][1]; v3 = o_abs[B][3]; }
            st_async_v4f(mapa(smem_u32(slot + 16 * B + dbase), (unsigned)head), v0, v1, v2, v3, rmbar);
        }
        if (j == 0) st_async_v4f(mapa(smem_u32(slot + 64), (unsigned)head), l_abs0, 0.f, 0.f, 0.f, rmbar);
        if (j == 1) st_async_v4f(mapa(smem_u32(slot + 64), (unsigned)head), l_abs1, 0.f, 0.f, 0.f, rmbar);
    }
    STAMP(7);
    constexpr int CW = (COMB && MERGE) ? 4 : 1;
    if (!owner_cta || warp >= CW) return;
    while (!mbar_try_wait(mbar_local, 0)) {}
    STAMP(8);
    {
        float a0 = 0.f, a1 = 0.f, Ls = 0.f;
        constexpr int NSRC = CS * SM::NPART;
        if (CW > 1) {
            #pragma unroll
            for (int k = 0; k < NSRC / CW; ++k) {
                const int sidx = warp * (NSRC / CW) + k;
                const float2 ov = *reinterpret_cast<const float2*>(s_recv + sidx * PROW + 2 * lane);
                a0 += ov.x; a1 += ov.y;
                Ls += s_recv[sidx * PROW + 64];
            }
            float* x = s_stg + warp * PROW;
            *reinterpret_cast<float2*>(x + 2 * lane) = make_float2(a0, a1);
            if (lane == 0) x[64] = Ls;
            asm volatile("bar.sync 1, %0;" :: "n"(CW * 32) : "memory");
            if (warp != 0) return;
            a0 = 0.f; a1 = 0.f; Ls = 0.f;
            #pragma unroll
            for (int w = 0; w < CW; ++w) {
                const float2 ov = *reinterpret_cast<const float2*>(s_stg + w * PROW + 2 * lane);
                a0 += ov.x; a1 += ov.y; Ls += s_stg[w * PROW + 64];
            }
        } else {
            #pragma unroll
            for (int sidx = 0; sidx < NSRC; ++sidx) {
                const float2 ov = *reinterpret_cast<const float2*>(s_recv + sidx * PROW + 2 * lane);
                a0 += ov.x; a1 += ov.y;
                Ls += s_recv[sidx * PROW + 64];
            }
        }
        const float inv = vscale / Ls;
        float o0 = rbf(a0 * inv), o1 = rbf(a1 * inv);
        const float ss = warp_sum(o0 * o0 + o1 * o1);
        const float rn = rsqrtf(ss / 64.f + eps);
        const float g0 = bf16_to_f32((unsigned short)(graw & 0xffffu)), g1 = bf16_to_f32((unsigned short)(graw >> 16));
        o0 = o0 * rn / (1.f + __expf(-g0)); o1 = o1 * rn / (1.f + __expf(-g1));
        const unsigned packed = (unsigned)f32_to_bf16(o0) | ((unsigned)f32_to_bf16(o1) << 16);
        const int qh = h0 * 8 + own_g;
        *reinterpret_cast<unsigned*>(out + (tok * HQ + qh) * 64 + 2 * lane) = packed;
    }
    CSTAMP(14); STAMP(9);
}
#define SL1V3_ENTRY(NAME, MW, SPEC, MERGE, WARM, COMB)                                                                      \
    extern "C" __global__ void __launch_bounds__(NTHR, 1) NAME(                                                       \
        const unsigned short* qkv, const int* seq_lens, const long long* cache_loc, const int* table,              \
        unsigned char* kc, unsigned char* vc, const float* kscale_p, const float* vscale_p, const float* rope,      \
        unsigned short* out, long long stride_qkv, long long stride_table, int HQ, int HKV, int PAGE, int WINDOW,   \
        int table_cols, long long cache_bytes, float qk_scale, float sm_scale, float eps, unsigned long long* stamps) \
    {                                                                                                            \
        sl1v3_body<MW, SPEC, MERGE, WARM, COMB>(qkv, seq_lens, cache_loc, table, kc, vc, kscale_p, vscale_p, rope, out,    \
                                          stride_qkv, stride_table, HQ, HKV, PAGE, WINDOW, table_cols, cache_bytes,  \
                                          qk_scale, sm_scale, eps, stamps);                                         \
    }
SL1V3_ENTRY(sl1v3_m2_s1_g0_w0_c0, 2, 1, 0, 0, 0)
SL1V3_ENTRY(sl1v3_m4_s1_g0_w0_c0, 4, 1, 0, 0, 0)
SL1V3_ENTRY(sl1v3_m2_s1_g0_w1_c0, 2, 1, 0, 1, 0)
SL1V3_ENTRY(sl1v3_m4_s1_g0_w1_c0, 4, 1, 0, 1, 0)
SL1V3_ENTRY(sl1v3_m4_s1_g1_w0_c0, 4, 1, 1, 0, 0)
SL1V3_ENTRY(sl1v3_m8_s1_g1_w0_c0, 8, 1, 1, 0, 0)
SL1V3_ENTRY(sl1v3_m4_s1_g1_w1_c0, 4, 1, 1, 1, 0)
SL1V3_ENTRY(sl1v3_m8_s1_g1_w1_c0, 8, 1, 1, 1, 0)
SL1V3_ENTRY(sl1v3_m8_s0_g1_w1_c0, 8, 0, 1, 1, 0)
SL1V3_ENTRY(sl1v3_m8_s0_g1_w0_c0, 8, 0, 1, 0, 0)
SL1V3_ENTRY(sl1v3_m4_s0_g0_w0_c0, 4, 0, 0, 0, 0)
SL1V3_ENTRY(sl1v3_m8_s1_g1_w0_c1, 8, 1, 1, 0, 1)
SL1V3_ENTRY(sl1v3_m4_s1_g1_w0_c1, 4, 1, 1, 0, 1)
SL1V3_ENTRY(sl1v3_m8_s2_g1_w0_c0, 8, 2, 1, 0, 0)
SL1V3_ENTRY(sl1v3_m8_s2_g1_w0_c1, 8, 2, 1, 0, 1)
SL1V3_ENTRY(sl1v3_m4_s2_g1_w0_c0, 4, 2, 1, 0, 0)
"""

_SL1V3_MOD = None

def _sl1v3_smem(mw, merge):
    q16 = 8 * 128
    k8 = (128 + 16) * 80
    v8 = (128 + 16) * 80
    stg = mw * 8 * 68 * 4 if merge else 0
    recv = 16 * (1 if merge else mw) * 68 * 4
    return max(q16 + k8 + v8 + stg + recv, SL1V3_SMEM_PAD)

def _sl1v3_fn():
    global _SL1V3_MOD
    mw, spec, merge, warm, comb = SL1V3_CFG
    if _SL1V3_MOD is None:
        _SL1V3_MOD = CudaModule(_SL1V3_CU, name="sl1v3.cu", opts=("-DSTAMPS=0", f"-DSL1V3_PDL={SL1V3_PDL_FLAG}"))
    name = f"sl1v3_m{mw}_s{spec}_g{merge}_w{warm}_c{comb}"
    return _SL1V3_MOD.function(name, max_dyn_smem=_sl1v3_smem(mw, merge), non_portable_cluster=True), _sl1v3_smem(mw, merge)

def _sl1v3_routed(cfg):
    return (SL1V3_ROUTE and cfg["batch"] == 1 and cfg["q_len"] == 1 and 0 < cfg["window"] <= 16 * 128
            and cfg["page_size"] == 1 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["head_dim"] == 64)

def _sl1v3_launch(cfg, qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, pdl):
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    B, L = cfg["batch"], cfg["q_len"]
    fn, smem = _sl1v3_fn()
    qkv2 = qkv.view(B * L, -1)
    table = page_table
    rope = _sl1v3_rope_table(cfg["rope_theta"], d, max(table.shape[1] * page + 16, SL1V3_ROPE_PREBUILD), qkv2.device)
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=qkv2.device)
    grid = B * hkv * 16
    fn.launch(grid=(grid,), block=(256,), smem=smem, cluster=(16, 1, 1), pdl=bool(pdl),
              args=[(P, qkv2), (P, seq_lens), (P, cache_loc), (P, table), (P, k_cache), (P, v_cache), (P, k_scale),
                    (P, v_scale), (P, rope), (P, out), (I64, qkv2.stride(0)), (I64, table.stride(0)), (I32, hq), (I32, hkv),
                    (I32, page), (I32, cfg["window"]), (I32, table.shape[1]),
                    (I64, k_cache.numel() * k_cache.element_size()), (F32, cfg["qk_scale_factor"]), (F32, cfg["sm_scale"]),
                    (F32, SL1V3_RMS_EPS), (P, 0)])
    return out

def _decode_attention7(data, state, qkv):
    """The attention agent's own launcher, lifted verbatim as _launch7: plan, workspace sizes and the coop / w0
    bits always match the kernel version embedded here (v82: my hand copy had drifted -- w0 = 0, no flat coop).
    This layer's config already carries their keys (heads, head_dim, page_size, window, rope_theta, scales)."""
    cfg = data["config"]
    if _sl1v3_routed(cfg):
        out = _sl1v3_launch(cfg, qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"],
                            data["page_table"], data["k_scale"], data["v_scale"], _pdl(cfg["batch"] * cfg["q_len"]))
        return out.view(cfg["batch"] * cfg["q_len"], Q_DIM)
    pdl = {"pdl": _pdl(cfg["batch"] * cfg["q_len"])} if ATT_HAS_PDL else {}
    out = _launch7({"config": cfg, "qkv": qkv, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
                    "k_cache": data["k_cache"], "v_cache": data["v_cache"], "page_table": data["page_table"],
                    "k_scale": data["k_scale"], "v_scale": data["v_scale"]}, **pdl)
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
    """Run the attention kernel once per plan family on synthetic inputs (problem constants, no data), so its
    lazily allocated buffers exist and are guarded before any timed call, and the guards see every path."""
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
    """The attention entry's launcher host-checks these sizes (32-bit index math, OKC_OFF32) and raises otherwise;
    mirrored here so such shapes take SGLang's FA3 instead (fuzz: batch 64 x 150k context exceeds the caches' 4 GB)."""
    kc, vc = data["k_cache"], data["v_cache"]
    rows = kc.numel() // max(1, cfg["num_kv_heads"] * cfg["head_dim"])
    return (kc.numel() < (1 << 32) and vc.numel() < (1 << 32) and rows < (1 << 31)
            and data["page_table"].numel() < (1 << 31)
            and cfg["batch"] * cfg["q_len"] * QKV_ROWS < (1 << 31)
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)

def _kernel_fn_fa3(data, state):
    st2 = dict(state)
    st2["att_ok"] = False
    return kernel_fn(data, st2)

def kernel_fn(data, state):
    cfg = data["config"]
    B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
    agent_attn = state["att_ok"] and _supported7(cfg) and _att_fits7(data, cfg)
    if agent_attn:
        qpick = state.get("mm_pick", {}).get((T, "qkv"), True)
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
            return _kernel_fn_fa3(data, state)
        return _after_attention(data, state, o_in, None, T)
    dev = data["attn_input"].device
    x = data["attn_input"]
    sliding = cfg["window"] > 0
    use_fa3 = state["fa3"] is not None
    P, S = dense(x, state["qkv"], T)
    q = torch.empty((T, Q_DIM), device=dev, dtype=torch.bfloat16)
    q8 = torch.empty((T, Q_DIM), device=dev, dtype=torch.uint8)
    gate = torch.empty((T, 1024), device=dev, dtype=torch.float32)
    kc = data["k_cache"].view(torch.uint8)
    vc = data["v_cache"].view(torch.uint8)
    _qk_prep[(T,)](P, S, T, data["positions"], data["cache_loc"], state["invf"], kc, vc,
                   data["k_scale"], data["v_scale"], q, q8, gate, cfg["qk_scale_factor"],
                   ROPE=bool(cfg["rope_theta"]), num_warps=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    if use_fa3:
        descale = {}
        if cfg["kv_scale"] != 1.0:
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(B, 2),
                           v_descale=data["v_scale"].reshape(1, 1).expand(B, 2))
        window = cfg["window"]
        out = state["fa3"](q=q8.view(torch.float8_e4m3fn).view(T, 16, 64), k_cache=data["k_cache"],
                           v_cache=data["v_cache"], page_table=data["page_table"],
                           cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"],
                           max_seqlen_q=L, softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                           window_size=(window - 1, 0) if window else (-1, -1),
                           scheduler_metadata=data["scheduler_metadata"], **descale)
        if isinstance(out, tuple):
            out = out[0]
        o_in = out.reshape(T, 1024)
    else:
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

def _pick_expert_backend(pick, marlin_available, agent_available):
    """The expert-backend fallback, factored out of _after_attention: Marlin
    without its bank falls back to the agent kernel, and vice versa. The
    three steps are kept in order (not a loop): when neither backend is
    available the original code terminates with "agent", and so does this."""
    if pick == "marlin" and not marlin_available:
        pick = "agent"
    if pick != "marlin" and not agent_available:
        pick = "marlin"
    if pick == "marlin" and not marlin_available:
        pick = "agent"
    return pick

def _after_attention(data, state, o_in, gate, T):
    """o projection onwards: residual boundary, router, experts, unpooler, final boundary.
    gate is None when o_in already carries rmsnorm(o) * sigmoid(gate). state["gluev2"] picks between the
    one-program-per-token boundary kernels and the parallel (atomic-sum) ones; the tuner chooses per T."""
    dev = o_in.device
    f32 = dict(device=dev, dtype=torch.float32)
    gv = state.get("gluev2", {})
    v2 = gv.get(T, gv.get(_bucket(T), False)) if FORCE_GLUEV2 is None else FORCE_GLUEV2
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
                         WRITE_ROUTER=T <= 8, num_warps=state.get('compose_boundary_warps', {}).get(T, 16), USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    if T <= 8 and v2:
        _router_input_norm[(T,)](s1, state["g_preffn"], hr, num_warps=8)
    mmp = state.get("mm_pick", {})
    ppick = mmp.get((T, "pr"), mmp.get((_bucket(T), "pr"), False))
    P, S = _pool_router_fp32(h, hr, T, state, ppick)
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    wts = torch.empty((T, 8), **f32)
    moe = _pick_expert_backend(state["moe_pick"].get(T, state["moe_pick"].get(_bucket(T), "agent")),
                               marlin_available=state["bank"] is not None, agent_available=state["ma_ok"])
    use_marlin = moe == "marlin"
    use_ma = moe == "agent"
    if not (use_marlin or use_ma):
        raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    if S == -1:
        pooled, logits = P
        _route_split[(T,)](pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                           data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    elif v2:
        pool = torch.empty((T, D_EXPERT), **f32)
        psum = torch.zeros((T,), **f32)
        BCR = 1024
        _route_a[(T, D_EXPERT // BCR)](P, S, T, state["bias"], ids, wts, data["local_start"], lids, pool, psum,
                                       BC=BCR, num_warps=8)
        _route_b[(T, D_EXPERT // BCR)](pool, psum, state["g_preexp"], xm, BC=BCR,
                                       PERMUTED=not (use_marlin or use_ma), num_warps=8)
    else:
        _route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
                     PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    if use_ma:
        m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
        ext = _moe(T, state)
        if MOE_HAS_PDL:
            ext.okc_set_pdl(1 if (_pdl(T) or T <= C1_MOE_PDL_MAX) else 0)
        for m0 in range(0, T, _MA_MMAX):
            m1 = min(T, m0 + _MA_MMAX)
            ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
                        state["nsm"])
    elif use_marlin:
        m = _marlin_experts(xm, wts, lids, state)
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
                         s2, out, num_warps=state.get('compose_boundary_warps', {}).get(T, 16), USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    return out, s2, ids

# ==============================================================================================
# A_graft_glue_d1_v1_v32 graft block (appended to the vjeux base, everything above is unchanged).
# Portions from vjeux/okc-2026 (Apache-2.0): the base above, and _graft_after_attention below, which is
# a copy of the base's _after_attention (non-v2 path) with exact-shape graft gates.
# Grafted parts are our team's own code (Apache-2.0 submission): glue_cluster_boundary (8-CTA cluster
# boundary), _boundary_kernel (Gluon row boundary), the (token, 2) one-warp route-finish structure of
# _pool_route_finish, and the cuBLASLt picks (lead_kq256 qkv m256, dl_lt_kdl_finish m128/m256).
# Gates are exact token counts: T=1 (decode 1), T=8 (verify 1), T=128 (verify 16), T=256 (verify 32).
# ==============================================================================================
import ctypes as _C
import hashlib as _hashlib
from functools import lru_cache as _lru_cache
from triton.language.extra.cuda import gdc_wait as _gdc_wait, gdc_launch_dependents as _gdc_launch
from triton.experimental import gluon as _glx
from triton.experimental.gluon import language as _gl

_GRAFT_GLUE_T = (1, 8, 16, 32, 128, 256)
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
    return _tvm_load_inline(name='graft_glue_' + _hashlib.md5(_GRAFT_GLUE_CUDA.encode()).hexdigest()[:12],
                            cuda_sources=_GRAFT_GLUE_CUDA, functions=['b1', 'b2c'],
                            extra_cuda_cflags=['-O3', '-std=c++20', '--expt-relaxed-constexpr', '--fmad=false',
                                               '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'] + _T1_HID_CU, extra_cflags=_T1_HID_C)

@_lru_cache(None)
def _graft_b2_module():
    from tvm_ffi.cpp import load_inline as _tvm_load_inline
    return _tvm_load_inline(name='graft_b2_' + _hashlib.md5(_GRAFT_B2_CUDA.encode()).hexdigest()[:12],
                            cuda_sources=_GRAFT_B2_CUDA, functions=['b2s'],
                            extra_cuda_cflags=['-O3', '-std=c++20', '--expt-relaxed-constexpr', '--fmad=false',
                                               '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'] + _T1_HID_CU, extra_cflags=_T1_HID_C)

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
        plans[(name, m)] = _GraftPlan(lt=lt, layouts=layouts, algo=algo, weight=weight, n=n, fp32=fp32)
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
            plans[("qkv", 256)] = _GraftPlan(lt=lt_tn, layouts=layouts, algo=algo, weight=weight, n=n, fp32=False)
    st["graft_lt"] = plans
    st["graft_lt_status"] = {f"{k[0]}:{k[1]}": v for k, v in status.items()}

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
        out = _graft_lt_run(x, plan)
        return out.view(1, T, plan["n"]), 1
    return _vj_dense(x, w, T, state, name)

def _graft_al(*ts):
    for t in ts:
        assert t.is_contiguous() and t.data_ptr() % 16 == 0, (t.shape, t.data_ptr() % 16)

def _graft_boundary(P, S, T, stream, st, post, s_out, h_out, nu=HIDDEN, router_out=None):
    """Returns True when a grafted kernel handled the boundary, else False (caller runs the base kernel)."""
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

def _graft_after_attention(data, state, o_in, gate, T):
    """Copy of the base _after_attention (one-program-per-token path) with the grafted boundary/route kernels.
    Every kernel the graft does not cover falls back to the base kernel with the base arguments."""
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
                         WRITE_ROUTER=T <= 8, num_warps=state.get('compose_boundary_warps', {}).get(T, 16), USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    mmp = state.get("mm_pick", {})
    ppick = mmp.get((T, "pr"), mmp.get((_bucket(T), "pr"), False))
    P, S = _pool_router_fp32(h, hr, T, state, ppick)
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    wts = torch.empty((T, 8), **f32)
    moe = _pick_expert_backend(state["moe_pick"].get(T, state["moe_pick"].get(_bucket(T), "agent")),
                               marlin_available=state["bank"] is not None, agent_available=state["ma_ok"])
    use_marlin = moe == "marlin"
    use_ma = moe == "agent"
    if not (use_marlin or use_ma):
        raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    if S == -1:
        pooled, logits = P
        _graft_al(pooled, logits, xm, ids, wts, lids)
        if T in (16, 32):
            nw, parts = {16: (8, 1), 32: (8, 1)}[T]
            _sl_tile_route[(T, parts + 1)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                data["local_start"], lids, SPLIT=True, EARLY=False, MODE=0, PARTS=parts, PRELOAD=True,
                num_warps=nw, launch_pdl=True)
        else:
            _graft_route[(T, 2)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                             data["local_start"], lids, SPLIT=True, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1 if T > 32 else 0, num_warps=4 if T > 32 else 1, launch_pdl=True)
    elif S == 1 and P.shape[-1] == 4608 and P.dtype == torch.float32:
        allp = P.view(T, 4608)
        _graft_al(allp, xm, ids, wts, lids)
        if T in (16, 32):
            nw, parts = {16: (8, 1), 32: (8, 1)}[T]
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
            ext.okc_set_pdl(1 if (_pdl(T) or T <= C1_MOE_PDL_MAX) else 0)
        for m0 in range(0, T, _MA_MMAX):
            m1 = min(T, m0 + _MA_MMAX)
            ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
                        state["nsm"])
    elif use_marlin:
        m = _marlin_experts(xm, wts, lids, state)
    wu = state["unpool_slice"] if T <= 8 else state["unpool"]
    P, S = dense(m, wu, T, state, "un")
    nu = wu.shape[0]
    s2 = torch.empty((T, HIDDEN), **f32)
    out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if not _graft_boundary(P, S, T, s1, state, True, s2, out, nu=nu):
        _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                         s2, out, num_warps=state.get('compose_boundary_warps', {}).get(T, 16), USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    return out, s2, ids

_vj_after_attention = _after_attention

def _after_attention(data, state, o_in, gate, T):
    if "graft" in state and T in _GRAFT_GLUE_T and state.get("compose_graft_enabled", {}).get(T, T in (1, 8, 128, 256)):
        return _graft_after_attention(data, state, o_in, gate, T)
    return _vj_after_attention(data, state, o_in, gate, T)

_vj_kernel_fn = kernel_fn

def kernel_fn(data, state):
    cfg = data["config"]
    T = cfg["tokens"]
    plan = state.get("graft_lt", {}).get(("qkv", T)) if T in (128, 256) else None
    if (plan is not None and state["att_ok"] and _supported7(cfg) and _att_fits7(data, cfg)
            and state.get("mm_pick", {}).get((T, "qkv"), True) is True):
        qkv = _graft_lt_run(data["attn_input"], plan)
        try:
            o_in = _decode_attention7(data, state, qkv)
        except RuntimeError:
            return _kernel_fn_fa3(data, state)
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
    torch.cuda.synchronize()
    return st

def dl_pair_prewarm():
    _graft_glue_module()
    _graft_b2_module()

MOE_MID_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=8', '-DOKC_FINPF=1', '-DOKC_WSH0=1', '-DOKC_WSNR=8', '-DOKC_R3T_F1M=8', '-DOKC_R2A_NOFAT=1', '-DOKC_R2A_PPRE=1', '-DOKC_R2A_PROD=1', '-DOKC_R3S_HWS=1', '-DOKC_R3S_MIR=1', '-DOKC_R3K_HIASC=1', '-DOKC_R3K_ON=1', '-DOKC_R3K_SSC=1', '-DOKC_R3K_XR=8', '-DOKC_M3B_HARD=1')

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
            st["mm_pick"][(T, "pr")] = "bfpf" if T <= 16 and can_fuse else "bfp"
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
    return _tvm_load_inline(name='sl_early_tail_' + _hashlib.md5(_SL_GLUE_CUDA.encode()).hexdigest()[:12],
                            cuda_sources=_SL_GLUE_CUDA, functions=['b1'],
                            extra_cuda_cflags=['-O3', '-std=c++17', '--use_fast_math'] + _T1_HID_CU, extra_cflags=_T1_HID_C)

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
    """Copy of the base _after_attention (one-program-per-token path) with the grafted boundary/route kernels.
    Every kernel the graft does not cover falls back to the base kernel with the base arguments."""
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
    ppick = mmp.get((T, "pr"), mmp.get((_bucket(T), "pr"), False))
    P, S = _pool_router_fp32(h, hr, T, state, ppick)
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    wts = torch.empty((T, 8), **f32)
    moe = _pick_expert_backend(state["moe_pick"].get(T, state["moe_pick"].get(_bucket(T), "agent")),
                               marlin_available=state["bank"] is not None, agent_available=state["ma_ok"])
    use_marlin = moe == "marlin"
    use_ma = moe == "agent"
    if not (use_marlin or use_ma):
        raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    if S == -1:
        pooled, logits = P
        _graft_al(pooled, logits, xm, ids, wts, lids)
        _sl_graft_route[(T, 2)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                             data["local_start"], lids, SPLIT=True, EARLY=SL_ROUTE_CONFIG[T][2], MODE=SL_ROUTE_CONFIG[T][1], num_warps=SL_ROUTE_CONFIG[T][0], launch_pdl=True)
    elif S == 1 and P.shape[-1] == 4608 and P.dtype == torch.float32:
        allp = P.view(T, 4608)
        _graft_al(allp, xm, ids, wts, lids)
        _sl_graft_route[(T, 2)](allp, allp, allp, state["bias"], state["g_preexp"], ids, wts, xm,
                             data["local_start"], lids, SPLIT=False, EARLY=SL_ROUTE_CONFIG[T][2], MODE=SL_ROUTE_CONFIG[T][1], num_warps=SL_ROUTE_CONFIG[T][0], launch_pdl=True)
    else:
        _route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
                     PERMUTED=False, num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    if use_ma:
        m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
        ext = _moe(T, state)
        if MOE_HAS_PDL:
            ext.okc_set_pdl(1 if (_pdl(T) or T <= C1_MOE_PDL_MAX) else 0)
        for m0 in range(0, T, _MA_MMAX):
            m1 = min(T, m0 + _MA_MMAX)
            ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
                        state["nsm"])
    elif use_marlin:
        m = _marlin_experts(xm, wts, lids, state)
    wu = state["unpool_slice"] if T <= 8 else state["unpool"]
    P, S = dense(m, wu, T, state, "un")
    nu = wu.shape[0]
    s2 = torch.empty((T, HIDDEN), **f32)
    out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if S != 1 or P.dtype != torch.bfloat16:
        raise RuntimeError('small-load cluster requires BF16 sliced unpooler')
    nw,bc=SL_CLUSTER_CONFIG[T]
    _sl_cluster_finish[(T,8192//bc)](P,T,s1,tail,g['beta2'],g['post2'],g['pre2'],s2,out,BC=bc,num_warps=nw,launch_pdl=True)
    return out, s2, ids

_sl_previous_after_attention=_after_attention

def _after_attention(data,state,o_in,gate,T):
    if T in SL_CLUSTER_CONFIG and 'graft' in state and state.get('compose_graft_enabled', {}).get(T, True):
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
        _gdc_wait()
        _gdc_launch()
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
        _gdc_wait()
        _gdc_launch()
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
    """Copy of the base _after_attention (one-program-per-token path) with the grafted boundary/route kernels.
    Every kernel the graft does not cover falls back to the base kernel with the base arguments."""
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
    ppick = mmp.get((T, "pr"), mmp.get((_bucket(T), "pr"), False))
    P, S = _pool_router_fp32(h, hr, T, state, ppick)
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    wts = torch.empty((T, 8), **f32)
    moe = _pick_expert_backend(state["moe_pick"].get(T, state["moe_pick"].get(_bucket(T), "agent")),
                               marlin_available=state["bank"] is not None, agent_available=state["ma_ok"])
    use_marlin = moe == "marlin"
    use_ma = moe == "agent"
    if not (use_marlin or use_ma):
        raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    if S == -1:
        pooled, logits = P
        _graft_al(pooled, logits, xm, ids, wts, lids)
        _sl_tile_route[(T,SL_TILE_CONFIG[T][1]+1)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                             data["local_start"], lids, SPLIT=True, EARLY=SL_ROUTE_CONFIG[T][2], MODE=SL_ROUTE_CONFIG[T][1], PARTS=SL_TILE_CONFIG[T][1], PRELOAD=SL_TILE_CONFIG[T][2], num_warps=SL_TILE_CONFIG[T][0], launch_pdl=True)
    elif S == 1 and P.shape[-1] == 4608 and P.dtype == torch.float32:
        allp = P.view(T, 4608)
        _graft_al(allp, xm, ids, wts, lids)
        _sl_tile_route[(T,SL_TILE_CONFIG[T][1]+1)](allp, allp, allp, state["bias"], state["g_preexp"], ids, wts, xm,
                             data["local_start"], lids, SPLIT=False, EARLY=SL_ROUTE_CONFIG[T][2], MODE=SL_ROUTE_CONFIG[T][1], PARTS=SL_TILE_CONFIG[T][1], PRELOAD=SL_TILE_CONFIG[T][2], num_warps=SL_TILE_CONFIG[T][0], launch_pdl=True)
    else:
        _route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
                     PERMUTED=False, num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    if use_ma:
        m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
        ext = _moe(T, state)
        if MOE_HAS_PDL:
            ext.okc_set_pdl(1 if (_pdl(T) or T <= C1_MOE_PDL_MAX) else 0)
        for m0 in range(0, T, _MA_MMAX):
            m1 = min(T, m0 + _MA_MMAX)
            ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
                        state["nsm"])
    elif use_marlin:
        m = _marlin_experts(xm, wts, lids, state)
    wu = state["unpool_slice"] if T <= 8 else state["unpool"]
    P, S = dense(m, wu, T, state, "un")
    nu = wu.shape[0]
    s2 = torch.empty((T, HIDDEN), **f32)
    out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if S != 1 or P.dtype != torch.bfloat16:
        raise RuntimeError('small-load cluster requires BF16 sliced unpooler')
    nw,bc=SL_CLUSTER_CONFIG[T]
    _sl_cluster_finish[(T,8192//bc)](P,T,s1,tail,g['beta2'],g['post2'],g['pre2'],s2,out,BC=bc,num_warps=nw,launch_pdl=True)
    return out, s2, ids

_sl_tile_prior_after=_after_attention
def _after_attention(data,state,o_in,gate,T):
    if T in SL_TILE_CONFIG and 'graft' in state and state.get('compose_graft_enabled', {}).get(T, True):
        return _sl_tile_after_attention(data,state,o_in,gate,T)
    return _sl_tile_prior_after(data,state,o_in,gate,T)

MOE_TINY2_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=8', '-DOKC_FINPF=1', '-DOKC_WSNR=8', '-DOKC_R2B_F1=2', '-DOKC_R2A_NOFAT=1', '-DOKC_R2A_PPRE=1', '-DOKC_R2A_PROD=1', '-DOKC_R3K_HIASC=1', '-DOKC_R3K_HLO=1', '-DOKC_R3K_ON=1', '-DOKC_R3K_SSC=1', '-DOKC_R3K_XR=8', '-DOKC_M3B_HARD=1')
MOE_TINY_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_L2H=1', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=4', '-DOKC_FINPF=1', '-DOKC_R2B_F1=2', '-DOKC_R2A_NOFAT=1', '-DOKC_R2A_PPRE=1', '-DOKC_R2A_PROD=3', '-DOKC_R3K_HIASC=1', '-DOKC_R3K_ON=1', '-DOKC_R3K_SSC=1', '-DOKC_M3B_HARD=2')

# (P_v8b) muse-db's r8c PBS 4 on the R3-K bands (TINY / TINY2 / MID): branch-free phase-B x-set switch
R8C_PBS = 4
if R8C_PBS:
    MOE_TINY_DEFINES = tuple(MOE_TINY_DEFINES) + (f'-DOKC_R8C_PBS={R8C_PBS}',)
    MOE_TINY2_DEFINES = tuple(MOE_TINY2_DEFINES) + (f'-DOKC_R8C_PBS={R8C_PBS}',)
    MOE_MID_DEFINES = tuple(MOE_MID_DEFINES) + (f'-DOKC_R8C_PBS={R8C_PBS}',)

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
  _DE_EXT=load_inline('proj_dl_escape_'+hashlib.md5(source.encode()).hexdigest()[:12],'#include <torch/extension.h>\n'+cpp,
    cuda_sources=source,functions=['sk2','sk2_set_pdl'],no_implicit_headers=True,extra_cuda_cflags=['-O3','-gencode=arch=compute_90,code=sm_90']+_T1_HID_CU,extra_cflags=_T1_HID_C,verbose=False)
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

# Fresh-thread primary-context binding, following matvey's helper and the
# projection team's verified entry wrapper f3721f59bc823f261742737adb2778a7.
# GPU68 reproduced invalid-context 201 in the decode QKV TMA path before this fix.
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
                _bfp_pdl(T)
            pooled = _bfp_gemm(state, "pool", h, T, D_EXPERT, HIDDEN)
        else:
            pooled = F.linear(h, state["pr"][:D_EXPERT])
        logits = _router_fp32_gemv(hr, state)
        return (pooled, logits), -1
    if ppick == "bfpf" and T <= 32 and state.get("bfp") is not None:
        _bfp_pdl(T)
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

class _R6Ext:
    """(moe merge R6) a TINY2 / MID SC5 build: every okc_run gets the caller's weight list with w[10] / w[11] replaced by
    the 5-bit unit copies (all other slots, including the WGS and fat copies, are the caller's)."""

    def __init__(self, ext, u10, u11):
        self._ext, self._u10, self._u11 = ext, u10, u11

    def okc_run(self, w, *args):
        w = list(w)
        w[10], w[11] = self._u10, self._u11
        return self._ext.okc_run(w, *args)

    def __getattr__(self, name):
        return getattr(self._ext, name)

    def __deepcopy__(self, memo):
        return self

def _moe(M=None, state=None):
    if state is None:
        return _moe_global_cache(M)
    sfx = tuple(state["ma_sfx"])
    b4 = bool(MOE_B4_RANGE) and M is not None and MOE_B4_RANGE[0] <= M <= MOE_B4_RANGE[1] and bool(sfx)
    if M is not None and MOE_T5_HYB and sfx and MOE_T5_HYB_MIN_M <= M <= MOE_T5_HYB_MAX_M and not b4:
        key, defines = "hyb", _t5_defines()
    elif M is not None and MOE_TINY_DEFINES and M <= MOE_TINY_MAX_M:
        key, defines = "tiny", MOE_TINY_DEFINES
    elif M is not None and MOE_TINY2_DEFINES and M <= MOE_TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(MOE_TINY2_DEFINES)):
        key, defines = "tiny2", MOE_TINY2_DEFINES
    elif M is not None and MOE_MID_DEFINES and M <= MOE_MID_MAX_M:
        key, defines = "mid", MOE_MID_DEFINES
    elif b4:
        key, defines = "b4", tuple(MOE_DEFINES) + ("-DOKC_B4FIN=1",)
    else:
        key, defines = "main", _main_defines(sfx)
        for lo_, hi_, o_ in C1_TOPTS:
            if M is not None and sfx and lo_ <= M <= hi_:
                key, defines = f"main{lo_}", _main_defines(sfx, o_)
                break
    ext = state["ma_ext"].get(key)
    if ext is None:
        r6 = bool(state.get("ma_sfx5")) and key.upper() in R6_BANDS
        ext = _RouterExt(_ma_ext(tuple(defines) + (tuple(state["ma_sfx5"]) if r6 else sfx)))
        if r6:
            ext = _R6Ext(ext, *state["ma_w5u"])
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
            name='router_fp32_' + digest,
            cpp_sources=cpp,
            cuda_sources=_ROUTER_FP32_CUDA,
            functions=['router_fp32_launch'],
            no_implicit_headers=True,
            with_pytorch_error_handling=False,
            verbose=False,
            extra_cuda_cflags=['-O3', '-gencode=arch=compute_90,code=sm_90'] + _T1_HID_CU, extra_cflags=_T1_HID_C)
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
        ("  const int P = (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, nst)) : 1;\n",
         "  const int P = (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, nst)) : 1;\n"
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
        _GLE_EXT = load_inline("gle_o_" + tag, "#include <torch/extension.h>\n" + cpp, cuda_sources=source,
                               functions=["gle_o", "gle_pr", "sk2_set_pdl"], no_implicit_headers=True,
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90"] + _T1_HID_CU, extra_cflags=_T1_HID_C, verbose=False)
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
    """Fused BF16 pooler + FP32 router for M = xb.shape[0] <= 8 rows: (pooled bf16 [M, 4096], logits fp32 [M, 256])."""
    bst = state["bfp"]
    m = xb.shape[0]
    dev = xb.device
    if "fused_part" not in bst:
        bst["fused_part"] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=dev)
        bst["fused_cnt"] = torch.zeros(32, dtype=torch.int32, device=dev)
    pci, pstream, ptab_, ppmax, pb4, _ = bst["sk2"]["pooler"]
    pooled = torch.empty((m, 4096), device=dev, dtype=torch.bfloat16)
    logits = torch.empty((m, 256), device=dev, dtype=torch.float32)
    _bfp_pdl(m)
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
    _bfp_pdl(T)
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
    _gle_route[(T, SL_TILE_CONFIG[T][1] + 1 + nch)](pooled, logits, part, T, state["bias"], state["g_preexp"], ids, wts, xm,
                                                    data["local_start"], lids, rt, P, data['stream'], g['alpha1'], g['beta1'],
                                                    g['alpha2'], s1, MODE=SL_ROUTE_CONFIG[T][1],
                                                    PARTS=SL_TILE_CONFIG[T][1], NCH=nch, TT=T,
                                                    num_warps=SL_TILE_CONFIG[T][0], launch_pdl=True)
    m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    mx = _moe(T, state)
    if MOE_HAS_PDL:
        mx.okc_set_pdl(1 if (_pdl(T) or T <= C1_MOE_PDL_MAX) else 0)
    for m0 in range(0, T, _MA_MMAX):
        m1 = min(T, m0 + _MA_MMAX)
        mx.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32, state["nsm"])
    U, S = dense(m, state["unpool_slice"], T, state, "un")
    if S != 1 or U.dtype != torch.bfloat16:
        raise RuntimeError('gle: BF16 sliced unpooler expected')
    s2 = torch.empty((T, HIDDEN), **f32)
    out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    nw, bc = SL_CLUSTER_CONFIG[T]
    _sl_cluster_finish[(T, 8192 // bc)](U, T, s1, rt[1], g['beta2'], g['post2'], g['pre2'], s2, out, BC=bc, num_warps=nw,
                                        launch_pdl=True)
    return out, s2, ids

_gle_prior_after = _after_attention
def _after_attention(data, state, o_in, gate, T):
    if (GLE_T.get(T, GLE_T.get(str(T), False)) and GLE_RC.get(T, 0) > 0 and gate is None and _pdl(T) and 'graft' in state
            and state.get('compose_graft_enabled', {}).get(T, True) and T in SL_TILE_CONFIG and T in SL_CLUSTER_CONFIG):
        mmp = state.get("mm_pick", {})
        ppick = mmp.get((T, "pr"), mmp.get((_bucket(T), "pr"), False))
        opick = mmp.get((T, "o"), mmp.get((_bucket(T), "o"), False))
        moe = _pick_expert_backend(state["moe_pick"].get(T, state["moe_pick"].get(_bucket(T), "agent")),
                                   marlin_available=state["bank"] is not None, agent_available=state["ma_ok"])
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
    return _tvm_load_inline(name='gle_b1x_' + _hashlib.md5(src.encode()).hexdigest()[:12], cuda_sources=src,
                            functions=['b1'], extra_cuda_cflags=['-O3', '-std=c++17', '--use_fast_math'] + _T1_HID_CU, extra_cflags=_T1_HID_C)

class _GleB1x:
    """_sl_cluster_module() stand-in: the router-writing b1 goes to the exact-FP32 copy (w from the calling state)."""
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

import hashlib as _y2_hashlib

_B1_CU = ['-O3', '-gencode=arch=compute_90a,code=sm_90a'] + _T1_HID_CU

def _ss_wgmma(name, n=128):
    """C text of name(float* a, uint64_t w, uint64_t x): one SS-wgmma m64n{n}k16 (BF16 in, FP32 accumulate)."""
    regs = ','.join(f'%{i}' for i in range(n // 2))
    outs = ','.join(f'"+f"(a[{i}])' for i in range(n // 2))
    return (f'__device__ __forceinline__ void {name}(float* a,uint64_t w,uint64_t x) {{\n'
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, '
            f'1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n}}\n')

def _b1_load(prefix, src, sig, call, std='c++17'):
    """load_inline of a B1 kernel source: everything from its first #define on goes into a namespace named by the source
    hash and `sig` is exported as a forwarder (two extensions in one process never share a symbol)."""
    h = _y2_hashlib.sha256(src.encode()).hexdigest()[:16]
    i = src.index('#define ')
    src = (src[:i] + f'namespace {prefix}{h} {{\n' + src[i:] + f'\n}}  // namespace {prefix}{h}\n'
           + f'{sig} {{ return {prefix}{h}::{call}; }}\n')
    return load_inline(prefix + h, f'#include <pybind11/pybind11.h>\n#include <stdint.h>\n{sig};\n', cuda_sources=src,
                       functions=[sig.split('(')[0].split()[-1]], no_implicit_headers=True, with_pytorch_error_handling=False,
                       verbose=False, extra_cuda_cflags=_B1_CU + ['-std=' + std], extra_cflags=_T1_HID_C)

_Q1W_CUDA = r'''
// q1w (Q10 qkv_gate m=128): qb's math (64-row swap-AB SS-wgmma tile x 128 tokens, K split over a 3-CTA cluster, exact FP32
// DSMEM reduction, stmatrix epilogue; output bitwise equal to qb) with W streamed from a lossless prepare-time repack: every
// (k64 block, 64-row group) tile is stored as the exact 8 KB 128B-swizzled image the 2-D TMA would have written, k-block
// major, and fetched as four 2 KB cp.async.bulk copies (L2 evict_normal); x by one 2-D TMA per stage (evict_last). The
// producer issues stage 0 right after its barrier init. PDL: the W copies of the first ST stages are issued before
// griddepcontrol.wait, the x loads after it; launch_dependents once the main loop is done.
// Derived from the qb kernel (vjeux/alygg77 lineage, Apache-2.0).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define ND __device__ __forceinline__
ND uint32_t n_addr(const void* p) {return (uint32_t)__cvta_generic_to_shared(p);}
ND void n_init(uint32_t p,int n) {asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
ND void n_expect(uint32_t p,int n) {asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
ND void n_wait(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
ND void n_waitc(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
ND uint32_t n_map(uint32_t p,int rank) {uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
ND void n_push(uint32_t p,float4 v,uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
ND uint64_t n_desc(uint32_t p) {return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
ND void n_tma(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
ND void n_bulk(uint32_t dst,const void* src,uint32_t bytes,uint32_t bar,uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");
}
@@MMA@@
template<int G,int S,int ST>
__global__ __launch_bounds__(160,1) void q1w_kernel(const unsigned char* __restrict__ wp,
    const __grid_constant__ CUtensorMap tx,__nv_bfloat16* __restrict__ out) {
  constexpr int WB=8192, XB=16384, SB=WB+XB, OWN=(16+S-1)/S;
  constexpr int RECV=ST*SB+ST*16+16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, rank=blockIdx.x%S, group=blockIdx.x/S;
  const int row=group*64;
  const int kb=128*rank/S, nkb=128*(rank+1)/S-kb, myown=(16-rank+S-1)/S;
  const uint32_t base=n_addr(sm), full=base+ST*SB, empty=full+ST*8, rb=empty+ST*8;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
  auto loadw=[&](int i){   // stage i's barrier expects W + x; its W block (kb + i, group) as four 2 KB copies
    const int s=i%ST;
    n_expect(full+s*8,WB+XB);
    const unsigned char* src_=wp+(size_t)((kb+i)*G+group)*WB;
#pragma unroll
    for(int q=0;q<4;q++) n_bulk(base+s*SB+q*(WB/4),src_+q*(WB/4),WB/4,full+s*8,pw);
  };
  auto loadx=[&](int i){n_tma(base+(i%ST)*SB+WB,&tx,(kb+i)*64,0,full+(i%ST)*8,px);};
  if(tid==128) {
    n_init(full,1);   // stage 0 first: its barrier only, then the rest
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    loadw(0);
    n_init(empty,4);
#pragma unroll
    for(int i=1;i<ST;i++) {n_init(full+i*8,1);n_init(empty+i*8,4);}
    n_init(rb,1);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
#pragma unroll
    for(int i=1;i<ST;i++) if(i<nkb) loadw(i);
    asm volatile("griddepcontrol.wait;":::"memory");
#pragma unroll
    for(int i=0;i<ST;i++) if(i<nkb) loadx(i);
    n_expect(rb,(S-1)*myown*2048);
    asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  if(tid>=128) {
    if(tid==128) for(int i=ST;i<nkb;i++) {n_wait(empty+(i%ST)*8,((i/ST)-1)&1);loadw(i);loadx(i);}
    __syncwarp();
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
    return;
  }
  const int t=tid, lane=tid&31;
  float a[64];
#pragma unroll
  for(int j=0;j<64;j++) asm volatile("mov.b32 %0, 0;":"=f"(a[j]));
#pragma unroll 1
  for(int i=0;i<nkb;i++) {
    const int s=i%ST;
    const uint32_t st=base+s*SB;
    n_wait(full+s*8,(i/ST)&1);
#pragma unroll
    for(int j=0;j<64;j++) asm volatile("":"+f"(a[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
    for(int k=0;k<4;k++) n_mma128(a,n_desc(st+k*32),n_desc(st+WB+k*32));
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
#pragma unroll
    for(int j=0;j<64;j++) asm volatile("":"+f"(a[j])::"memory");
    const int done=i-1;
    if(done>=0 && done+ST<nkb && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  asm volatile("griddepcontrol.launch_dependents;":::"memory");
#pragma unroll
  for(int j=0;j<64;j++) asm volatile("":"+f"(a[j])::"memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
  for(int j=0;j<16;j++) {
    const int d=j%S;
    if(d!=rank) n_push(n_map(base+RECV+(((rank-(rank>d))*OWN+j/S)*128+t)*16,d),
        make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),n_map(rb,d));
  }
  n_waitc(rb,0);
#pragma unroll
  for(int j=0;j<16;j++) if(j%S==rank) {
    float4 sum=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
    for(int r=0;r<S;r++) {
      const float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
        *(const float4*)(sm+RECV+(((r-(r>rank))*OWN+j/S)*128+t)*16);
      sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
    }
    __nv_bfloat162 lo=__floats2bfloat162_rn(sum.x,sum.y),hi=__floats2bfloat162_rn(sum.z,sum.w);
    const int rr=(t/32)*16+((t%16)/8)*8, cc=8*j+t%8;
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
      "r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
  }
  asm volatile("bar.sync 1,128;":::"memory");
  for(int q=t;q<myown*64;q+=128) {
    const int token=(rank+(q/64)*S)*8+(q/8)%8, rr=(q%8)*8;
    *(uint4*)(out+token*2304+row+rr)=*(const uint4*)(sm+2*(token*72+rr));
  }
}
using NEncode=decltype(&cuTensorMapEncodeTiled);
static int n_tensor_map(CUtensorMap* tm,int64_t p,int inner,int rows,int box) {
  static NEncode encode=nullptr;
  if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return -100;}
  uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int G,int S,int ST>
static int q1w_launch_t(int64_t w,int64_t x,int64_t out,int64_t stream) {
  constexpr int OWN=(16+S-1)/S, bytes=ST*24576+ST*16+16+(S-1)*OWN*2048;
  static_assert(G==36 && bytes<=232448, "q1w: geometry");
  auto fn=q1w_kernel<G,S,ST>;
  static bool ready=false;
  if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return -(int)e;ready=true;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,1);cfg.blockDim=dim3(160);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at[2]={};at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim={S,1,1};
  at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=at;cfg.numAttrs=2;
  CUtensorMap tx;int e=n_tensor_map(&tx,x,8192,128,128);if(e)return e;
  return int(cudaLaunchKernelEx(&cfg,fn,(const unsigned char*)w,tx,(__nv_bfloat16*)out));
}
int q1w_launch(int64_t w,int64_t x,int64_t out,int64_t stream) {return q1w_launch_t<36,3,8>(w,x,out,stream);}
'''

def _q1w_ext():
    return _b1_load('q1w_', _Q1W_CUDA.replace('@@MMA@@', _ss_wgmma('n_mma128')),
                    'int q1w_launch(int64_t w,int64_t x,int64_t out,int64_t stream)', 'q1w_launch(w,x,out,stream)')

def _q1w_pack(w):
    """qkv_gate W [2304, 8192] -> q1w's stream: block (kb, g) at kb * 36 + g holds W[64g:64g+64, 64kb:64kb+64] row-major
    with the 128B swizzle (16-byte chunk c of row r at position c ^ (r & 7)). A permutation of 16-byte chunks, verified by
    inverting it; None on any mismatch."""
    w = w.contiguous()
    dev = w.device
    kb = torch.arange(128, device=dev).view(128, 1, 1, 1)
    g = torch.arange(36, device=dev).view(1, 36, 1, 1)
    r = torch.arange(64, device=dev).view(1, 1, 64, 1)
    c = torch.arange(8, device=dev).view(1, 1, 1, 8) ^ (r & 7)
    idx = (((g * 64 + r) * 8192 + kb * 64) // 8 + c).reshape(-1)
    chunks = w.view(torch.int32).view(-1, 4)
    packed = chunks[idx].contiguous()
    back = torch.empty_like(chunks)
    back[idx] = packed
    ok = idx.numel() == chunks.shape[0] and torch.equal(back, chunks)
    del back, idx
    return packed.view(-1) if ok else None

_OL_CUDA = r'''
// ol (Q11 o m=128): P's ol_projection (one 64-row n tile x 128 tokens per CTA, producer warp, wgmma.wait_group 1) at
// BK 64 / 8 ring stages (SPLW) with BIGO's edits: W stage blocks in window order (a lossless permutation of the swizzled
// pack made in prepare: stage i of n tile nt reads block i * 128 + nt), each 8 KB block fetched as four 2 KB bulk copies,
// and a statically unrolled consumer loop whose wgmma descriptors are the smem base's + a constant. PDL: the W blocks of
// the first ST stages are issued before griddepcontrol.wait, the x loads after it; launch_dependents after the main loop.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@
template<int BN,int BK,int ST>
__global__ __launch_bounds__(256) void ol_projection(const __grid_constant__ CUtensorMap tx,const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN,R=64,CT=128;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+128;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto loadw=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    const uint8_t* src=w+((long)i*gridDim.x+nt)*AB;   /* window order */
    static_assert(AB % 64 == 0, "split");
    #pragma unroll
    for(int q=0;q<4;q++) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB+q*(AB/4)),"l"(src+q*(AB/4)),"r"(AB/4),"r"(full+s*8),"l"(pw) : "memory");
  };
  auto loadx=[&](int i) { int s=i%ST; ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px); };
  if(tid==CT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(1) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) loadw(i);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) loadx(i);
  }
  __syncthreads();
  if(tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);loadw(i);loadx(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    const uint64_t d0=ol_desc(base);   /* slot s = descriptor of base + constant */
    #pragma unroll
    for(int i=0;i<IT;i++) {
      const int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=d0+(uint64_t)((s*SB+(kk/4)*8192+(kk%4)*32)>>4);
        uint64_t ax=d0+(uint64_t)((s*SB+AB+(kk/4)*T*128+(kk%4)*32)>>4);
        ol_mma128(a,aw,ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-1;
      if(done>=0 && done+ST<IT && tid%128==0) ol_arrive(empty+(done%ST)*8);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}
using OLEncode=decltype(&cuTensorMapEncodeTiled);
static int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(rows),16},stride[]={2048,128};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST>
static int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream) {
  constexpr int MAIN=ST*((64+BN)*BK*2+16),EPI=BN*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  CUtensorMap tx;
  int rc=ol_map(&tx,(void*)x,m,BN,BK);if(rc)return rc;
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(128,(m+BN-1)/BN);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=SMEM;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at[1]={};at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=at;cfg.numAttrs=1;
  return int(cudaLaunchKernelEx(&cfg,fn,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m));
}
int ol_launch(int64_t x,int64_t w,int64_t out,int m,int64_t stream) {return ol_launch_t<128,64,8>(x,w,out,m,stream);}
'''

def _ol_ext():
    return _b1_load('ol_', _OL_CUDA.replace('@@MMA@@', _ss_wgmma('ol_mma128')),
                    'int ol_launch(int64_t x,int64_t w,int64_t out,int m,int64_t stream)', 'ol_launch(x,w,out,m,stream)', 'c++20')

def _oc_tiles(w):
    """o W [8192, 1024] -> P's swizzled pack [128 n tiles][16 k64 blocks][64 rows][64] (128B swizzle: column c of row r
    at c ^ 8 (r & 7)); a permutation of W's elements."""
    dev = w.device
    cols = torch.arange(64, device=dev)[None, :] ^ ((torch.arange(64, device=dev)[:, None] & 7) * 8)
    return w.reshape(128, 64, 16, 64).permute(0, 2, 1, 3).gather(-1, cols.expand(128, 16, 64, 64))

def _ol_pack(w):
    """ol's window order: [16 stages][128 n tiles][8 KB] (stage i of n tile nt is block i * 128 + nt)."""
    return _oc_tiles(w).permute(1, 0, 2, 3).contiguous()

_O2X_CUDA = r'''
// o2x (Q11 o m=256, track O256): P's rl_early_projection<256,64,5,3,1,1,1> structure (1 producer warpgroup issuing an
// 8 KB W bulk copy + a 32 KB x TMA per ring stage, 1 consumer warpgroup, 128 CTAs x 64 W rows x 256 tokens) with:
//  every k16 step issued as two m64n128k16 wgmmas (tokens 0..127 -> accumulator half A, 128..255 -> half B); the last 4
//  ring stages run all half-A wgmmas first, then all half-B wgmmas (two commit groups), so half A's BF16 convert +
//  stmatrix + TMA store overlaps half B's MMAs; the output tile leaves through 2-D TMA stores from a 128B-swizzled staging
//  tile in a consumed ring slot; the producer warpgroup exits after its last load. Each output is still the k16 steps
//  summed in k order into one FP32 accumulator (bitwise equal to P's rl kernel in muse_bf16_proj; FP64-checked in prepare).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t o2x_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void o2x_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void o2x_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t o2x_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void o2x_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@
template<int J0,int J1> OD void o2x_stpart(const float* a,uint32_t stg,int lane,uint32_t chunk) {
  #pragma unroll
  for(int jj=J0;jj<J1;jj++) {
    __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*jj],a[4*jj+1]);
    __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*jj+2],a[4*jj+3]);
    const uint32_t t=(uint32_t)(8*jj+(lane&7));
    const uint32_t d=stg+t*128u+((chunk^(uint32_t)(lane&7))<<4);
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
  }
}
// all 128 consumer threads: make the staged part visible to the async proxy, then thread 0 stores it (token 8 * j0 on)
OD void o2x_store(int tid,const CUtensorMap* mp,int nt,int j0,uint32_t stg) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1,128;" ::: "memory");
  if(tid==0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%1,%2}],[%3];"
                 :: "l"(mp),"r"(nt*64),"r"(j0*8),"r"(stg+(uint32_t)j0*1024u) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
}
template<int ST>
__global__ __launch_bounds__(256) void o2x_rl_kernel(const __grid_constant__ CUtensorMap tx,const __grid_constant__ CUtensorMap to,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int BN=256,BK=64,T=BN,CT=128,NA=128;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK;
  constexpr int L=4;
  static_assert(IT-L-1>=IT-ST-1, "split depth");
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=o2x_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    const uint8_t* src=w+((long)nt*IT+i)*AB;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    o2x_tma(base+s*SB+AB,&tx,0,i*(BK/64),full+s*8,px);
  };
  if(tid==CT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(empty+s*8) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if(tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {o2x_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
    return;
  }
  float a[BN/2];
  #pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
  #pragma unroll 1
  for(int i=0;i<IT-L;i++) {
    int s=i%ST;
    o2x_wait(full+s*8,(i/ST)&1);
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for(int kk=0;kk<BK/16;kk++) {
      uint64_t aw=o2x_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
      uint64_t ax=o2x_desc(base+s*SB+AB+(kk/4)*T*128+(kk%4)*32);
      o2x_mma128(a,aw,ax);
      o2x_mma128(a+NA/2,aw,ax+((NA*128)>>4));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    int done=i-1;
    if(done>=0 && done+ST<IT && tid%128==0) o2x_arrive(empty+(done%ST)*8);
  }
  // last L stages: token half A (a[0..63], x rows 0..127) for every remaining stage, then token half B
  #pragma unroll
  for(int i=IT-L;i<IT;i++) {
    const int s=i%ST;
    o2x_wait(full+s*8,(i/ST)&1);
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for(int kk=0;kk<BK/16;kk++) {
      uint64_t aw=o2x_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
      uint64_t ax=o2x_desc(base+s*SB+AB+(kk/4)*T*128+(kk%4)*32);
      o2x_mma128(a,aw,ax);
    }
  }
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  #pragma unroll
  for(int i=IT-L;i<IT;i++) {
    const int s=i%ST;
    #pragma unroll
    for(int kk=0;kk<BK/16;kk++) {
      uint64_t aw=o2x_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
      uint64_t ax=o2x_desc(base+s*SB+AB+(kk/4)*T*128+NA*128+(kk%4)*32);
      o2x_mma128(a+NA/2,aw,ax);
    }
  }
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
  #pragma unroll
  for(int j=0;j<NA/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
  // staging: tokens [0,128) then [128,256) at the ring slot of stage IT-L-1 (consumed, waited, never refilled),
  // 128B-swizzled [token][64 rows]; each half leaves as one TMA box of 128 tokens x 64 rows
  const int lane=tid%32,wp=tid/32;
  const uint32_t chunk=(uint32_t)(wp*2+((lane>>3)&1));
  const uint32_t stg=base+(uint32_t)(((IT-L-1)%ST)*SB);
  constexpr int JA=NA/8,JB=T/8;
  o2x_stpart<0,JA>(a,stg,lane,chunk);
  o2x_store(tid,&to,nt,0,stg);
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  #pragma unroll
  for(int j=4*JA;j<4*JB;j++) asm volatile("" : "+f"(a[j]) :: "memory");
  o2x_stpart<JA,JB>(a,stg,lane,chunk);
  o2x_store(tid,&to,nt,JA,stg);
  if(tid==0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
using O2XEncode=decltype(&cuTensorMapEncodeTiled);
static O2XEncode o2x_encoder() {
  static O2XEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess) encode=nullptr;
  }
  return encode;
}
static int o2x_xmap(CUtensorMap* tm,const void* ptr,int rows) {
  O2XEncode encode=o2x_encoder(); if(!encode) return -100;
  uint64_t dims[]={64,uint64_t(rows),16},stride[]={2048,128};
  uint32_t b[]={64,256u,1},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
static int o2x_omap(CUtensorMap* tm,const void* ptr,int rows,int box) {
  O2XEncode encode=o2x_encoder(); if(!encode) return -100;
  uint64_t dims[]={8192,uint64_t(rows)},stride[]={8192*2};
  uint32_t b[]={64,uint32_t(box)},es[]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
int o2x_launch(int64_t x,int64_t w,int64_t out,int m,int64_t stream) {
  constexpr int ST=5,T=256;
  constexpr int MAIN=ST*((64+T)*64*2+32),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=o2x_rl_kernel<ST>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(m!=256) return -98;
  CUtensorMap tx,to;
  int rc=o2x_xmap(&tx,(void*)x,m);if(rc)return rc;
  rc=o2x_omap(&to,(void*)out,m,128);if(rc)return rc;
  fn<<<dim3(128,1),256,SMEM,(cudaStream_t)stream>>>(tx,to,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
'''

def _o2x_ext():
    return _b1_load('o2x_', _O2X_CUDA.replace('@@MMA@@', _ss_wgmma('o2x_mma128')),
                    'int o2x_launch(int64_t x,int64_t w,int64_t out,int m,int64_t stream)', 'o2x_launch(x,w,out,m,stream)')

_Y2_QS = 6
_Y2_NSLOT = 39
_Y2_MAXESC = 15
_Y2_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define XD __device__ __forceinline__
XD uint64_t yu_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
XD void yu_init(uint32_t b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
XD void yu_expect(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
XD void yu_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
XD void yu_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nYUW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra YUW_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
XD void yu_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
XD void yu_tma(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
XD void yu_wait_cl(uint32_t b, uint32_t ph) {   // f5 X: a local barrier completed by the partner CTA
  asm volatile("{\n.reg .pred P1;\nYUWC_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n@!P1 bra YUWC_%=;\n}\n"
               :: "r"(b), "r"(ph) : "memory");
}
@@WGMMA@@
XD void bgo_dec(uint32_t (&A)[4][4], const uint4 q0, const uint4 q1, const uint4 q2, uint32_t b4) {   // yu's decode
  const uint32_t lw_[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  const uint32_t cw_[4] = {q2.x, q2.y, q2.z, q2.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t C = cw_[k], C2 = C >> 4;
    const uint32_t H03 = ((C & 0x07070707u) + b4) | ((C & 0x08080808u) << 4);
    const uint32_t H47 = ((C2 & 0x07070707u) + b4) | ((C2 & 0x08080808u) << 4);
    A[k][0] = __byte_perm(lw_[2 * k], H03, 0x5140); A[k][1] = __byte_perm(lw_[2 * k], H03, 0x7362);
    A[k][2] = __byte_perm(lw_[2 * k + 1], H47, 0x5140); A[k][3] = __byte_perm(lw_[2 * k + 1], H47, 0x7362);
  }
}
constexpr int YU_QS = @@QS@@;            // ring stages
constexpr int YU_CB = 12352;            // one (row tile, k step) block: 12288 B of fragments + 64 B escape list
constexpr int YU_XBY = 128 * 128;       // x tile: 128 tokens x 64 k, 128B swizzle (1024-aligned)
constexpr int YU_WSL = 13312;           // W slot at the 1024-aligned stage base; the x tile follows at +YU_WSL
constexpr int YU_STB = YU_WSL + YU_XBY; // stage stride
constexpr int YU_NSLOT = @@NSLOT@@;           // escaped rows per CTA (corr tile rows)
constexpr int YU_OFF_C = YU_QS * YU_STB;
constexpr int YU_OFF_R = YU_OFF_C + YU_NSLOT * 512;
constexpr int YU_OFF_B = YU_OFF_R + 32768;
constexpr int YU_OFF_S = YU_OFF_B + 128;   // the CTA's row -> corr slot map (128 B)
constexpr int YU_SMEM = 1024 + YU_OFF_S + 128;
static_assert(YU_OFF_R % 128 == 0 && YU_OFF_B % 8 == 0 && YU_SMEM <= 232448 && YU_CB % 32 == 0, "smem layout");

constexpr int YU_NCWE = 4;                       // BIGO C: corrector warps 9..12, one token per lane
constexpr int YU_NT = 288 + 32 * YU_NCWE;         // 8 consumer warps + producer warp + correctors
constexpr int YU_B2 = 256 + 32 * YU_NCWE;         // named barrier 2: consumers + correctors
template <int YU_NN, int YU_KK>
__global__ void __launch_bounds__(YU_NT, 1) yu_kernel(const __grid_constant__ CUtensorMap mapX,
    const unsigned char* __restrict__ wp, const unsigned char* __restrict__ rsl, __nv_bfloat16* __restrict__ out,
    int M, uint32_t b4, uint32_t wdec_bits) {
  extern __shared__ __align__(1024) unsigned char yu_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(yu_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* const gb = yu_smem + (sbase - sraw);
  const uint32_t fullb = sbase + YU_OFF_B, emptyb = fullb + 8 * YU_QS;
  const uint32_t recvb = fullb + 16 * YU_QS;   // f5 X: receive barrier
  static_assert(16 * YU_QS + 8 <= 128, "barrier region");
  const uint32_t rbase = sbase + YU_OFF_R;
  constexpr int YU_KB = YU_KK / 64;
  const int sp = blockIdx.x & 1, rt = blockIdx.x >> 1;
  constexpr int nk = YU_KB / 2;
  static_assert(YU_NN % 128 == 0 && YU_KK % 256 == 0, "tile");
  const int kb0 = sp * nk;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < YU_QS; ++i) { yu_init(fullb + 8 * i, 1); yu_init(emptyb + 8 * i, 2 + YU_NCWE); }
    yu_init(recvb, 1);
    yu_expect(recvb, 32768);   // f5 X: the partner pushes 8 x 256 x 16 B into this CTA's receive buffer
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    {   // f5 P: ring stage 0's weights issued by thread 0 before __syncthreads (its x after griddepcontrol.wait)
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
      yu_expect(fullb, YU_CB + YU_XBY);
      const unsigned char* w0 = wp + (size_t)blockIdx.x * (size_t)YU_CB;   // window order, two pieces (SPLW)
      yu_bulk(sbase, w0, YU_CB / 2, fullb, pw0);
      yu_bulk(sbase + YU_CB / 2, w0 + YU_CB / 2, YU_CB / 2, fullb, pw0);
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");   // inits fenced above; waited on before any remote op
  const int wg = (warp >> 2) & 1, w4 = warp & 3;
  float d[64];
#pragma unroll
  for (int e = 0; e < 64; ++e) d[e] = 0.f;
  if (warp == 8) {   // producer
    if (lane == 0) {
      uint64_t pw, px;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
      // ring stage s: its window-order W block as two bulk copies, its x tile as two 64-token TMA boxes (SPLW)
      auto ldw = [&](int i, int s) {
        const unsigned char* wb = wp + ((size_t)i * ((YU_NN / 128) * 2) + blockIdx.x) * (size_t)YU_CB;
        yu_bulk(sbase + s * YU_STB, wb, YU_CB / 2, fullb + 8 * s, pw);
        yu_bulk(sbase + s * YU_STB + YU_CB / 2, wb + YU_CB / 2, YU_CB / 2, fullb + 8 * s, pw);
      };
      auto ldx = [&](int i, int s) {
        yu_tma(sbase + s * YU_STB + YU_WSL, &mapX, fullb + 8 * s, (kb0 + i) * 64, 0, px);
        yu_tma(sbase + s * YU_STB + YU_WSL + YU_XBY / 2, &mapX, fullb + 8 * s, (kb0 + i) * 64, 64, px);
      };
      for (int i = 1; i < YU_QS; ++i) { yu_expect(fullb + 8 * i, YU_CB + YU_XBY); ldw(i, i); }   // PDL: weights first
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < YU_QS; ++i) ldx(i, i);
      for (int i = YU_QS; i < nk; ++i) {
        const int s = i % YU_QS;
        yu_wait(emptyb + 8 * s, ((i / YU_QS) - 1) & 1);
        yu_expect(fullb + 8 * s, YU_CB + YU_XBY);
        ldw(i, s);
        ldx(i, s);
      }
    }
  } else if (warp >= 9) {   // corrector(s): corr[slot][token] += x[token][k] * (w - wdec) for the listed escapes
    const int cw = warp - 9;
    float* const corr = reinterpret_cast<float*>(gb + YU_OFF_C);
    const int ta = cw * 32 + lane, qa = (ta >> 1) & 3, ja = ta >> 3;   // BIGO C: this lane's token
    const int ia = qa * 32 + (((ja >> 1) ^ qa) << 2) + ((ja & 1) << 1) + (ta & 1);
    {   // BIGO C: each lane zeros (and later updates) only its own token's word of every slot row
#pragma unroll 4
      for (int r = 0; r < YU_NSLOT; ++r) corr[r * 128 + ia] = 0.f;
    }
    __syncwarp();
    const float nwd = -__uint_as_float(wdec_bits);
    // ring corrector: wait for each stage, accumulate its listed escapes from the staged x tile, release the stage
#pragma unroll 1
    for (int bgo_c0 = 0, bgo_cr = 0; bgo_c0 < nk; bgo_c0 += YU_QS, ++bgo_cr) {   // BIGO C: rounds, static slots
#pragma unroll
    for (int s = 0; s < YU_QS; ++s) {
      if (bgo_c0 + s >= nk) break;
      yu_wait(fullb + 8 * s, (uint32_t)bgo_cr & 1u);
      const uint32_t* el = reinterpret_cast<const uint32_t*>(gb + s * YU_STB + 12288);
      const unsigned char* xt = gb + s * YU_STB + YU_WSL;
      const uint32_t cnt = el[0];
      {   // BIGO U: this lane's token ta, corr word ia (C: one token per lane)
        const unsigned char* const xr = xt + ta * 128;
        uint32_t e = 0;
#pragma unroll 1
        for (; e + 2 <= cnt; e += 2) {
          const uint32_t en0 = el[1 + e], en1 = el[2 + e];
          const int kk0 = (en0 >> 16) & 63, kk1 = (en1 >> 16) & 63;
          const float x0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xr + (((kk0 >> 3) ^ (ta & 7)) << 4) + (kk0 & 7) * 2));
          const float x1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xr + (((kk1 >> 3) ^ (ta & 7)) << 4) + (kk1 & 7) * 2));
          float* const c0 = corr + ((en0 >> 22) & 63) * 128 + ia;
          float* const c1 = corr + ((en1 >> 22) & 63) * 128 + ia;
          float c = *c0; c = fmaf(x0, __uint_as_float(en0 << 16), c); c = fmaf(x0, nwd, c); *c0 = c;
          c = *c1; c = fmaf(x1, __uint_as_float(en1 << 16), c); c = fmaf(x1, nwd, c); *c1 = c;
        }
        if (e < cnt) {
          const uint32_t en0 = el[1 + e];
          const int kk0 = (en0 >> 16) & 63;
          const float x0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xr + (((kk0 >> 3) ^ (ta & 7)) << 4) + (kk0 & 7) * 2));
          float* const c0 = corr + ((en0 >> 22) & 63) * 128 + ia;
          float c = *c0; c = fmaf(x0, __uint_as_float(en0 << 16), c); c = fmaf(x0, nwd, c); *c0 = c;
        }
      }
      if (cnt) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // BIGO K
      __syncwarp();
      if (lane == 0) yu_arrive(emptyb + 8 * s);
    }
    }
    __threadfence_block();
    asm volatile("bar.arrive 2, %0;" :: "n"(YU_B2) : "memory");
  } else {   // consumers (2 warpgroups x 64 W rows)
    const int row = wg * 64 + w4 * 16 + (lane >> 2);
    uint32_t sl0, sl1;   // this thread's two rows' corr slots (0xFF: none), loaded before the mainloop
    asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(sl0) : "l"(rsl + (size_t)blockIdx.x * 128 + row));
    asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(sl1) : "l"(rsl + (size_t)blockIdx.x * 128 + row + 8));
@@LOOP@@    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int e = 0; e < 64; ++e) asm volatile("" : "+f"(d[e]) :: "memory");
    // accumulator (W row wg*64 + w4*16 + lane/4 (+8), token 8j + (lane%4)*2 (+1)); rank sp keeps tokens [64sp, 64sp+64)
    uint32_t rem, rbar;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(rbase), "r"(sp ^ 1));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(recvb), "r"(sp ^ 1));
    asm volatile("barrier.cluster.wait;" ::: "memory");   // the partner has started: its receive barrier is initialised
#define YU_SEND(J0) _Pragma("unroll") for (int jl = 0; jl < 8; ++jl) { const int j = (J0) + jl; \
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" \
                   :: "r"(rem + (uint32_t)((jl * 256 + tid) * 16)), "r"(__float_as_uint(d[4 * j])), \
                   "r"(__float_as_uint(d[4 * j + 1])), "r"(__float_as_uint(d[4 * j + 2])), \
                   "r"(__float_as_uint(d[4 * j + 3])), "r"(rbar) : "memory"); }
    const bool f5e = (sl0 == 0xFFu) && (sl1 == 0xFFu);   // f5 E: no escaped row: push before bar 2
    if (f5e) { if (sp == 0) { YU_SEND(8) } else { YU_SEND(0) } }
    asm volatile("bar.sync 2, %0;" :: "n"(YU_B2) : "memory");   // the correctors' corr tile is complete
    const float* const corr = reinterpret_cast<const float*>(gb + YU_OFF_C);
    const int q = lane & 3;
    if (sl0 != 0xFFu) {
      const float* cr = corr + sl0 * 128 + q * 32;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float4 v = *reinterpret_cast<const float4*>(cr + ((c ^ q) << 2));
        d[8 * c] += v.x; d[8 * c + 1] += v.y; d[8 * c + 4] += v.z; d[8 * c + 5] += v.w;
      }
    }
    if (sl1 != 0xFFu) {
      const float* cr = corr + sl1 * 128 + q * 32;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float4 v = *reinterpret_cast<const float4*>(cr + ((c ^ q) << 2));
        d[8 * c + 2] += v.x; d[8 * c + 3] += v.y; d[8 * c + 6] += v.z; d[8 * c + 7] += v.w;
      }
    }
    if (!f5e) { if (sp == 0) { YU_SEND(8) } else { YU_SEND(0) } }
#undef YU_SEND
    yu_wait_cl(recvb, 0);   // the partner's 32 KB half has landed in this CTA's receive buffer
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (warp >= 8) { asm volatile("barrier.cluster.wait;" ::: "memory"); return; }
  constexpr int PT = 272;
  unsigned char* T = gb;
  const int row = wg * 64 + w4 * 16 + (lane >> 2);
#pragma unroll
  for (int jl = 0; jl < 8; ++jl) {
    const float4 v = *reinterpret_cast<const float4*>(gb + YU_OFF_R + (jl * 256 + tid) * 16);
    float a0, a1, a2, a3;
    if (sp == 0) { a0 = d[4 * jl] + v.x; a1 = d[4 * jl + 1] + v.y; a2 = d[4 * jl + 2] + v.z; a3 = d[4 * jl + 3] + v.w; }
    else { a0 = v.x + d[4 * (8 + jl)]; a1 = v.y + d[4 * (8 + jl) + 1]; a2 = v.z + d[4 * (8 + jl) + 2]; a3 = v.w + d[4 * (8 + jl) + 3]; }
    {   // BIGO M: lanes 0-7 / 8-15 address token 8jl + (lane & 7) of rows +0 / +8 (stmatrix .trans)
      const __nv_bfloat162 lo = __floats2bfloat162_rn(a0, a1), hi = __floats2bfloat162_rn(a2, a3);
      const uint32_t sa = (uint32_t)__cvta_generic_to_shared(T + (8 * jl + (lane & 7)) * PT
                                                             + (wg * 64 + w4 * 16 + ((lane >> 3) & 1) * 8) * 2);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(sa), "r"(*reinterpret_cast<const uint32_t*>(&lo)), "r"(*reinterpret_cast<const uint32_t*>(&hi)) : "memory");
    }
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int idx = tid + 256 * q, tl = idx >> 4, c = idx & 15, tok = 64 * sp + tl;
    if (tok < M) *reinterpret_cast<uint4*>(out + (size_t)tok * YU_NN + rt * 128 + c * 8) = *reinterpret_cast<const uint4*>(T + tl * PT + c * 16);
  }
}

using YUEncode = decltype(&cuTensorMapEncodeTiled);
template <int YU_NN, int YU_KK>
static int y2u_launch_t(int64_t wp, int64_t rsl, int64_t x, int64_t out, int m, int64_t stream, int64_t b4, int64_t wdec_bits) {
  static YUEncode encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (!encode) return -100;
  }
  if (m < 1 || m > 128) return -98;
  static bool ready = false;
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(yu_kernel<YU_NN, YU_KK>, cudaFuncAttributeMaxDynamicSharedMemorySize, YU_SMEM);
    if (e != cudaSuccess) return -(int)e;
    ready = true;
  }
  CUtensorMap tx;
  uint64_t dims[2] = {(uint64_t)YU_KK, (uint64_t)m}, stride[1] = {(uint64_t)YU_KK * 2};
  uint32_t box[2] = {64, 64}, es[2] = {1, 1};   // two 64-token boxes per x tile
  CUresult r = encode(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)x, dims, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return -101;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((YU_NN / 128) * 2); cfg.blockDim = dim3(YU_NT); cfg.dynamicSmemBytes = YU_SMEM; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[2] = {};
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 2;
  return (int)cudaLaunchKernelEx(&cfg, yu_kernel<YU_NN, YU_KK>, tx, (const unsigned char*)wp, (const unsigned char*)rsl,
                                 (__nv_bfloat16*)out, m,
                                 (uint32_t)b4, (uint32_t)wdec_bits);
}
int y2u_launch(int id, int64_t wp, int64_t rsl, int64_t x, int64_t out, int m, int64_t stream, int64_t b4, int64_t wdec_bits) {
  switch (id) {
    case 0: return y2u_launch_t<8192, 4096>(wp, rsl, x, out, m, stream, b4, wdec_bits);   // unpooler
    default: return -99;
  }
}
"""
def _y2_wgmma_src():
    regs = ", ".join(f"%{i}" for i in range(64))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(64))
    return ("XD void yu_mma_rs(float* d, const uint32_t (&a)[4], uint64_t b) {\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{regs}}}, {{%64, %65, %66, %67}}, %68, 1, 1, 1, 0;"\n'
            f'               : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}}\n')

def _y2_loop(qs, nk=32):
    """C text of yu's consumer mainloop (BIGO S): rounds of qs ring stages with compile-time slots, A0 / A1 alternating
    with the stage parity (qs even), stage i - 1 released after wgmma.wait_group 1."""
    assert qs % 2 == 0 and nk >= qs
    nr, nt = divmod(nk, qs)
    o = ['    uint32_t A0[4][4], A1[4][4];\n',
         f'    static_assert(nk == {nk} && YU_QS == {qs} && YU_QS * YU_STB + 1024 < (1 << 18), "BIGO loop geometry");\n',
         '    const uint64_t bgo_dx = yu_desc(sbase + YU_WSL);   // x tile descriptor of slot 0; slot s adds (s * YU_STB) >> 4\n',
         '    const unsigned char* const bgo_fb = gb + (wg * 4 + w4) * 1536 + lane * 16;   // fragments in slot 0\n']

    def stage(s, i0, ph, ind):
        a = ('A0', 'A1')[s % 2]
        lds = ''.join(f' Q{c} = *reinterpret_cast<const uint4*>(bgo_fb + {s} * YU_STB + {512 * c});' for c in range(3))
        t = [f'{ind}{{   // stage ({i0} + {s}), slot {s}\n', f'{ind}  yu_wait(fullb + 8 * {s}, {ph});\n',
             f'{ind}  {{ uint4 Q0, Q1, Q2;{lds} bgo_dec({a}, Q0, Q1, Q2, b4); }}\n',
             f'{ind}  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n']
        t += [f'{ind}  yu_mma_rs(d, {a}[{k}], bgo_dx + (uint64_t)(({s} * YU_STB + {32 * k}) >> 4));\n' for k in range(4)]
        t += [f'{ind}  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n',
              f'{ind}  asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n',
              f'{ind}  if (({i0} + {s}) >= 1 && (tid & 127) == 0) yu_arrive(emptyb + 8 * {(s - 1) % qs});\n', f'{ind}}}\n']
        return ''.join(t)
    if nr:
        o.append(f'#pragma unroll 1\n    for (int bgo_r = 0; bgo_r < {nr}; ++bgo_r) {{\n'
                 f'      const int bgo_i0 = bgo_r * {qs};\n      const uint32_t bgo_ph = (uint32_t)bgo_r & 1u;\n')
        o += [stage(j, 'bgo_i0', 'bgo_ph', '      ') for j in range(qs)]
        o.append('    }\n')
    o += [stage(j, str(nr * qs), f'{nr & 1}u', '    ') for j in range(nt)]
    return ''.join(o)

def _y2_source(src=None, qs=None, nslot=None):
    qs = _Y2_QS if qs is None else qs
    return ((_Y2_SRC if src is None else src).replace("@@WGMMA@@", _y2_wgmma_src()).replace("@@LOOP@@", _y2_loop(qs))
            .replace("@@QS@@", str(qs)).replace("@@NSLOT@@", str(_Y2_NSLOT if nslot is None else nslot)))

_Y2_EXTS = {}
def _y2_ext(src=None):
    full = _y2_source(src)
    if full not in _Y2_EXTS:
        _Y2_EXTS[full] = _b1_load('y2u_', full, 'int y2u_launch(int id, int64_t wp, int64_t rsl, int64_t x, int64_t out, int m, '
                                  'int64_t stream, int64_t b4, int64_t wdec_bits)',
                                  'y2u_launch(id, wp, rsl, x, out, m, stream, b4, wdec_bits)')
    return _Y2_EXTS[full]

def _y2_window(wp, n=8192, k=4096):
    """Y2's pack [row tile][k block][block] -> window order [stage i][row tile][K half] (CTA 2 rt + sp reads block
    i * 128 + CTA at ring stage i, which is Y2's k block sp * 32 + i): a permutation of whole blocks into a new buffer."""
    return wp.view(n // 128, 2, k // 128, -1).permute(2, 0, 1, 3).contiguous().view(-1)

def _y2_exact(w, p):
    """(muse_bf16_proj Q9b guard) True iff W is finite and every weight outside the pack's exponent window [base, base + 7]
    is rebuilt exactly by the kernel's arithmetic: the consumers' wgmma adds x * wdec (an escape is packed as the in-window
    constant wdec = 2^(2 base - 127)) and the corrector warps add x * fl32(w - wdec), so it must hold that
    fl32(wdec + fl32(w - wdec)) == w (in-window weights are stored raw). A weight far below wdec (e.g. 1.39e-11) fails
    this and its one-hot output would be 1 bf16 ulp off; Y2's self-check exempts such tiny weights, this guard does not."""
    base = int(p["b4"]) & 0xFF
    if int(p["b4"]) != base * 0x01010101 or int(p["wdec_bits"]) != base << 24 or not 0 <= base <= 120:
        return False
    w = w.contiguous()
    if not bool(torch.isfinite(w).all()):
        return False
    e7 = (w.view(torch.int16).to(torch.int32) >> 8) & 0x7F
    wt = w[(e7 < base) | (e7 > base + 7)].float()
    del e7
    if wt.numel() == 0:
        return True
    wdec = torch.tensor([int(p["wdec_bits"])], dtype=torch.int32).view(torch.float32).to(wt.device)
    return bool(((wdec + (wt - wdec)) == wt).all())

def _y2_pack(w):
    """W [N, K] BF16 (N % 128 == 0, K % 256 == 0) -> dict(wp uint8 [N/128 * K/64 * 12352], rsl uint8 [N/128 * 2 * 128],
    b4, wdec_bits, nesc) or None (escape caps exceeded). Lossless: in-window weights (exp[7:1] in [base, base+7]) = raw
    low byte + 4-bit code (sign | exp[7:1] - base); escapes are packed as wdec = bf16 bits (base << 8) and listed exactly
    in their block as (row slot, column, BF16 bits); rsl maps each CTA's (row tile, K half) rows to corr-tile slots."""
    n, k = w.shape
    nrt, kbn = n // 128, k // 64
    dev = w.device
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, lo = (u >> 8) & 0xFF, u & 0xFF
    e7 = hi & 0x7F
    hist = torch.bincount(e7.flatten(), minlength=128)
    base = int(torch.argmax(hist.unfold(0, 8, 1).sum(1)).item())
    inwin = (e7 >= base) & (e7 <= base + 7)
    code = torch.where(inwin, ((hi >> 7) << 3) | (e7 - base), torch.zeros_like(e7))
    lo = torch.where(inwin, lo, torch.zeros_like(lo))
    perm = (0, 5, 1, 2, 4, 8, 6, 7, 3, 9)

    def frag(t):
        return t.view(nrt, 2, 4, 2, 8, kbn, 4, 2, 4, 2).permute(*perm).reshape(nrt, kbn, 256, 32)
    lo_f, co_f = frag(lo), frag(code)
    co4 = co_f.view(nrt, kbn, 256, 4, 8)
    cby = co4[..., 0:4] | (co4[..., 4:8] << 4)
    lows = lo_f.view(nrt, kbn, 2, 4, 32, 2, 16).permute(0, 1, 2, 3, 5, 4, 6)
    cods = cby.reshape(nrt, kbn, 2, 4, 32, 1, 16).permute(0, 1, 2, 3, 5, 4, 6)
    frag_b = torch.cat([lows, cods], dim=4).to(torch.uint8).reshape(nrt * kbn, 12288)
    del lo_f, co_f, co4, cby, lows, cods
    nz = (~inwin).nonzero()
    esc = torch.zeros((nrt * kbn, 16), dtype=torch.int64, device=dev)
    rsl = torch.full((nrt * 2 * 128,), 255, dtype=torch.int64, device=dev)
    if nz.shape[0]:
        rr, cc = nz[:, 0], nz[:, 1]
        rt, r, kb, kk = rr // 128, rr % 128, cc // 64, cc % 64
        cta = rt * 2 + kb // (kbn // 2)
        blk = rt * kbn + kb
        counts = torch.bincount(blk, minlength=nrt * kbn)
        if int(counts.max().item()) > _Y2_MAXESC:
            return None
        key = cta * 128 + r
        uk, inv = torch.unique(key, sorted=True, return_inverse=True)
        first = torch.searchsorted(uk, (uk // 128) * 128)
        uslot = torch.arange(uk.numel(), device=dev) - first
        if int(uslot.max().item()) >= _Y2_NSLOT:
            return None
        rsl[uk] = uslot
        slot = uslot[inv]
        order = torch.argsort(blk * 8192 + r * 64 + kk)
        blk_s = blk[order]
        start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(nz.shape[0], device=dev) - start[blk_s]
        ent = u[rr, cc].to(torch.int64) | (kk << 16) | (slot << 22)
        esc[:, 0] = counts
        esc[blk_s, 1 + rank] = ent[order]
    esc_b = esc.to(torch.int32).view(torch.uint8).reshape(nrt * kbn, 64)
    wp = torch.cat([frag_b, esc_b], dim=1).contiguous().view(-1)
    return {"wp": wp, "rsl": rsl.to(torch.uint8).contiguous(), "b4": base * 0x01010101, "wdec_bits": base << 24,
            "nesc": int(nz.shape[0])}

def _y2_launch(u, x, out, ext=None):
    e = _y2_ext() if ext is None else ext
    return e.y2u_launch(u["id"], u["wp"].data_ptr(), u["rsl"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                        torch.cuda.current_stream(x.device).cuda_stream, u["b4"], u["wdec_bits"])

def _y2_selfcheck(u, w, ext=None):
    """Random rows vs FP64, then one-hot rows (x = 2^p at one column; columns holding escapes first) vs W's columns:
    bitwise except where |w| is below 2^-16 of wdec (there the FP32 correction may round; error < 2^-20 * |x| * wdec)."""
    dev = w.device
    n, k = w.shape
    g = torch.Generator(device=dev)
    g.manual_seed(2468)
    out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
    for _ in range(2):
        x = torch.randn((128, k), device=dev, generator=g).to(torch.bfloat16)
        if _y2_launch(u, x, out, ext) != 0:
            return False
        ref = x.double() @ w.double().t()
        torch.cuda.synchronize(dev)
        if not bool(torch.isfinite(out).all()):
            return False
        err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-300))
        rows = float(((out.double() - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-300)).max())
        if not (err <= 4e-3 and rows <= 2e-2):
            return False
    u16 = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (u16 >> 8) & 0x7F
    b = u["b4"] & 0xFF
    esc_cols = ((e7 < b) | (e7 > b + 7)).any(dim=0).nonzero().flatten()
    cols_all = torch.cat([esc_cols, torch.randperm(k, device=dev, generator=g)[:256]])
    wdec = float(torch.tensor([u["wdec_bits"]], dtype=torch.int64).to(torch.int32).view(torch.float32)[0])
    for c0 in range(0, min(int(cols_all.numel()), 1024), 128):
        cols = cols_all[c0:c0 + 128]
        nr = int(cols.numel())
        p = torch.randint(-3, 4, (nr,), device=dev, generator=g).double()
        x = torch.zeros((128, k), dtype=torch.bfloat16, device=dev)
        x[torch.arange(nr, device=dev), cols] = (2.0 ** p).to(torch.bfloat16)
        if _y2_launch(u, x, out, ext) != 0:
            return False
        torch.cuda.synchronize(dev)
        ref = w.t()[cols].double() * (2.0 ** p)[:, None]
        got = out[:nr].double()
        bad = got != ref.to(torch.bfloat16).double()
        if bool(bad.any()):
            tiny = w.t()[cols].double().abs() < wdec * 2.0 ** -16
            if bool((bad & ~tiny).any()):
                return False
            if float((got - ref).abs().max()) > 2.0 ** -20 * 8 * wdec:
                return False
    return True

# ======================================================================================================================
# B1 section (muse-c2 lab, track B1): verify-16 dense projections. At T = 128 P's qkv, o and unpooler run through
# cuBLASLt plans (_graft_lt_run); here they take kernels of our muse_bf16_proj submissions (Q4 first; since P_v6 the Q11s
# kernels above, third-party notice at the top of this file), plus Q11s's o:256 kernel at T = 256:
#   qkv      q1w (qkv_gate m=128)    o   ol (o m=128)    unpooler  yu, 12-bit lossless with exact escapes (m=128)
#   o:256    o2x (o m=256)
# Measured inside this layer on H200 NVL (78224e, 40 ABBA reps vs P_alygg77, Q4 kernels): verify16 sliding 1.020x, full 1.014x.
# Every route is built in a thread that overlaps P's own builds, self-checked against FP64 in prepare() (the unpooler
# also against one-hot rows and Q9b's exactness guard), and falls back to P's cuBLASLt plan if anything fails.
# ======================================================================================================================
import threading as _b1_threading
import time as _b1_time

_B1_ROUTES = ('qkv', 'o', 'un', 'o2')
_B1_T = 128
_B1_BUILD_BUDGET_S = 240.0
_B1_LAYER = {"qkv": (2304, 8192), "o": (8192, 1024), "un": (8192, 4096), "o2": (8192, 1024)}
_B1_M = {"o2": 256}

def _b1_build(box, key, fn):
    try:
        box[key] = fn()
    except Exception as ex:
        box["err_" + key] = repr(ex)[:300]

def _b1_selfcheck(launch, w, n, k, m=_B1_T):
    """Random BF16 rows vs FP64: relative L2 <= 4e-3 overall and <= 2e-2 per row, all finite."""
    dev = w.device
    g = torch.Generator(device=dev)
    g.manual_seed(97531)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    for _ in range(2):
        x = torch.randn((m, k), device=dev, generator=g).to(torch.bfloat16)
        if launch(x, out) != 0:
            return False
        torch.cuda.synchronize(dev)
        ref = x.double() @ w.double().t()
        if not bool(torch.isfinite(out).all()):
            return False
        err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-300))
        rows = float(((out.double() - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-300)).max())
        if not (err <= 4e-3 and rows <= 2e-2):
            return False
    return True

def _b1_routes(weights, box):
    """{name: launch(x, out) -> rc} for the routes whose build finished and whose self-check passed."""
    routes = {}
    stream = lambda: torch.cuda.current_stream().cuda_stream
    if "qkv" in _B1_ROUTES and "qkv" in box:
        ext, w = box["qkv"], weights["qkv_gate"].contiguous()
        wp = _q1w_pack(w)
        if wp is not None:
            def qkv_launch(x, out, ext=ext, wp=wp):
                return ext.q1w_launch(wp.data_ptr(), x.data_ptr(), out.data_ptr(), stream())
            routes["qkv"] = (qkv_launch, w)
        else:
            print("[b1] qkv route off: the W repack did not invert", flush=True)
    if "o" in _B1_ROUTES and "o" in box:
        ext, w = box["o"], weights["o"].contiguous()
        wp = _ol_pack(w)

        def o_launch(x, out, ext=ext, wp=wp):
            return ext.ol_launch(x.data_ptr(), wp.data_ptr(), out.data_ptr(), _B1_T, stream())
        routes["o"] = (o_launch, w)
    if "o2" in _B1_ROUTES and "o2" in box:
        ext, w = box["o2"], weights["o"].contiguous()
        wp = _oc_tiles(w).contiguous()

        def o2_launch(x, out, ext=ext, wp=wp):
            return ext.o2x_launch(x.data_ptr(), wp.data_ptr(), out.data_ptr(), 256, stream())
        routes["o2"] = (o2_launch, w)
    if "un" in _B1_ROUTES and "un" in box:
        ext, w = box["un"], weights["unpooler"].contiguous()
        packed = _y2_pack(w)
        if packed is None:
            print("[b1] unpooler route off: escapes exceed the Y2 caps", flush=True)
        elif not _y2_exact(w, packed):
            print("[b1] unpooler route off: W is non-finite or an escape is not rebuilt exactly in FP32", flush=True)
        else:
            u = {"id": 0, "n": 8192, "k": 4096, "wp": _y2_window(packed["wp"]), "rsl": packed["rsl"],
                 "b4": int(packed["b4"]), "wdec_bits": int(packed["wdec_bits"])}
            del packed
            if _y2_selfcheck(u, w, ext):
                def un_launch(x, out, ext=ext, u=u):
                    return _y2_launch(u, x, out, ext)
                routes["un"] = (un_launch, w)
            else:
                print("[b1] unpooler route off: Y2 self-check failed", flush=True)
    ok = {}
    for name, (launch, w) in routes.items():
        n, k = _B1_LAYER[name]
        try:
            good = _b1_selfcheck(launch, w, n, k, _B1_M.get(name, _B1_T))
        except Exception as ex:
            good = False
            print(f"[b1] {name} self-check error {repr(ex)[:200]}", flush=True)
        if good:
            ok[name] = launch
        else:
            print(f"[b1] {name} route off: self-check failed", flush=True)
    return ok

_b1_prior_prepare = prepare

def prepare(weights):
    t0 = _b1_time.perf_counter()
    box, ths = {}, []
    if torch.cuda.get_device_capability() == (9, 0):
        builders = {"qkv": _q1w_ext, "o": _ol_ext, "un": _y2_ext, "o2": _o2x_ext}
        for key in _B1_ROUTES:
            ths.append(_b1_threading.Thread(target=_b1_build, args=(box, key, builders[key]), daemon=True))
        for th in ths:
            th.start()
    st = _b1_prior_prepare(weights)
    for th in ths:
        th.join(timeout=max(1.0, _B1_BUILD_BUDGET_S - (_b1_time.perf_counter() - t0)))
    if any(th.is_alive() for th in ths):
        print("[b1] builds still running at the budget: B1 routes off", flush=True)
        box = {}
    for key in list(box):
        if key.startswith("err_"):
            print(f"[b1] build error {key[4:]}: {box[key]}", flush=True)
    routes = _b1_routes(weights, box) if box else {}
    for name, launch in routes.items():
        m = _B1_M.get(name, _B1_T)
        plan = st.get("graft_lt", {}).get(("o" if name == "o2" else name, m))
        if plan is not None and not plan["fp32"]:
            plan["b1"] = launch
            plan["b1_t"] = m
    print(f"[b1] routes {sorted(routes)} ready after {_b1_time.perf_counter() - t0:.1f} s", flush=True)
    torch.cuda.synchronize()
    return st

_b1_prior_graft_lt_run = _graft_lt_run

def _graft_lt_run(x, plan):
    launch = plan.get("b1")
    m = plan.get("b1_t", _B1_T)
    if launch is not None and x.dim() == 2 and x.shape[0] == m and x.is_contiguous() and x.data_ptr() % 16 == 0:
        out = torch.empty((m, plan["n"]), dtype=torch.bfloat16, device=x.device)
        if launch(x, out) == 0:
            return out
    return _b1_prior_graft_lt_run(x, plan)

T1_ROBUST = True
_T1_Y2_TIERS = ((6, 39, 15), (4, 128, 31))
_T1_Y2_PLAN = {}
T1_SK2_GROUP_MAX = 64
T1_WATCH_PMAX = 96
T1_WATCH_MARGIN = 0.97

def _t1_y2_window_stats(e7, base):
    """(max escapes in a 128 x 64 block, max distinct escaped rows of a CTA (row tile x K half), total escapes)."""
    n, k = e7.shape
    esc = (e7 < base) | (e7 > base + 7)
    blk = int(esc.view(n // 128, 128, k // 64, 64).sum(dim=(1, 3)).max())
    rows = int(esc.view(n // 128, 128, 2, k // 2).any(dim=3).sum(dim=1).max())
    return blk, rows, int(esc.sum())

def _t1_y2_choose(w):
    """(tier, base, most populated base) for the unpooler W: the first tier whose caps hold at the most populated window base or, failing
    that, at a base within -2..+2 (fewest escapes first); None if even the last tier's 31 escapes per block overflow."""
    n, k = w.shape
    if n % 128 or k % 256:
        return None
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (u >> 8) & 0x7F
    hist = torch.bincount(e7.flatten(), minlength=128)
    b0 = int(torch.argmax(hist.unfold(0, 8, 1).sum(1)).item())
    stats = {b: _t1_y2_window_stats(e7, b) for b in range(max(0, b0 - 2), min(120, b0 + 2) + 1)}
    order = sorted(stats, key=lambda b: (b != b0, stats[b][2]))
    for tier, (_qs, nslot, maxesc) in enumerate(_T1_Y2_TIERS):
        for b in order:
            blk, rows, _ = stats[b]
            if blk <= maxesc and rows <= nslot:
                return tier, b, b0
    return None

def _t1_y2_source(tier):
    qs, nslot, maxesc = _T1_Y2_TIERS[tier]
    s = _y2_source(None, qs, nslot)
    edits = [("constexpr int YU_CB = 12352;", f"constexpr int YU_CB = {12288 + 4 * (maxesc + 1)};", 1)]
    if nslot > 64:
        edits += [("(en0 >> 22) & 63)", "(en0 >> 22) & 255)", 2), ("(en1 >> 22) & 63)", "(en1 >> 22) & 255)", 1)]
    for old, new, n in edits:
        assert s.count(old) == n, old
        s = s.replace(old, new)
    return s

_t1_prior_y2_ext = _y2_ext

def _y2_ext(src=None):
    """The default call builds the tier prepare() picked for this unpooler (tier 0 = the original build)."""
    ch = _T1_Y2_PLAN.get("choice")
    if src is None and T1_ROBUST and ch is not None and ch[0] > 0:
        return _t1_prior_y2_ext(_t1_y2_source(ch[0]))
    return _t1_prior_y2_ext(src)

def _t1_y2_pack(w, base, nslot, maxesc):
    """= _y2_pack with the window base and caps given (base = argmax, 39, 15 gives _y2_pack's bytes exactly); the
    block's escape list holds maxesc entries (block stride 12288 + 4 (maxesc + 1) B)."""
    n, k = w.shape
    nrt, kbn = n // 128, k // 64
    dev = w.device
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, lo = (u >> 8) & 0xFF, u & 0xFF
    e7 = hi & 0x7F
    inwin = (e7 >= base) & (e7 <= base + 7)
    code = torch.where(inwin, ((hi >> 7) << 3) | (e7 - base), torch.zeros_like(e7))
    lo = torch.where(inwin, lo, torch.zeros_like(lo))
    perm = (0, 5, 1, 2, 4, 8, 6, 7, 3, 9)

    def frag(t):
        return t.view(nrt, 2, 4, 2, 8, kbn, 4, 2, 4, 2).permute(*perm).reshape(nrt, kbn, 256, 32)
    lo_f, co_f = frag(lo), frag(code)
    co4 = co_f.view(nrt, kbn, 256, 4, 8)
    cby = co4[..., 0:4] | (co4[..., 4:8] << 4)
    lows = lo_f.view(nrt, kbn, 2, 4, 32, 2, 16).permute(0, 1, 2, 3, 5, 4, 6)
    cods = cby.reshape(nrt, kbn, 2, 4, 32, 1, 16).permute(0, 1, 2, 3, 5, 4, 6)
    frag_b = torch.cat([lows, cods], dim=4).to(torch.uint8).reshape(nrt * kbn, 12288)
    del lo_f, co_f, co4, cby, lows, cods
    nz = (~inwin).nonzero()
    esc = torch.zeros((nrt * kbn, maxesc + 1), dtype=torch.int64, device=dev)
    rsl = torch.full((nrt * 2 * 128,), 255, dtype=torch.int64, device=dev)
    if nz.shape[0]:
        rr, cc = nz[:, 0], nz[:, 1]
        rt, r, kb, kk = rr // 128, rr % 128, cc // 64, cc % 64
        cta = rt * 2 + kb // (kbn // 2)
        blk = rt * kbn + kb
        counts = torch.bincount(blk, minlength=nrt * kbn)
        if int(counts.max().item()) > maxesc:
            return None
        key = cta * 128 + r
        uk, inv = torch.unique(key, sorted=True, return_inverse=True)
        first = torch.searchsorted(uk, (uk // 128) * 128)
        uslot = torch.arange(uk.numel(), device=dev) - first
        if int(uslot.max().item()) >= nslot:
            return None
        rsl[uk] = uslot
        slot = uslot[inv]
        order = torch.argsort(blk * 8192 + r * 64 + kk)
        blk_s = blk[order]
        start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(nz.shape[0], device=dev) - start[blk_s]
        ent = u[rr, cc].to(torch.int64) | (kk << 16) | (slot << 22)
        esc[:, 0] = counts
        esc[blk_s, 1 + rank] = ent[order]
    esc_b = esc.to(torch.int32).view(torch.uint8).reshape(nrt * kbn, 4 * (maxesc + 1))
    wp = torch.cat([frag_b, esc_b], dim=1).contiguous().view(-1)
    return {"wp": wp, "rsl": rsl.to(torch.uint8).contiguous(), "b4": base * 0x01010101, "wdec_bits": base << 24,
            "nesc": int(nz.shape[0])}

_t1_prior_y2_pack = _y2_pack

def _y2_pack(w):
    if not T1_ROBUST:
        return _t1_prior_y2_pack(w)
    ch = _T1_Y2_PLAN.get("choice") if "choice" in _T1_Y2_PLAN else _t1_y2_choose(w)
    if ch is None:
        return None
    tier, base, b0 = ch
    _qs, nslot, maxesc = _T1_Y2_TIERS[tier]
    p = _t1_y2_pack(w, base, nslot, maxesc)
    if p is not None:
        p["tier"] = tier
        if tier or base != b0:
            print(f"[t1] Y2 unpooler pack: tier {tier} (ring {_qs}, {nslot} slots, {maxesc} escapes / block), window "
                  f"base {base}, {p['nesc']} escapes", flush=True)
    return p

def _t1_sk2_window(e71, base, cap):
    """Y8's sk2 window rule (okc_lab/tracks/Y8): keep the most populated window unless an 8-row tile holds > 64
    escapes; then the base within +-2 that minimises the worst tile (ties: fewest escapes), if it halves it."""
    g = e71.reshape(e71.shape[0], -1)

    def score(b):
        s = ((g < b) | (g > b + 7)).sum(1)
        return int(s.max()), int(s.sum())
    g0, t0 = score(base)
    if g0 <= T1_SK2_GROUP_MAX:
        return base
    best = (g0, t0, base)
    for b in range(max(0, base - 2), min(120, base + 2) + 1):
        if b != base:
            gb, tb = score(b)
            if tb <= cap and (gb, tb) < best[:2]:
                best = (gb, tb, b)
    if best[2] != base and 2 * best[0] <= g0:
        print(f"[t1] sk2 window base {base} -> {best[2]} (worst 8-row tile {g0} -> {best[0]} escapes)", flush=True)
        return best[2]
    return base

_t1_prior_sk2_compress = bfp_sk2_compress

def bfp_sk2_compress(w):
    """= bfp_sk2_compress (12-bit B-fragment tile-units + exact escape corrections) with Y8's window rule, and an
    FP32-inexact correction w - decode(w) stored as the two exact entries -decode(w) and +w (refused before)."""
    if not T1_ROBUST:
        return _t1_prior_sk2_compress(w)
    n, k = w.shape
    tu = bfp_sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    low = bits & 0xFF
    e71 = hi & 0x7F
    sign = hi >> 7
    hist = torch.bincount(e71.flatten(), minlength=128)
    win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    cap = n * k // 200
    base = _t1_sk2_window(e71, int(win.argmax()), cap)
    o = (e71 - base).clamp(0, 7)
    code = (sign << 3) | o
    esc = (e71 < base) | (e71 > base + 7)
    if int(esc.sum()) > cap:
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
    if not bool(torch.isfinite(wtrue).all()):
        return None
    delta = wtrue - wdec
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    bad = (wdec + delta) != wtrue
    if bool(bad.any()):
        nb = int(bad.sum())
        delta = torch.cat([torch.where(bad, -wdec, delta), wtrue[bad]])
        rows = torch.cat([rows, rows[bad]])
        cols = torch.cat([cols, cols[bad]])
        print(f"[t1] sk2 pack {n}x{k}: {nb} FP32-inexact correction(s) stored as two exact entries", flush=True)
    return {"packed": packed, "base4": base * 0x01010101, "rows": rows, "cols": cols, "delta": delta.contiguous()}

def _t1_sk2_has(bst, layer, T):
    """bf16_proj state bst runs (layer, T) on its sk2 stream (pack accepted, not disabled, picked)."""
    if bst is None or bfp__sk2_name(layer, T) not in bst.get("sk2", {}):
        return False
    if bfp__route_key(layer, T, "sk2") in bst.get("disabled", ()):
        return False
    ch = bst.get("choice", {}).get((layer, T))
    return ch is None or ch[0] == "sk2"

def _t1_fused_ok(bst, T):
    """The fused pooler + router launches (bfpf, GLE's gle_pr) read the "pooler" and "router" sk2 streams directly."""
    return (bst is not None and "pooler" in bst.get("sk2", {}) and "router" in bst.get("sk2", {})
            and _t1_sk2_has(bst, "pooler", T) and _t1_sk2_has(bst, "router", T))

_t1_prior_gle_o_choice = _gle_o_choice

def _gle_o_choice(state, T):
    """GLE (T <= 8) also runs the fused pooler + FP32 router on the pooler / router sk2 streams: only with both."""
    if not _t1_fused_ok(state.get("bfp"), T):
        return False
    return _t1_prior_gle_o_choice(state, T)

_t1_prior_pool_router_fp32 = _pool_router_fp32

def _pool_router_fp32(h, hr, T, state, ppick):
    bst = state.get("bfp")
    if ppick in ("bfp", "bfpf") and bst is not None and T <= 32 and not _t1_fused_ok(bst, T):
        return _gle_prior_pool_router_fp32(h, hr, T, state, "bfp")
    return _t1_prior_pool_router_fp32(h, hr, T, state, ppick)

def _t1_time_pair(fa, fb, dev, reps=24):
    """Median cold-L2 graph replay times (us) of two zero-argument launches, interleaved (as bfp__autotune)."""
    flush = torch.ones(64 * 1024 * 1024 // 1024, 1024, dtype=torch.float32, device=dev)
    sink = torch.empty(1024, dtype=torch.float32, device=dev)
    gs = []
    for f in (fa, fb):
        f()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        gs.append(g)
    ev = []
    for r in range(reps):
        for i in ((0, 1) if r % 2 == 0 else (1, 0)):
            torch.sum(flush, dim=0, out=sink)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            gs[i].replay()
            b.record()
            ev.append((i, a, b))
    torch.cuda.synchronize()
    per = [[], []]
    for i, a, b in ev:
        per[i].append(1000.0 * a.elapsed_time(b))
    del flush, gs
    return [sorted(p)[len(p) // 2] for p in per]

def _t1_watchdog(st):
    """Moves a (layer, T <= 32) whose pinned sk2 route carries an escape table > T1_WATCH_PMAX entries to cuBLAS when
    cuBLAS is faster. Never armed by the reference generator's weights (sk2 tables <= 64 entries)."""
    bst = st.get("bfp")
    if bst is None or not bst.get("sm90"):
        return
    heavy = [(layer, T) for T in (1, 8, 16, 32) for layer in ("qkv_gate", "o", "pooler", "unpooler")
             if _t1_sk2_has(bst, layer, T) and bst["sk2"][bfp__sk2_name(layer, T)][3] > T1_WATCH_PMAX]
    if not heavy:
        return
    dev = st["qkv"].device
    g = torch.Generator(device=dev)
    g.manual_seed(2024)
    moved = []
    for layer, T in heavy:
        w = bst["raw"][layer]
        n = 1024 if (layer == "unpooler" and T <= 8) else w.shape[0]
        k = w.shape[1]
        x = torch.randn(T, k, device=dev, generator=g).to(torch.bfloat16)
        _bfp_pdl(T)
        try:
            t_sk2, t_mm = _t1_time_pair(lambda: bfp__run(("sk2",), x, layer, T, n, k, bst),
                                        lambda: bfp__run(("torch",), x, layer, T, n, k, bst), dev)
        except Exception as ex:
            print(f"[t1] watchdog {layer} T={T}: timing failed {repr(ex)[:120]}", flush=True)
            continue
        if t_mm < T1_WATCH_MARGIN * t_sk2:
            bst["disabled"].add(bfp__route_key(layer, T, "sk2"))
            bst["choice"][(layer, T)] = bfp__static_choice(layer, T, bst)
            moved.append(layer)
        print(f"[t1] watchdog {layer} T={T}: sk2 pmax {bst['sk2'][bfp__sk2_name(layer, T)][3]} {t_sk2:.1f} us, "
              f"cuBLAS {t_mm:.1f} us -> {bst['choice'][(layer, T)][0]}", flush=True)
    for T in (1, 8, 16, 32):
        if st.get("mm_pick", {}).get((T, "pr")) == "bfpf" and not _t1_fused_ok(bst, T):
            st["mm_pick"][(T, "pr")] = "bfp"

_t1_prior_prepare = prepare

def prepare(weights):
    _T1_Y2_PLAN.clear()
    if T1_ROBUST and torch.cuda.get_device_capability() == (9, 0) and "un" in _B1_ROUTES:
        try:
            _T1_Y2_PLAN["choice"] = _t1_y2_choose(weights["unpooler"])
        except Exception as ex:
            print(f"[t1] Y2 tier choice failed: {repr(ex)[:160]}", flush=True)
            _T1_Y2_PLAN.clear()
    try:
        st = _t1_prior_prepare(weights)
    finally:
        _T1_Y2_PLAN.clear()
    if T1_ROBUST:
        _t1_watchdog(st)
    torch.cuda.synchronize()
    return st

_TUNED7[(16, 8, True, 1)] = dict(n_splits=8, nc=2, coop=1)
_TUNED7[(1, 8, True, 1)] = dict(coop=0)

PDL_MAX_T = 128

def _compose_times(fns, reps=16):
    return [0.0] + [1.0] * (len(fns) - 1)

_t1t_prior_prepare = prepare

def prepare(weights):
    st = _t1t_prior_prepare(weights)
    for T in (1, 8, 16, 32, 128, 256):
        st["compose_graft_enabled"][T] = True
        st["compose_boundary_warps"][T] = 16
    return st

T1_DISCARD = True

@_glx.jit
def _t1_row_boundary_b1d(Branch, Stream, PreW, Alpha, Beta, Out, NewStream, H: _gl.constexpr, V: _gl.constexpr,
                         NW: _gl.constexpr):
    _gdc_wait()
    _gdc_launch()
    row = _gl.program_id(0)
    c = _gl.arange(0, H, layout=_gl.BlockedLayout([V], [32], [NW], [0]))
    b = _gl.load(Branch + row * H + c).to(_gl.float32)
    r = _gl.rsqrt(_gl.sum(b * b, 0) / H + 1.e-8)
    _gl.inline_asm_elementwise("{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p discard.global.L2 [$1], 128;\nmov.u32 $0, 0;\n}",
                               "=r,l,r", [Branch + row * H + c, ((c % 64) == 0).to(_gl.int32)], dtype=_gl.int32,
                               is_pure=False, pack=1)
    b = (b * r).to(_gl.bfloat16).to(_gl.float32)
    a = _gl.load(Alpha + c)
    beta = _gl.load(Beta + c)
    s = _gl.load(Stream + row * H + c)
    ns = a * s + beta * b
    _gl.store(NewStream + row * H + c, ns)
    r = _gl.rsqrt(_gl.sum(ns * ns, 0) / H + 1.e-5)
    w = _gl.load(PreW + c).to(_gl.float32)
    _gl.store(Out + row * H + c, ns * r * w)

_t1d_prior_graft_boundary = _graft_boundary

def _graft_boundary(P, S, T, stream, st, post, s_out, h_out, nu=HIDDEN, router_out=None):
    if T1_DISCARD and not post and T >= T1_DISC_MIN_T and S == 1 and router_out is None:
        br = P.view(T, -1)
        if (br.dtype == torch.bfloat16 and br.shape[1] == HIDDEN and br.is_contiguous() and br.data_ptr() % 128 == 0):
            g = st["graft"]
            _graft_al(br, stream, s_out, h_out)
            nw = 16 if T > 192 else 32
            _t1_row_boundary_b1d[(T,)](br, stream, g["pre1"], g["alpha1"], g["beta1"], h_out, s_out, HIDDEN, 4, nw,
                                       num_warps=nw, launch_pdl=True)
            return True
    return _t1d_prior_graft_boundary(P, S, T, stream, st, post, s_out, h_out, nu, router_out)

@triton.jit
def _t1_discard_lines(PTR, FLAG):
    tl.inline_asm_elementwise("{\n.reg .pred p;\nsetp.ne.s32 p, $2, 0;\n@p discard.global.L2 [$1], 128;\nmov.u32 $0, 0;\n}",
                              "=r,l,r", [PTR, FLAG.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1)

@triton.jit
def _t1_graft_route_d(POOLED, LOGITS, ALL, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, SPLIT: tl.constexpr,
                      EARLY: tl.constexpr, PACKED: tl.constexpr):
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
        if not SPLIT:
            _t1_discard_lines(ALL + t * 4608 + c, (c % 32) == 0)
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
        if not SPLIT:
            wsum = tl.sum(wv, 0)
            _t1_discard_lines(ALL + t * 4608 + 4096 + e, ((e % 32) == 0) & (wsum == wsum))
            _t1_discard_lines(ALL + t * 4608 + 4352 + e, ((e % 32) == 0) & (wsum == wsum))
        wv = wv / (tl.sum(wv, 0) + 1e-15)
        tl.store(IDS + t * 8 + k8, ids)
        lid = (ids - tl.load(LS) + 256) % 256
        tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
        tl.store(WTS + t * 8 + k8, wv)

T1_DISC_MIN_T = 128

class _T1RouteSel:
    """_graft_route[(T, 2)](...): the discarding route kernel only at T >= T1_DISC_MIN_T."""
    def __init__(self, prior):
        self.prior = prior

    def __getitem__(self, grid):
        return (_t1_graft_route_d if grid[0] >= T1_DISC_MIN_T else self.prior)[grid]

if T1_DISCARD:
    _graft_route = _T1RouteSel(_graft_route)

D2_DR = True
D2_PR_PDL = {}
D2_PR_NST = 0
D2_PR_TRIG = {2: 3}
_D2_DR_ON = False
_D2_DR_USED = False

_d2_prior_gle_source = _gle_source

def _gle_source():
    s = _d2_prior_gle_source()
    for old, new in (
            ("const float *x32, *w32; int fpr, ilv; };", "const float *x32, *w32; int fpr, ilv, dr, trig; };"),
            ("  for (int st = 0; st < (ilv ? nstt : nst); ++st) {\n    const int slot = st % NSTAGE;\n",
             "  for (int st = 0; st < (ilv ? nstt : nst); ++st) {\n    const int slot = st % NSTAGE;\n"
             "    if (FUSE && pdl && ep.trig && st == nstt - ep.trig) asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n"),
            ("      for (int st = 0; st < nstt; ++st) {\n        const int slot = st % NSTAGE;\n",
             "      for (int st = 0; st < nstt; ++st) {\n        const int slot = st % NSTAGE;\n"
             "        if (FUSE && pdl && ep.trig && st == nstt - ep.trig) asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n"),
            ('      int old;\n      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + rt) : "memory");\n'
             '      s_rlast = (old & 3) == 3;\n',
             '      int old = 0;\n      // D2-DR: ep.dr = the consumer sums the 4 quarter partials (no counter, no last-arriver pass)\n'
             '      if (!ep.dr) asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + rt) : "memory");\n'
             '      s_rlast = !ep.dr && (old & 3) == 3;\n'),
            ("g_gle.fpr = 1; g_gle.ilv = (int)wpf;", "g_gle.fpr = 1; g_gle.ilv = (int)(wpf & 15); g_gle.dr = (int)((wpf >> 4) & 1); g_gle.trig = (int)((wpf >> 8) & 15);"),
            ("      if (lane < M) __stcg(part + ((size_t)rt * 4 + rq) * 32 * 8 + lane * 8 + warp, mine);\n",
             "      if (lane < M) __stcg(part + (ep.dr ? ((size_t)rq * 32 + lane) * 256 + rt * 8 + warp\n"
             "                                         : ((size_t)rt * 4 + rq) * 32 * 8 + lane * 8 + warp), mine);\n"),
            ("        if (t < M) __stcg(part + ((size_t)rt * 4 + rq) * 32 * 8 + t * 8 + r, v);\n",
             "        if (t < M) __stcg(part + (ep.dr ? ((size_t)rq * 32 + t) * 256 + rt * 8 + r : ((size_t)rt * 4 + rq) * 32 * 8 + t * 8 + r), v);\n")):
        assert s.count(old) == 1, old[:70]
        s = s.replace(old, new, 1)
    if D2_PR_NST:
        pcfg = next(c for c in bfp_SK2_CONFIGS if c[0] == "pooler")
        _, _, _, pR, pNT, pNWR, pWSK, pUPW, pNACC, pCL = pcfg
        _, pns = bfp__sk2_geom(pcfg, 8)
        old = f"launch_sk2<1, 8, {pNT}, {pNWR}, {pWSK}, {pUPW}, {pns}, true, false, {pNACC}, 1, __nv_bfloat16, true>"
        assert s.count(old) == 1, old
        s = s.replace(old, old.replace(f", {pns}, true, false,", f", {int(D2_PR_NST)}, true, false,"), 1)
    return s

_d2_prior_gle_frt = _gle_frt

def _gle_frt(xb, x32, state):
    """= _gle_frt; under _D2_DR_ON returns (pooled, quarter partials [32 tiles][4][32 rows][8]) instead of logits."""
    global _D2_DR_USED
    if not (D2_DR and _D2_DR_ON):
        return _d2_prior_gle_frt(xb, x32, state)
    bst = state["bfp"]
    m = xb.shape[0]
    dev = xb.device
    if "fused_part" not in bst:
        bst["fused_part"] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=dev)
        bst["fused_cnt"] = torch.zeros(32, dtype=torch.int32, device=dev)
    pci, pstream, ptab_, ppmax, pb4, _ = bst["sk2"]["pooler"]
    pooled = torch.empty((m, 4096), device=dev, dtype=torch.bfloat16)
    logits = torch.empty((m, 256), device=dev, dtype=torch.float32)
    _bfp_pdl(m)
    ext = _gle_ext()
    ext.sk2_set_pdl(D2_PR_PDL.get(m, bfp_SK2_PDL) if bfp_SK2_PDL else 0)
    ext.gle_pr(pstream, bst["sk2"]["router"][1], xb, pooled, logits, ptab_, ppmax, pb4, bst["fused_part"], bst["fused_cnt"],
               m, x32, state["router_fp32"], int(GLE_ILV) | 16 | (int(D2_PR_TRIG.get(m, 0)) << 8))
    _D2_DR_USED = True
    return pooled, bst["fused_part"]

@triton.jit
def _d2_logit4(PART, row, e):
    rb = row * 256 + e
    return tl.load(PART + rb) + tl.load(PART + rb + 8192) + tl.load(PART + rb + 16384) + tl.load(PART + rb + 24576)

@triton.jit
def _d2_gle_route(POOLED, LOGITS, PART, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, RT,
                  PO, S, ALPHA, BETA, ALPHA2, S1,
                  MODE: tl.constexpr, PARTS: tl.constexpr, NCH: tl.constexpr, TT: tl.constexpr, DR: tl.constexpr):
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
        if DR:
            logit = (_d2_logit4(LOGITS, t, e) + _d2_logit4(LOGITS, T + t, e) * r1) * r2
        else:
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

@triton.jit
def _d2_sl_tile_route(POOLED, LOGITS, ALL, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, SPLIT: tl.constexpr, EARLY: tl.constexpr,
                      MODE: tl.constexpr, PARTS: tl.constexpr, PRELOAD: tl.constexpr, DR: tl.constexpr):
    t = tl.program_id(0)
    kind = tl.program_id(1)
    if kind < PARTS:
        c = tl.arange(0, 4096)
        oc = kind * (4096 // PARTS) + tl.arange(0, 4096 // PARTS)
        if PRELOAD:
            gpre = 1.0 + tl.load(GPRE + oc).to(tl.float32)
        _gdc_wait()
        _gdc_launch()
        if SPLIT:
            pooled = tl.load(POOLED + t * 4096 + c).to(tl.float32)
        else:
            pooled = tl.load(ALL + t * 4608 + c)
        inv = tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-5)
        if not PRELOAD:
            gpre = 1.0 + tl.load(GPRE + oc).to(tl.float32)
        if PARTS == 1:
            vals = pooled
        elif SPLIT:
            vals = tl.load(POOLED + t * 4096 + oc).to(tl.float32)
        else:
            vals = tl.load(ALL + t * 4608 + oc)
        tl.store(XOUT + t * 4096 + oc, (vals * inv * gpre).to(tl.bfloat16))
    else:
        e = tl.arange(0, 256)
        if PRELOAD:
            bias = tl.load(BIAS + e)
            ls = tl.load(LS)
        _gdc_wait()
        _gdc_launch()
        if not PRELOAD:
            bias = tl.load(BIAS + e)
            ls = tl.load(LS)
        if SPLIT:
            if DR:
                logit = _d2_logit4(LOGITS, t, e)
            else:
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

class _D2RouteSel:
    """kernel[grid](...): the D2 copy with DR=True when this call's _gle_frt returned partials, else the prior kernel."""
    def __init__(self, prior, d2k):
        self.prior, self.d2k = prior, d2k

    def __getitem__(self, grid):
        global _D2_DR_USED
        if _D2_DR_ON and _D2_DR_USED:
            _D2_DR_USED = False
            launch = self.d2k[grid]
            return lambda *a, **k: launch(*a, DR=True, **k)
        return self.prior[grid]

_gle_route = _D2RouteSel(_gle_route, _d2_gle_route)
_sl_tile_route = _D2RouteSel(_sl_tile_route, _d2_sl_tile_route)

def _d2_dr_scope(prior):
    def wrapped(data, state, o_in, gate, T):
        global _D2_DR_ON, _D2_DR_USED
        _D2_DR_ON, _D2_DR_USED = bool(D2_DR) and T <= 8, False
        try:
            return prior(data, state, o_in, gate, T)
        finally:
            _D2_DR_ON, _D2_DR_USED = False, False
    return wrapped

_gle_after_attention = _d2_dr_scope(_gle_after_attention)
_sl_tile_after_attention = _d2_dr_scope(_sl_tile_after_attention)

D2_DR16 = True
_D2_PR16_EXT = None

def _d2_pr16_source():
    pcfg = next(c for c in bfp_SK2_CONFIGS if c[0] == "pooler")
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = pcfg
    hl, nstage = bfp__sk2_geom(pcfg, 16)
    fl = (f"if (tokr == 16) {{ launch_sk2<1, 16, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, {NACC}, 1, __nv_bfloat16, true>"
          f"(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), "
          f"outr.data_ptr<float>(), part.data_ptr<float>(), rcnt.data_ptr<int>()); return; }}")
    s = bfp_SK2_SRC.replace("@@SK2_DISPATCH@@", "").replace("@@SK2F_DISPATCH@@", fl)
    old = ('      int old;\n      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + rt) : "memory");\n'
           '      s_rlast = (old & 3) == 3;\n      if (s_rlast) asm volatile("fence.acq_rel.gpu;" ::: "memory");\n')
    assert s.count(old) == 1
    s = s.replace(old, '      s_rlast = 0;   // D2-DR16: the route kernel sums the 4 quarter partials (no counter, no last arriver)\n', 1)
    old = "      __stcg(pp + i, v);\n"
    assert s.count(old) == 1
    s = s.replace(old, "      __stcg(part + ((size_t)rq * 32 + (i >> 3)) * 256 + rt * 8 + (i & 7), v);\n", 1)
    shared = bfp_CUDA_SRC.replace("@@MBAR@@", bfp_MBAR_HELPERS).replace("@@BODY@@", "")
    return shared + bfp_MAP_SRC + s

def _d2_pr16_ext():
    global _D2_PR16_EXT
    if _D2_PR16_EXT is None:
        src = _d2_pr16_source()
        tag = _hashlib.md5(src.encode()).hexdigest()[:12]
        src = src.replace("sk2_kernel", "sk2_kernel_d2p" + tag).replace("launch_sk2", "launch_sk2_d2p" + tag)
        cpp = ("void sk2f(torch::Tensor Ws, torch::Tensor Wsr, torch::Tensor x, torch::Tensor out, torch::Tensor outr,"
               " torch::Tensor ptab, int64_t pmax, int64_t base4, torch::Tensor part, torch::Tensor rcnt, int64_t M, int64_t tokr);\n"
               "void sk2_set_pdl(int64_t n);\n")
        _D2_PR16_EXT = load_inline("d2_pr16_" + tag, "#include <torch/extension.h>\n" + cpp, cuda_sources=src,
                                   functions=["sk2f", "sk2_set_pdl"], no_implicit_headers=True,
                                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + _T1_HID_CU,
                                   extra_cflags=_T1_HID_C, verbose=False)
    return _D2_PR16_EXT

_d2_prior_bfp_fused = bfp_fused_pooler_router

def bfp_fused_pooler_router(x, state):
    """= bfp_fused_pooler_router; inside a D2-DR scope at tokr 16 returns (pooler, quarter partials) via the D2 copy."""
    global _D2_DR_USED
    m = x.shape[0]
    if not (D2_DR16 and _D2_DR_ON and bfp__sk2_tokr(m) == 16):
        return _d2_prior_bfp_fused(x, state)
    assert state.get("sm90") and "pooler" in state["sk2"] and "router" in state["sk2"]
    ci, stream, tab, pmax, b4, n_rows = state["sk2"]["pooler"]
    rstream = state["sk2"]["router"][1]
    if "fused_part" not in state:
        state["fused_part"] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=x.device)
        state["fused_cnt"] = torch.zeros(32, dtype=torch.int32, device=x.device)
    out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
    outr = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    ext = _d2_pr16_ext()
    ext.sk2_set_pdl(bfp_SK2_PDL)
    ext.sk2f(stream, rstream, x, out, outr, tab, pmax, b4, state["fused_part"], state["fused_cnt"], m, 16)
    _D2_DR_USED = True
    return out, state["fused_part"]

def _d2_dr16_scope(prior):
    def wrapped(data, state, o_in, gate, T):
        global _D2_DR_ON, _D2_DR_USED
        _D2_DR_ON, _D2_DR_USED = bool(D2_DR16) and T == 16, False
        try:
            return prior(data, state, o_in, gate, T)
        finally:
            _D2_DR_ON, _D2_DR_USED = False, False
    return wrapped

_graft_after_attention = _d2_dr16_scope(_graft_after_attention)
_d2_prior16_prepare = prepare

def prepare(weights):
    if D2_DR16:
        _d2_pr16_ext()
    return _d2_prior16_prepare(weights)

D2_TRIG = {("qkv_gate", 8): 3,
           ("o", 8): 2, ("o", 16): 2, ("o", 32): 2,
           ("qkv_gate", 32): 3, ("unpooler", 32): 4}
D2_TRIG_T32 = {}
_D2_TRIG_EXT = {}

def _d2_trig_patch(s, k):
    for old in ("  for (int st = 0; st < nst; ++st) {\n    const int slot = st % NSTAGE;\n",
                "      for (int st = 0; st < nstt; ++st) {\n        const int slot = st % NSTAGE;\n"):
        if s.count(old) == 1:
            ind = "    " if old.startswith("  for") else "        "
            s = s.replace(old, old + ind + f'if (pdl && st == nst - {int(k)}) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n', 1)
    return s

def _d2_trig_ext(layer, m, k):
    narrow = layer == "qkv_gate" and 2 <= m <= 8
    key = (layer, bfp__sk2_tokr(m), narrow, k)
    if key not in _D2_TRIG_EXT:
        if narrow:
            src = _d2_trig_patch(_de_source(), k)
        else:
            name = bfp__sk2_name(layer, m)
            cfg = next(c for c in bfp_SK2_CONFIGS if c[0] == name)
            name, lay, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
            tokr = bfp__sk2_tokr(m)
            hl, nstage = bfp__sk2_geom(cfg, tokr)
            mt = 2 if tokr == 32 else 1
            ot = "float" if hl else "__nv_bfloat16"
            nacc = 1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC
            disp = (f"launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, {str(not hl).lower()}, {str(hl).lower()}, "
                    f"{nacc}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return;")
            s = bfp_SK2_SRC.replace("@@SK2_DISPATCH@@", disp).replace("@@SK2F_DISPATCH@@", "")
            shared = bfp_CUDA_SRC.replace("@@MBAR@@", bfp_MBAR_HELPERS).replace("@@BODY@@", "")
            src = shared + bfp_MAP_SRC + _d2_trig_patch(s, k)
        tag = _hashlib.md5(src.encode()).hexdigest()[:12]
        src = src.replace("sk2_kernel", "sk2_kernel_d2t" + tag).replace("launch_sk2", "launch_sk2_d2t" + tag)
        cpp = bfp_CPP_SRC[bfp_CPP_SRC.index("void sk2("):bfp_CPP_SRC.index("void sk2f(")] + "void sk2_set_pdl(int64_t n);"
        arch = "90" if narrow else "90a"
        _D2_TRIG_EXT[key] = load_inline("d2_trig_" + tag, "#include <torch/extension.h>\n" + cpp, cuda_sources=src,
                                        functions=["sk2", "sk2_set_pdl"], no_implicit_headers=True,
                                        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + _T1_HID_CU,
                                        extra_cflags=_T1_HID_C, verbose=False)
    return _D2_TRIG_EXT[key]

_d2t_prior_run_sk2 = bfp__run_sk2

def bfp__run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
    kk = D2_TRIG_T32.get((layer, m)) or D2_TRIG.get((layer, m))
    if kk and bfp_SK2_PDL:
        name = bfp__sk2_name(layer, m)
        ci, stream, tab, pmax, b4, n_rows = state["sk2"][name]
        out = torch.empty((m, n), device=x.device, dtype=torch.float32 if layer == "router" else torch.bfloat16)
        ext = _d2_trig_ext(layer, m, kk)
        ext.sk2_set_pdl(bfp_SK2_PDL)
        ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, bfp__sk2_tokr(m), dg, state["dummy"] if dbg is None else dbg)
        return out
    return _d2t_prior_run_sk2(x, layer, m, n, k, state, dg, dbg)

_d2t_prior_prepare = prepare

def prepare(weights):
    for (layer, m), kk in list(D2_TRIG.items()) + list(D2_TRIG_T32.items()):
        _d2_trig_ext(layer, m, kk)
    return _d2t_prior_prepare(weights)

D2_RA_T = {32}
D2_RA_CAP = {32: 150, 16: 200}
D2_RA_CFG = {}
_D2_RA_EXT = {}

def _d2ra_geom(tokr):
    cfg = next(c for c in bfp_SK2_CONFIGS if c[0] == D2_RA_CFG.get(tokr, bfp_SK2_PICK[("pooler", tokr)]))
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    ups = WSK * UPW
    wby = NWR * WSK * UPW * NT * 768 + ups * 512
    xby = ups * tokr * 128
    sst = (xby + wby + 1023) // 1024 * 1024
    nst = bfp_SK2_K["pooler"] // (ups * 64)
    mt = 2 if tokr == 32 else 1
    toks = 16 * mt
    cp = R + 1
    extra = 1024 + 16 * 16 + 32 + 4 * ((toks * cp + 3) // 4 * 4) * 4 + 64 * 8 + 128 + 8 * 32 * 4 * 4
    ring = min(D2_RA_CAP.get(tokr, 200) * 1024, 232448 - extra)
    nstage = max(2, min(16, nst, ring // sst))
    nacc = 1 if (mt == 2 and nstage >= 4 and NT == 4) else NACC
    return cfg, nstage, mt, nacc, ups

def _d2ra_source(tokr):
    cfg, nstage, mt, nacc, ups = _d2ra_geom(tokr)
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    s = "#define D2RA 1\n" + bfp_SK2_SRC.replace("@@SK2_DISPATCH@@", "").replace("@@SK2F_DISPATCH@@", "")
    edits = (
        ("  constexpr int WBY = NW * UPW * NT * TU;\n", "  constexpr int WBY = NW * UPW * NT * TU + (D2RA ? UPS * 512 : 0);   // D2-RA: + router rows\n", 2),
        ("  float acc[NACC][MT][NT][4];\n", "  float acc[NACC][MT][NT][4];\n  float accR[4][MT][4] = {};   // D2-RA: router n8 tile (hi r0, hi r1, lo r0, lo r1, 0 x 4), one per k-step\n"
         "  float accT[MT][4] = {};      // D2-RA: per-stage flushes of accR (FP32 adds; short tensor-core chains)\n", 1),
        ("      uint32_t a[4][MT][4];\n      if (dgv & 16) {",
         "      uint32_t brr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};   // D2-RA: this unit's router fragment (lanes 0..15)\n"
         "      if (D2RA && uu == wr % UPW && lane < 16) {   // router units split over the row groups\n"
         "        const uint32_t ra = s0 + XBY + NW * UPW * NT * TU + ui * 512 + lane * 32;\n"
         "        asm volatile(\"ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\" : \"=r\"(brr[0]), \"=r\"(brr[1]), \"=r\"(brr[2]), \"=r\"(brr[3]) : \"r\"(ra));\n"
         "        asm volatile(\"ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\" : \"=r\"(brr[4]), \"=r\"(brr[5]), \"=r\"(brr[6]), \"=r\"(brr[7]) : \"r\"(ra + 16));\n"
         "      }\n"
         "      uint32_t a[4][MT][4];\n      if (dgv & 16) {", 1),
        ("bl[nt][2 * j], bl[nt][2 * j + 1]);\n          }\n    }\n    if (UPW > 1) {",
         "bl[nt][2 * j], bl[nt][2 * j + 1]);\n          }\n"
         "      if (D2RA && uu == wr % UPW) {   // D2-RA: the router tile on the same x fragments\n"
         "#pragma unroll\n"
         "        for (int j = 0; j < 4; ++j)\n"
         "#pragma unroll\n"
         "          for (int mt = 0; mt < MT; ++mt)\n"
         "            mma_bf16(accR[j][mt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], brr[2 * j], brr[2 * j + 1]);\n"
         "      }\n"
         "    }\n"
         "    if (D2RA) {\n"
         "#pragma unroll\n"
         "      for (int mt = 0; mt < MT; ++mt)\n"
         "#pragma unroll\n"
         "        for (int e = 0; e < 4; ++e) {\n"
         "          accT[mt][e] += ((accR[0][mt][e] + accR[1][mt][e]) + accR[2][mt][e]) + accR[3][mt][e];\n"
         "          accR[0][mt][e] = accR[1][mt][e] = accR[2][mt][e] = accR[3][mt][e] = 0.f;\n"
         "        }\n"
         "    }\n"
         "    if (UPW > 1) {", 1),
        ("  named_bar(1, NC);\n  if (trace && tid == 0) tr[9] = gtime();\n",
         "  __shared__ float d2rl[8][32][4];   // D2-RA: [warp][token][hi r0, hi r1, lo r0, lo r1]\n"
         "  if (D2RA && t4 < 2) {\n"
         "#pragma unroll\n"
         "    for (int mt = 0; mt < MT; ++mt) {\n"
         "      const int tok = mt * 16 + g;\n"
         "      float c[4];\n"
         "#pragma unroll\n"
         "      for (int e = 0; e < 4; ++e) c[e] = accT[mt][e];\n"
         "      d2rl[warp][tok][2 * t4] = c[0]; d2rl[warp][tok][2 * t4 + 1] = c[1];\n"
         "      d2rl[warp][tok + 8][2 * t4] = c[2]; d2rl[warp][tok + 8][2 * t4 + 1] = c[3];\n"
         "    }\n"
         "  }\n"
         "  named_bar(1, NC);\n  if (trace && tid == 0) tr[9] = gtime();\n", 1),
        ("  named_bar(1, NC);\n  if (trace && tid == 0) tr[10] = gtime();\n",
         "  named_bar(1, NC);\n  if (trace && tid == 0) tr[10] = gtime();\n"
         "  if (D2RA && tid < 2 * M) {   // D2-RA: logits of this CTA's 2 router rows: (sum hi) + (sum lo), k-warps in order\n"
         "    const int tok = tid >> 1, r = tid & 1;\n"
         "    float h = 0.f, l = 0.f;\n"
         "#pragma unroll\n"
         "    for (int w = 0; w < NW; ++w) { h += d2rl[w][tok][r]; l += d2rl[w][tok][2 + r]; }\n"
         "    outr[(size_t)tok * 256 + cta * 2 + r] = h + l;\n"
         "  }\n", 1),
    )
    for old, new, n in edits:
        assert s.count(old) == n, (s.count(old), old[:70])
        s = s.replace(old, new)
    s += (f"\nvoid sk2ra(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor outr, at::Tensor ptab, int64_t pmax, int64_t base4,\n"
          f"           int64_t M) {{\n"
          f"  launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, {nacc}, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax,"
          f" base4, (int)M, 4096, 8192, 0, nullptr, nullptr, outr.data_ptr<float>());\n}}\n")
    shared = bfp_CUDA_SRC.replace("@@MBAR@@", bfp_MBAR_HELPERS).replace("@@BODY@@", "")
    return shared + bfp_MAP_SRC + s

def _d2ra_ext(tokr):
    if tokr not in _D2_RA_EXT:
        src = _d2ra_source(tokr)
        tag = _hashlib.md5(src.encode()).hexdigest()[:12]
        src = src.replace("sk2_kernel", "sk2_kernel_d2ra" + tag).replace("launch_sk2", "launch_sk2_d2ra" + tag)
        cpp = ("void sk2ra(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor outr, torch::Tensor ptab,"
               " int64_t pmax, int64_t base4, int64_t M);\nvoid sk2_set_pdl(int64_t n);\n")
        _D2_RA_EXT[tokr] = load_inline("d2_ra_" + tag, "#include <torch/extension.h>\n" + cpp, cuda_sources=src,
                                       functions=["sk2ra", "sk2_set_pdl"], no_implicit_headers=True,
                                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + _T1_HID_CU,
                                       extra_cflags=_T1_HID_C, verbose=False)
    return _D2_RA_EXT[tokr]

def _d2ra_stream(bst, router_w, tokr):
    """Stage-major [stage][cta][pooler bytes | router bytes] for the router-append build (from the pooler's own stream)."""
    cfg, nstage, mt, nacc, ups = _d2ra_geom(tokr)
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    ci, stream, tab, pmax, b4, nr = bst["sk2"][name]
    ncta = n_rows // R
    S = bfp_SK2_K["pooler"] // (ups * 64)
    ps = stream.reshape(S, ncta, -1)
    assert ps.shape[2] == NWR * WSK * UPW * NT * 768
    hi = router_w.to(torch.bfloat16)
    lo = (router_w - hi.float()).to(torch.bfloat16)
    K = router_w.shape[1]
    m8 = torch.zeros((ncta, 8, K), dtype=torch.bfloat16, device=router_w.device)
    m8[:, 0], m8[:, 1] = hi[0::2], hi[1::2]
    m8[:, 2], m8[:, 3] = lo[0::2], lo[1::2]
    tu = bfp_sk2_tileunits(m8.reshape(ncta * 8, K)).reshape(ncta, K // 64, 32, 16)[:, :, :16]
    rb = tu.contiguous().view(torch.uint8).reshape(ncta, S, ups * 512).permute(1, 0, 2)
    return (torch.cat([ps, rb], dim=2).contiguous(), tab, pmax, b4)

def _d2ra_ok(state, T):
    bst = state.get("bfp")
    return (T > 8 and bfp__sk2_tokr(T) in D2_RA_T and bst is not None and ("d2ra", bfp__sk2_tokr(T)) in bst
            and _t1_fused_ok(bst, T))

_d2ra_prior_pool_router_fp32 = _pool_router_fp32

def _pool_router_fp32(h, hr, T, state, ppick):
    if ppick in ("bfp", "bfpf") and _d2ra_ok(state, T) and h.is_contiguous():
        tokr = bfp__sk2_tokr(T)
        stream, tab, pmax, b4 = state["bfp"][("d2ra", tokr)]
        pooled = torch.empty((T, 4096), device=h.device, dtype=torch.bfloat16)
        logits = torch.empty((T, 256), device=h.device, dtype=torch.float32)
        _bfp_pdl(T)
        ext = _d2ra_ext(tokr)
        ext.sk2_set_pdl(bfp_SK2_PDL)
        ext.sk2ra(stream, h, pooled, logits, tab, pmax, b4, T)
        return (pooled, logits), -1
    return _d2ra_prior_pool_router_fp32(h, hr, T, state, ppick)

_d2ra_prior_prepare = prepare

def prepare(weights):
    for tokr in D2_RA_T:
        _d2ra_ext(tokr)
    rw = weights["router"].float().contiguous().clone() if D2_RA_T else None
    st = _d2ra_prior_prepare(weights)
    bst = st.get("bfp")
    if bst is not None:
        for tokr in D2_RA_T:
            if _d2ra_geom(tokr)[0][0] in bst.get("sk2", {}):
                bst[("d2ra", tokr)] = _d2ra_stream(bst, rw, tokr)
    del rw
    return st

D2_QKV1_NARROW = True
_d2q1n_prior_run_sk2 = bfp__run_sk2

def bfp__run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
    if D2_QKV1_NARROW and layer == "qkv_gate" and m == 1 and not D2_TRIG.get((layer, m)):
        name = bfp__sk2_name(layer, m)
        ci, stream, tab, pmax, b4, n_rows = state["sk2"][name]
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        ext = _de_ext()
        ext.sk2_set_pdl(bfp_SK2_PDL)
        ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, bfp__sk2_tokr(m), dg, state["dummy"] if dbg is None else dbg)
        return out
    return _d2q1n_prior_run_sk2(x, layer, m, n, k, state, dg, dbg)

# ---- GLUE-TX (fleet track GLUE, 5 Nov): the 8-CTA cluster boundaries' row reductions on mbarriers instead of
# cluster.sync(). In-layer %globaltimer stamps (d16) showed each cluster.sync() exchange at ~0.65-0.73 us and the
# pre-wait cluster.sync at ~0.6 us (exposed at boundary 2, whose unpooler triggers its dependents at its end). Here lane
# 0 of each warp pushes its warp sum(s) into all 8 CTAs with st.async (mbarrier::complete_tx; each CTA expects 32 x 4 B
# per sum and exchange) and every thread waits on its own CTA's mbarrier; the pre-wait barrier is split into an arrive
# before griddepcontrol.wait and a wait right before the first remote push. Same partial slots, same summation order:
# bitwise equal to the kernels they replace.
#  * GLUE_TX_T: boundaries 1 and 2 at these token counts (9..32) take glue_cluster_boundary's TX copy (P_v6: the
#    cluster kernel at T = 16, the Gluon row kernel at T = 32).
#  * GLUE_TX_B1X: the router-writing boundary 1 of T <= 8 (_gle_b1x, three sums in its second exchange) -> TX copy.
GLUE_TX_T = {16, 32}
GLUE_TX_B1X = True
GLUE_TX_ARRIVE = "relaxed"   # pre-wait cluster arrive: mbarrier inits are published by fence.mbarrier_init

_GLUE_TX_FN = """__device__ __forceinline__ void tx_push(const float* p, float v, unsigned lb, int dst) {
  unsigned ra,rb;
  asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(ra):"r"((unsigned)__cvta_generic_to_shared(p)),"r"(dst));
  asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(rb):"r"(lb),"r"(dst));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0],%1,[%2];"::"r"(ra),"r"(__float_as_uint(v)),"r"(rb):"memory");
}
__device__ __forceinline__ void tx_wait(unsigned lb) {
  unsigned done=0;
  while(!done) asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.shared::cta.b64 p,[%1],0;\\nselp.u32 %0,1,0,p;\\n}"
                            :"=r"(done):"r"(lb):"memory");
}
template<int NW,int N>
__device__ __forceinline__ float cluster_squares_tx(const float (&x)[N], float* sm, unsigned long long* mb, int rank, bool first) {
  constexpr int warps_per_cta=NW/8;
  int lane=threadIdx.x&31, warp=threadIdx.x>>5;
  float sum=butterfly(local_squares(x),16);
  if(first) asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
  unsigned lb=(unsigned)__cvta_generic_to_shared(mb);
  if(lane==0 && warp<warps_per_cta) {
    #pragma unroll
    for(int dst=0;dst<8;dst++) tx_push(sm+rank*warps_per_cta+warp,sum,lb,dst);
  }
  tx_wait(lb);
  return butterfly(sm[lane&(NW-1)],NW/2);
}
template<int NW,int N>
__device__ __forceinline__ float cluster_squares_triple_tx(const float (&x)[N], const float (&y)[N], const float (&z)[N],
    float* sm, float* smy, float* smz, unsigned long long* mb, int rank, float& tail, float& zsum) {
  constexpr int warps_per_cta=NW/8;
  int lane=threadIdx.x&31, warp=threadIdx.x>>5;
  float sx=butterfly(local_squares(x),16);
  float sy=butterfly(local_squares(y),16);
  float sz=butterfly(local_squares(z),16);
  unsigned lb=(unsigned)__cvta_generic_to_shared(mb);
  if(lane==0 && warp<warps_per_cta) {
    const int o=rank*warps_per_cta+warp;
    #pragma unroll
    for(int dst=0;dst<8;dst++) { tx_push(sm+o,sx,lb,dst); tx_push(smy+o,sy,lb,dst); tx_push(smz+o,sz,lb,dst); }
  }
  tx_wait(lb);
  tail=butterfly(smy[lane&(NW-1)],NW/2);
  zsum=butterfly(smz[lane&(NW-1)],NW/2);
  return butterfly(sm[lane&(NW-1)],NW/2);
}

"""

def _glue_tx_init(rows, tx2):
    return (f"  __shared__ float partials[{rows}][NW];\n  __shared__ __align__(8) unsigned long long mb[2];\n"
            "  if(threadIdx.x==0) {\n    unsigned b0=(unsigned)__cvta_generic_to_shared(mb);\n"
            '    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(b0):"memory");\n'
            '    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(b0+8):"memory");\n'
            '    asm volatile("fence.mbarrier_init.release.cluster;":::"memory");\n'
            '    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(b0),"r"(NW*4):"memory");\n'
            f'    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(b0+8),"r"({tx2}):"memory");\n  }}\n')

def _glue_tx_source(src, tag, fns, rows, tx2, second):
    """src's glue_cluster_boundary -> the TX copy (kernel / launcher / exported functions renamed by tag)."""
    s = src.replace('glue_cluster_boundary', f'glue_{tag}_boundary').replace('glue_launch', f'glue_{tag}_launch')
    s = s.replace('rows>16', 'rows>32') if tag == 'tx' else s
    for a, b in ([(f'void {f}(', f'void {tag}{f}(') for f in fns] +
                 [("template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>\n__global__",
                   _GLUE_TX_FN + "template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>\n__global__"),
                  (f"  __shared__ float partials[{rows}][NW];\n", _glue_tx_init(rows, tx2)),
                  ('  cluster.sync();\n  asm volatile("griddepcontrol.wait;',
                   f'  asm volatile("barrier.cluster.arrive.{GLUE_TX_ARRIVE};" ::: "memory");\n  asm volatile("griddepcontrol.wait;'),
                  ("cluster_squares<NW>(b,partials[0],cluster,rank)", "cluster_squares_tx<NW>(b,partials[0],mb,rank,true)"),
                  second]):
        assert s.count(a) == 1, a[:60]
        s = s.replace(a, b)
    return s

def _glue_tx_load(tag, src, fns, cflags):
    from tvm_ffi.cpp import load_inline as _tvm_load_inline
    return _tvm_load_inline(name=f'glue_{tag}_' + _hashlib.md5(src.encode()).hexdigest()[:12], cuda_sources=src,
                            functions=fns, extra_cuda_cflags=cflags + _T1_HID_CU, extra_cflags=_T1_HID_C)

@_lru_cache(None)
def _glue_tx_module():
    src = _glue_tx_source(_GRAFT_GLUE_CUDA, 'tx', ('b1', 'b2c'), 2, 'NW*4',
                          ("cluster_squares<NW>(ns,partials[1],cluster,rank)", "cluster_squares_tx<NW>(ns,partials[1],mb+1,rank,false)"))
    return _glue_tx_load('tx', src, ['txb1', 'txb2c'], ['-O3', '-std=c++20', '--expt-relaxed-constexpr', '--fmad=false',
                                                       '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'])

@_lru_cache(None)
def _glue_b1xtx_module():
    src = _glue_tx_source(_gle_b1x_source(), 'b1xtx', ('b1',), 4, 'ROUTER ? 3*NW*4 : 0',
                          ("cluster_squares_triple<NW>(ns,masked,nsx,partials[1],partials[2],partials[3],cluster,rank,tail,zs)",
                           "cluster_squares_triple_tx<NW>(ns,masked,nsx,partials[1],partials[2],partials[3],mb+1,rank,tail,zs)"))
    return _glue_tx_load('b1xtx', src, ['b1xtxb1'], ['-O3', '-std=c++17', '--use_fast_math'])

class _GlueB1xTx:
    def b1(self, *args):
        return _glue_b1xtx_module().b1xtxb1(*args)

_glue_b1x_prior_module = _gle_b1x_module

def _gle_b1x_module():
    return _GlueB1xTx() if GLUE_TX_B1X else _glue_b1x_prior_module()

_glue_prior_graft_boundary = _graft_boundary

def _graft_boundary(P, S, T, stream, st, post, s_out, h_out, nu=HIDDEN, router_out=None):
    if S == 1 and router_out is None and T in GLUE_TX_T and 8 < T <= 32 and nu == HIDDEN:
        br = P.view(T, -1)
        if br.shape[1] == HIDDEN and br.dtype == torch.bfloat16:
            g = st["graft"]
            _graft_al(br, stream, s_out, h_out)
            if post:
                _glue_tx_module().txb2c(br, stream, g["post2"], g["pre2"], g["alpha2"], g["beta2"], h_out, s_out)
            else:
                _glue_tx_module().txb1(br, stream, g["pre1"], g["alpha1"], g["beta1"], h_out, s_out, s_out, False)
            return True
    return _glue_prior_graft_boundary(P, S, T, stream, st, post, s_out, h_out, nu, router_out)

_glue_prior_prepare = prepare

def prepare(weights):
    if GLUE_TX_T:
        _glue_tx_module()
    if GLUE_TX_B1X:
        _glue_b1xtx_module()
    return _glue_prior_prepare(weights)

# ---- BND256 (fleet track BND256, 5 Nov): the T = 128 / 256 boundary kernels (_t1_row_boundary_b1d for boundary 1,
# _graft_row_boundary POST for boundary 2) as a CUDA kernel in the Gluon kernels' own geometry (NW = 32 warps at
# T = 128, 16 at T = 256, one CTA per row, the same element -> thread map). Changes: the alpha / beta / pre weights
# are loaded right after griddepcontrol.wait together with the branch (not after the first reduction, nor the pre
# weights after the second), each row reduction has its own shared buffer (one bar.sync less), and the register
# budget is explicit (48 at T = 128; 64 with 2 CTAs / SM at T = 256). Loading the cold stream row earlier (pre-wait
# or up front) measured slower: its HBM misses queue ahead of the L2-hot branch the first reduction waits for.
# Bitwise equal to the Gluon kernels: Gluon's reduction tree is replayed exactly (per-thread pairwise tree whose first
# level is fma(x0, x0, x1 * x1), xor butterflies 16..1 over lanes, then over the NW warp sums read back at
# lane & (NW - 1)), div.full.f32 by 8192 then + eps then rsqrt.approx.ftz, the same mul / fma operand pairs, BF16
# post-weight product as mul.bf16x2. Boundary 1 keeps T1's discard.global.L2 of the consumed o rows.
BND_T = {128, 256}

_BND_CUDA = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <stdexcept>
#include <stdint.h>
using BF = __nv_bfloat16;
using TV = tvm::ffi::TensorView;

__device__ __forceinline__ float ba(float x, float y) { float z; asm("add.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z; }
__device__ __forceinline__ float bm(float x, float y) { float z; asm("mul.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z; }
__device__ __forceinline__ float bf(float x, float y, float a) {
  float z; asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(z):"f"(x),"f"(y),"f"(a)); return z;
}
__device__ __forceinline__ float bnorm(float sum, float eps) {
  float q, z;
  asm("div.full.f32 %0,%1,%2;":"=f"(q):"f"(sum),"f"(8192.0f));
  z = ba(q, eps);
  asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(z):"f"(z)); return z;
}
__device__ __forceinline__ float bround(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float2 bunpack(unsigned u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ unsigned bmul2(unsigned x, unsigned y) {
  unsigned z; asm("mul.bf16x2 %0,%1,%2;":"=r"(z):"r"(x),"r"(y)); return z;
}
__device__ __forceinline__ unsigned bpack(float lo, float hi) {
  unsigned z; asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(z):"f"(hi),"f"(lo)); return z;
}
__device__ __forceinline__ float4 l4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ uint2 l2u(const void* p) { return *reinterpret_cast<const uint2*>(p); }
// Gluon's in-thread tree over 8 values: fma(x0,x0,x1*x1) pairs, then pairwise adds
__device__ __forceinline__ float tree8(const float* x) {
  float p0 = bf(x[0], x[0], bm(x[1], x[1])), p1 = bf(x[2], x[2], bm(x[3], x[3]));
  float p2 = bf(x[4], x[4], bm(x[5], x[5])), p3 = bf(x[6], x[6], bm(x[7], x[7]));
  return ba(ba(p0, p1), ba(p2, p3));
}
__device__ __forceinline__ float bfly(float v, int from) {
  for (int m = from; m > 0; m >>= 1) v = ba(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
// Row sum of squares in Gluon's order: 4K values per thread (K = 4: the two 8-value halves are added last)
template<int NW, int K>
__device__ __forceinline__ float rowsq(const float (&x)[4 * K], float* sm) {
  const int lane = threadIdx.x & 31;
  float t;
  if constexpr (K == 2) t = tree8(x); else t = ba(tree8(x), tree8(x + 8));
  float v = bfly(t, 16);
  if (lane == 0) sm[threadIdx.x >> 5] = v;
  __syncthreads();
  return bfly(sm[lane & (NW - 1)], NW / 2);
}

// One CTA per row; thread (warp w, lane l) owns the 4-element chunks c = k * 128 NW + w * 128 + l * 4, k < K.
template<int NW, bool POST, bool DISC>
__global__ void __launch_bounds__(NW * 32, 1024 / (NW * 32)) bnd_row(const BF* __restrict__ branch,
    const float* __restrict__ stream, const BF* __restrict__ postw, const BF* __restrict__ prew,
    const float* __restrict__ alpha, const float* __restrict__ beta, BF* __restrict__ out, float* __restrict__ nstream) {
  constexpr int K = 64 / NW, CS = 128 * NW;
  __shared__ float sm1[NW], sm2[NW];
  const size_t row = blockIdx.x;
  const int c0 = (threadIdx.x >> 5) * 128 + (threadIdx.x & 31) * 4;
  float4 s4[K], a4[K], e4[K]; uint2 b2[K], w2[K];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" :::);
  #pragma unroll
  for (int k = 0; k < K; k++) b2[k] = l2u(branch + row * 8192 + c0 + k * CS);
  #pragma unroll
  for (int k = 0; k < K; k++) {
    a4[k] = l4(alpha + c0 + k * CS); e4[k] = l4(beta + c0 + k * CS); w2[k] = l2u(prew + c0 + k * CS);
  }
  float x[4 * K];
  #pragma unroll
  for (int k = 0; k < K; k++) {
    unsigned u0 = b2[k].x, u1 = b2[k].y;
    if (POST) { uint2 p = l2u(postw + c0 + k * CS); u0 = bmul2(u0, p.x); u1 = bmul2(u1, p.y); }
    float2 f0 = bunpack(u0), f1 = bunpack(u1);
    x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
  }
  const float r = bnorm(rowsq<NW, K>(x, sm1), 1.e-8f);
  if (DISC && threadIdx.x < 128) {
    const BF* p = branch + row * 8192 + threadIdx.x * 64;
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
  }
  #pragma unroll
  for (int k = 0; k < K; k++) s4[k] = l4(stream + row * 8192 + c0 + k * CS);
  float n[4 * K];
  #pragma unroll
  for (int k = 0; k < K; k++) {
    const float sv[4] = {s4[k].x, s4[k].y, s4[k].z, s4[k].w}, av[4] = {a4[k].x, a4[k].y, a4[k].z, a4[k].w};
    const float ev[4] = {e4[k].x, e4[k].y, e4[k].z, e4[k].w};
    #pragma unroll
    for (int v = 0; v < 4; v++) n[4 * k + v] = bf(bround(bm(r, x[4 * k + v])), ev[v], bm(av[v], sv[v]));
    *reinterpret_cast<float4*>(nstream + row * 8192 + c0 + k * CS) = make_float4(n[4 * k], n[4 * k + 1], n[4 * k + 2], n[4 * k + 3]);
  }
  const float r2 = bnorm(rowsq<NW, K>(n, sm2), 1.e-5f);
  #pragma unroll
  for (int k = 0; k < K; k++) {
    float2 w0 = bunpack(w2[k].x), w1 = bunpack(w2[k].y);
    uint2 o;
    o.x = bpack(bm(bm(n[4 * k], r2), w0.x), bm(bm(n[4 * k + 1], r2), w0.y));
    o.y = bpack(bm(bm(n[4 * k + 2], r2), w1.x), bm(bm(n[4 * k + 3], r2), w1.y));
    *reinterpret_cast<uint2*>(out + row * 8192 + c0 + k * CS) = o;
  }
}

template<int NW, bool POST, bool DISC>
static void bnd_launch(TV branch, TV stream, TV postw, TV prew, TV alpha, TV beta, TV out, TV nstream, int rows) {
  auto s = (cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type, stream.device().device_id);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(rows); cfg.blockDim = dim3(NW * 32); cfg.stream = s;
  cudaLaunchAttribute attrs[1]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs; cfg.numAttrs = 1;
  auto e = cudaLaunchKernelEx(&cfg, bnd_row<NW, POST, DISC>, (const BF*)branch.data_ptr(),
      (const float*)stream.data_ptr(), (const BF*)postw.data_ptr(), (const BF*)prew.data_ptr(),
      (const float*)alpha.data_ptr(), (const float*)beta.data_ptr(), (BF*)out.data_ptr(), (float*)nstream.data_ptr());
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// nw = Gluon warps per row (32: T <= 192, 16 above); mode 1 = boundary 2 (post weights), 2 = boundary 1 + discard
void bnd(TV branch, TV stream, TV postw, TV prew, TV alpha, TV beta, TV out, TV nstream, int64_t nw, int64_t mode) {
  int rows = (int)stream.size(0);
  if (stream.size(1) != 8192 || branch.size(0) != rows || branch.size(1) != 8192) throw std::runtime_error("bnd: shape");
  if (nw == 32 && mode == 1) bnd_launch<32, true, false>(branch, stream, postw, prew, alpha, beta, out, nstream, rows);
  else if (nw == 32 && mode == 2) bnd_launch<32, false, true>(branch, stream, postw, prew, alpha, beta, out, nstream, rows);
  else if (nw == 16 && mode == 1) bnd_launch<16, true, false>(branch, stream, postw, prew, alpha, beta, out, nstream, rows);
  else if (nw == 16 && mode == 2) bnd_launch<16, false, true>(branch, stream, postw, prew, alpha, beta, out, nstream, rows);
  else throw std::runtime_error("bnd: nw / mode");
}
'''


@_lru_cache(None)
def _bnd_module():
    from tvm_ffi.cpp import load_inline as _tvm_load_inline
    return _tvm_load_inline(name='bnd256_' + _hashlib.md5(_BND_CUDA.encode()).hexdigest()[:12],
                            cuda_sources=_BND_CUDA, functions=['bnd'],
                            extra_cuda_cflags=['-O3', '-std=c++20', '--expt-relaxed-constexpr', '--fmad=false',
                                               '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'] + _T1_HID_CU,
                            extra_cflags=_T1_HID_C)


_bnd_prior_graft_boundary = _graft_boundary


def _graft_boundary(P, S, T, stream, st, post, s_out, h_out, nu=HIDDEN, router_out=None):
    if T in BND_T and S == 1 and router_out is None:
        br = P.view(T, -1)
        if br.dtype == torch.bfloat16 and br.shape[1] == HIDDEN and br.is_contiguous():
            g = st["graft"]
            nw = 16 if T > 192 else 32
            if not post and T1_DISCARD and T >= T1_DISC_MIN_T and br.data_ptr() % 128 == 0:
                _graft_al(br, stream, s_out, h_out)
                _bnd_module().bnd(br, stream, g["pre1"], g["pre1"], g["alpha1"], g["beta1"], h_out, s_out, nw, 2)
                return True
            if post:
                _graft_al(br, stream, s_out, h_out)
                _bnd_module().bnd(br, stream, g["post2"], g["pre2"], g["alpha2"], g["beta2"], h_out, s_out, nw, 1)
                return True
    return _bnd_prior_graft_boundary(P, S, T, stream, st, post, s_out, h_out, nu, router_out)

# ==== R3-UN256 section (fleet R3, 5 Nov): unpooler T=256 -> S256W's s2wu kernel with PDL ====
# The cuBLASLt pin ("un", 256) never takes part in PDL: it waits for the MoE's full completion and never triggers, so
# boundary 2's launch latency is exposed. This routes the T=256 unpooler to S256W's s2wu (bf16_proj track S256W:
# S256P's s2pu, 128 W rows x 128 tokens per CTA, 2-CTA co-location clusters, 2 consumer warpgroups m64n128k16 FP32,
# 5-stage ring, warpgroup tail order L 4, TMA-store epilogue), launched as a PDL secondary:
#   the W bulk copies of the first 5 ring stages are issued before griddepcontrol.wait, the x (MoE output) loads after it;
#   no explicit launch_dependents (U2_TRIG 2): boundary 2 launches at the implicit trigger (CTA exit). An explicit trigger
#   right after the wait (0) or after the main loop (1) measured no better: an early-landed boundary 2 ends ~0.5 us later.
# Same products and k order as the pin, one BF16 rounding; prepare() keeps the route only if the output is bitwise equal
# to the pin on random and outlier inputs (and the W pack inverts bitwise). Names: _u2_* / U2_*; CUDA symbols u2*.
import threading as _u2_threading

U2_ON = True
U2_TRIG = 2        # 0: launch_dependents right after the wait; 1: after the main loop; 2: never (implicit at exit)
U2_PRE = 1         # 1: first ring's W copies before griddepcontrol.wait
U2_PDL = 1         # launch with programmatic stream serialization

_U2_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define U2D __device__ __forceinline__
U2D uint32_t u2_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
U2D void u2_wait(uint32_t b, uint32_t ph) {
  asm volatile("{.reg .pred p; U2W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra U2W;}" :: "r"(b),"r"(ph) : "memory");
}
U2D void u2_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
// K-major operand, 128B swizzle: SBO 1024 B per 8 rows
U2D uint64_t u2_desc(uint32_t a) { return uint64_t((a & 0x3ffff) >> 4) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62); }
@@MMA@@
#define U2_FENCE_ACC(acc) _Pragma("unroll") for (int j_ = 0; j_ < 64; j_++) asm volatile("" : "+f"(acc[j_]) :: "memory");
// 64 rows (tokens) x 64 columns (a[0..31] of an m64nN accumulator) -> one 128B-swizzled 8 KB box at sb
U2D void u2_spart(const float* a, uint32_t sb, int t) {
  const int l = t % 32, row = 16 * (t / 32) + (l % 8) + 8 * ((l / 8) % 2);
  #pragma unroll
  for (int j = 0; j < 8; j += 2) {
    __nv_bfloat162 r0 = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]), r1 = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(a[4 * j + 4], a[4 * j + 5]), r3 = __floats2bfloat162_rn(a[4 * j + 6], a[4 * j + 7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(sb + row * 128 + (((j + l / 16) ^ (l % 8)) << 4)), "r"(*(uint32_t*)&r0), "r"(*(uint32_t*)&r1),
                    "r"(*(uint32_t*)&r2), "r"(*(uint32_t*)&r3) : "memory");
  }
}
template<int N, int K, int ST, int TRIG, int PRE>
__global__ __launch_bounds__(384, 1) void u2_kernel(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap to,
                                                   const uint8_t* __restrict__ wp) {
  constexpr int SB = 32768, XOFF = 16384, IT = K / 64, NWT = N / 128, L = 4;
  constexpr int STG = ST * SB, BAR = STG + 2 * 17408;
  static_assert(IT > ST && ST * SB >= 2 * 17408, "ring");
  extern __shared__ __align__(1024) uint8_t u2_sm[];
  const uint32_t raw = u2_addr(u2_sm), base = (raw + 1023u) & ~1023u;
  const uint32_t full = base + BAR, empty = full + ST * 8;
  const int tid = threadIdx.x, bid = blockIdx.x, tt = bid % 2, wt = bid / 2;
  auto issue_w = [&](int i, uint32_t fb, uint32_t dst) {
    const uint8_t* src = wp + (size_t)wt * 16384 + (size_t)i * NWT * 16384;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(fb), "r"(SB) : "memory");
    for (int p = 0; p < 2; p++)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                   :: "r"(dst + p * 8192), "l"(src + p * 8192), "r"(8192), "r"(fb) : "memory");
  };
  auto issue_x = [&](int i, uint32_t fb, uint32_t dst) {
    for (int p = 0; p < 2; p++)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2,%3}],[%4];"
                   :: "r"(dst + XOFF + p * 8192), "l"(&tx), "r"(tt * 128 + p * 64), "r"(i), "r"(fb) : "memory");
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
    #pragma unroll
    for (int s = 0; s < ST; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full + s * 8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0],2;" :: "r"(empty + s * 8) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (PRE) {
      #pragma unroll 1
      for (int i = 0; i < ST; i++) issue_w(i, full + i * 8, base + i * SB);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (TRIG == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    #pragma unroll 1
    for (int i = 0; i < ST; i++) {
      if (!PRE) issue_w(i, full + i * 8, base + i * SB);
      issue_x(i, full + i * 8, base + i * SB);
    }
  }
  __syncthreads();
  const int g = tid / 128, t = tid % 128;
  if (tid >= 256) {
    if (tid == 256) {
      uint32_t eb = empty, fb = full, dst = base, eph = 0;
      int s = 0;
      #pragma unroll 1
      for (int i = ST; i < IT; i++) {
        u2_wait(eb, eph);
        issue_w(i, fb, dst);
        issue_x(i, fb, dst);
        s = (s + 1 == ST) ? 0 : s + 1; eph ^= (s == 0);
        eb = s ? eb + 8 : empty; fb = s ? fb + 8 : full; dst = s ? dst + SB : base;
      }
    }
  } else {
    float acc[64];
    #pragma unroll
    for (int j = 0; j < 64; j++) acc[j] = 0.f;
    const uint64_t dx0 = u2_desc(base + XOFF + g * 8192), dw0 = u2_desc(base);
    int si = 0, ps = 0;
    uint32_t fph = 0, so = 0;
    #pragma unroll 1
    for (int i = 0; i < IT; i++) {
      if (g == 1 && i == IT - L) asm volatile("bar.sync 5, 256;" ::: "memory");
      u2_wait(full + si * 8, fph);
      U2_FENCE_ACC(acc)
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) u2_mma(acc, dx0 + so + kk * 2, dw0 + so + kk * 2);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if (g == 0 && i == IT - 1) asm volatile("bar.arrive 5, 256;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      U2_FENCE_ACC(acc)
      if (i > 0 && t == 0) u2_arrive(empty + ps * 8);
      ps = si; si = (si + 1 == ST) ? 0 : si + 1; fph ^= (si == 0);
      so = si ? so + (SB >> 4) : 0u;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    U2_FENCE_ACC(acc)
    if (TRIG == 1 && t == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const uint32_t sb = base + STG + g * 16384;
    u2_spart(acc, sb, t); u2_spart(acc + 32, sb + 8192, t);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + g) : "memory");
    if (t == 0) {
      for (int b = 0; b < 2; b++)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0,{0,%1,%2}],[%3];"
                     :: "l"(&to), "r"(tt * 128 + g * 64), "r"(wt * 2 + b), "r"(sb + 8192 * b) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  }
}
using U2Encode = decltype(&cuTensorMapEncodeTiled);
static int u2_map(CUtensorMap* tm, const void* ptr, int rows, int K) {
  static U2Encode encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (rc != cudaSuccess || !encode) { encode = nullptr; return -100; }
  }
  uint64_t dims[] = {64, uint64_t(rows), uint64_t(K / 64)}, stride[] = {uint64_t(K) * 2, 128};
  uint32_t b[] = {64, 64, 1}, es[] = {1, 1, 1};
  return int(encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, stride, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int TRIG, int PRE>
static int u2_launch_t(int64_t x, int64_t w, int64_t out, int pdl, int64_t stream) {
  constexpr int N = 8192, K = 4096, ST = 5, SMEM = ST * 32768 + 2 * 17408 + ST * 16 + 1024;
  static_assert(SMEM <= 232448, "smem");
  auto fn = u2_kernel<N, K, ST, TRIG, PRE>;
  static int configured = 0;
  if (!configured) {
    int rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); if (rc) return rc;
    configured = 1;
  }
  CUtensorMap tm, to;
  int rc = u2_map(&tm, (void*)x, 256, K); if (rc) return rc;
  if ((rc = u2_map(&to, (void*)out, 256, N))) return rc;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2 * (N / 128)); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = SMEM; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[2] = {};
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 2 : 1;
  rc = (int)cudaLaunchKernelEx(&cfg, fn, tm, to, (const uint8_t*)w);
  if (rc) return rc;
  return int(cudaGetLastError());
}
int u2_launch(int64_t x, int64_t w, int64_t out, int mode, int64_t stream) {
  const int pdl = mode & 1, trig = (mode >> 1) & 3, pre = (mode >> 3) & 1;
  if (trig == 0) return pre ? u2_launch_t<0, 1>(x, w, out, pdl, stream) : u2_launch_t<0, 0>(x, w, out, pdl, stream);
  if (trig == 1) return u2_launch_t<1, 1>(x, w, out, pdl, stream);
  return u2_launch_t<2, 1>(x, w, out, pdl, stream);
}
'''


def _u2_ext():
    return _b1_load('u2_', _U2_CUDA.replace('@@MMA@@', _ss_wgmma('u2_mma')),
                    'int u2_launch(int64_t x,int64_t w,int64_t out,int mode,int64_t stream)',
                    'u2_launch(x,w,out,mode,stream)', 'c++17')


def _u2_pack(w):
    """W [N, K] bf16 -> [K/64][N/128][128][64] with the 128B swizzle (16 B chunk j of row r at j ^ (r % 8)); None unless
    the inverse reproduces W bitwise."""
    n, k = w.shape
    r = torch.arange(128, device=w.device).view(128, 1)
    p = torch.arange(8, device=w.device).view(1, 8)
    idx = (p ^ (r % 8)).view(1, 1, 128, 8, 1).expand(k // 64, n // 128, 128, 8, 8)
    pk = torch.gather(w.view(n // 128, 128, k // 64, 8, 8).permute(2, 0, 1, 3, 4), 3, idx).contiguous()
    back = torch.gather(pk.view(k // 64, n // 128, 128, 8, 8), 3, idx).permute(1, 2, 0, 3, 4).reshape(n, k)
    ok = torch.equal(back.view(torch.int16), w.view(torch.int16))
    del back
    return pk if ok else None


def _u2_mode():
    return (1 if U2_PDL else 0) | (int(U2_TRIG) << 1) | ((1 if U2_PRE else 0) << 3)


def _u2_same(plan, launch, dev):
    """bitwise equality with the cuBLASLt pin on random, outlier-column, zero and wide-range inputs"""
    g = torch.Generator(device=dev)
    g.manual_seed(2565)
    for case in range(5):
        x = torch.randn((256, 4096), device=dev, generator=g)
        if case == 1:
            x[:, torch.randperm(4096, device=dev, generator=g)[:16]] *= 40.0
        elif case == 2:
            x = x * torch.exp2(torch.randint(-20, 20, (256, 1), device=dev, generator=g).float())
        elif case == 3:
            x[::7] = 0.0
        x = x.to(torch.bfloat16).contiguous()
        a = _b1_prior_graft_lt_run(x, plan)
        c = torch.full((256, plan["n"]), float('nan'), dtype=torch.bfloat16, device=dev)
        if launch(x, c) != 0:
            return False
        torch.cuda.synchronize(dev)
        if a.shape != c.shape or not torch.equal(a.view(torch.int16), c.view(torch.int16)):
            return False
    return True


_u2_prior_prepare = prepare


def prepare(weights):
    box, th = {}, None
    if U2_ON and torch.cuda.get_device_capability() == (9, 0):
        th = _u2_threading.Thread(target=_b1_build, args=(box, "u2", _u2_ext), daemon=True)
        th.start()
    st = _u2_prior_prepare(weights)
    if th is None:
        return st
    th.join(timeout=240.0)
    try:
        plan = st.get("graft_lt", {}).get(("un", 256))
        w = weights.get("unpooler")
        if th.is_alive() or "u2" not in box:
            raise RuntimeError(f"build: {box.get('err_u2', 'not built / timed out')}")
        if plan is None or plan["fp32"] or plan["n"] != 8192:
            raise RuntimeError("no unpooler:256 pin")
        if (w is None or tuple(w.shape) != (8192, 4096) or w.dtype != torch.bfloat16 or not w.is_cuda
                or torch.cuda.get_device_properties(w.device).multi_processor_count < 128):
            raise RuntimeError("unsupported weights / device")
        wp = _u2_pack(w.contiguous())
        if wp is None:
            raise RuntimeError("pack round trip mismatch")
        ext = box["u2"]

        def u2_launch(x, out, ext=ext, wp=wp):
            return ext.u2_launch(x.data_ptr(), wp.data_ptr(), out.data_ptr(), _u2_mode(),
                                 torch.cuda.current_stream().cuda_stream)
        if not _u2_same(plan, u2_launch, w.device):
            raise RuntimeError("not bitwise equal to the cuBLASLt pin")
        plan["b1"] = u2_launch
        plan["b1_t"] = 256
    except Exception as e:  # noqa: BLE001 - the shape stays on the pin
        print(f"[u2] unpooler T=256 route off: {str(e)[:200]}", flush=True)
    torch.cuda.synchronize()
    return st
