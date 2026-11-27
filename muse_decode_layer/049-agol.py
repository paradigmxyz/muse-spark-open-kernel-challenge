# okc: problem=muse_decode_layer
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 agol
# Adapted from https://github.com/vjeux/okc-2026 (commit f35a41e: muse_decode_layer.py, muse_moe_w4a16.py)
#   Copyright vjeux (Christopher Chedeau), Apache License 2.0
# Adapted from https://github.com/NathenFernandes/muse-bf16-proj (commit 86aff75: v18; the c12 weight format, the BF16
#   projection kernels, cuBLASLt plans)
#   Copyright (c) 2026 Nathen Fernandes, MIT License (notice below)
# Adapted from https://github.com/chenwainuo/okc (commit 3d418e1: the c12 register-A wgmma kernels)
#   Copyright chenwainuo, Apache License 2.0
# Adapted from https://github.com/alygg77/okc-muse-spark-kernels (commit 6cae49a: boundary 2's carry / tail split)
#   Copyright alygg77, Apache License 2.0
# Adapted from https://github.com/lee101/openkernels (commit b962743: attention v45, by the Open Kernel Lab)
#   Copyright (c) lee101, Apache License 2.0
# Adapted from https://github.com/ZhimaoL/sglang (branch x-vfgpdl), as trimmed in
#   https://github.com/keell0renz/muse-open-kernel-challenge (commit 890809c: the verify full-layer attention kernel)
#   Copyright ZhimaoL, keell0renz, Apache License 2.0
#
# MIT License (the code derived from Nathen Fernandes's v18 submission)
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
"""Muse Spark decode layer on one H200 (TP8 / EP8, no communication): one CUDA-graph-capturable kernel_fn, CUDA C++.

Pipeline: the qkv projection; attention (QK-norm, RoPE, FP8 KV-cache write, split-KV FP8 attention, merge, per-head
RMSNorm * sigmoid(gate)); the o projection and boundary 1 (residual gate, pre-FFN norm); the pooler and router, then
routing (top 8 of the biased sigmoid scores) with the pre-expert norm; the NVFP4 routed experts (this GPU's 32 of 256);
the unpooler and boundary 2 (residual gate, post-FFN norm, the next layer's pre-attention norm). Each stage's kernel is
chosen by token count from one band table (DECODE_BANDS, ATTENTION_BANDS); programmatic dependent launch chains the
kernels up to 128 tokens.

Numerics: BF16 weights stay BF16 or a lossless 11- / 12-bit packing with exact escape correction; NVFP4 experts stay
NVFP4; FP8 queries and KV cache as SGLang; FP32 accumulation; the router in FP32 up to 8 tokens, BF16 hi + lo weights
with FP32 accumulation above; activations BF16 where SGLang keeps BF16.

Entry points: prepare(weights) builds, packs and self-tests; kernel_fn(data, state) runs one layer step.
"""


# ====================================================================================================================
# common: Model dimensions, the programmatic-dependent-launch switch and the scratch-buffer guards of every stage.
# ====================================================================================================================

import concurrent.futures
from typing import NamedTuple

import torch
from torch.utils.cpp_extension import load_inline


# Model shape (the task's dimensions); the CUDA sources compile standalone and repeat them.
HIDDEN = 8192
D_EXPERT = 4096
N_EXPERTS = 256
QKV_ROWS = 2304
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
LOCAL_EXPERTS = 32  # this GPU's routed experts (EP8)
HEAD_DIM = 64
Q_DIM = NUM_Q_HEADS * HEAD_DIM  # 1024: q / o-projection width
ROPE_THETA = 500000.0
LOG2E = 1.4426950408889634


# Programmatic dependent launch up to PDL_MAX_T tokens: each kernel launches while its producer drains and waits
# (griddepcontrol.wait) right before its first read of producer data; weights and older inputs load before the wait.
PDL = True
PDL_MAX_T = 128


def _pdl(T):
    return PDL and T <= PDL_MAX_T


SCRATCH_GUARD = 1 << 16  # sentinel words after each guarded buffer: wide enough for far overruns
SCRATCH_SENTINEL = 0x5EADBEEF


# Every buffer the layer allocates or caches is a view into an allocation followed by SCRATCH_GUARD sentinel words;
# prepare() checks them after the self-tests and the warm-up ran every path, so an overrun fails loudly.
_GUARDS = []


def _guarded(t):
    nbytes = t.numel() * t.element_size()
    words = (nbytes + 3) // 4
    full = torch.full((words + SCRATCH_GUARD,), SCRATCH_SENTINEL, dtype=torch.int32, device=t.device)
    full.view(torch.uint8)[:nbytes].copy_(t.reshape(-1).view(torch.uint8))
    v = full.view(torch.uint8)[:nbytes].view(t.dtype).view(t.shape)
    _GUARDS.append((full, words))
    return v


def _check_guards():
    torch.cuda.synchronize()
    for full, words in _GUARDS:
        bad = int((full[words:] != SCRATCH_SENTINEL).sum())
        if bad:
            raise RuntimeError(f"a component kernel wrote {bad} words past a {words * 4}-byte buffer")


# ====================================================================================================================
# attention: Attention: attn_fp8_splitkv (vjeux/okc-2026's kernel: QK-norm, RoPE, FP8 cache write, split-KV FP8
# attention, merge, per-head RMSNorm * sigmoid(gate)) for every load ATTENTION_BANDS' modules do not serve; its launch
# plan, workspace and self-test.
# ====================================================================================================================

ATT7_CUDA_SRC = r"""
// FP8 (e4m3) KV-cache split-KV decode attention (sm_90, q_len 1 / 8): fused q / k norm, RoPE, gated output
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

// tuned on H200
#define OKC_NP 128  // producer threads of the flat kernels
#define OKC_ST1F 3
#define OKC_ST8F 4
#define OKC_STN 3
#define OKC_SEGK8 600  // flat q_len 8: virtual keys per request boundary
#define OKC_SEGK1 400  // flat q_len 1: the same
__device__ __noinline__ void spin_fail() {
  asm volatile("" ::: "memory");
}  // grid-spin watchdog after 2^24 polls: no trap, the poll goes on
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK                           \
  do {                                       \
    if (++_spin_n > (1u << 24)) spin_fail(); \
  } while (0)
template <int L, bool F>
struct AttnCfg {
  static constexpr int NT = (L == 1) ? 128 : 256;
  // flat kernels: a producer warpgroup issues the K/V copies
  static constexpr bool WS = F;
  static constexpr int NP = WS ? OKC_NP : 0;
  static constexpr int NTX = NT + NP;
  static constexpr int MINB = 2;  // CTAs per SM the registers must allow
  // setmaxnreg split (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1 && NP <= 128) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248
                                   : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : OKC_ST8F) : OKC_STN;
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;  // bytes per tile row: 2 KV heads x 64 e4m3
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;   // flat partition: requests per call
constexpr int MAXSEG = 64;  // flat partition: segments per CTA

struct AttnParams {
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
  // Zero between launches (the finalize re-zeroes). ws_cnt ints: [bp] split counters; 8192 / 12288 + bp coop
  // key counters, 24576 + bp their epoch; 30000.. flat-grid counters (epoch 30022), 31000.. per-SM slots
  float* ws_acc;  // [bp][nc][q_len][16][64] FP32, bp = b * Hkv / 2 + pair
  float* ws_l;    // [bp][nc][q_len][16] FP32 row sums
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;
  int cs, ncl;
  float* scratch;
  int* bar;
  int ld_qkv, row_bytes;
  float scale_log2;  // sm_scale * qk_scale_factor * log2(e)
  int tma;
  int coop;  // grid resident: every CTA finalizes a slice of the rows
  int lp;
  int lrb;            // log2(row bytes of a cache row: Hkv * 64)
  int off32;          // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  int w0;             // flat grids, 2 CTAs per SM: key share of the first CTA on each SM (1024 = even)
  int resident;       // the host checked: the grid is exactly 2 CTAs per SM and all of them are resident
  unsigned ns_magic;  // ceil(2^32 / n_splits) (0: n_splits == 1); exact for ntl < 2^20
  int bshift;         // sorted flat kernels: the cache's rows span SORT_BUCKETS buckets of index >> bshift
  int pdlf;
  CUtensorMap tk, tv;
  CUtensorMap tpt;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n" ::"r"(dst),
      "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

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
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile(
      "{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
// Named barriers: 1 consumers, 2 producers, 3 / 4 warpgroups, 7 all (barrier.sync: roles arrive from different code)
__device__ __forceinline__ void xrole_sync() { asm volatile("barrier.sync 7, %0;\n" ::"r"(blockDim.x) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory"); }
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
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float pr8(float x) { return x; }
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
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

__device__ __forceinline__ void gpu_fence() { __threadfence(); }
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3)
               : "memory");
}

__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(e[0]),
        "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// floor(x / d), exact for 0 <= x, d < 2^24
__device__ __forceinline__ int fdiv_i(int x, int d) {
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
typedef int ix_t;  // 32-bit offsets: sizes checked on the host
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const AttnParams& p, int64_t row,
                                                    int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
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

// Unused members keep the tuned shared-memory layout.
template <int L, bool F, bool SRT = false>
struct AttnSharedStorage {
  uint8_t k[AttnCfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[AttnCfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];
  uint64_t pbar[4];  // producer mode: page-index slots landed (TMA)
  int pgc;
  int dbgn;
  int vidx;                      // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];  // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];              // producer mode: stage landed (NP producer arrivals, cp.async .noinc)
  uint64_t empty[8];             // producer mode: stage consumed (NT consumer arrivals)
  uint64_t vtf[2];
  uint64_t vte[2];
  uint64_t qdone;
  int claim[2];
  int nxt[4][2];
  int idx[2 * AttnCfg<L, F>::STAGES * TILE];
  // L == 1: bf16 q rows; L == 8: q staging, then per KV head a double-buffered 72 x 64 e4m3 V^T (K-major, 64B swizzle)
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];  // L == 8: e4m3 q per KV head (64 x 64, K-major, 64B swizzle)
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];  // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];
  uint8_t kn[L * ROWB];  // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];
  float scl[4];
  long long cloc[L];
  int flag;
  int sense;  // the cooperative counters' epoch
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
  int srt[SRT ? SORT_KEYS : 0];                 // SRT: cached page indices, bucketed by row
  int hst[SRT ? SORT_BUCKETS : 0];              // unused
  int wsm[SRT ? 8 : 0];                         // warp sums of the scan
  int wc[SRT ? 8 : 0][SRT ? SORT_BUCKETS : 1];  // per-warp bucket counts, then starts
};

template <int L>
__device__ __forceinline__ void sum_copies(const AttnParams& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (p.nc == 1) {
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
  if (p.nc == 8) {
    if (act) {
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

// Last-CTA finalize, nc == 1: normalize, RMSNorm * sigmoid(gate), store, re-zero
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const AttnParams& p, const int b, const int pair, const int bp,
                                        const float vscale) {
  const int tid = threadIdx.x;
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
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 +
                                                (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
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
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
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
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
          *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      if constexpr (!PTR)
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
            *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    // st.shared rows are read by the QK wgmma (async proxy)
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const AttnParams& p, AttnSharedStorage<L, FLAT, (MODE & 16) != 0>& S,
                                        const int b_, const int pair_, const bool first, const int start_,
                                        const int end_, const int seq_, const int n_keys_, const int copy_,
                                        const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
  // false only on a SPEC length miss (nothing written): the caller re-runs with the real length
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)  // warp-uniform: address math in uniform registers
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // MODE & 3: 1 split-KV, 2 never launched, 3 cooperative, 0 run-time; & 4 ONE (<= 1 tile/split), & 8 SPEC
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  constexpr bool SRT = (MODE & 16) != 0;  // q_len 1 flat: page indices sorted by row
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = AttnCfg<L, FLAT>::NT;
  constexpr int STAGES = AttnCfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = AttnCfg<L, FLAT>::WS;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;

  if constexpr (WS) {
    constexpr int NP = AttnCfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;
    constexpr int PK = TILE / PR;
    if (!skip_init_) {
      if (ROLE == 2 && tid == 0) {
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);
        }
        mbar_fence_init();
      }
      xrole_sync();
    }
    if constexpr (ROLE == 1) {
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      constexpr bool TMAPG_ON = L == 1 && !SRT;
      constexpr int PS = 4, PD = 3;
      if constexpr (TMAPG_ON) {
        if (q == 0) {
          for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
          mbar_fence_init();
        }
        asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
      }
      // 16-byte aligned window: stays inside the table's allocation (256-byte aligned)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & ~3LL;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = x % PS;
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
        const int slot = x % PS;
        mbar_wait_full(&S.pbar[slot], (x / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
        fence_proxy_async();  // slot reads before its bulk_load refill (after bar.sync 2)
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          if constexpr (SRT)
            dst[k] = (x < ntiles && pos < cache_end) ? S.srt[chunk + pos - start] : 0;
          else
            dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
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
              if (p.off32) {
                const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) +
                                     (uint32_t)(pair * 128 + ch * 16);
                cp_async16(kb + so, p.k_cache + off, 16);
                cp_async16(vb + so, p.v_cache + off, 16);
              } else {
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
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");  // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      cp_wait<0>();
      xrole_sync();
      return true;
    }
  }
  if constexpr (ROLE != 1) {
    const int prow = tid >> 1, phalf = tid & 1;
    const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
    const int part = tid & 7;

    const int cchunk = tid & 7, crow0 = tid >> 3;
    constexpr int RPP = NT / 8;
    auto issue_kv = [&](int x, bool with_new) {
      const int st = x % STAGES;
      const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
      bool generic = false;  // st.shared into a K stage: needs a proxy fence
      if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {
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
          if (p.off32) {
            const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) +
                                 (uint32_t)(pair * 128 + cchunk * 16);
            cp_async16(smem_u32(dk), p.k_cache + off, 16);
            cp_async16(smem_u32(dv), p.v_cache + off, 16);
          } else {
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
        } else {  // past the range: masked out of S; V must be finite (P = 0 times V)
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
    auto ws_acquire = [&](int i, int st) {
      mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
      const int t0 = start + i * TILE;
      const int lo = max(t0, seq), hi = min(t0 + TILE, end);
      if (lo < hi) {
        for (int e = tid; e < (hi - lo) * 8; e += NT) {
          const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        if (L == 8) fence_proxy_async();
      }
      return lo < hi;
    };

    int tidL = tid, partL = part;  // SPEC: re-read below
    constexpr int QPASS = L * 16 / RPP;
    const bool has_new = end > seq;
    constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
    constexpr bool IDXF = !WS;
    {
      if constexpr (!WS) {
#pragma unroll
        for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
      }
      cp_commit();
      if (!WS && (MODE & 8)) {
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));  // late read: q math after the index copies
        partL = tidL & 7;
      }

      // PDL: qkv is the previous kernel's output; no qkv access before this wait
      pdl_wait();
      tfor<L * 16 * 8, NT>(tidL, [&](int e) {
        const int rr = e >> 3, ch = e & 7;
        const int j = rr >> 4, hh = rr & 15;
        cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]),
                   p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
      });
      if (has_new) {
        tfor<L * 4 * 8, NT>(tidL, [&](int e) {
          const int rr = e >> 3, ch = e & 7;
          const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
          const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
          cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
        });
      }
      if (tidL < 8)
        cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
      else if (tidL == 8)
        cp_async4(smem_u32(&S.scl[0]), p.k_scale);
      else if (tidL == 9)
        cp_async4(smem_u32(&S.scl[1]), p.v_scale);
      else if (!FLAT && M_COOP && tidL == 10)
        cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
      else if (tidL >= 16 && tidL < 16 + L) {
        const int jj = tidL - 16;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])),
                     "l"(p.cache_loc + b * L + jj));
      }
      cp_commit();
      if (split == 0 && (FLAT || !M_CL)) {  // warm L2 with the gate rows for whichever CTA finishes last
        tfor<L * 16, NT>(tidL, [&](int e) {
          const __nv_bfloat16* gp =
              p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
        });
      }

      cp_wait<IDXF ? 1 : 0>();
      csync<WS, NT>();
      if constexpr (!FLAT && (MODE & 8) != 0) {
        if (seq_real_ != seq) {
          cp_wait<0>();
          __syncthreads();
          return false;
        }
      }
      if constexpr (!WS) {
        bool one = false;
        if (ONE && p.off32 && p.lp == 0) {
          one = true;
          const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
          const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
          const int cend = min(end, seq);
#pragma unroll
          for (int k = 0; k < TILE / RPP; ++k) {
            const int r = crow0 + RPP * k;
            const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
            const int pr = start + r;
            const bool cached = pr < cend;
            const bool doit = cached || pr >= end;
            const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
            cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
            cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
          }
#pragma unroll
          for (int k = 0; k < STAGES - 1; ++k) cp_commit();
        }
        if (!one) {
#pragma unroll
          for (int k = 0; k < STAGES - 1; ++k) {
            if (k < ntiles) issue_kv(k, false);
            issue_idx(k + STAGES - 1);
            cp_commit();
          }
        }
      }
    }

    if constexpr (IDXF) {
      cp_wait<STAGES - 1>();
      csync<WS, NT>();
    }
    if (p.rope) {
      tfor<L * 32, NT>(tidL, [&](int e) {
        const int j = e >> 5, i = e & 31;
        const float ang = (float)(seq + j) * S.ifreq[i];
        float sv, cv;
        // Cody-Waite mod 2 pi, then __sincosf on [-pi, pi] (~5e-7 abs error)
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
      uint4 qw;
      uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
      // q_len 8 rounds q to e4m3: kept unit-RMS (as SGLang); the scale goes on the scores (else subnormals)
      const float qsc = (L == 8) ? 1.f : sl2;
      const int hk = hh >> 3, gg = hh & 7;
#pragma unroll
      for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
      if constexpr (L == 1) {
        const uint32_t t1 = qwp[1];
        qwp[1] = qwp[2];
        qwp[2] = t1;
      }
      if constexpr (WS) {
        *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
      } else {
        uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;  // last stage, still free
        *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
      }
    }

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
        ss = oct_sum(ss);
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
          sc = __fdividef(1.f, kscale);  // exact for power-of-two scales
        } else {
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
            uint8_t* g8 = const_cast<uint8_t*>(
                cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
            *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
          }
        }
      }
    }
    csync<WS, NT>();
    if (!WS && has_new) {
      for (int x = 0; x < STAGES - 1 && x < ntiles; ++x) {
        const int st = x % STAGES;
#pragma unroll
        for (int k = 0; k < TILE / RPP; ++k) {
          const int r = crow0 + RPP * k;
          const int pos = start + x * TILE + r;
          if (pos >= seq && pos < end) {
            const int sw = ((cchunk ^ (r & 7)) << 4);
            *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
            *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          }
        }
      }
      if (L == 8) fence_proxy_async();
    }

    constexpr int MT = 1;
    constexpr int NROW = (L == 1) ? 1 : 2;
    const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);
    const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);
    float o[MT][8][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
    float m_r[NROW], l_r[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      m_r[r] = -INFINITY;
      l_r[r] = 0.f;
    }
    const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
    const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

    if constexpr (L == 1) {
      uint32_t qa[4][2];
      {
        const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
        const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
        const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
        qa[0][0] = l0.x;
        qa[0][1] = l0.y;
        qa[1][0] = l0.z;
        qa[1][1] = l0.w;
        qa[2][0] = l1.x;
        qa[2][1] = l1.y;
        qa[3][0] = l1.z;
        qa[3][1] = l1.w;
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
        float s[4][4];
        uint32_t kw[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int key = 32 * wsub + 8 * nt + g;
          const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
          kw[nt][0] = kb.x;
          kw[nt][1] = kb.y;
          kw[nt][2] = kb.z;
          kw[nt][3] = kb.w;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]),
                    cvt2h(kw[nt][2 * h]));
            mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]),
                    cvt2h(kw[nt][2 * h + 1]));
          }
          s[nt][0] = se[0] + so[2];
          s[nt][1] = se[1] + so[3];
          s[nt][2] = 0.f;
          s[nt][3] = 0.f;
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
          if constexpr (ONE) {
            l_r[0] = ls;
          } else {
            l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              o[0][t][0] *= alpha;
              o[0][t][1] *= alpha;
            }
          }
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t b0[8], b1[8];
            load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
            const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
            const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
            for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
          }
        }
        if constexpr (WS) {
          __syncwarp();
          mbar_arrive(&S.empty[(tb + i) % STAGES]);
        }
      }
      pdl_launch_dependents();
    } else {
      // L == 8: FP8 wgmma QK^T, PV (warpgroup = KV head, rows = 8 tokens x 8 heads); e4m3 P as in SGLang's FA3;
      // lazily moved per-row offset; row sums from 8 rows of ones in V^T
      uint32_t qa8[2][4];
      {
        const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
        const int r0 = 16 * wsub + g, r1 = r0 + 8;
        const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
        const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
            const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
            const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
            qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
            qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
          }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int kb = 32 * ks + 16 * hf + 4 * tig;
            *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) +
                                         (kb & 15)) = qa8[ks][2 * hf];
            *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) +
                                         (kb & 15)) = qa8[ks][2 * hf + 1];
          }
        fence_proxy_async();
      }
      float cr[2] = {0.f, 0.f};
      const float ssc = sl2;  // raw score -> log2 units
      float lacc[4] = {0.f, 0.f, 0.f, 0.f};
      bool first = true;
      {  // pin the zero init before the loop (ptxas C7515)
        float* oz = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
      }
      const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
      const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
      const int vr0 = (vw >= 4) ? 1 : 0;
      const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
      const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
      const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
      const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
      const int stj = lane & 7, stm = lane >> 3;
      const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
      constexpr bool STSM_ON = !FLAT;
      // P fragments of the in-flight PV wgmma: live (fenced) until the next wgmma wait
      uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
      int st_c = tb % STAGES;
      uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
      const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
      const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
      const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
      const uint32_t vsrc0 = smem_u32(S.v);
      uint8_t* vtb_c = S.kvq + hk * 4608;
      const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
      uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
      const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
      const int i_new = seq > start ? (seq - start) / TILE : 0;
      uint32_t r_lo = 0x7fffffffu, r_span = 0u;  // tiles [r_lo, r_lo + r_span]: no mask, no new rows
      if constexpr (WS) {
        const int hi2 = min(end - 1, seq - 1);
        const int a = (lo_all - start + TILE - 1) / TILE;
        const int z = hi2 - (TILE - 1) - start;
        const int bz = z >= 0 ? z / TILE : -1;
        r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
        r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
      }
      constexpr int UNR8 = WS ? 2 : 1;  // pragma arguments are not macro-expanded
#pragma unroll(UNR8)
      for (int jj = 0; jj < ntiles; ++jj) {
        const int i = jj;
        if constexpr (WS) {
          // warpgroups sync only at tile 0 and on patched tiles: V^T is double-buffered and each warp's
          // wgmma wait covers the PV that read it
          mbar_wait_full(&S.full[st_c], ph_c);
          const bool patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) &&
                               ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
          if (patched || i == 0) csync<WS, NT>();
        } else {
          cp_wait<STAGES - 2>();
          __syncthreads();
        }

        const int st = st_c;
        float s[32];
        wgmma_fence();
        {
          const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
          const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
          const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
          const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
          wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
          wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
        }
        wgmma_commit();
        if constexpr (!WS) {
          if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);  // refills tile i-1's stage
          issue_idx(i + 2 * STAGES - 2);
          cp_commit();
        }
        if constexpr (FLAT) {
          wgmma_wait<1>();
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          float* od0 = &o[0][0][0];
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
        }
        uint8_t* vtb = vtb_c;
        // V^T rows 64..71: e4m3 ones (0x38), so PV also yields the row sums
        if (jj == 0) {
          const int wt = tid & 127;
          *reinterpret_cast<uint2*>(S.kvq + ((wt >> 6) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
              make_uint2(0x38383838u, 0x38383838u);
        }
        // V -> V^T (72 x 64): k = 4q + 2h + b for key = 8h + 2q + b in each 16-key block
        {
          const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t r0, r1, r2, r3;
            ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
            if constexpr (STSM_ON) {
              stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                      prmt(r2, r3, vsel1));
            } else {
#pragma unroll
              for (int g2 = 0; g2 < 2; ++g2) {
                const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
                const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
                *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;
                *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;
              }
            }
          }
        }
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(s[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        if constexpr (WS) {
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
        // PCHK: P > 256 (score > offset + 8, byte > 0x78) sets bit 7 of byte + 7: move the offsets, repack P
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
        if (!chk) {
          mlo *= ssc;
          mhi *= ssc;
        }
        float dlo, dhi;
        if (first) {
          mlo = quad_max(mlo);
          mhi = quad_max(mhi);
          dlo = (mlo == -INFINITY) ? 0.f : mlo;
          dhi = (mhi == -INFINITY) ? 0.f : mhi;
          cr[0] = dlo;
          cr[1] = dhi;
          first = false;
        } else {
          dlo = cr[0];
          dhi = cr[1];
          if (!PCHK && __any_sync(0xffffffffu, mlo > cr[0] + 8.f || mhi > cr[1] + 8.f)) {
            mlo = quad_max(mlo);
            mhi = quad_max(mhi);
            const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              o[0][t][0] *= alo;
              o[0][t][1] *= alo;
              o[0][t][2] *= ahi;
              o[0][t][3] *= ahi;
            }
            lacc[0] *= alo;
            lacc[1] *= alo;
            lacc[2] *= ahi;
            lacc[3] *= ahi;
            cr[0] = nlo;
            cr[1] = nhi;
            dlo = nlo;
            dhi = nhi;
          }
        }
        {
          if constexpr (PCHK) {
            auto pack2 = [&]() {
#pragma unroll
              for (int kk = 0; kk < 2; ++kk) {
                const float* sv = s + 16 * kk;
                pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)),
                                    ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
                pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)),
                                    ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
                pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)),
                                    ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
                pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)),
                                    ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
              }
            };
            pack2();
            if (chk) {
              constexpr uint32_t PB = 0x07070707u;
              const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                                   (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) &
                                  0x80808080u;
              if (__any_sync(0xffffffffu, ov != 0u)) {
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
                for (int t = 0; t < 8; ++t) {
                  o[0][t][0] *= alo;
                  o[0][t][1] *= alo;
                  o[0][t][2] *= ahi;
                  o[0][t][3] *= ahi;
                }
                lacc[0] *= alo;
                lacc[1] *= alo;
                lacc[2] *= ahi;
                lacc[3] *= ahi;
                cr[0] = nlo;
                cr[1] = nhi;
                dlo = nlo;
                dhi = nhi;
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
            fence_proxy_async();
            wgsync(hk);
            wgmma_fence();
            wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
            wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
            wgmma_commit();
          }
#pragma unroll
          for (int kk = 0; kk < (PCHK ? 0 : 2); ++kk) {
            const float* sv = s + 16 * kk;
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)),
                                ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)),
                                ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)),
                                ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)),
                                ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
            float* od = &o[0][0][0];
            if (kk == 0) {
              fence_proxy_async();
              wgsync(hk);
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
          wgmma_wait<0>();  // none in flight across the loop edge (ptxas C7515)
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        }
        {
          if (++st_c == STAGES) {
            st_c = 0;
            ph_c ^= 1u;
          }
          vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
          vdesc_c ^= vdesc_x;
        }
      }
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
      l_r[0] = 0.25f * lacc[0];  // each quad lane holds the full sum; the merge quad-sums
      l_r[1] = 0.25f * lacc[2];
    }

    // merge: o, l scaled by 2^m (m <= 126) to the common reference 2^0; FP32 red.add into the workspace
    bool do_red = true;
    if (L == 1) {
      cp_wait<0>();
      csync<WS, NT>();
      float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
      if (wsub == 1) {
        xs[0] = m_r[0];
        xs[1] = l_r[0];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          xs[2 + 2 * t] = o[0][t][0];
          xs[3 + 2 * t] = o[0][t][1];
        }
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
    if (M_CL) {  // MODE 2, never launched: kept, as it changes ptxas output of the other builds
      cp_wait<0>();
      csync<WS, NT>();
      float* PB = reinterpret_cast<float*>(S.k);
      float* PL = PB + L * 16 * 64;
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
            if constexpr (L == 1) {  // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t
#pragma unroll
              for (int c = 0; c < 2; ++c)
#pragma unroll
                for (int t4 = 0; t4 < 8; t4 += 4)
                  *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
                      make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                                  o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
            } else {  // natural dims: n-tile t, column c <-> dim 8*t + 2*tig + c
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
      return true;
    }
    if (do_red) {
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
        } else {
          const bool odd = tig & 1;  // tig, tig ^ 1 swap halves: 16-byte reds
#pragma unroll
          for (int t = 0; t < 8; t += 2) {
            const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
            const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
            const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
            const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
            red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0,
                   odd ? b1 : r1);
          }
        }
        if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
      }
    }
    // no per-thread fences: thread 0's acq_rel atomic after the CTA barrier releases all reds (cumulativity,
    // as CUTLASS's semaphore) and acquires the other CTAs'
    csync<WS, NT>();
    if ((FLAT && L == 8) && M_COOP) {
    } else if (!FLAT && M_COOP) {
      const int split_idx = (int)blockIdx.x;
      int nact = fdiv_i(n_keys + chunk - 1, chunk);
      int R = fdiv_i(L * 16 + nact - 1, nact);
      asm volatile("" : "+r"(nact), "+r"(R));  // keeps both divisions above the spin
      if (tid == 0) {
        // key counters alternate by epoch parity; the last split zeroes the other and bumps the epoch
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
      }
      csync<WS, NT>();
      const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
      const int part = tid & 7;
      for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
        const int rr = rbase + (tid >> 3);
        const bool act = rr < r_hi;
        const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
        const uint4 graw =
            act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 +
                                                  (16 * pair + hh) * 64 + part * 8)
                : make_uint4(0, 0, 0, 0);
        float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float lsum = 0.f;
        sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
        const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          y[e] = pr8(y[e] * inv);
          ss += y[e] * y[e];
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
        if (act)
          *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
      }
    } else {
      if (tid == 0) {
        const int mine = end - start;
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
                     : "=r"(old)
                     : "l"(p.ws_cnt + bp), "r"(mine)
                     : "memory");
        S.flag = (old + mine == n_keys);  // the last split by key count finalizes
      }
      csync<WS, NT>();
      if (S.flag) {
        if (p.nc == 1) {
          fin_nc1<L, NT>(p, b, pair, bp, vscale);
        } else {
          const int part = tid & 7;
          for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
            const int j = rr >> 4, hh = rr & 15;
            float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float lsum = 0.f;
            const uint4 graw = *reinterpret_cast<const uint4*>(
                p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
            sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
            const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              y[e] = pr8(y[e] * inv);
              ss += y[e] * y[e];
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
    if constexpr (WS)
      xrole_sync();
    else
      __syncthreads();
  }
  return true;
}

// Flat coop grid: after a grid-wide count each CTA finalizes a row slice; the last arrival resets counters
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const AttnParams& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
  csync<WS, NT>();
  if (tid == 0) {
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      {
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
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv +
                                                             (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      y[e] = pr8(y[e] * inv);
      ss += y[e] * y[e];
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
__global__ void __launch_bounds__(AttnCfg<L, FLAT>::NTX, AttnCfg<L, FLAT>::MINB)
    attn_fp8_splitkv_kernel(const __grid_constant__ AttnParams p) {
  constexpr bool SRT = (MODE & 16) != 0;
  constexpr int NT = AttnCfg<L, FLAT>::NT;
  constexpr int STAGES = AttnCfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // wgmma swizzled tiles need a 1024-byte aligned base
  AttnSharedStorage<L, FLAT, SRT>& S =
      *reinterpret_cast<AttnSharedStorage<L, FLAT, SRT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  if (!FLAT) {
    const int split = blockIdx.x, b = blockIdx.y;
    // SPEC (B = 1, page size 1): SGLang's FA3 page_table has seq_len + q_len columns, so seq = width - q_len is
    // speculated and checked before any index is used
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
      chunk = (chunk + 15) & ~15;
      if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
        const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
        chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      }
      int start = lo + split * chunk;
      int end = min(seq + L, start + chunk);
      if (start >= end) {
        if (SPEC && seq != seq_ld) {
          seq = seq_ld;
          continue;
        }
        return;
      }
      if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys,
                                    split - fdiv_i(split, p.nc) * p.nc, chunk, 0, SPEC ? seq_ld : seq))
        return;
      seq = seq_ld;
    }
  }
  if constexpr (FLAT && L == 8) {
    if (p.coop && threadIdx.x == 0) {
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  const bool w0on = p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  if (w0on && threadIdx.x == 32) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
    const int Gx = gridDim.x;
    w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
    if (w0_rank >= 2) atomicExch(p.ws_cnt + 30003, 1);
    if (w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
    gpu_fence();
    atomicAdd(p.ws_cnt + 30002, 1);
  }
  if constexpr (L == 1 && AttnCfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {
      for (int st = 0; st < AttnCfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], AttnCfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], AttnCfg<L, FLAT>::NT);
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int run = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  // SEGK virtual keys before each request after the first: a crossing CTA pays for its extra segment
  constexpr int SEGK = (L == 8) ? OKC_SEGK8 : (SRT ? OKC_SEGK1S : OKC_SEGK1);
  const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
  const int c = blockIdx.x, G = gridDim.x;
  int cs, ce;
  if constexpr (SRT) {
    const int ne = max(0, G - SORT_LATE_CTAS);
    const double sc = (double)T / (double)(G * 1024 + SORT_EARLY * ne);
    cs = (int)(sc * (double)(c * 1024 + SORT_EARLY * min(c, ne)));
    ce = c + 1 == G ? (int)T : (int)(sc * (double)((c + 1) * 1024 + SORT_EARLY * min(c + 1, ne)));
  } else {
    cs = (int)((int64_t)c * T / G);
    ce = (int)((int64_t)(c + 1) * T / G);
  }
  int vc = c;
  if (w0on) {
    // slot 2 * SM + arrival rank sets the share (w0): two CTAs on one SM progress unequally
    if (threadIdx.x == 32) {
      const unsigned smid = w0_smid;
      int* arrive = p.ws_cnt + 30002;
      int* bad = p.ws_cnt + 30003;
      int rank = w0_rank;
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
      if (!v) {
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n"
                     : "=r"(other)
                     : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1))
                     : "memory");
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
  if (SEGK > 0) {
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v)
          lo_b = mid;
        else
          hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (cs >= ce) {
    if constexpr (L == 8) {
      if (p.coop) {
        if constexpr (AttnCfg<L, FLAT>::WS) {
          if (threadIdx.x < AttnCfg<L, FLAT>::NT) flat_finalize<L, true, AttnCfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, AttnCfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }
  if constexpr (SRT) {
    if (threadIdx.x < 32) {
      int n = 0;
      for (int b0 = 0; b0 < p.B; b0 += 32) {
        const int b = b0 + (int)threadIdx.x;
        const int c0 = b < p.B ? S.cum[b] : 0, c1 = b < p.B ? S.cum[b + 1] : 0;
        const bool in = b < p.B && c0 < ce && c1 > cs;
        const unsigned m = __ballot_sync(0xffffffffu, in);
        const int idx = n + __popc(m & ((1u << threadIdx.x) - 1u));
        if (in && idx < MAXSEG) {
          S.seg[idx][0] = b;
          S.seg[idx][1] = max(cs, c0) - c0;
          S.seg[idx][2] = min(ce, c1) - c0;
        }
        n += __popc(m);
      }
      if (threadIdx.x == 0) S.nseg = min(n, MAXSEG);
    }
  } else if (threadIdx.x == 0) {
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
  __syncthreads();
  const int nseg = S.nseg;
  if constexpr (SRT) {
    // SRT: bucket page indices by cache row; positions depend only on the input (warp-private counters,
    // __syncwarp-ordered rounds), so replays sum the keys in the same order
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    constexpr int NTH = AttnCfg<L, FLAT>::NTX;
    constexpr int NW = NTH / 32;
    constexpr int NBS = SORT_BUCKETS / 2;  // buckets per segment
    static_assert(SORT_BUCKETS == NTH, "one bucket per thread in the scan");
    constexpr int JM = (SORT_KEYS + NTH - 1) / NTH;
    static_assert(JM * 32 < 65536, "16-bit offsets");
    const unsigned sh = (unsigned)p.bshift + 1;
    int off = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; k += 2) {
      const bool two = k + 1 < nseg;
      const int b0 = S.seg[k][0], s00 = S.seg[k][1], s01 = S.seg[k][2];
      const int b1 = two ? S.seg[k + 1][0] : b0, s10 = two ? S.seg[k + 1][1] : 0, s11 = two ? S.seg[k + 1][2] : 0;
      const int n0 = min(s01, __ldg(p.seq_lens + b0)) - s00;            // cached keys of segment 0
      const int n1 = two ? min(s11, __ldg(p.seq_lens + b1)) - s10 : 0;  // and of segment 1
      const int len0 = s01 - s00;  // segment 0's list span (its new-row slots last)
      const int tot = len0 + n1;
      const int* src0 = p.page_table + (ix_t)b0 * p.max_pages + s00;
      const int* src1 = p.page_table + (ix_t)b1 * p.max_pages + s10 - len0;
      unsigned rv[JM];
#pragma unroll
      for (int j = 0; j < JM; ++j) {
        const int i = tid + NTH * j;
        rv[j] = (i < n0) ? (unsigned)__ldg(src0 + i) : (i >= len0 && i < tot) ? (unsigned)__ldg(src1 + i) : 0u;
      }
#pragma unroll
      for (int u = 0; u < NW; ++u) S.wc[u][tid] = 0;
      __syncthreads();
      uint16_t* ofs = reinterpret_cast<uint16_t*>(S.k);
      static_assert(JM * NTH * 2 <= (int)sizeof(S.k), "the offsets fit the K stages");
#pragma unroll
      for (int j0 = 0; j0 < JM; j0 += SORT_RB) {
        int o[SORT_RB];
#pragma unroll
        for (int t = 0; t < SORT_RB; ++t) {
          const int j = j0 + t, i = tid + NTH * j;
          o[t] = 0;
          if (j < JM && (i < n0 || (i >= len0 && i < tot))) {
            const int bk = (i >= len0 ? NBS : 0) + (int)min(rv[j] >> sh, (unsigned)(NBS - 1));
            o[t] = atomicAdd(&S.wc[w][bk], 1);
          }
          __syncwarp();  // the warp's counter updates in round order
        }
#pragma unroll
        for (int t = 0; t < SORT_RB; ++t)
          if (j0 + t < JM) ofs[(j0 + t) * NTH + tid] = (uint16_t)o[t];
      }
      __syncthreads();
      {
        int cw[NW];
        int v = (tid == NBS - 1) ? len0 - n0 : 0;
#pragma unroll
        for (int u = 0; u < NW; ++u) {
          cw[u] = S.wc[u][tid];
          v += cw[u];
        }
        int x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int t = __shfl_up_sync(0xffffffffu, x, o);
          if (lane >= o) x += t;
        }
        if (lane == 31) S.wsm[w] = x;
        __syncthreads();
        int base = off + x - v;
        for (int u = 0; u < w; ++u) base += S.wsm[u];
#pragma unroll
        for (int u = 0; u < NW; ++u) {
          S.wc[u][tid] = base;
          base += cw[u];
        }
      }
      __syncthreads();
#pragma unroll
      for (int j0 = 0; j0 < JM; j0 += SORT_RB) {
        int ps[SORT_RB];
#pragma unroll
        for (int t = 0; t < SORT_RB; ++t) {
          const int j = j0 + t, i = tid + NTH * j;
          ps[t] = -1;
          if (j < JM && (i < n0 || (i >= len0 && i < tot))) {
            const int bk = (i >= len0 ? NBS : 0) + (int)min(rv[j] >> sh, (unsigned)(NBS - 1));
            ps[t] = S.wc[w][bk] + (int)ofs[j * NTH + tid];
          }
        }
#pragma unroll
        for (int t = 0; t < SORT_RB; ++t)
          if (ps[t] >= 0) S.srt[ps[t]] = (int)rv[j0 + t < JM ? j0 + t : 0];
      }
      __syncthreads();
      off += len0 + (two ? s11 - s10 : 0);
    }
    fence_proxy_async();  // the K stages' generic writes before the async proxy
  }
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    // segments restart the stage ring and mbarrier phases; soff: offset in the sorted list
    int tb = 0, soff = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      if (s0 < s1) {
        segment<L, FLAT, R, (FLAT ? MODE : 0)>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys,
                                               vc - fdiv_i(vc, p.nc) * p.nc, SRT ? soff : 0, 0, 0,
                                               L == 1 && AttnCfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      soff += s1 - s0;
    }
  };
  if constexpr (AttnCfg<L, FLAT>::WS) {
    if (threadIdx.x >= AttnCfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(AttnCfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(AttnCfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8) {
        if (p.coop) flat_finalize<L, true, AttnCfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && L == 8) {
      if (p.coop) flat_finalize<L, false, AttnCfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}
}  // namespace

template <int L>
void launch(const AttnParams& p0, dim3 grid, cudaStream_t stream, bool pdl, bool sorted) {
  AttnParams p = p0;
  p.pdlf = pdl ? 1 : 0;
  static bool init = false;
  const int sm_f = (int)sizeof(AttnSharedStorage<L, true>) + 1024,
            sm_n = (int)sizeof(AttnSharedStorage<L, false>) + 1024;
  const int sm_s = L == 1 ? (int)sizeof(AttnSharedStorage<1, true, true>) + 1024 : 0;
  const int sm = p.flat ? (sorted ? sm_s : sm_f) : sm_n;
  static int occ_c = 0, occ_f = 0, occ_s = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
  typedef void (*KernFn)(const AttnParams);
  static const KernFn kn[4] = {attn_fp8_splitkv_kernel<L, false, 2>, attn_fp8_splitkv_kernel<L, false, 1>,
                               attn_fp8_splitkv_kernel<L, false, 2>, attn_fp8_splitkv_kernel<L, false, 3>};
  static const KernFn kn1[4] = {nullptr, attn_fp8_splitkv_kernel<L, false, 5>, nullptr,
                                attn_fp8_splitkv_kernel<L, false, 7>};
  static const KernFn ksp[4] = {nullptr, attn_fp8_splitkv_kernel<L, false, 9>, nullptr,
                                attn_fp8_splitkv_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {nullptr, attn_fp8_splitkv_kernel<L, false, 13>, nullptr,
                                 attn_fp8_splitkv_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; ++m) cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_fp8_splitkv_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], AttnCfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], AttnCfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], AttnCfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], AttnCfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_fp8_splitkv_kernel<L, true>, AttnCfg<L, true>::NTX,
                                                  sm_f);
    if constexpr (L == 1) {
      cudaFuncSetAttribute(attn_fp8_splitkv_kernel<1, true, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_s);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_s, attn_fp8_splitkv_kernel<1, true, 16>, AttnCfg<1, true>::NTX,
                                                    sm_s);
    }
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  AttnParams q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
  KernFn kern = p.flat ? (KernFn)attn_fp8_splitkv_kernel<L, true> : kn[q.coop ? 3 : 1];
  if constexpr (L == 1) {
    if (p.flat && sorted) {
      TORCH_CHECK(occ_s >= 2, "the sorted flat kernel must fit two CTAs per SM");
      kern = attn_fp8_splitkv_kernel<1, true, 16>;
    }
  }
  if (!p.flat) {
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  if (!p.flat && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (q.coop && !p.flat) {
    // the launched instance must hold the whole grid, else its grid barrier waits forever
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) {
      occ_k = occ_c1;
      plain = kn1[1];
    }
    if (kern == ksp[3]) {
      occ_k = occ_sp;
      plain = ksp[1];
    }
    if (kern == ksp1[3]) {
      occ_k = occ_sp1;
      plain = ksp1[1];
    }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? AttnCfg<L, true>::NTX : AttnCfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, q);
  } else {
    kern<<<grid, p.flat ? AttnCfg<L, true>::NTX : AttnCfg<L, false>::NTX, sm, stream>>>(q);
  }
}

void attn_fp8_splitkv_launch(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
                             torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale,
                             torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc,
                             torch::Tensor ws_l, torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv,
                             int64_t P, int64_t window, int64_t rope, int64_t n_splits, int64_t flat, int64_t nc,
                             double scale_log2, int64_t tma) {
  AttnParams p;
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
  p.B = (int)B;
  p.Hq = (int)Hq;
  p.Hkv = (int)Hkv;
  p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window;
  p.rope = (int)rope;
  p.n_splits = (int)n_splits;
  p.flat = (int)flat;
  p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024)
                   ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits)
                   : 0u;
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024 (ns_magic)");
  p.dbg = nullptr;
  p.cs = 0;
  p.ncl = 1;
  p.scratch = nullptr;
  p.bar = nullptr;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "32-bit offsets: workspace too large");
  p.bshift = 0;
  while (((k_cache.numel() / (Hkv * 64) - 1) >> p.bshift) >= SORT_BUCKETS) ++p.bshift;
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "32-bit offsets: qkv too large");
  TORCH_CHECK(out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31),
              "32-bit offsets: out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  p.tma = 0;
  p.coop = (int)((tma >> 1) & 1);
  p.w0 = (int)((tma >> 2) & 4095);
  if (p.w0 == 0) p.w0 = 1024;
  memset(&p.tk, 0, sizeof(p.tk));
  memset(&p.tv, 0, sizeof(p.tv));
  memset(&p.tpt, 0, sizeof(p.tpt));
  const bool pdl = ((tma >> 16) & 1) && major >= 9;
  const bool sorted = flat && L == 1 && ((tma >> 17) & 1);
  if (L == 1)
    launch<1>(p, grid, stream, pdl, sorted);
  else
    launch<8>(p, grid, stream, pdl, false);
}
"""
ATT7_CPP_SRC = r"""
void attn_fp8_splitkv_launch(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
                             torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale,
                             torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc,
                             torch::Tensor ws_l, torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv,
                             int64_t P, int64_t window, int64_t rope, int64_t n_splits, int64_t flat, int64_t nc,
                             double scale_log2, int64_t tma);
"""


# The sorted flat kernel (SRT; q_len 1, full layers, 32 requests): each CTA counting-sorts its page indices by cache
# row, so the K/V caches are read in address order and every replay sums the keys in the same order.
SORT_KEYS = 10880  # page indices per CTA share (the largest, weighted share of 32 requests is 10828)
SORT_BUCKETS = 256  # row buckets: half per segment
SORT_EARLY = 40  # /1024 extra keys for the CTAs on the SMs the preceding qkv kernel (108 CTAs) leaves free
SORT_LATE_CTAS = 216  # the CTAs placed beside the qkv kernel's; blockIdx < grid - 216 are the early ones
SORT_SEGK = 600  # virtual keys per request boundary (OKC_SEGK1S)
SORT_BATCH = 32
SORT_REPLAYS = 32  # self-test: replays of one input
SORT_REPLAY_REL = 1e-4  # their bound: relative L2 against the first
SORT_REPLAY_DIFF = 16  # and differing output elements
SORT_RB = 8  # sort rounds whose atomics (counting) or loads (scatter) are in flight together

_ATT7 = None


def _att7():
    global _ATT7
    if _ATT7 is None:
        _ATT7 = load_inline(
            name="decode_attn_fp8_splitkv",
            cpp_sources=ATT7_CPP_SRC,
            cuda_sources=ATT7_CUDA_SRC,
            functions=["attn_fp8_splitkv_launch"],
            extra_cflags=["-fno-gnu-unique"],
            extra_cuda_cflags=[
                "-Xcompiler",
                "-fno-gnu-unique",
                "-gencode=arch=compute_90a,code=sm_90a",
                "-O3",
                "--expt-relaxed-constexpr",
                f"-DSORT_KEYS={SORT_KEYS}",
                f"-DSORT_BUCKETS={SORT_BUCKETS}",
                f"-DSORT_RB={SORT_RB}",
                f"-DSORT_EARLY={SORT_EARLY}",
                f"-DSORT_LATE_CTAS={SORT_LATE_CTAS}",
                f"-DOKC_SEGK1S={SORT_SEGK}",
            ],
            verbose=False,
        )
    return _ATT7


_WS7 = {}
_NUM_SMS7 = {}


def _workspace7(n_rows, device):
    """Persistent FP32 accumulators (zero between calls: the last CTA resets them), each guarded (_guarded)."""
    key = str(device)
    ws = _WS7.get(key)
    if ws is None or ws[0].numel() < n_rows * 64:
        n = max(n_rows, 1 << 15)
        ws = tuple(
            _guarded(t)
            for t in (
                torch.zeros(n * 64, dtype=torch.float32, device=device),
                torch.zeros(n, dtype=torch.float32, device=device),
                torch.zeros(n, dtype=torch.int32, device=device),
            )
        )
        _WS7[key] = ws
    return ws


def _num_sms7(device):
    key = str(device)
    if key not in _NUM_SMS7:
        _NUM_SMS7[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SMS7[key]


# _plan7 overrides measured on H200: (batch, q_len, sliding, kv pairs) -> plan fields
_TUNED7 = {
    # one long q_len 1 request: cooperative finalize over 8 workspace copies (fewer serialize the reds of 250 splits)
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),  # vjeux/okc-2026's sweep
    # q_len 8 flat at 16 / 32 requests: even shares, no per-SM registration
    (32, 8, False, 1): dict(w0=1024),  # even shares: measured faster here than OKC_W0_L8's uneven split
    (16, 8, False, 1): dict(w0=1024),
}


OKC_W0_L1 = 1024  # flat: first CTA's share on each SM, /1024 (even)
OKC_W0_PR = 1024  # per-request coop grids, one request, more splits than SMs: first-wave tile weight /1024
OKC_W0_L8 = 1135  # q_len 8 flat: the lower-blockIdx CTA of each SM takes 1135/2048 (H200 sweep: best 1130-1140)


def _plan7(B, pairs, L, window, max_pages, P, device):
    """Launch plan: n_splits CTAs per (request, KV pair) or, flat, per KV pair; nc workspace copies."""
    sms = _num_sms7(device)
    target = 2 * sms
    if not window and 1 < B <= 512:
        # full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair; one workspace copy
        # suffices with the 16-byte merge atomics and the parity barriers (single requests keep several: contention)
        return dict(n_splits=max(1, target // pairs), flat=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + 63) // 64)
    reqs = B * pairs
    if not window:
        # one long request: plain split-KV over 2 CTAs per SM; q_len 8: 252 CTAs and 8 workspace copies
        if L == 8:
            n = max(1, min(tiles, ((target * 21) // 22) // reqs))
            return dict(n_splits=n, flat=0, nc=max(1, min(n, 8)))
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, nc=max(1, min(n, 4)), coop=0)
    if L == 1 and reqs < 24:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, nc=1)
    if L == 8 and reqs < 16:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, nc=1, coop=1)
    if L == 8 and reqs >= 16:
        # q_len 8, many requests: plain split-KV, about one CTA per SM (two from 24 requests), cooperative finalize
        n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
        return dict(n_splits=n, flat=0, nc=1, coop=1)
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, nc=1)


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


def _launch7(data, pdl, sort=False):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = dict(
        _plan7(B, pairs, L, window, page_table.shape[1], P, device), **_TUNED7.get((B, L, bool(window), pairs), {})
    )
    n_splits, flat, nc = plan["n_splits"], plan["flat"], plan["nc"]
    # tma bits: 1 cooperative finalize (all CTAs resident), 2-13 w0, 16 PDL, 17 sorted flat kernel. Cooperative finalize
    # only for long single-request grids (a last-CTA finalize would read and zero tens of KB from one SM)
    if flat:  # grid-wide finalize after all segments (the kernel re-checks residency)
        coop = int(plan.get("coop", int(L == 8 and n_splits * pairs <= 2 * _num_sms7(device))))
    else:
        coop = int(plan.get("coop", 0 if n_splits < 64 else int(n_splits * B * pairs <= 2 * _num_sms7(device))))
    w0 = int(
        plan.get(
            "w0",
            (OKC_W0_L1 if L == 1 else OKC_W0_L8)
            if (flat and (coop or L == 1))
            else (OKC_W0_PR if (coop and not flat and B * pairs == 1) else 1024),
        )
    )
    tma = (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(bool(pdl)) << 16) | (int(bool(sort and flat)) << 17)
    ws_acc, ws_l, ws_cnt = _workspace7(B * pairs * nc * L * 16, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    _att7().attn_fp8_splitkv_launch(
        qkv,
        data["seq_lens"],
        data["cache_loc"],
        data["k_cache"],
        data["v_cache"],
        page_table,
        data["k_scale"],
        data["v_scale"],
        _inv_freq(cfg["rope_theta"], device),
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        B,
        L,
        hq,
        hkv,
        P,
        window,
        1 if cfg["rope_theta"] else 0,
        n_splits,
        flat,
        nc,
        scale_log2,
        tma,
    )
    return out


def _sort_serves(data, cfg):
    """Whether the sorted flat kernel serves this call: q_len 1, full layer, page size 1, SORT_BATCH requests, every CTA
    share (the largest is an early CTA's) within the sorted list."""
    if not (cfg["batch"] == SORT_BATCH and cfg["q_len"] == 1 and cfg["window"] == 0 and cfg["page_size"] == 1):
        return False
    G = 2 * _num_sms7(data["k_cache"].device)
    B, slots = data["page_table"].shape
    largest = G * 1024 + SORT_EARLY * max(0, G - SORT_LATE_CTAS)
    return -(-((B * slots + (B - 1) * SORT_SEGK) * (1024 + SORT_EARLY)) // largest) <= SORT_KEYS


def _supported7(cfg):
    P = cfg["page_size"]
    return (
        cfg["head_dim"] == 64
        and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
        and cfg["num_kv_heads"] % 2 == 0
        and cfg["q_len"] in (1, 8)
        and cfg["batch"] <= 512
        and P > 0
        and (P & (P - 1)) == 0
        and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096
    )


class AttnLimits(NamedTuple):
    """What the sliding attention modules size a state for."""

    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    max_pages: int
    window: int
    rope_theta: float
    device: torch.device


def _attn_prepare(device):
    """Each attention module's state per (layer type, batch, q_len) of its ATTENTION_BANDS rows (PDL build, launch
    attributes, co-residency checks; sliding: the RoPE table), sized for any context."""
    st = {}
    for (layer, L), rows in ATTENTION_BANDS.items():
        window, theta = (2048, ROPE_THETA) if layer == "sliding" else (0, 0.0)
        for lo, hi, mod in rows:
            for b in range(lo, hi + 1):
                lim = AttnLimits(b, L, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, 1, 1 << 20, window, theta, device)
                st[(layer, b, L)] = ATTENTION_MODULES[mod][1](lim)
    return st


def _attn_module(data, cfg, state):
    """(module run, its state) of the ATTENTION_BANDS row for this call if the module's preconditions hold, else None.
    The full-layer modules need FULL_MIN_SLOTS page-table slots or more: d1f's split count is fixed at prepare for the
    scored contexts (128 splits; its partials' launch-parity tags need the same count on every call); fewer slots
    (shorter contexts than the scored loads') run attn_fp8_splitkv.cu's kernel."""
    layer = "sliding" if cfg["window"] else "full"
    mod = _band(ATTENTION_BANDS.get((layer, cfg["q_len"]), ()), cfg["batch"])
    if not (
        mod
        and cfg["page_size"] == 1
        and data["page_table"].dtype == torch.int32
        and data["page_table"].is_contiguous()
        and data["k_cache"].is_contiguous()
        and data["v_cache"].is_contiguous()
        and (
            0 < cfg["window"] <= 2048 and cfg["rope_theta"] == ROPE_THETA
            if layer == "sliding"
            else cfg["rope_theta"] == 0.0 and data["page_table"].shape[1] >= FULL_MIN_SLOTS
        )
    ):
        return None
    return ATTENTION_MODULES[mod][2], state["attn"][(layer, cfg["batch"], cfg["q_len"])]


FULL_MIN_SLOTS = 128 * 128


def _decode_attention7(data, state, qkv):
    """The loads ATTENTION_BANDS names: the muse_attention_decode board's modules; else attn_fp8_splitkv_kernel
    through _launch7, vjeux/okc-2026's launcher for it unchanged, so plan, workspace sizes and the coop / w0 bits match
    it."""
    cfg = data["config"]
    hit = _attn_module(data, cfg, state)
    if hit is not None:
        B, L = cfg["batch"], cfg["q_len"]
        out = torch.empty((B, L, Q_DIM), dtype=torch.bfloat16, device=qkv.device)
        hit[0](hit[1], {**data, "qkv": qkv}, out)
        return out.view(B * L, Q_DIM)
    out = _launch7(
        {
            "config": cfg,
            "qkv": qkv,
            "seq_lens": data["seq_lens"],
            "cache_loc": data["cache_loc"],
            "k_cache": data["k_cache"],
            "v_cache": data["v_cache"],
            "page_table": data["page_table"],
            "k_scale": data["k_scale"],
            "v_scale": data["v_scale"],
        },
        _pdl(cfg["batch"] * cfg["q_len"]),
        _sort_serves(data, cfg),
    )
    return out.view(cfg["batch"] * cfg["q_len"], Q_DIM)


def _synthetic_cfg(B, L, window, P, kv_scale):
    return dict(
        batch=B,
        q_len=L,
        num_q_heads=NUM_Q_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=P,
        kv_scale=kv_scale,
        window=window,
        rope_theta=ROPE_THETA if window else 0.0,
        qk_scale_factor=5.4730064863875,
        sm_scale=0.125,
    )


def _attn_selftest(st):
    """Run the attention kernel once per plan family on synthetic inputs, so its lazy buffers exist and are guarded."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(4242)
    nq = st["qkv"].shape[0]
    for window, L, B, ctx, P in (
        (2048, 1, 1, 3000, 1),
        (2048, 1, 16, 2500, 1),
        (2048, 1, 32, 2500, 1),
        (0, 1, 1, 3000, 1),
        (0, 1, 16, 1500, 1),
        (0, 1, 33, 1000, 1),
        (0, 8, 1, 3000, 1),
        (0, 8, 16, 1500, 1),
        (0, 8, 32, 800, 1),
        (2048, 1, 4, 3000, 64),
        (0, 8, 4, 3000, 64),
    ):
        cfg = _synthetic_cfg(B, L, window, P, 1.0)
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
        _decode_attention7(
            {
                "config": cfg,
                "seq_lens": seq,
                "cache_loc": loc,
                "k_cache": kc,
                "v_cache": vc,
                "page_table": pt,
                "k_scale": one,
                "v_scale": one,
            },
            st,
            qkv,
        )
    _sort_selftest()


def _sort_selftest():
    """The sorted flat kernel against the plain one on synthetic decode 32 full inputs with scattered cache rows:
    outputs within FP32 sum-order noise, the same new cache rows; and replays of the longest input agree to the
    atomic merge's noise (an order of the keys that varied would show at ten times that)."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(777)
    B = SORT_BATCH
    cfg = _synthetic_cfg(B, 1, 0, 1, 0.25)
    qkv = torch.randn(B, QKV_ROWS, generator=g, device=dev).to(torch.bfloat16)
    scale = torch.tensor(0.25, dtype=torch.float32, device=dev)
    for ctx in (1500, 40000, 80000):
        seq = (ctx * (1 + 0.075 * (2 * torch.rand((B,), generator=g, device=dev) - 1))).int()
        slots = int(ctx * 1.075) + 2
        pt = torch.randperm(B * slots, generator=g, device=dev).int().view(B, slots).contiguous()
        loc = torch.gather(pt.long(), 1, seq.long()[:, None]).reshape(-1)
        kc = (torch.randn((B * slots, 1, 2, 64), generator=g, device=dev) * 4).to(torch.float8_e4m3fn)
        vc = (torch.randn((B * slots, 1, 2, 64), generator=g, device=dev) * 4).to(torch.float8_e4m3fn)
        outs = []
        for sort in (False, True):
            k2, v2 = kc.clone(), vc.clone()
            d = dict(config=cfg, qkv=qkv, seq_lens=seq, cache_loc=loc, k_cache=k2, v_cache=v2, page_table=pt)
            d.update(k_scale=scale, v_scale=scale)
            if sort and not _sort_serves(d, cfg):
                raise RuntimeError(f"attention: sorted flat kernel: self-test shape not served (ctx {ctx})")
            outs.append((_launch7(d, True, sort).float(), k2, v2))
        torch.cuda.synchronize()
        (a, ka, va), (b, kb, vb) = outs
        err = float((a - b).norm() / a.norm())
        same = torch.equal(ka.view(torch.uint8), kb.view(torch.uint8))
        same = same and torch.equal(va.view(torch.uint8), vb.view(torch.uint8))
        if not (err < 1e-3 and same):
            raise RuntimeError(f"attention: sorted flat kernel differs from the plain one at ctx {ctx} ({err:.3g})")
    first = None
    for _ in range(SORT_REPLAYS):
        out = _launch7(d, True, True).float()
        first = out if first is None else first
        rel = float((out - first).norm() / first.norm())
        ndiff = int((out != first).sum())
        if rel > SORT_REPLAY_REL or ndiff > SORT_REPLAY_DIFF:
            raise RuntimeError(f"attention: sorted flat kernel replays differ ({rel:.3g}, {ndiff} elements)")


def _att_fits7(data, cfg):
    """The launcher's host check of the 32-bit index math sizes, mirrored so kernel_fn rejects such shapes early."""
    kc, vc = data["k_cache"], data["v_cache"]
    rows = kc.numel() // max(1, cfg["num_kv_heads"] * cfg["head_dim"])
    return (
        kc.numel() < (1 << 32)
        and vc.numel() < (1 << 32)
        and rows < (1 << 31)
        and data["page_table"].numel() < (1 << 31)
        and cfg["batch"] * cfg["q_len"] * QKV_ROWS < (1 << 31)
        and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096
    )


# ====================================================================================================================
# proj: BF16 projections up to 32 tokens: vjeux/okc-2026's sk2 GEMV (proj_c12_gemv, lossless 12-bit weights) for qkv, o
# and the unpooler; the pooler + router in one launch (pooler_*_router*, the c11p / pr32 / c11v / pr16 / poolr32
# helpers); the pooler + router cuBLASLt plan at 256 tokens (ltf). The router: FP32 up to 8 tokens (as SGLang), else
# BF16 hi + lo with FP32 accumulation.
# ====================================================================================================================

PROJ_CUDA_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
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

// lw0 / lw1: low bytes of weights 0-3 / 4-7; nw byte b: code (s<<3 | o) of weight b (low nibble), 4+b (high).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {
  }
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok)
        : "r"(bar), "r"(parity), "r"(0x989680u)
        : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(bar) : "memory");
}
// The fence orders the warp's generic reads of the slot before the async-proxy refill the arrive allows.
__device__ __forceinline__ void slot_free(uint32_t bar, int lane) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (lane == 0) mbar_arrive(bar);
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" ::"r"(bar), "r"(bytes)
               : "memory");
}
// L2: weights read once (evict_first); x re-read by every CTA (evict_last)
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(dst),
      "l"(src), "r"(bytes), "r"(bar), "l"(l2_pol_ef())
      : "memory");
}
#include <cudaTypedefs.h>
#include <cstring>
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1,
                                            int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, "
      "%4, %5}], [%2], %6;" ::"r"(dst),
      "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(l2_pol_el())
      : "memory");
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

// x as {64 k, M, K / 64}: one TMA brings `units` [rows x 128 B] tiles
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

#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
// 0: off; N: the first N weight stages go out before griddepcontrol.wait; N | 256 (EARLY): trigger at entry too.
static int g_sk2_pdl = 0;
void proj_c12_gemv_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
// Swapped operands: A = x (16 tokens x 16 k), B = 8 weight rows. A CTA owns R rows; warps split rows and K (WSK).
// Derived from vjeux/okc-2026 (Apache-2.0) and Nathen Fernandes's v18 submission (MIT License; notice in the header).
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL,
          typename OutT, bool PK, int FUSE, bool EARLY>
__global__ void __launch_bounds__((NWR * WSK + 1 + (NSTAGE >= 4 ? 4 : NSTAGE)) * 32, 1)
    proj_c12_gemv_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
                         const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out, const int2* __restrict__ ptab,
                         int pmax, uint32_t base4, int M, int N, int K, int dg, unsigned long long* __restrict__ dbg,
                         const uint8_t* __restrict__ Wsr, float* __restrict__ outr, float* __restrict__ part,
                         int* __restrict__ rcnt, int pdl, const float* __restrict__ xr) {
  static_assert(COMP && !HL && CL == 1 && sizeof(OutT) == 2,
                "sk2: 12-bit packed weights, one CTA per row block, BF16 out");
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = 768;
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);  // >= R, = 8 (mod 32): conflict-free 64-bit stores
  constexpr int CP = R + 1;                       // corr[warp][token][CP]: odd stride, conflict-free
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = NSTAGE >= 4 ? 4 : NSTAGE;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  int2* ptab_s = reinterpret_cast<int2*>(corr + NESC * CSZ);                // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);  // 128 B of zeros (x rows >= M)
  // PK: x packed at M rows per unit (rows >= M read zrow)
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);  // reuses the ring once every stage is consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x;
  const int nst = K / (UPS * 64);
  // stage-major: all CTAs stream one contiguous region
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)gridDim.x * WBY;
  const int P = pdl > 0 ? min(EARLY ? pdl & 255 : pdl, min(NSTAGE, nst)) : 1;
  if (EARLY && (pdl & 256)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
    mbar_init(full0, 1);
    for (int i = 1; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // weights do not depend on the previous kernel; x (its output) loads after the wait
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, XBYr + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * st);
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, st * UPS);
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(pbar, pmax * 8);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    mbar_init(empty0, NW + NESC);
    for (int i = 1; i < NSTAGE; ++i) {
      if (i >= P) mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW + NESC);
    }
    mbar_init(cbar, 32 * NESC);
    mbar_init(qbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

  if (warp == NW) {
    if (lane == 0) {
      for (int st = P; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, st * UPS);
      }
    }
    __syncwarp();
    return;
  }
  if (warp >= NW + 1) {
    // Escape warps take stages in turn: exact corrections from the ring's x tiles; lane t owns token t (no atomics).
    const int ew = warp - (NW + 1);
    float* cr = corr + ew * CSZ;
    for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    mbar_wait_sleep(pbar, 0);
    const int cnt = ptab_s[0].x;
    constexpr int KST = UPS * 64;
    int pe = 1;
    for (int st = 0; st < nst; ++st) {
      const int slot = st % NSTAGE;
      const int kbeg = st * KST, kend = kbeg + KST;
      // each escape warp hands back every stage (empty count NW + NESC): no parity wait aliases a phase two ahead
      SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
      if ((st % NESC) != ew) {  // another warp's stage
        while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
        slot_free(empty0 + 8 * slot, lane);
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
      slot_free(empty0 + 8 * slot, lane);
    }
    mbar_arrive(cbar);
    __syncwarp();
    return;
  }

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
      for (int nt = 0; nt < NT; ++nt)
        acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w)
                     : "r"(wb + nt * TU + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"
                     : "=r"(cw[nt].x), "=r"(cw[nt].y)
                     : "r"(wb + nt * TU + 512 + lane * 8));
      }
      uint32_t a[4][MT][4];
      {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                                          : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      // the stage is in registers: free the slot before decode and MMA
      if (UPW == 1 && uu == 0) {
        slot_free(empty0 + 8 * slot, lane);
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
        decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
            mma_bf16(acc[(uu * 4 + j) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j],
                     b[nt][2 * j + 1]);
    }
    if (UPW > 1) {
      slot_free(empty0 + 8 * slot, lane);
    }
  }
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  mbar_wait(cbar, 0);
  named_bar(1, NC);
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
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  named_bar(1, NC);
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < NESC; ++c) {
      v.x += corr[c * CSZ + tt * CP + row];
      v.y += corr[c * CSZ + tt * CP + row + 1];
      v.z += corr[c * CSZ + tt * CP + row + 2];
      v.w += corr[c * CSZ + tt * CP + row + 3];
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x;
      v.y += p.y;
      v.z += p.z;
      v.w += p.w;
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(o) = pk;
  }
}

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL,
          typename OutT, int FUSE = 0, bool EARLY = false>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab, int64_t pmax,
                       int64_t base4, int M, int N, int K, const uint8_t* wsr = nullptr, float* outr = nullptr,
                       float* part = nullptr, int* rcnt = nullptr, const float* xr = nullptr) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = 768;
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int CP = R + 1;
  constexpr int NESC = NSTAGE >= 4 ? 4 : NSTAGE;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
                      (size_t)pmax * 8 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = proj_c12_gemv_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE, EARLY>;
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
    if (pdl > 0) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[1];
      at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at_[0].val.programmaticStreamSerializationAllowed = 1;
      lc.attrs = at_;
      lc.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, 0, nullptr,
                                        wsr, outr, part, rcnt, pdl, xr));
    } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
          xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, 0, nullptr, wsr, outr, part, rcnt, 0, xr);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (TOKR == 8 || M < TOKR)
    go(std::true_type{});
  else
    go(std::false_type{});
}

void proj_c12_gemv_launch(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
                          int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr) {
  // clang-format off
  @@SK2_DISPATCH@@
      // clang-format on
      TORCH_CHECK(false, "sk2: no config");
}
"""
POOL_CUDA_SRC = r"""
// c11: low bytes L0 (weights 0-3), L1 (4-7); nibbles sl / sh (window code + 4 * sign) pick high bytes from T0 / T1.
__device__ __forceinline__ void dec11(uint32_t L0, uint32_t L1, uint32_t sl, uint32_t sh, uint32_t T0, uint32_t T1,
                                      uint32_t* a) {
  const uint32_t hlo = prmt(T0, T1, sl);
  const uint32_t hhi = prmt(T0, T1, sh);
  a[0] = prmt(L0, hlo, 0x5140u);
  a[1] = prmt(L0, hlo, 0x7362u);
  a[2] = prmt(L1, hhi, 0x5140u);
  a[3] = prmt(L1, hhi, 0x7362u);
}
__device__ __forceinline__ void dec_unit(uint4 La, uint4 Lb, uint32_t C0, uint32_t C1, uint32_t C2, uint32_t T0,
                                         uint32_t T1, uint32_t* bA, uint32_t* bB) {
  const uint32_t s3 = ((C0 >> 3) & 0x11111111u) | ((C1 >> 2) & 0x22222222u) | ((C2 >> 1) & 0x44444444u);
  const uint32_t M0 = C0 & 0x77777777u, M1 = C1 & 0x77777777u, M2 = C2 & 0x77777777u;
  dec11(La.x, La.y, M0, M0 >> 16, T0, T1, bA);
  dec11(La.z, La.w, M1, M1 >> 16, T0, T1, bA + 4);
  dec11(Lb.x, Lb.y, M2, M2 >> 16, T0, T1, bB);
  dec11(Lb.z, Lb.w, s3, s3 >> 16, T0, T1, bB + 4);
}

// reduce-scatter step: v[0..2N) -> v[0..N), lanes with bit N / 2 keep the upper half
template <int N>
__device__ __forceinline__ void pool_halve(float* v, int lane) {
  const bool up = (lane & (N / 2)) != 0;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float send = up ? v[i] : v[i + N], keep = up ? v[i + N] : v[i];
    v[i] = keep + __shfl_xor_sync(0xffffffffu, send, N / 2);
  }
}

// 16 pooler stages with the 4 router stages at R0, R0 + RSTEP, ...
template <int R0, int RSTEP, int NSTR, int NSTT>
struct PoolOrder {
  static_assert(R0 >= 2 && RSTEP >= 1 && R0 + 3 * RSTEP < NSTT, "the prologue's stages are pooler stages");
  __device__ static bool router(int st) { return st >= R0 && (st - R0) % RSTEP == 0 && (st - R0) / RSTEP < NSTR; }
  __device__ static int rj(int st) { return (st - R0) / RSTEP; }
  __device__ static int ps(int st) { return st - (st <= R0 ? 0 : min(NSTR, (st - R0 - 1) / RSTEP + 1)); }
};

struct PoolLaunch {
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at_[1];
  PoolLaunch(int warps, size_t smem, int pdl) {
    lc.gridDim = dim3(128);
    lc.blockDim = dim3(warps * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at_[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at_;
    lc.numAttrs = pdl > 0 ? 1 : 0;
  }
};

template <class K>
void pool_opt_in(K kern) {
  int dev = 0, optin = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  cudaFuncAttributes fa;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, kern));
  C10_CUDA_CHECK(
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes));
}
"""  # shared by the fused pooler + router kernels
bfp_CPP_SRC = """
void proj_c12_gemv_launch(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax,
                          int64_t base4, int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr);
void proj_c12_gemv_set_pdl(int64_t n);
"""


bfp__ext = None


def bfp__get_ext():
    """The sk2 kernels as one CUDA translation unit (sm_90a); it includes only the ATen headers it needs (torch/types.h
    alone costs ~45 s of nvcc time)."""
    global bfp__ext
    if bfp__ext is None:
        cuda_src = bfp__sk2_src()
        bfp__ext = load_inline(
            name="decode_proj_c12_gemv",
            cpp_sources="#include <torch/extension.h>\n" + bfp_CPP_SRC,
            cuda_sources=cuda_src,
            functions=["proj_c12_gemv_launch", "proj_c12_gemv_set_pdl"],
            extra_cflags=["-fno-gnu-unique"],
            extra_cuda_cflags=["-Xcompiler", "-fno-gnu-unique", "-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            no_implicit_headers=True,
            verbose=False,
        )
    return bfp__ext


# ------------------------------------------------------- sk2: m <= 32, swapped operands, no cross-CTA reduction
# (name, layer, n_rows, R rows/CTA, NT, NWR, WSK, UPW, NACC, CL); a name ending in _rNNN caps the ring at NNN KB
bfp_SK2_CONFIGS = [
    ('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1),
    ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
    ('pooler', 'pooler', 4096, 32, 4, 1, 8, 1, 2, 1),
    ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1),
    ('qkv16_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('qkv8_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3),
    ('slice8_r192', 'unpooler', 1024, 8, 1, 1, 8, 2, 2, 1),
    ('unpooler16h_r100', 'unpooler', 8192, 32, 4, 1, 4, 1, 2, 1),
    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
]


bfp_SK2_PICK = {  # (layer, tokr) -> config name
    ('o', 8): 'o8h_r88',
    ('o', 16): 'o8h_r88',
    ('o', 32): 'o32h_r100',
    ('qkv_gate', 8): 'qkv8_r176',
    ('qkv_gate', 16): 'qkv16_r176',
    ('qkv_gate', 32): 'qkv32_r208',
    ('unpooler', 8): 'slice8_r192',
    ('unpooler', 16): 'unpooler16h_r100',
    ('unpooler', 32): 'unpooler32_r144',
}


bfp_SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192}
# (layer, tokr) with an EARLY instance too (proj_c12_gemv.cu), taken by launches with SK2_EARLY: the o and unpooler at
# one token and at 9-32 tokens
bfp_SK2_EARLY = {("o", 8), ("unpooler", 8), ("o", 16), ("unpooler", 16), ("o", 32), ("unpooler", 32)}


def bfp__sk2_name(layer, m):
    return bfp_SK2_PICK[(layer, bfp__sk2_tokr(m))]


def bfp__sk2_tokr(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32


def bfp__sk2_geom(cfg, tokr):
    """The ring depth (stages) of a 12-bit packed config's kernel for tokr token rows."""
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    assert CL == 1, name
    ups = WSK * UPW
    wby = NWR * WSK * UPW * NT * 768
    xby = ups * tokr * 128
    sst = (xby + wby + 1023) // 1024 * 1024
    nst = bfp_SK2_K[layer] // (ups * 64)
    toks = 16 * (2 if tokr == 32 else 1)
    cp = R + 1
    nesc = 4  # (3 when the ring has 3 stages; sized for 4 here)
    # everything but the ring: alignment pad, barriers, corrections, escape table (<= 64 entries), zero row
    extra = 1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + 64 * 8 + 128
    cap = 200
    tail = name.rsplit("_r", 1)
    if len(tail) == 2 and tail[1].isdigit():
        cap = int(tail[1])
    ring = min(cap * 1024, 232448 - extra)
    return max(2, min(16, nst, ring // sst))


def bfp__sk2_src():
    lines = []
    for ci, cfg in enumerate(bfp_SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        for tokr in (8, 16, 32):
            if bfp_SK2_PICK.get((layer, tokr)) != name:
                continue
            nstage = bfp__sk2_geom(cfg, tokr)
            mt = 2 if tokr == 32 else 1
            nacc = 1 if (mt == 2 and nstage >= 4 and NT == 4) else NACC
            targs = f"{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, {nacc}, 1, __nv_bfloat16"
            call = "(Ws, x, out, ptab, pmax, base4, M, N, K); return; }"
            if (layer, tokr) in bfp_SK2_EARLY:  # its EARLY instance first, for launches with SK2_EARLY
                early = f"cfg == {ci} && tokr == {tokr} && (g_sk2_pdl & 256)"
                lines.append(f"if ({early}) {{ launch_sk2<{targs}, 0, true>{call}")
            lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{targs}>{call}")
    return PROJ_CUDA_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines))


def bfp_sk2_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)  # [tile, g, unit, j, h, t, p]: k = 64u + 16j + 8h + 2t + p
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def bfp_sk2_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes,
    lane-major, then 256 B of 4-bit codes) + escapes (row, k, delta) that the kernel corrects exactly.  Returns None if
    unsuitable."""
    n, k = w.shape
    tu = bfp_sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    low = bits & 0xFF
    e71 = hi & 0x7F
    sign = hi >> 7
    hist = torch.bincount(e71.flatten(), minlength=128)
    win = torch.stack([hist[b : b + 8].sum() for b in range(121)])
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
    codes = torch.cat([w0, w1], dim=-1)  # [T, U, 32, 8]
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()  # [E, 4]: tile, unit, lane, v
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    # A delta FP32 cannot hold exactly (a tiny weight far below the window, ~1 in 20 random weight seeds) becomes two
    # entries at the same (row, k), -wdec and +wtrue: the kernel sums corrections linearly, both are BF16 values.
    bad = (wdec + delta) != wtrue
    if bool(bad.any()):
        rows, cols = torch.cat([rows, rows[bad]]), torch.cat([cols, cols[bad]])
        delta = torch.cat([torch.where(bad, -wdec, delta), wtrue[bad]])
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
    order = torch.argsort(cta.long() * 65536 + cols.long())  # per CTA in k order (the kernel walks K once)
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
    shared = {}
    for ci, cfg in enumerate(bfp_SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        w = weights[layer]
        if layer == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            T, U = w.shape[0] // 8, w.shape[1] // 64
            tub = torch.cat(
                [
                    bfp_sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024),
                    bfp_sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024),
                ],
                dim=-1,
            )
            stream = bfp_sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
            tab, pmax, b4 = state["dummy"], 0, 0
        else:
            comp = state.setdefault("sk2_comp", {}).get(layer)
            if comp is None:
                comp = bfp_sk2_compress(w.contiguous())
                state["sk2_comp"][layer] = comp
            if comp is None:
                continue
            lkey = (layer, n_rows, R, NT, NWR, WSK, UPW)  # configs differing only in NACC / ring depth share a stream
            if lkey not in shared:
                shared[lkey] = (bfp_sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW),) + tuple(
                    bfp_sk2_table(comp, n_rows, R)
                )
            stream, tab, pmax = shared[lkey]
            b4 = comp["base4"]
        state["sk2"][name] = (ci, stream, tab, pmax, b4, n_rows)
    state.pop("sk2_comp", None)


def bfp__run_sk2(x, layer, m, n, k, state):
    name = bfp__sk2_name(layer, m)
    ci, stream, tab, pmax, b4, n_rows = state["sk2"][name]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    ext = bfp__get_ext()
    ext.proj_c12_gemv_set_pdl(bfp_SK2_PDL)
    ext.proj_c12_gemv_launch(stream, x, out, tab, pmax, b4, m, n, k, ci, bfp__sk2_tokr(m))
    return out


# The fused pooler + router kernels' router partials (2-32 tokens; c11p's scratch at one token), added by glue route_q;
# the CUDA sources check the same size.
ROUTER_PART_SHAPE = (32, 4, 32, 8)  # [tile][k class][token][row], FP32
ROUTER_PART_NUMEL = 32 * 4 * 32 * 8


def _fused_ext(name, cpp, cuda, functions, cflags=("-O3", "-fno-gnu-unique")):
    """A fused pooler + router extension: proj_c12_gemv.cu's helpers (everything before its sk2 section) + `cuda`."""
    return load_inline(
        name=name,
        cpp_sources=cpp,
        cuda_sources=PROJ_CUDA_SRC.split("#define SK2_WAIT")[0] + cuda,
        functions=functions,
        extra_cflags=list(cflags),
        extra_cuda_cflags=["-Xcompiler", "-fno-gnu-unique", "-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        no_implicit_headers=True,
        verbose=False,
    )


# c11p: pooler_c11_gemv_routerfp32_splitk, one token; pooler weights in the c11 format (muse_kernels.formats.c11).
C11P_CPP_SRC = """#include <torch/extension.h>
void pooler_c11_gemv_routerfp32_splitk_launch(torch::Tensor Ws, torch::Tensor blob, int64_t blob_bytes, int64_t t0,
                                              torch::Tensor Wr32, torch::Tensor x, torch::Tensor xr, torch::Tensor out,
                                              torch::Tensor outr, torch::Tensor part, torch::Tensor rcnt, int64_t pdl);
"""
C11P_CUDA_SRC = r"""
// c11p: pooler [1, 4096] BF16 (lossless 11-bit, exact escapes) + FP32 router [1, 256]. Specialization of
// proj_c12_gemv.cu's proj_c12_gemv_kernel<1, 8, 4, 1, 8, 1, 6, ..., FUSE = 2> (vjeux/okc-2026, Apache-2.0; Nathen
// Fernandes's v18, MIT): the same ring, producer, router piece and FMA order; the pooler stream is c11 and its escapes
// are corrected lane-parallel from a per-CTA blob.
namespace pooler_c11_gemv_routerfp32_splitk {
constexpr int NW = 8, NESC = 4, NC = NW * 32;
constexpr int SEG = 2816;  // a warp's stage: 2 c11 units (2 n8 tiles x 64 k each), low bytes then code words
constexpr int WBY = NW * SEG;
constexpr int XBY = 1024;  // x of the stage: 512 k of the one token, unswizzled
constexpr int SST = XBY + WBY;
constexpr int NSTAGE = C11P_NSTAGE, NST = 16, NSTR = 4;  // ring depth: set per build (proj.py)
constexpr int WBYR = NW * 2048;                          // a router stage: 8 rows x 512 k FP32 at s0 + 2048, xr at s0
constexpr int HB = 1040;  // blob header: u16 group starts [16 stages][32 rows] (+ end), padded
static_assert(SST % 1024 == 0 && SST >= 2048 + WBYR, "c11p: stage size");

__device__ __forceinline__ void bulk_pol(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(dst),
      "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
__global__ void __launch_bounds__((NW + 1 + NESC) * 32, 1)
    pooler_c11_gemv_routerfp32_splitk_kernel(const uint8_t* __restrict__ Ws, const __nv_bfloat16* __restrict__ x,
                                             __nv_bfloat16* __restrict__ out, const uint8_t* __restrict__ blob,
                                             int blob_bytes, uint32_t T0, const uint8_t* __restrict__ Wsr,
                                             float* __restrict__ outr, float* __restrict__ part, int* __restrict__ rcnt,
                                             int pdl, const float* __restrict__ xr) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8;
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 16);  // [NESC][2][32]
  float* red = corr + NESC * 64;                                                    // [NW][32]
  unsigned char* bsm = reinterpret_cast<unsigned char*>(red + NW * 32);             // escape blob
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(bsm + blob_bytes);       // 128 B of zeros (x rows >= 1)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)gridDim.x * WBY;
  const int rt = cta >> 2, rq = cta & 3;
  const uint8_t* wsr = Wsr + (size_t)rt * WBYR;
  constexpr int nstt = NST + NSTR;
  const int P = pdl > 0 ? min(pdl, NSTAGE) : 1;

  if (tid == 0) {
    mbar_init(full0, 1);
    for (int i = 1; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, XBY + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * st);
    }
    mbar_expect_tx(pbar, (uint32_t)blob_bytes);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(bsm), blob + (size_t)cta * blob_bytes, (uint32_t)blob_bytes, pbar);
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    const uint64_t pel = l2_pol_el();
    for (int st = 0; st < P; ++st) bulk_pol(sbase + st * SST, x + st * 512, XBY, full0 + 8 * st, pel);
    mbar_init(empty0, NW + 1);  // the consumer warps + the stage's escape warp
    for (int i = 1; i < NSTAGE; ++i) {
      if (i >= P) mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW + 1);
    }
    mbar_init(cbar, 32 * NESC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(bsm + blob_bytes)[tid - 32] = 0u;
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

  if (warp == NW) {
    if (lane == 0) {
      const uint64_t pel = l2_pol_el();
      for (int st = P; st < nstt; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        if (st < NST) {
          mbar_expect_tx(full0 + 8 * slot, XBY + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * slot);
          bulk_pol(s0, x + st * 512, XBY, full0 + 8 * slot, pel);
        } else {  // FP32 router stage: weights and xr (512 k)
          const int gsr = rq * NSTR + (st - NST);
          mbar_expect_tx(full0 + 8 * slot, 2048 + WBYR);
          bulk_g2s(s0 + 2048, wsr + (size_t)gsr * (32 * WBYR), WBYR, full0 + 8 * slot);
          bulk_g2s(s0, xr + gsr * 512, 2048, full0 + 8 * slot);
        }
      }
    }
    __syncwarp();
    return;
  }
  const float W0 = __uint_as_float((T0 & 0xFFu) << 24);
  if (warp >= NW + 1) {
    const int ew = warp - (NW + 1);  // owns pooler stages st % NESC == ew; lane = row, entries in k order
    mbar_wait_sleep(pbar, 0);
    const uint16_t* hdr = reinterpret_cast<const uint16_t*>(bsm);
    const uint32_t* ent = reinterpret_cast<const uint32_t*>(bsm + HB);
    float c = 0.f, s = 0.f;
    for (int st = ew; st < NST; st += NESC) {
      const int slot = st % NSTAGE;
      if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);  // then the full parity is unique
      mbar_wait_sleep(full0 + 8 * slot, (st / NSTAGE) & 1);
      const uint16_t* xs = reinterpret_cast<const uint16_t*>(gbase + slot * SST);
      const int e = hdr[st * 32 + lane + 1];
      int i = hdr[st * 32 + lane];
      for (; i + 1 < e; i += 2) {
        const uint32_t ea = ent[i], eb = ent[i + 1];
        const float xa = __uint_as_float((uint32_t)xs[ea >> 16] << 16);
        const float xb = __uint_as_float((uint32_t)xs[eb >> 16] << 16);
        c = fmaf(__uint_as_float(ea << 16), xa, c);
        s += xa;
        c = fmaf(__uint_as_float(eb << 16), xb, c);
        s += xb;
      }
      if (i < e) {
        const uint32_t ea = ent[i];
        const float xa = __uint_as_float((uint32_t)xs[ea >> 16] << 16);
        c = fmaf(__uint_as_float(ea << 16), xa, c);
        s += xa;
      }
      slot_free(empty0 + 8 * slot, lane);
    }
    corr[ew * 64 + lane] = -W0 * s;
    corr[ew * 64 + 32 + lane] = c;
    mbar_arrive(cbar);
    __syncwarp();
    return;
  }

  const uint32_t T1 = T0 | 0x80808080u;
  const int g = lane >> 2, t4 = lane & 3;
  const int chi = (lane >> 3) >> 1;
  float acc[2][4][4];
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[c][nt][0] = acc[c][nt][1] = acc[c][nt][2] = acc[c][nt][3] = 0.f;

  for (int st = 0; st < NST; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
    const uint32_t wb = s0 + XBY + warp * SEG;
    uint4 L[4], CA;
    uint2 CB;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(L[i].x), "=r"(L[i].y), "=r"(L[i].z), "=r"(L[i].w)
                   : "r"(wb + i * 512 + lane * 16));
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(CA.x), "=r"(CA.y), "=r"(CA.z), "=r"(CA.w)
                 : "r"(wb + 2048 + lane * 16));
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(CB.x), "=r"(CB.y) : "r"(wb + 2560 + lane * 8));
    uint32_t a[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      ldsm_x4((lane & 7) ? zrow : s0 + warp * 128 + ((2 * j + chi) << 4), a[j][0], a[j][1], a[j][2], a[j][3]);
    slot_free(empty0 + 8 * slot, lane);
    uint32_t b[4][8];
    dec_unit(L[0], L[1], CA.x, CA.y, CA.z, T0, T1, b[0], b[1]);
    dec_unit(L[2], L[3], CA.w, CB.x, CB.y, T0, T1, b[2], b[3]);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        mma_bf16(acc[j & 1][nt], a[j][0], a[j][1], a[j][2], a[j][3], b[nt][2 * j], b[nt][2 * j + 1]);
  }
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  {  // FP32 router (sk2's FUSE == 2 at M = 1): CUDA-core FMA in fixed order, then a lane butterfly
    const int r0 = 2 * (warp & 3);
    const bool rw = warp < 4;
    float ra0 = 0.f, ra1 = 0.f;
    for (int st = NST; st < nstt; ++st) {
      const int slot = st % NSTAGE;
      mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
      const float* sx = reinterpret_cast<const float*>(gbase + slot * SST);
      const float* sw = sx + 512;
      if (rw) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int q = 4 * (lane + 32 * j);
          const float4 w0 = *reinterpret_cast<const float4*>(sw + r0 * 512 + q);
          const float4 w1 = *reinterpret_cast<const float4*>(sw + (r0 + 1) * 512 + q);
          const float4 xv = *reinterpret_cast<const float4*>(sx + q);
          ra0 = fmaf(w0.w, xv.w, fmaf(w0.z, xv.z, fmaf(w0.y, xv.y, fmaf(w0.x, xv.x, ra0))));
          ra1 = fmaf(w1.w, xv.w, fmaf(w1.z, xv.z, fmaf(w1.y, xv.y, fmaf(w1.x, xv.x, ra1))));
        }
      }
      slot_free(empty0 + 8 * slot, lane);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ra0 += __shfl_xor_sync(0xffffffffu, ra0, o);
      ra1 += __shfl_xor_sync(0xffffffffu, ra1, o);
    }
    float* pp = part + ((size_t)rt * 4 + rq) * 32 * 8;
    if (rw && lane == 0) {
      __stcg(pp + r0, ra0);
      __stcg(pp + r0 + 1, ra1);
    }
    named_bar(1, NC);
    __shared__ int s_rlast;
    if (tid == 0) {
      int old;
      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + rt) : "memory");
      s_rlast = (old & 3) == 3;  // the tile's 4th CTA adds the 4 partials in order (rcnt mod 4)
      if (s_rlast) asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    named_bar(1, NC);
    if (s_rlast && tid < 8) {
      const float* pr = part + (size_t)rt * 4 * 32 * 8;
      outr[rt * 8 + tid] = __ldcg(pr + tid) + __ldcg(pr + 256 + tid) + __ldcg(pr + 512 + tid) + __ldcg(pr + 768 + tid);
    }
  }

  if (g == 0) {  // token 0's K-warp partials
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      red[warp * 32 + nt * 8 + 2 * t4] = acc[0][nt][0] + acc[1][nt][0];
      red[warp * 32 + nt * 8 + 2 * t4 + 1] = acc[0][nt][1] + acc[1][nt][1];
    }
  }
  mbar_wait(cbar, 0);
  named_bar(1, NC);
  if (tid < 32) {
    float p = red[tid];
#pragma unroll
    for (int w = 1; w < NW; ++w) p += red[w * 32 + tid];
    const float ca = ((corr[tid] + corr[64 + tid]) + corr[128 + tid]) + corr[192 + tid];
    const float cb = ((corr[32 + tid] + corr[96 + tid]) + corr[160 + tid]) + corr[224 + tid];
    out[cta * 32 + tid] = __float2bfloat16_rn((p + ca) + cb);
  }
}

static void launch(const at::Tensor& Ws, const at::Tensor& blob, int blob_bytes, uint32_t t0, const at::Tensor& Wr32,
                   const at::Tensor& x, const at::Tensor& xr, at::Tensor& out, at::Tensor& outr, at::Tensor& part,
                   at::Tensor& rcnt, int pdl) {
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 16 + (NESC * 64 + NW * 32) * 4 + blob_bytes + 128;
  auto kern = pooler_c11_gemv_routerfp32_splitk_kernel;
  static size_t set = 0;
  if (smem > set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    set = smem;
  }
  PoolLaunch pl(NW + 1 + NESC, smem, pdl);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&pl.lc, kern, reinterpret_cast<const uint8_t*>(Ws.data_ptr()),
                                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                    reinterpret_cast<const uint8_t*>(blob.data_ptr()), blob_bytes, t0,
                                    reinterpret_cast<const uint8_t*>(Wr32.data_ptr()), outr.data_ptr<float>(),
                                    part.data_ptr<float>(), rcnt.data_ptr<int>(), pdl, xr.data_ptr<float>()));
}
}  // namespace pooler_c11_gemv_routerfp32_splitk

void pooler_c11_gemv_routerfp32_splitk_launch(at::Tensor Ws, at::Tensor blob, int64_t blob_bytes, int64_t t0,
                                              at::Tensor Wr32, at::Tensor x, at::Tensor xr, at::Tensor out,
                                              at::Tensor outr, at::Tensor part, at::Tensor rcnt, int64_t pdl) {
  TORCH_CHECK(Ws.is_cuda() &&
                  Ws.numel() ==
                      (int64_t)pooler_c11_gemv_routerfp32_splitk::NST * 128 * pooler_c11_gemv_routerfp32_splitk::WBY &&
                  blob.is_cuda() && blob.numel() * blob.element_size() == 128 * blob_bytes && blob_bytes % 16 == 0 &&
                  Wr32.scalar_type() == at::kFloat && Wr32.numel() == 256 * 8192 && x.scalar_type() == at::kBFloat16 &&
                  x.is_contiguous() && x.numel() == 8192 && xr.scalar_type() == at::kFloat && xr.is_contiguous() &&
                  xr.numel() == 8192 && out.scalar_type() == at::kBFloat16 && out.numel() == 4096 &&
                  outr.scalar_type() == at::kFloat && outr.numel() == 256 && part.numel() >= 32 * 4 * 32 * 8 &&
                  rcnt.numel() >= 32 && (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(xr.data_ptr()) & 15) == 0,
              "c11p: m = 1 pooler + FP32 router (c11 stream, blob, FP32 router stream, x / xr [1, 8192])");
  pooler_c11_gemv_routerfp32_splitk::launch(Ws, blob, (int)blob_bytes, (uint32_t)t0, Wr32, x, xr, out, outr, part, rcnt,
                                            (int)pdl);
}
"""
C11P_STAGES = {True: 7, False: 6}  # ring stages by layer type (sliding?): a deeper ring pays only on sliding layers
_C11P = {}


def _c11p_ext(sliding):
    """c11p's extension for a sliding or full layer (two builds that differ in ring depth)."""
    if sliding not in _C11P:
        src = f"#define C11P_NSTAGE {C11P_STAGES[sliding]}\n" + POOL_CUDA_SRC + C11P_CUDA_SRC
        name = f"decode_pooler_c11_gemv_routerfp32_splitk_s{C11P_STAGES[sliding]}"
        _C11P[sliding] = _fused_ext(
            name, C11P_CPP_SRC, src, ["pooler_c11_gemv_routerfp32_splitk_launch"], cflags=("-fno-gnu-unique",)
        )
    return _C11P[sliding]


def _c11p_place(nz):
    """(R, C, lane, value) of c11p units -> (row, k) of the pooler weight."""
    R, C, lane, val = nz.unbind(1)
    vv = val % 16
    row = 16 * R + 8 * (val // 16) + (lane >> 2)
    k = 64 * C + 16 * (vv // 4) + 8 * ((vv // 2) % 2) + 2 * (lane & 3) + vv % 2
    return row, k


def c11p_pack(w):
    """W bf16 [4096, 8192] -> the c11 stream (stage-major [16 stages][128 CTAs][8 warps][2816 B]), the per-CTA escape
    blobs and the decode table. A c11 unit = two of sk2's n8 B-fragment tile units (lane (g, t) value 16 h + 4 j + 2 e
    + p = row 8 h + g, k = 16 j + 8 e + 2 t + p); escaped slots store 0 (decode to W0). Proved exact (main decode and
    the blob decoded back == W) before any GPU check."""
    n, k = w.shape
    tub = bfp_sk2_tileunits(w.contiguous()).contiguous()  # [512, 128, 32, 16]
    v = (tub.view(torch.int16).long() & 65535).view(n // 16, 2, k // 64, 32, 16).permute(0, 2, 3, 1, 4)
    v = v.reshape(n // 16, k // 64, 32, 32).contiguous()
    data, base, inwin = c11_bytes(v)  # [256, 128, 1408]
    # escapes -> blobs: CTA = row // 32, group = stage * 32 + row % 32, entry = pattern | k in the stage << 16
    nz = (~inwin).nonzero()
    pat = v[nz[:, 0], nz[:, 1], nz[:, 2], nz[:, 3]]
    row, kk = _c11p_place(nz)
    key = (row // 32) * 512 + (kk // 512) * 32 + row % 32
    blob, ne = c11_blob(key, pat | (kk % 512) << 16, 128, 512, 1040, "c11p")
    # exactness: in-window slots decode to W, escaped ones to W0; the blob decoded back restores every escape
    val = c11_unpack(data, base)
    if not bool((val[~inwin] == base << 8).all()) or not torch.equal(val[inwin], v[inwin]):
        raise RuntimeError("c11p: main decode is not exact")
    hd = blob[:, :260].contiguous().view(torch.int16)[:, :513].long() & 65535
    cnt = hd[:, 1:] - hd[:, :-1]  # [128, 512]
    if not bool((cnt >= 0).all()) or int(cnt.sum()) != int(nz.shape[0]) or not bool((hd[:, 512] <= ne).all()):
        raise RuntimeError("c11p: bad blob header")
    dev = w.device
    gid = torch.arange(128 * 512, device=dev).repeat_interleave(cnt.flatten())
    first = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), cnt.flatten().cumsum(0)])
    pos = hd[gid // 512, gid % 512] + (torch.arange(gid.numel(), device=dev) - first[gid])
    e = blob[gid // 512, 260 + pos].long() & 4294967295
    erow = (gid // 512) * 32 + gid % 32
    ek = (gid % 512) // 32 * 512 + (e >> 16)
    ep = e & 65535
    rr, cc = erow // 16, ek // 64
    kc = ek % 64
    lane = 4 * (erow % 8) + (kc % 16 % 8) // 2
    vv = 16 * ((erow % 16) // 8) + 4 * (kc // 16) + 2 * ((kc % 16) // 8) + kc % 2
    val[rr, cc, lane, vv] = ep
    if not torch.equal(val, v):
        raise RuntimeError("c11p: pack is not exact")
    # stream: [stage][cta][warp]: unit 0's 1024 low bytes, unit 1's, then the code words lane-major (u0 w0-2, u1 w0 |
    # u1 w1-2)
    d = data.view(128, 2, 16, 8, 1408).permute(2, 0, 3, 1, 4).contiguous()  # [st, cta, wk, u, 1408]
    low = d[..., :1024].reshape(16, 128, 8, 2048)
    cw = d[..., 1024:].contiguous().view(torch.int32).view(16, 128, 8, 2, 3, 32)
    ca = torch.stack([cw[:, :, :, 0, 0], cw[:, :, :, 0, 1], cw[:, :, :, 0, 2], cw[:, :, :, 1, 0]], -1)
    cb = torch.stack([cw[:, :, :, 1, 1], cw[:, :, :, 1, 2]], -1)
    seg = torch.cat(
        [
            low,
            ca.contiguous().view(torch.uint8).view(16, 128, 8, 512),
            cb.contiguous().view(torch.uint8).view(16, 128, 8, 256),
        ],
        -1,
    )
    return {
        "ws": seg.contiguous().view(-1),
        "blob": blob.contiguous(),
        "blob_bytes": blob.shape[1] * 4,
        "t0": c11_table(base),
        "n_esc": int(nz.shape[0]),
    }


def c11p_run(st, x, xr, pdl, sliding):
    """pooled bf16 [1, 4096], logits fp32 [1, 256] (the router in FP32: xr x the FP32 router weights), by the build for
    a sliding or full layer."""
    out = torch.empty((1, 4096), dtype=torch.bfloat16, device=x.device)
    outr = torch.empty((1, 256), dtype=torch.float32, device=x.device)
    _c11p_ext(sliding).pooler_c11_gemv_routerfp32_splitk_launch(
        st["ws"], st["blob"], st["blob_bytes"], st["t0"], st["router32"], x, xr, out, outr, st["part"], st["cnt"], pdl
    )
    return out, outr


def c11p_verify(st, weights, sliding):
    """One-hot (every pooler column exactly: any decode / stream / escape error shows), then random inputs against FP64
    (pooled < 5e-3, logits < 2e-6), PDL form included; two replays bitwise equal."""
    w = weights["pooler"]
    dev = w.device
    xr0 = torch.zeros(1, 8192, dtype=torch.float32, device=dev)

    def run(x, out):
        out.copy_(c11p_run(st, x, xr0, 0, sliding)[0].view(-1))

    onehot(run, w, 1, "c11p")
    g = torch.Generator(device=dev).manual_seed(4321)
    for pdl in (0, POOL_PDL_N):
        xr = torch.randn(1, 8192, device=dev, generator=g)
        xr[:, 7] *= 50.0
        x = xr.to(torch.bfloat16)
        pooled, logits = c11p_run(st, x, xr, pdl, sliding)
        p2, l2 = c11p_run(st, x, xr, pdl, sliding)
        if not (torch.equal(pooled, p2) and torch.equal(logits, l2)):
            raise RuntimeError("c11p: replays differ")
        for out, xx, ww, tol in ((pooled, x, w, 5e-3), (logits, xr, weights["router"], 2e-6)):
            ref = xx.double() @ ww.double().T
            err = ((out.double() - ref).norm() / ref.norm()).item()
            if not err < tol:
                raise RuntimeError(f"c11p: relative error {err:.3g} (pdl {pdl})")


# c11v: pooler_c11_gemv_routerfp32, 8 tokens, on c11p's stream and escape blob (one copy of the weights).
C11V_CPP_SRC = """#include <torch/extension.h>
void pooler_c11_gemv_routerfp32_launch(torch::Tensor Ws, torch::Tensor blob, int64_t blob_bytes, int64_t t0,
                                       torch::Tensor Wr, torch::Tensor x, torch::Tensor xr, torch::Tensor out,
                                       torch::Tensor part, int64_t pdl);
"""
C11V_CUDA_SRC = r"""
// c11v: pooler [8, 4096] BF16 (lossless 11-bit, exact escapes) + FP32 router [8, 256], partials bitwise pr32's.
// pooler_c12_gemv_routerfp32.cu's kernel (a specialization of proj_c12_gemv.cu's proj_c12_gemv_kernel FUSE == 2;
// vjeux/okc-2026, Apache-2.0; Nathen Fernandes's v18, MIT) on pooler_c11_gemv_routerfp32_splitk.cu's pooler stream and
// escape blob.
namespace pooler_c11_gemv_routerfp32 {
constexpr int NW = 8, NC = NW * 32, NESC = 4;  // consumer warp w: unit w of every pooler stage
constexpr int NT = 4, R = 32;                  // 4 n8 tiles = 32 pooler rows
constexpr int SEG = 2816, WBY = NW * SEG;      // a warp's stage: 2 c11 units (low bytes, then code words)
constexpr int XBY = 8 * 8 * 128;               // x of a pooler stage: [8 units][M rows][128 B], 128B-swizzled
constexpr int SST = 32768;                     // a router stage: M x 2 KB of xr + 16 KB of FP32 weights
constexpr int NSTAGE = 6, NST = 16, NSTR = 4, NSTT = NST + NSTR;
constexpr int TOKS = 16, RP = R + 8;
constexpr int WR = 4096 * 4;    // a router stage's weights [8 rows][512 k] FP32, at s0 + 16 KB
constexpr int HB = 1040;        // blob header: u16 group starts [16 stages][32 rows] (+ end)
constexpr int CW = 2 * 8 * 32;  // escape corrections [2][token][row]: -W0 sum x, sum w x
static_assert(XBY + WBY <= SST && 8 * 2048 + WR <= SST, "c11v: stage size");

template <int R0, int RSTEP>
__global__ void __launch_bounds__((NW + 1 + NESC) * 32, 1)
    pooler_c11_gemv_routerfp32_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
                                      const uint8_t* __restrict__ blob, int blob_bytes, uint32_t T0,
                                      const float* __restrict__ Wr, const float* __restrict__ xr,
                                      __nv_bfloat16* __restrict__ out, float* __restrict__ part, int pdl) {
  using O = PoolOrder<R0, RSTEP, NSTR, NSTT>;
  constexpr int M = 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ float rred[NW * 64];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8;
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);  // [CW]
  unsigned char* bsm = reinterpret_cast<unsigned char*>(corr + CW);                 // escape blob
  constexpr uint32_t XU = M * 128u, XBYr = 8u * XU;                                 // x box: M rows per 64-k unit
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, rt = cta >> 2, rq = cta & 3;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)gridDim.x * WBY;
  const int P = pdl > 0 ? min(pdl, NSTAGE) : 1;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
    for (int i = 0; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, XBYr + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * st);
    }
    mbar_expect_tx(pbar, (uint32_t)blob_bytes);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(bsm), blob + (size_t)cta * blob_bytes, (uint32_t)blob_bytes, pbar);
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, st * 8);
    for (int i = 0; i < NSTAGE; ++i) {
      if (i >= P) mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW + NESC);
    }
    mbar_init(cbar, 32 * NESC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

  if (warp == NW) {
    if (lane == 0) {
      for (int st = P; st < NSTT; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        if (O::router(st)) {  // the stage's FP32 weights [8 rows][512 k] and M rows of xr (512 k each)
          const int gsr = rq * NSTR + O::rj(st);
          mbar_expect_tx(full0 + 8 * slot, M * 2048 + WR);
          bulk_g2s(s0 + 16384, Wr + ((size_t)gsr * 32 + rt) * 4096, WR, full0 + 8 * slot);
          for (int t = 0; t < M; ++t)
            bulk_g2s(s0 + t * 2048, xr + (size_t)t * 8192 + gsr * 512, 2048, full0 + 8 * slot);
        } else {
          const int ps = O::ps(st);
          mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)ps * wstride, WBY, full0 + 8 * slot);
          tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, ps * 8);
        }
      }
    }
    return;
  }
  const float W0 = __uint_as_float((T0 & 0xFFu) << 24);
  if (warp > NW) {
    const int row = 8 * (warp - (NW + 1)) + (lane >> 2), q = lane & 3;  // entries q, q + 4, ... of the row
    mbar_wait_sleep(pbar, 0);
    const uint16_t* hdr = reinterpret_cast<const uint16_t*>(bsm);
    const uint32_t* ent = reinterpret_cast<const uint32_t*>(bsm + HB);
    float c[8], s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) c[t] = s[t] = 0.f;
    auto acc8 = [&](uint32_t sx, uint32_t en) {
      const uint32_t kl = en >> 16;
      const uint32_t a0 = sx + ((kl >> 6) << 10) + (((kl >> 3) & 7) << 4) + ((kl & 7) << 1);
      const float w = __uint_as_float(en << 16);
      uint16_t xh[8];  // token t at a0 ^ (t * 0x90): the TMA 128B swizzle, 8 rows per unit
#pragma unroll
      for (int t = 0; t < 8; ++t)
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xh[t]) : "r"(a0 ^ (uint32_t)(t * 0x90)));
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const float xv = __uint_as_float((uint32_t)xh[t] << 16);
        c[t] = fmaf(w, xv, c[t]);
        s[t] += xv;
      }
    };
    for (int st = 0; st < NSTT; ++st) {
      const int slot = st % NSTAGE;
      mbar_wait_sleep(full0 + 8 * slot, (st / NSTAGE) & 1);
      if (!O::router(st)) {
        const int ps = O::ps(st);
        const uint32_t sx = sbase + slot * SST;
        const int e = hdr[ps * 32 + row + 1];
        int i = hdr[ps * 32 + row] + q;
        for (; i + 4 < e; i += 8) {
          const uint32_t ea = ent[i], eb = ent[i + 4];
          acc8(sx, ea);
          acc8(sx, eb);
        }
        if (i < e) acc8(sx, ent[i]);
      }
      slot_free(empty0 + 8 * slot, lane);
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      c[t] += __shfl_xor_sync(0xffffffffu, c[t], 1);
      c[t] += __shfl_xor_sync(0xffffffffu, c[t], 2);
      s[t] += __shfl_xor_sync(0xffffffffu, s[t], 1);
      s[t] += __shfl_xor_sync(0xffffffffu, s[t], 2);
    }
    if (q == 0) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        corr[t * 32 + row] = -W0 * s[t];
        corr[256 + t * 32 + row] = c[t];
      }
    }
    mbar_arrive(cbar);
    return;
  }

  const uint32_t T1 = T0 | 0x80808080u;
  const int g = lane >> 2, t4 = lane & 3, chi = lane >> 4, trow = lane & 7;
  float acc[2][NT][4];
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[c][nt][0] = acc[c][nt][1] = acc[c][nt][2] = acc[c][nt][3] = 0.f;
  float racc[4][8];  // router partials [row 4 h + r][token]
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int t = 0; t < 8; ++t) racc[r][t] = 0.f;
  const int rh = lane >> 4, kq = 64 * warp + 4 * (lane & 15);

  for (int st = 0; st < NSTT; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
    if (O::router(st)) {
      const float* sx = reinterpret_cast<const float*>(gbase + slot * SST);
      const float* sw = sx + 4096;
      float4 wv[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) wv[r] = *reinterpret_cast<const float4*>(sw + (4 * rh + r) * 512 + kq);
#pragma unroll
      for (int t = 0; t < M; ++t) {
        const float4 xv = *reinterpret_cast<const float4*>(sx + t * 512 + kq);
#pragma unroll
        for (int r = 0; r < 4; ++r)
          racc[r][t] = fmaf(wv[r].w, xv.w, fmaf(wv[r].z, xv.z, fmaf(wv[r].y, xv.y, fmaf(wv[r].x, xv.x, racc[r][t]))));
      }
      slot_free(empty0 + 8 * slot, lane);
      if (O::rj(st) == NSTR - 1) {  // as pr32's: fixed-order reduce-scatter, lane l keeps o = 2 l, 2 l + 1
        float v[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = racc[i >> 3][i & 7];
        pool_halve<16>(v, lane);
        pool_halve<8>(v, lane);
        pool_halve<4>(v, lane);
        pool_halve<2>(v, lane);
        *reinterpret_cast<float2*>(rred + warp * 64 + 2 * lane) = make_float2(v[0], v[1]);
      }
      continue;
    }
    const uint32_t xt = s0 + warp * XU;
    const uint32_t wb = s0 + XBY + warp * SEG;
    uint4 L[4], CA;
    uint2 CB;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(L[i].x), "=r"(L[i].y), "=r"(L[i].z), "=r"(L[i].w)
                   : "r"(wb + i * 512 + lane * 16));
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(CA.x), "=r"(CA.y), "=r"(CA.z), "=r"(CA.w)
                 : "r"(wb + 2048 + lane * 16));
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(CB.x), "=r"(CB.y) : "r"(wb + 2560 + lane * 8));
    uint32_t a[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      ldsm_x4(xt + trow * 128 + (((2 * j + chi) ^ ((warp * M + trow) & 7)) << 4), a[j][0], a[j][1], a[j][2], a[j][3]);
    slot_free(empty0 + 8 * slot, lane);
    uint32_t b[NT][8];
    dec_unit(L[0], L[1], CA.x, CA.y, CA.z, T0, T1, b[0], b[1]);
    dec_unit(L[2], L[3], CA.w, CB.x, CB.y, T0, T1, b[2], b[3]);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        mma_bf16(acc[j % 2][nt], a[j][0], a[j][1], a[j][2], a[j][3], b[nt][2 * j], b[nt][2 * j + 1]);
  }
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  named_bar(1, NC);
  if (tid < 64) {  // o = 8 row + token -> part[rt][rq][token][row]
    float s = rred[tid];
#pragma unroll
    for (int w = 1; w < NW; ++w) s += rred[w * 64 + tid];
    part[((size_t)rt * 4 + rq) * 32 * 8 + (tid & 7) * 8 + (tid >> 3)] = s;
  }
  // the last router stage's slot: never refilled, never read by the escape warps (which may still be running)
  constexpr int RLAST = R0 + (NSTR - 1) * RSTEP;
  static_assert(RLAST + NSTAGE >= NSTT && NW * TOKS * RP * 4 <= SST, "c11v: the reduction's ring slot");
  float* red = reinterpret_cast<float*>(gbase + (RLAST % NSTAGE) * SST);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int row = nt * 8 + 2 * t4;
    float* r0 = red + (warp * TOKS + g) * RP + row;
    float vv[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) vv[e] = acc[0][nt][e] + acc[1][nt][e];
    *reinterpret_cast<float2*>(r0) = make_float2(vv[0], vv[1]);
    *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(vv[2], vv[3]);
  }
  named_bar(1, NC);
  for (int idx = tid; idx < (R / 4) * M; idx += NC) {
    const int tt = idx / (R / 4), row = (idx - tt * (R / 4)) * 4;
    float4 p = *reinterpret_cast<const float4*>(red + tt * RP + row);
#pragma unroll
    for (int w = 1; w < NW; ++w) {
      const float4 q = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      p.x += q.x;
      p.y += q.y;
      p.z += q.z;
      p.w += q.w;
    }
    mbar_wait(cbar, 0);  // the escape corrections
    float v[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int o = tt * 32 + row + e;
      v[e] = (v[e] + corr[o]) + corr[256 + o];
    }
    __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(out + (size_t)tt * 4096 + cta * R + row) = pk;
  }
}

constexpr int R0 = 2, RSTEP = 4;
}  // namespace pooler_c11_gemv_routerfp32

void pooler_c11_gemv_routerfp32_launch(at::Tensor Ws, at::Tensor blob, int64_t blob_bytes, int64_t t0, at::Tensor Wr,
                                       at::Tensor x, at::Tensor xr, at::Tensor out, at::Tensor part, int64_t pdl) {
  using namespace pooler_c11_gemv_routerfp32;
  constexpr int M = 8;
  TORCH_CHECK(x.dim() == 2 && x.size(0) == M && Ws.is_cuda() && Ws.numel() == (int64_t)NST * 128 * WBY &&
                  blob.is_cuda() && blob.numel() * blob.element_size() == 128 * blob_bytes && blob_bytes % 16 == 0 &&
                  x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.numel() == M * 8192 &&
                  xr.scalar_type() == at::kFloat && xr.is_contiguous() && xr.numel() == M * 8192 &&
                  Wr.scalar_type() == at::kFloat && Wr.numel() == 256 * 8192 && out.numel() == M * 4096 &&
                  part.numel() == 32 * 4 * 32 * 8 && pdl >= 0 && pdl <= R0,
              "c11v: 8 tokens, c11 stream + blob, xr [8, 8192]");
  auto kern = pooler_c11_gemv_routerfp32_kernel<R0, RSTEP>;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)CW * 4 + blob_bytes;
  static size_t set = 0;
  if (smem > set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    set = smem;
  }
  CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, 8192, (uint32_t)M, 8);
  PoolLaunch pl(NW + 1 + NESC, smem, pdl);
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &pl.lc, kern, xm, reinterpret_cast<const uint8_t*>(Ws.data_ptr()),
      reinterpret_cast<const uint8_t*>(blob.data_ptr()), (int)blob_bytes, (uint32_t)t0, Wr.data_ptr<float>(),
      xr.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), part.data_ptr<float>(), (int)pdl));
}
"""
C11V_PDL_N = 2  # c11v's pooler weight stages before its griddepcontrol.wait (its first router stage is stage 2)
_C11V = None


def _c11v_ext():
    """c11v's extension."""
    global _C11V
    if _C11V is None:
        _C11V = _fused_ext(
            "decode_pooler_c11_gemv_routerfp32",
            C11V_CPP_SRC,
            POOL_CUDA_SRC + C11V_CUDA_SRC,
            ["pooler_c11_gemv_routerfp32_launch"],
        )
    return _C11V


def c11v_run(c, h, hr, part, pdl):
    """pooled [8, 4096] BF16 for h BF16 / hr FP32 [8, 8192] on the c11 pack c; router quarter partials -> `part`."""
    pooled = torch.empty((h.shape[0], 4096), dtype=torch.bfloat16, device=h.device)
    _c11v_ext().pooler_c11_gemv_routerfp32_launch(
        c["ws"], c["blob"], c["blob_bytes"], c["t0"], c["router32"], h, hr, pooled, part, pdl
    )
    return pooled


def c11v_verify(c, weights, st):
    """One-hot at 8 tokens; random inputs (PDL included): pooled vs FP64 (< 5e-3), partials bitwise pr32's."""
    w = weights["pooler"]
    dev = w.device
    part = torch.zeros(ROUTER_PART_NUMEL, dtype=torch.float32, device=dev)
    xr0 = torch.zeros(8, 8192, dtype=torch.float32, device=dev)

    def run(x, out):
        out.copy_(c11v_run(c, x, xr0, part, 0))

    onehot(run, w, 8, "c11v")
    g = torch.Generator(device=dev).manual_seed(4321)
    ref_part = torch.zeros_like(part)
    pst = {"bfp": st["bfp"], "pr_part": ref_part}
    for pdl in (0, C11V_PDL_N):
        xr = torch.randn(8, 8192, device=dev, generator=g)
        xr[:, 7] *= 50.0
        x = xr.to(torch.bfloat16)
        part.zero_()
        ref_part.zero_()
        pooled = c11v_run(c, x, xr, part, pdl)
        p1 = part.clone()
        p2 = c11v_run(c, x, xr, part, pdl)
        if not (torch.equal(pooled, p2) and torch.equal(part, p1)):
            raise RuntimeError(f"c11v: replays differ (pdl {pdl})")
        pr32_run(x, xr, pst, pdl)
        if not torch.equal(part, ref_part):
            raise RuntimeError(f"c11v: router partials differ from pr32's (pdl {pdl})")
        ref = x.double() @ w.double().T
        err = ((pooled.double() - ref).norm() / ref.norm()).item()
        if not err < 5e-3:
            raise RuntimeError(f"c11v: pooled relative error {err:.3g} (pdl {pdl})")


# pr32: pooler_c12_gemv_routerfp32, 2-7 tokens; the routing kernel adds its quarter-K router partials.
PR32_CPP_SRC = """#include <torch/extension.h>
void pooler_c12_gemv_routerfp32_launch(torch::Tensor Ws, torch::Tensor ptab, int64_t pmax, int64_t base4,
                                       torch::Tensor Wr, torch::Tensor x, torch::Tensor xr, torch::Tensor out,
                                       torch::Tensor part, int64_t pdl);
"""
PR32_CUDA_SRC = r"""
// pr32 (m <= 8): pooler [m, 4096] BF16 (lossless 12-bit, exact escapes) + FP32 router [m, 256]. Specialization of
// proj_c12_gemv.cu's proj_c12_gemv_kernel<1, 8, 4, 1, 8, 1, 6, ..., FUSE = 2> (vjeux/okc-2026, Apache-2.0; Nathen
// Fernandes's v18, MIT): pooler part unchanged; the router piece's work shape and stage order are new.
#define PR32_WAIT(bar, par) mbar_wait_sleep((bar), (par))
namespace pooler_c12_gemv_routerfp32 {
constexpr int NW = 8, NC = NW * 32;      // consumer warp w: unit w of every pooler stage
constexpr int NT = 4, R = 32, TU = 768;  // 4 n8 tiles = 32 pooler rows per CTA; 12-bit tile-unit bytes
constexpr int WBY = NW * NT * TU, XBY = 8 * 8 * 128, SST = 32768;  // a stage: x [8 units][8 rows][128 B] + weights
constexpr int NSTAGE = 6, NESC = 4, NST = 16, NSTR = 4, NSTT = NST + NSTR;
constexpr int TOKS = 16, RP = R + 8, CP = R + 1, CSZ = (TOKS * CP + 3) & ~3;
constexpr int WR = 4096 * 4;  // a router stage's weights: [8 rows][512 k] FP32, at s0 + 16 KB
}  // namespace pooler_c12_gemv_routerfp32

template <int R0, int RSTEP>
__global__ void __launch_bounds__((pooler_c12_gemv_routerfp32::NW + 1 + pooler_c12_gemv_routerfp32::NESC) * 32, 1)
    pooler_c12_gemv_routerfp32_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
                                      const int2* __restrict__ ptab, int pmax, uint32_t base4, int M,
                                      const float* __restrict__ Wr, const float* __restrict__ xr,
                                      __nv_bfloat16* __restrict__ out, float* __restrict__ part, int pdl) {
  using namespace pooler_c12_gemv_routerfp32;
  using O = PoolOrder<R0, RSTEP, NSTR, NSTT>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ float rred[NW * 64];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8;
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);  // [NESC][TOKS][CP]
  int2* ptab_s = reinterpret_cast<int2*>(corr + NESC * CSZ);                        // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);          // 128 B of zeros
  const uint32_t XU = (uint32_t)M * 128u, XBYr = 8u * XU;  // x box: exactly M rows per 64-k unit
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, rt = cta >> 2, rq = cta & 3;  // router piece: rows 8 rt.., k quarter rq
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)gridDim.x * WBY;
  const int P = pdl > 0 ? min(pdl, NSTAGE) : 1;  // pooler weight stages issued before griddepcontrol.wait

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
    for (int i = 0; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, XBYr + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * st);
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, st * 8);
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(pbar, pmax * 8);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    for (int i = 0; i < NSTAGE; ++i) {
      if (i >= P) mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW + NESC);
    }
    mbar_init(cbar, 32 * NESC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

  if (warp == NW) {  // producer
    if (lane == 0) {
      for (int st = P; st < NSTT; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) PR32_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        if (O::router(st)) {  // the stage's FP32 weights [8 rows][512 k] and M rows of xr (512 k each)
          const int gsr = rq * NSTR + O::rj(st);
          mbar_expect_tx(full0 + 8 * slot, M * 2048 + WR);
          bulk_g2s(s0 + 16384, Wr + ((size_t)gsr * 32 + rt) * 4096, WR, full0 + 8 * slot);
          for (int t = 0; t < M; ++t)
            bulk_g2s(s0 + t * 2048, xr + (size_t)t * 8192 + gsr * 512, 2048, full0 + 8 * slot);
        } else {
          const int ps = O::ps(st);
          mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)ps * wstride, WBY, full0 + 8 * slot);
          tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, ps * 8);
        }
      }
    }
    return;
  }
  if (warp > NW) {
    const int ew = warp - (NW + 1);
    float* cr = corr + ew * CSZ;
    for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    mbar_wait_sleep(pbar, 0);
    const int cnt = ptab_s[0].x;
    int pe = 1;
    for (int st = 0; st < NSTT; ++st) {
      const int slot = st % NSTAGE;
      PR32_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
      if (!O::router(st)) {
        const int ps = O::ps(st), kend = (ps + 1) * 512;
        if ((ps % NESC) != ew) {
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
        } else {
          const unsigned char* xs = gbase + slot * SST;
          while (pe <= cnt) {
            const int2 e = ptab_s[pe];
            const int kk = e.x & 0xFFFF;
            if (kk >= kend) break;
            if (lane < M) {
              const int kl = kk - ps * 512, u = kl >> 6, kc = kl & 63;
              const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                  xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * M + lane) & 7)) << 4) + (kc & 7) * 2);
              cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
            }
            ++pe;
          }
        }
      }
      slot_free(empty0 + 8 * slot, lane);
    }
    mbar_arrive(cbar);
    return;
  }

  const int g = lane >> 2, t4 = lane & 3, chi = lane >> 4, trow = lane & 7;
  float acc[2][NT][4];
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[c][nt][0] = acc[c][nt][1] = acc[c][nt][2] = acc[c][nt][3] = 0.f;
  float racc[4][8];  // router partials [row 4 h + r][token]
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int t = 0; t < 8; ++t) racc[r][t] = 0.f;
  const int rh = lane >> 4, kq = 64 * warp + 4 * (lane & 15);

  for (int st = 0; st < NSTT; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
    if (O::router(st)) {
      const float* sx = reinterpret_cast<const float*>(gbase + slot * SST);
      const float* sw = sx + 4096;
      float4 wv[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) wv[r] = *reinterpret_cast<const float4*>(sw + (4 * rh + r) * 512 + kq);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < M) {
          const float4 xv = *reinterpret_cast<const float4*>(sx + t * 512 + kq);
#pragma unroll
          for (int r = 0; r < 4; ++r)
            racc[r][t] = fmaf(wv[r].w, xv.w, fmaf(wv[r].z, xv.z, fmaf(wv[r].y, xv.y, fmaf(wv[r].x, xv.x, racc[r][t]))));
        }
      }
      slot_free(empty0 + 8 * slot, lane);
      if (O::rj(st) == NSTR - 1) {  // fixed-order reduce-scatter: lane l keeps o = 8 row + token = 2 l, 2 l + 1
        float v[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = racc[i >> 3][i & 7];
        pool_halve<16>(v, lane);
        pool_halve<8>(v, lane);
        pool_halve<4>(v, lane);
        pool_halve<2>(v, lane);
        *reinterpret_cast<float2*>(rred + warp * 64 + 2 * lane) = make_float2(v[0], v[1]);
      }
      continue;
    }
    const uint32_t xt = s0 + warp * XU;
    const uint32_t wb = s0 + XBY + warp * NT * TU;
    uint4 lw[NT];
    uint2 cw[NT];
    uint32_t b[NT][8];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w)
                   : "r"(wb + nt * TU + lane * 16));
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"
                   : "=r"(cw[nt].x), "=r"(cw[nt].y)
                   : "r"(wb + nt * TU + 512 + lane * 8));
    }
    uint32_t a[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      ldsm_x4(trow >= M ? zrow : xt + trow * 128 + (((2 * j + chi) ^ ((warp * M + trow) & 7)) << 4), a[j][0], a[j][1],
              a[j][2], a[j][3]);
    slot_free(empty0 + 8 * slot, lane);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
      decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        mma_bf16(acc[j % 2][nt], a[j][0], a[j][1], a[j][2], a[j][3], b[nt][2 * j], b[nt][2 * j + 1]);
  }
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  mbar_wait(cbar, 0);  // the escape warps are done with the ring
  named_bar(1, NC);
  if (tid < 64) {  // o = 8 row + token -> part[rt][rq][token][row], added in order by route_q
    float s = rred[tid];
#pragma unroll
    for (int w = 1; w < NW; ++w) s += rred[w * 64 + tid];
    if ((tid & 7) < M) part[((size_t)rt * 4 + rq) * 32 * 8 + (tid & 7) * 8 + (tid >> 3)] = s;
  }
  float* red = reinterpret_cast<float*>(gbase);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int row = nt * 8 + 2 * t4;
    float* r0 = red + (warp * TOKS + g) * RP + row;
    float vv[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) vv[e] = acc[0][nt][e] + acc[1][nt][e];
    *reinterpret_cast<float2*>(r0) = make_float2(vv[0], vv[1]);
    *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(vv[2], vv[3]);
  }
  named_bar(1, NC);
  for (int idx = tid; idx < (R / 4) * M; idx += NC) {
    const int tt = idx / (R / 4), row = (idx - tt * (R / 4)) * 4;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < NESC; ++c) {
      s.x += corr[c * CSZ + tt * CP + row];
      s.y += corr[c * CSZ + tt * CP + row + 1];
      s.z += corr[c * CSZ + tt * CP + row + 2];
      s.w += corr[c * CSZ + tt * CP + row + 3];
    }
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      s.x += p.x;
      s.y += p.y;
      s.z += p.z;
      s.w += p.w;
    }
    __nv_bfloat162 lo = __floats2bfloat162_rn(s.x, s.y), hi = __floats2bfloat162_rn(s.z, s.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(out + (size_t)tt * 4096 + cta * R + row) = pk;
  }
}

constexpr int PR32_R0 = 2, PR32_RSTEP = 4;

void pooler_c12_gemv_routerfp32_launch(at::Tensor Ws, at::Tensor ptab, int64_t pmax, int64_t base4, at::Tensor Wr,
                                       at::Tensor x, at::Tensor xr, at::Tensor out, at::Tensor part, int64_t pdl) {
  using namespace pooler_c12_gemv_routerfp32;
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 1 && M <= 8 && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.numel() == M * 8192 &&
                  xr.scalar_type() == at::kFloat && xr.is_contiguous() && xr.numel() == M * 8192 &&
                  Wr.scalar_type() == at::kFloat && Wr.numel() == 256 * 8192 && out.numel() == M * 4096 &&
                  part.numel() == 32 * 4 * 32 * 8 && pdl >= 0 && pdl <= PR32_R0,
              "pr32: m <= 8, FP32 xr [m, 8192]");
  auto kern = pooler_c12_gemv_routerfp32_kernel<PR32_R0, PR32_RSTEP>;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * CSZ * 4 + (size_t)pmax * 8 + 128;
  static bool attr_done = false;
  if (!attr_done) {
    pool_opt_in(kern);
    attr_done = true;
  }
  CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, 8192, (uint32_t)M, 8);
  PoolLaunch pl(NW + 1 + NESC, smem, pdl);
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &pl.lc, kern, xm, reinterpret_cast<const uint8_t*>(Ws.data_ptr()), reinterpret_cast<const int2*>(ptab.data_ptr()),
      (int)pmax, (uint32_t)base4, M, Wr.data_ptr<float>(), xr.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), part.data_ptr<float>(), (int)pdl));
}
"""
PR32_PDL_N = 2  # pr32's pooler weight stages before its griddepcontrol.wait (its first router stage is stage 2)
_PR32 = None


def _pr32():
    """pr32's extension."""
    global _PR32
    if _PR32 is None:
        _PR32 = _fused_ext(
            "decode_pooler_c12_gemv_routerfp32",
            PR32_CPP_SRC,
            POOL_CUDA_SRC + PR32_CUDA_SRC,
            ["pooler_c12_gemv_routerfp32_launch"],
        )
    return _PR32


def pr32_run(h, hr, st, pdl):
    """pooled [T, 4096] BF16 for h BF16 / hr FP32 [T, 8192], 2 <= T <= 8; router quarter partials -> st["pr_part"]."""
    ci, stream, tab, pmax, b4, n_rows = st["bfp"]["sk2"]["pooler"]
    pooled = torch.empty((h.shape[0], 4096), dtype=torch.bfloat16, device=h.device)
    _pr32().pooler_c12_gemv_routerfp32_launch(
        stream, tab, pmax, b4, st["bfp"]["router32"], h, hr, pooled, st["pr_part"], PR32_PDL_N if pdl else 0
    )
    return pooled


def pr32_selftest(weights, st):
    """pr32 on a random 8-token input against FP64: pooler < 5e-3 relative, router logits (quarters added in route_q's
    order) < 2e-6; a mismatch raises."""
    g = torch.Generator(device=st["qkv"].device)
    g.manual_seed(4321)
    xr = torch.randn(8, HIDDEN, device=st["qkv"].device, generator=g)
    xr[:, 7] *= 50.0
    x = xr.to(torch.bfloat16)
    pooled = pr32_run(x, xr, st, False)
    q = st["pr_part"].view(ROUTER_PART_SHAPE)[:, :, :8]
    logits = (((q[:, 0] + q[:, 1]) + q[:, 2]) + q[:, 3]).permute(1, 0, 2).reshape(8, 256)
    for name, out, xx, ww, tol in (
        ("pooler", pooled, x, weights["pooler"], 5e-3),
        ("FP32 router", logits, xr, weights["router"], 2e-6),
    ):
        ref = xx.double() @ ww.double().T
        err = ((out.double() - ref).norm() / ref.norm()).item()
        if not err < tol:
            raise RuntimeError(f"pr32: {name} relative error {err:.3g}")


# pr16: pooler_c12_gemv_routerhilo, 9-16 tokens; router partials part[tile][quarter][token][row], added by the
# routing kernel in sk2f's order.
PR16_CPP_SRC = """#include <torch/extension.h>
void pooler_c12_gemv_routerhilo_launch(torch::Tensor Ws, torch::Tensor ptab, int64_t pmax, int64_t base4,
                                       torch::Tensor Wr, torch::Tensor x, torch::Tensor out, torch::Tensor part,
                                       int64_t pdl);
"""
PR16_CUDA_SRC = r"""
// pr16 (9 <= m <= 16): pooler [m, 4096] BF16 (lossless 12-bit) + router quarter-K partials (BF16 hi + lo, FP32).
// proj_c12_gemv.cu's proj_c12_gemv_kernel<1, 16, 4, 1, 8, 1, 5, ..., FUSE = 1> without its last-CTA counter
// (vjeux/okc-2026, Apache-2.0; Nathen Fernandes's v18, MIT).
#define PR16_WAIT(bar, par) mbar_wait_sleep((bar), (par))
namespace pooler_c12_gemv_routerhilo {
constexpr int NW = 8, NC = NW * 32;      // consumer warp w: unit w of every stage
constexpr int NT = 4, R = 32, TU = 768;  // 4 n8 tiles = 32 pooler rows per CTA; 12-bit tile-unit bytes
constexpr int WBY = NW * NT * TU, XBY = 8 * 16 * 128, SST = XBY + WBY;  // x [8 units][<= 16 rows][128 B] + weights
constexpr int WBYR = NW * 2048;  // a router stage's weights: [8 warps][hi 1 KB | lo 1 KB]
constexpr int NSTAGE = 5, NESC = 4, NST = 16, NSTR = 4, NSTT = NST + NSTR;
constexpr int TOKS = 16, RP = R + 8, CP = R + 1, CSZ = (TOKS * CP + 3) & ~3;
}  // namespace pooler_c12_gemv_routerhilo

__global__ void __launch_bounds__((pooler_c12_gemv_routerhilo::NW + 1 + pooler_c12_gemv_routerhilo::NESC) * 32, 1)
    pooler_c12_gemv_routerhilo_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
                                      const int2* __restrict__ ptab, int pmax, uint32_t base4, int M,
                                      const uint8_t* __restrict__ Wr, __nv_bfloat16* __restrict__ out,
                                      float* __restrict__ part, int pdl) {
  using namespace pooler_c12_gemv_routerhilo;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ float rred[NW * TOKS * 8];  // router sums [warp][token][row]
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8;
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  int2* ptab_s = reinterpret_cast<int2*>(corr + NESC * CSZ);
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const uint32_t XU = (uint32_t)M * 128u, XBYr = 8u * XU;  // x box: exactly M rows per 64-k unit
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, rt = cta >> 2, rq = cta & 3;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)gridDim.x * WBY;
  const uint8_t* wsr = Wr + (size_t)rt * WBYR;
  const int P = pdl > 0 ? min(pdl, NSTAGE) : 1;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
    for (int i = 0; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, XBYr + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * st);
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, st * 8);
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(pbar, pmax * 8);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    for (int i = 0; i < NSTAGE; ++i) {
      if (i >= P) mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW + 1);  // the consumer warps + the stage's escape warp
    }
    mbar_init(cbar, 32 * NESC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

  if (warp == NW) {
    if (lane == 0) {
      for (int st = P; st < NSTT; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) PR16_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        if (st >= NST) {  // router stage rq * 4 + (st - NST) of tile rt and its x box
          const int gsr = rq * NSTR + (st - NST);
          mbar_expect_tx(full0 + 8 * slot, XBYr + WBYR);
          bulk_g2s(s0 + XBY, wsr + (size_t)gsr * (32 * WBYR), WBYR, full0 + 8 * slot);
          tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, gsr * 8);
        } else {
          mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * slot);
          tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, st * 8);
        }
      }
    }
    return;
  }
  if (warp > NW) {
    const int ew = warp - (NW + 1);
    float* cr = corr + ew * CSZ;
    for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    mbar_wait_sleep(pbar, 0);
    const int cnt = ptab_s[0].x;
    int pe = 1;
    for (int st = 0; st < NST; ++st) {
      const int slot = st % NSTAGE;
      const int kend = (st + 1) * 512;
      if ((st % NESC) != ew) {  // another warp's stage: skip its entries
        while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
      } else {
        if (st >= NSTAGE) PR16_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);  // then the full parity is unique
        PR16_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M) {
            const int kl = kk - st * 512, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * M + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
          }
          ++pe;
        }
        slot_free(empty0 + 8 * slot, lane);
      }
    }
    mbar_arrive(cbar);
    return;
  }

  const int g = lane >> 2, t4 = lane & 3, chi = lane >> 4;
  const int trow = (lane & 7) + 8 * ((lane >> 3) & 1);
  float acc[2][NT][4];
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[c][nt][0] = acc[c][nt][1] = acc[c][nt][2] = acc[c][nt][3] = 0.f;
  for (int st = 0; st < NST; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
    const uint32_t xt = s0 + warp * XU;
    const uint32_t wb = s0 + XBY + warp * NT * TU;
    uint4 lw[NT];
    uint2 cw[NT];
    uint32_t b[NT][8], a[4][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w)
                   : "r"(wb + nt * TU + lane * 16));
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"
                   : "=r"(cw[nt].x), "=r"(cw[nt].y)
                   : "r"(wb + nt * TU + 512 + lane * 8));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      ldsm_x4(trow >= M ? zrow : xt + trow * 128 + (((2 * j + chi) ^ ((warp * M + trow) & 7)) << 4), a[j][0], a[j][1],
              a[j][2], a[j][3]);
    slot_free(empty0 + 8 * slot, lane);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
      decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        mma_bf16(acc[j % 2][nt], a[j][0], a[j][1], a[j][2], a[j][3], b[nt][2 * j], b[nt][2 * j + 1]);
  }
  float accr[2][4] = {};  // router: tile rt (8 rows), k quarter rq; hi, lo
  for (int st = NST; st < NSTT; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
    const uint32_t xt = s0 + warp * XU;
    const uint32_t a0 = s0 + XBY + warp * 2048 + lane * 32;
    uint32_t bh[8], bo[8], a[4][4];
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(bh[0]), "=r"(bh[1]), "=r"(bh[2]), "=r"(bh[3])
                 : "r"(a0));
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(bh[4]), "=r"(bh[5]), "=r"(bh[6]), "=r"(bh[7])
                 : "r"(a0 + 16));
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(bo[0]), "=r"(bo[1]), "=r"(bo[2]), "=r"(bo[3])
                 : "r"(a0 + 1024));
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(bo[4]), "=r"(bo[5]), "=r"(bo[6]), "=r"(bo[7])
                 : "r"(a0 + 1040));
#pragma unroll
    for (int j = 0; j < 4; ++j)
      ldsm_x4(trow >= M ? zrow : xt + trow * 128 + (((2 * j + chi) ^ ((warp * M + trow) & 7)) << 4), a[j][0], a[j][1],
              a[j][2], a[j][3]);
    slot_free(empty0 + 8 * slot, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      mma_bf16(accr[0], a[j][0], a[j][1], a[j][2], a[j][3], bh[2 * j], bh[2 * j + 1]);
      mma_bf16(accr[1], a[j][0], a[j][1], a[j][2], a[j][3], bo[2 * j], bo[2 * j + 1]);
    }
  }
  float* rr = rred + warp * TOKS * 8;
  rr[g * 8 + 2 * t4] = accr[0][0] + accr[1][0];
  rr[g * 8 + 2 * t4 + 1] = accr[0][1] + accr[1][1];
  rr[(g + 8) * 8 + 2 * t4] = accr[0][2] + accr[1][2];
  rr[(g + 8) * 8 + 2 * t4 + 1] = accr[0][3] + accr[1][3];
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  mbar_wait(cbar, 0);  // the escape warps are done with the ring
  named_bar(1, NC);
  if (tid < TOKS * 8 && (tid >> 3) < M) {  // part[rt][rq][token][row], as pr32's
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) v += rred[w * TOKS * 8 + tid];
    part[((size_t)rt * 4 + rq) * 32 * 8 + tid] = v;
  }
  float* red = reinterpret_cast<float*>(gbase);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int row = nt * 8 + 2 * t4;
    float* r0 = red + (warp * TOKS + g) * RP + row;
    float vv[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) vv[e] = acc[0][nt][e] + acc[1][nt][e];
    *reinterpret_cast<float2*>(r0) = make_float2(vv[0], vv[1]);
    *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(vv[2], vv[3]);
  }
  named_bar(1, NC);
  for (int idx = tid; idx < (R / 4) * M; idx += NC) {
    const int tt = idx / (R / 4), row = (idx - tt * (R / 4)) * 4;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < NESC; ++c) {
      s.x += corr[c * CSZ + tt * CP + row];
      s.y += corr[c * CSZ + tt * CP + row + 1];
      s.z += corr[c * CSZ + tt * CP + row + 2];
      s.w += corr[c * CSZ + tt * CP + row + 3];
    }
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      s.x += p.x;
      s.y += p.y;
      s.z += p.z;
      s.w += p.w;
    }
    __nv_bfloat162 lo = __floats2bfloat162_rn(s.x, s.y), hi = __floats2bfloat162_rn(s.z, s.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(out + (size_t)tt * 4096 + cta * R + row) = pk;
  }
}

void pooler_c12_gemv_routerhilo_launch(at::Tensor Ws, at::Tensor ptab, int64_t pmax, int64_t base4, at::Tensor Wr,
                                       at::Tensor x, at::Tensor out, at::Tensor part, int64_t pdl) {
  using namespace pooler_c12_gemv_routerhilo;
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 9 && M <= 16 && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.numel() == M * 8192 &&
                  Wr.numel() == 256 * 8192 * 4 && out.numel() == M * 4096 && part.numel() == 32 * 4 * 32 * 8 &&
                  pdl >= 0 && pdl <= NSTAGE,
              "pr16: 9 <= m <= 16, x bf16 [m, 8192]");
  auto kern = pooler_c12_gemv_routerhilo_kernel;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * CSZ * 4 + (size_t)pmax * 8 + 128;
  static bool attr_done = false;
  if (!attr_done) {
    pool_opt_in(kern);
    attr_done = true;
  }
  CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, 8192, (uint32_t)M, 8);
  PoolLaunch pl(NW + 1 + NESC, smem, pdl);
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &pl.lc, kern, xm, reinterpret_cast<const uint8_t*>(Ws.data_ptr()), reinterpret_cast<const int2*>(ptab.data_ptr()),
      (int)pmax, (uint32_t)base4, M, reinterpret_cast<const uint8_t*>(Wr.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), part.data_ptr<float>(), (int)pdl));
}
"""
PR16_PDL_N = 2  # pooler weight stages issued before griddepcontrol.wait
_PR16 = None


def _pr16():
    """pr16's extension."""
    global _PR16
    if _PR16 is None:
        _PR16 = _fused_ext(
            "decode_pooler_c12_gemv_routerhilo",
            PR16_CPP_SRC,
            POOL_CUDA_SRC + PR16_CUDA_SRC,
            ["pooler_c12_gemv_routerhilo_launch"],
        )
    return _PR16


def pr16_run(h, st, pdl):
    """pooled [T, 4096] BF16 for h BF16 [T, 8192], 9 <= T <= 16; router quarter partials -> st["pr_part"]."""
    ci, stream, tab, pmax, b4, n_rows = st["bfp"]["sk2"]["pooler"]
    pooled = torch.empty((h.shape[0], 4096), dtype=torch.bfloat16, device=h.device)
    _pr16().pooler_c12_gemv_routerhilo_launch(
        stream, tab, pmax, b4, st["bfp"]["sk2"]["router"][1], h, pooled, st["pr_part"], PR16_PDL_N if pdl else 0
    )
    return pooled


def pr16_selftest(weights, st):
    """pr16 at 9 and 16 tokens against FP64: pooled (BF16) < 5e-3 relative, logits (quarters added in route_q's order)
    < 2e-5; a mismatch raises."""
    g = torch.Generator(device=st["qkv"].device)
    g.manual_seed(4322)
    for m in (9, 16):
        x = torch.randn(m, HIDDEN, device=st["qkv"].device, generator=g).to(torch.bfloat16)
        pooled = pr16_run(x, st, False)
        q = st["pr_part"].view(ROUTER_PART_SHAPE)[:, :, :m]
        logits = (((q[:, 0] + q[:, 1]) + q[:, 2]) + q[:, 3]).permute(1, 0, 2).reshape(m, N_EXPERTS)
        for name, out, w, tol in (
            ("pooled", pooled, weights["pooler"], 5e-3),
            ("logits", logits, weights["router"], 2e-5),
        ):
            ref = x.double() @ w.double().T
            err = ((out.double() - ref).norm() / ref.norm()).item()
            if not err < tol:
                raise RuntimeError(f"pr16 m={m}: {name} relative error {err:.3g}")


# poolr32: pooler_c12_gemv_routerhilo_2tile, 17-32 tokens; a router tile rides every pooler stage, the routing kernel
# adds its k-class partials.
POOLR32_CPP_SRC = """#include <torch/extension.h>
void pooler_c12_gemv_routerhilo_2tile_setup();
void pooler_c12_gemv_routerhilo_2tile_launch(torch::Tensor Ws, torch::Tensor ptab, int64_t pmax, int64_t base4,
                                             torch::Tensor x, torch::Tensor out, torch::Tensor part, int64_t pdl);
"""
POOLR32_CUDA_SRC = r"""
// poolr32 (17 <= m <= 32): pooler [m, 4096] BF16 (lossless 12-bit) + FP32 router logits as 4 k-class partials
// (BF16 hi + lo weights). Specialization of proj_c12_gemv.cu's proj_c12_gemv_kernel<2, 32, 2, 2, 4, 1, 5, ...>
// (vjeux/okc-2026, Apache-2.0; Nathen Fernandes's v18, MIT): the pooler part as sk2's (4 k-warps instead of 2); the
// router rows riding its stages are new.
#define POOLR32_WAIT(bar, par) mbar_wait_sleep((bar), (par))
namespace pooler_c12_gemv_routerhilo_2tile {
constexpr int NWR = 2, WSK = 4, NW = NWR * WSK, NC = NW * 32;  // consumer warps: 2 row halves x 4 64-k units
constexpr int NT = 2, UPS = WSK;                               // 2 n8 tiles per warp, 4 units a stage
constexpr int R = NWR * NT * 8, TU = 768;                      // 32 pooler rows per CTA; 12-bit tile-unit bytes
constexpr int WBY = NW * NT * TU;                              // a stage's pooler weights (12 KB)
constexpr int RBY = 2048;  // its router weights: one 8 x 64 tile-unit, hi | lo (2 KB)
constexpr int WBYT = WBY + RBY, XBY = UPS * 32 * 128, SST = XBY + WBYT;  // x [4 units][32 rows][128 B] first
constexpr int NSTAGE = 5, NESC = 4, NST = 8192 / (UPS * 64);
constexpr int TOKS = 32, RP = R + 8, CP = R + 1, CSZ = (TOKS * CP + 3) & ~3;
static_assert(SST % 1024 == 0, "poolr32: stages stay 1024-aligned (128B-swizzled x tiles)");
}  // namespace pooler_c12_gemv_routerhilo_2tile

// CTA c: pooler rows 32 c .. 32 c + 31; router tile c / 4 on k class c % 4, stage s carrying its unit (c + s) % 4.
// The tile's 4 CTAs store disjoint partials that the routing kernel adds in a fixed order (no cross-CTA wait).
template <bool PK>
__global__ void __launch_bounds__((pooler_c12_gemv_routerhilo_2tile::NW + 1 + pooler_c12_gemv_routerhilo_2tile::NESC) *
                                      32,
                                  1)
    pooler_c12_gemv_routerhilo_2tile_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
                                            const int2* __restrict__ ptab, int pmax, uint32_t base4, int M,
                                            __nv_bfloat16* __restrict__ out, float* __restrict__ part, int pdl) {
  using namespace pooler_c12_gemv_routerhilo_2tile;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ float rred[WSK * 32 * 8];  // router: [k-warp][token][row]
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8;
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  int2* ptab_s = reinterpret_cast<int2*>(corr + NESC * CSZ);
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const int Mb = PK ? M : 32;  // PK: M x rows per unit; else 32, with compile-time addressing
  const uint32_t XU = (uint32_t)Mb * 128u, XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x;
  const uint8_t* wsrc = Ws + (size_t)cta * WBYT;  // [stage][cta][pooler | router]
  const size_t wstride = (size_t)gridDim.x * WBYT;
  const int P = pdl > 0 ? min(pdl, NSTAGE) : 1;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
    for (int i = 0; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, XBYr + WBYT);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)st * wstride, WBYT, full0 + 8 * st);
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, st * UPS);
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(pbar, pmax * 8);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    for (int i = 0; i < NSTAGE; ++i) {
      if (i >= P) mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW + 1);  // the consumer warps + the stage's escape warp
    }
    mbar_init(cbar, 32 * NESC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");  // every thread: x and the outputs are ours

  if (warp == NW) {
    if (lane == 0) {
      for (int st = P; st < NST; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) POOLR32_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, XBYr + WBYT);
        bulk_g2s(s0 + XBY, wsrc + (size_t)st * wstride, WBYT, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, st * UPS);
      }
    }
    return;
  }
  if (warp > NW) {
    const int ew = warp - (NW + 1);  // owns stages st % NESC == ew; lane t owns token t
    float* cr = corr + ew * CSZ;
    for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    mbar_wait_sleep(pbar, 0);
    const int cnt = ptab_s[0].x;
    int pe = 1;
    for (int st = 0; st < NST; ++st) {
      const int slot = st % NSTAGE;
      const int kbeg = st * UPS * 64, kend = kbeg + UPS * 64;
      if ((st % NESC) != ew) {
        while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
      } else {
        if (st >= NSTAGE) POOLR32_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);  // then the full parity is unique
        POOLR32_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
          }
          ++pe;
        }
        slot_free(empty0 + 8 * slot, lane);
      }
    }
    mbar_arrive(cbar);
    return;
  }

  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3, q = lane >> 3, chi = q >> 1;
  int trow[2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) trow[mt] = mt * 16 + (lane & 7) + 8 * (q & 1);
  float acc[2][NT][4];  // pooler [token half][tile]
  float racc[2][4];     // router [hi | lo], token half wr, over the stages whose router unit is wk
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
    racc[mt][0] = racc[mt][1] = racc[mt][2] = racc[mt][3] = 0.f;
  }

  for (int st = 0; st < NST; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
    const uint32_t xt = s0 + wk * XU;
    const uint32_t wb = s0 + XBY + warp * NT * TU;
    uint4 lw[NT];
    uint2 cw[NT];
    uint32_t b[NT][8];
    uint32_t bh[8], bo[8];
    const bool rtr = ((cta + st) & 3) == wk;  // this stage's router unit is this warp's
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w)
                   : "r"(wb + nt * TU + lane * 16));
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"
                   : "=r"(cw[nt].x), "=r"(cw[nt].y)
                   : "r"(wb + nt * TU + 512 + lane * 8));
    }
    if (rtr) {
      const uint32_t rb = s0 + XBY + WBY + lane * 32;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(bh[0]), "=r"(bh[1]), "=r"(bh[2]), "=r"(bh[3])
                   : "r"(rb));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(bh[4]), "=r"(bh[5]), "=r"(bh[6]), "=r"(bh[7])
                   : "r"(rb + 16));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(bo[0]), "=r"(bo[1]), "=r"(bo[2]), "=r"(bo[3])
                   : "r"(rb + 1024));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(bo[4]), "=r"(bo[5]), "=r"(bo[6]), "=r"(bo[7])
                   : "r"(rb + 1040));
    }
    uint32_t a[4][2][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        ldsm_x4(
            (PK && trow[mt] >= M) ? zrow : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((wk * Mb + trow[mt]) & 7)) << 4),
            a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
    slot_free(empty0 + 8 * slot, lane);  // the stage is in registers: free the slot before decode and MMA
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
      decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          mma_bf16(acc[mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
    if (rtr) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t ar[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) ar[i] = wr ? a[j][1][i] : a[j][0][i];
        mma_bf16(racc[0], ar[0], ar[1], ar[2], ar[3], bh[2 * j], bh[2 * j + 1]);
        mma_bf16(racc[1], ar[0], ar[1], ar[2], ar[3], bo[2 * j], bo[2 * j + 1]);
      }
    }
  }
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  {
    float* rp = rred + (wk * 32 + wr * 16 + g) * 8 + 2 * t4;
    rp[0] = racc[0][0] + racc[1][0];
    rp[1] = racc[0][1] + racc[1][1];
    rp[64] = racc[0][2] + racc[1][2];
    rp[65] = racc[0][3] + racc[1][3];
  }
  mbar_wait(cbar, 0);  // the escape warps read the ring's x tiles until they are done
  named_bar(1, NC);
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      float* r0 = red + (wk * TOKS + mt * 16 + g) * RP + row;
      *reinterpret_cast<float2*>(r0) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
    }
  named_bar(1, NC);
  if (tid < 8 * M)  // part[tile][k class][token][row] (route_q's layout); k-warps summed in order
    part[(size_t)cta * 256 + tid] = ((rred[tid] + rred[256 + tid]) + rred[512 + tid]) + rred[768 + tid];
  for (int idx = tid; idx < (R / 4) * M; idx += NC) {
    const int tt = idx / (R / 4), row = (idx - tt * (R / 4)) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < NESC; ++c) {
      v.x += corr[c * CSZ + tt * CP + row];
      v.y += corr[c * CSZ + tt * CP + row + 1];
      v.z += corr[c * CSZ + tt * CP + row + 2];
      v.w += corr[c * CSZ + tt * CP + row + 3];
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x;
      v.y += p.y;
      v.z += p.z;
      v.w += p.w;
    }
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(out + (size_t)tt * 4096 + cta * R + row) = pk;
  }
}

static size_t poolr32_smem(int64_t pmax) {
  using namespace pooler_c12_gemv_routerhilo_2tile;
  return 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * CSZ * 4 + (size_t)pmax * 8 + 128;
}

void pooler_c12_gemv_routerhilo_2tile_setup() {
  pool_opt_in(pooler_c12_gemv_routerhilo_2tile_kernel<false>);
  pool_opt_in(pooler_c12_gemv_routerhilo_2tile_kernel<true>);
}

void pooler_c12_gemv_routerhilo_2tile_launch(at::Tensor Ws, at::Tensor ptab, int64_t pmax, int64_t base4, at::Tensor x,
                                             at::Tensor out, at::Tensor part, int64_t pdl) {
  using namespace pooler_c12_gemv_routerhilo_2tile;
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 17 && M <= 32 && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.numel() == M * 8192 &&
                  out.numel() == M * 4096 && part.scalar_type() == at::kFloat && part.numel() == 128 * 32 * 8 &&
                  Ws.numel() == (int64_t)NST * 128 * WBYT && pdl >= 0,
              "poolr32: 17 <= m <= 32, x [m, 8192] BF16");
  const bool pk = M < 32;
  CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, 8192, pk ? (uint32_t)M : 32u, UPS);
  PoolLaunch pl(NW + 1 + NESC, poolr32_smem(pmax), pdl);
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &pl.lc, pk ? pooler_c12_gemv_routerhilo_2tile_kernel<true> : pooler_c12_gemv_routerhilo_2tile_kernel<false>, xm,
      reinterpret_cast<const uint8_t*>(Ws.data_ptr()), reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax,
      (uint32_t)base4, M, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), part.data_ptr<float>(), (int)pdl));
}
"""
_POOLR32 = None


def _poolr32():
    """poolr32's extension."""
    global _POOLR32
    if _POOLR32 is None:
        src = POOL_CUDA_SRC + POOLR32_CUDA_SRC
        _POOLR32 = _fused_ext(
            "decode_pooler_c12_gemv_routerhilo_2tile",
            POOLR32_CPP_SRC,
            src,
            ["pooler_c12_gemv_routerhilo_2tile_setup", "pooler_c12_gemv_routerhilo_2tile_launch"],
        )
    return _POOLR32


def poolr32_pack(weights, bfp):
    """The pooler32_r144 stream [32 stages][128 CTAs][12288 B] with CTA c's router tile-unit appended per stage: tile
    c / 4 (8 rows), unit 4 s + (c + s) % 4 of stage s, hi then lo, in sk2's B-fragment order (bfp_sk2_tileunits). hi +
    lo is the sk2 router's split of the FP32 router weight; the rest is a permutation."""
    _, stream, tab, pmax, b4, _ = bfp["sk2"]["pooler32_r144"]
    w = weights["router"].float()
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    dev = w.device
    c = torch.arange(128, device=dev).view(1, -1)
    s = torch.arange(32, device=dev).view(-1, 1)
    tile, unit = (c // 4).expand(32, 128), 4 * s + (c + s) % 4  # [stage][CTA]
    rtr = torch.stack([bfp_sk2_tileunits(v)[tile, unit] for v in (hi, lo)], dim=2)  # [32][128][hi | lo][32][16]
    ws = torch.cat([stream.view(32, 128, 12288), rtr.contiguous().view(torch.uint8).reshape(32, 128, 2048)], dim=-1)
    return {"ws": ws.contiguous(), "tab": tab, "pmax": pmax, "base4": b4}


def poolr32_run(h, st, pdl):
    """pooled [T, 4096] BF16 for h BF16 [T, 8192], 17 <= T <= 32; router k-class partials -> st["pr_part"]."""
    p = st["poolr32"]
    pooled = torch.empty((h.shape[0], D_EXPERT), dtype=torch.bfloat16, device=h.device)
    _poolr32().pooler_c12_gemv_routerhilo_2tile_launch(
        p["ws"], p["tab"], p["pmax"], p["base4"], h, pooled, st["pr_part"], BFP_PDL_N if pdl else 0
    )
    return pooled


def poolr32_selftest(weights, st):
    """poolr32 at 17 and 32 tokens against FP64: pooled (BF16) < 5e-3 relative, logits (partials added in route_q's
    order) < 2e-5; a mismatch raises."""
    g = torch.Generator(device=st["qkv"].device)
    g.manual_seed(4321)
    for T in (17, 32):
        x = torch.randn(T, HIDDEN, device=st["qkv"].device, generator=g).to(torch.bfloat16)
        pooled = poolr32_run(x, st, False)
        q = st["pr_part"].view(ROUTER_PART_SHAPE)[:, :, :T]
        logits = (((q[:, 0] + q[:, 1]) + q[:, 2]) + q[:, 3]).permute(1, 0, 2).reshape(T, N_EXPERTS)
        for name, out, w, tol in (
            ("pooled", pooled, weights["pooler"], 5e-3),
            ("logits", logits, weights["router"], 2e-5),
        ):
            ref = x.double() @ w.double().T
            err = ((out.double() - ref).norm() / ref.norm()).item()
            if not err < tol:
                raise RuntimeError(f"poolr32 T={T}: {name} relative error {err:.3g}")


def poolr32_prepare(weights, st):
    """poolr32's stream (the pooler32_r144 sk2 stream, which it replaces) and self-test."""
    _poolr32().pooler_c12_gemv_routerhilo_2tile_setup()
    st["poolr32"] = poolr32_pack(weights, st["bfp"])
    poolr32_selftest(weights, st)
    del st["bfp"]["sk2"]["pooler32_r144"]


# ltf: pooler_bf16_gemm_routerhilo, 256 tokens, one pinned cuBLASLt plan (FP32 out, router as BF16 hi + lo rows);
# bitwise torch.mm's outputs (same per-element k order).
LTF_CPP_SRC = r"""
// m = 256 pooler + router: out FP32 = x @ W.T by one cuBLASLt plan restored from a fixed algo config.
// Follows the lt256 module's plan (derived from Nathen Fernandes's v18 submission, MIT License,
// Copyright (c) Nathen Fernandes) with an FP32 output.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <array>
#include <memory>
#include <vector>

#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)

namespace ltf {
using Config = std::array<int64_t, 9>;

// Fields 0-8: algo id, tile, split-K, reduction, swizzle, custom option, stages, inner, cluster shape (7, 8: 16-bit).
Config config_of(const cublasLtMatmulAlgo_t& a) {
  Config c{};
  for (int i = 0; i < 9; ++i) {
    size_t written = 0;
    if (i >= 7) {
      uint16_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &value, sizeof(value),
                                           &written);
      c[i] = value;
    } else {
      uint32_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &value, sizeof(value),
                                           &written);
      c[i] = value;
    }
  }
  return c;
}

bool set_config(cublasLtMatmulAlgo_t& a, int attr, int64_t value) {
  if (attr >= 7) {
    uint16_t v = value;
    return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) ==
           CUBLAS_STATUS_SUCCESS;
  }
  uint32_t v = value;
  return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) ==
         CUBLAS_STATUS_SUCCESS;
}

struct Ctx {
  cublasLtHandle_t handle = nullptr;
  torch::Tensor workspace;
  explicit Ctx(torch::Tensor ws) : workspace(ws) {
    c10::cuda::CUDAGuard guard(ws.device());
    LT_OK(cublasLtCreate(&handle));
  }
  ~Ctx() {
    if (handle) cublasLtDestroy(handle);
  }
};

// out [m, n] = x [m, k] @ W.T, W [n, k] as stored: column-major descriptors (W as A^T), FP32 compute, no fast accum.
struct Plan {
  std::shared_ptr<Ctx> ctx;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, d_layout = nullptr;
  torch::Tensor weight;
  int m, n, k;
  cublasLtMatmulAlgo_t algo{};
  size_t ws = 0;

  Plan(std::shared_ptr<Ctx> c, torch::Tensor w, int rows, int cols, int inner)
      : ctx(c), weight(w), m(rows), n(cols), k(inner) {
    c10::cuda::CUDAGuard guard(w.device());
    LT_OK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    int8_t fast = 0;
    LT_OK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    LT_OK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    LT_OK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, k, n, k));
    LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));
    LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_32F, n, m, n));
    cublasLtEpilogue_t e = CUBLASLT_EPILOGUE_DEFAULT;
    LT_OK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
  }
  ~Plan() {
    if (op) cublasLtMatmulDescDestroy(op);
    if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
    if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
    if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
  }

  // accepted only without split-K, with FP32 accumulation, no TF32, and validated within the workspace
  bool restore(std::vector<int64_t> values) {
    TORCH_CHECK(values.size() == 9, "expected nine cuBLASLt configuration fields");
    cublasLtMatmulAlgo_t a{};
    if (cublasLtMatmulAlgoInit(ctx->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F,
                               CUDA_R_32F, values[0], &a) != CUBLAS_STATUS_SUCCESS)
      return false;
    for (int i = 1; i < 9; ++i)
      if (!set_config(a, i, values[i]) && values[i] != 0) return false;
    Config c = config_of(a);
    if (c[2] != 1 || c[3] != CUBLASLT_REDUCTION_SCHEME_NONE) return false;
    uint64_t flags = 0;
    size_t written = 0;
    if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags),
                                          &written) != CUBLAS_STATUS_SUCCESS)
      return false;
    if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
      return false;
    if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) return false;
    cublasLtMatmulHeuristicResult_t result{};
    if (cublasLtMatmulAlgoCheck(ctx->handle, op, a_layout, b_layout, d_layout, d_layout, &a, &result) !=
        CUBLAS_STATUS_SUCCESS)
      return false;
    if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > size_t(ctx->workspace.numel())) return false;
    algo = a;
    ws = result.workspaceSize;
    return true;
  }

  std::vector<int64_t> config() const {
    Config c = config_of(algo);
    return std::vector<int64_t>(c.begin(), c.end());
  }

  int run(torch::Tensor x, torch::Tensor out) {
    const float alpha = 1.0f, beta = 0.0f;
    return int(cublasLtMatmul(ctx->handle, op, &alpha, weight.data_ptr(), a_layout, x.data_ptr(), b_layout, &beta,
                              out.data_ptr(), d_layout, out.data_ptr(), d_layout, &algo, ctx->workspace.data_ptr(), ws,
                              at::cuda::getCurrentCUDAStream(x.get_device())));
  }
};
}  // namespace ltf
using namespace ltf;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("version", []() { return cublasLtGetVersion(); });
  pybind11::class_<Ctx, std::shared_ptr<Ctx>>(m, "Ctx", pybind11::module_local()).def(pybind11::init<torch::Tensor>());
  pybind11::class_<Plan, std::shared_ptr<Plan>>(m, "Plan", pybind11::module_local())
      .def(pybind11::init<std::shared_ptr<Ctx>, torch::Tensor, int, int, int>())
      .def("restore", &Plan::restore)
      .def("config", &Plan::config)
      .def("run", &Plan::run);
}
"""
LTF_M = 256
LTF_CONFIG = [66, 125, 1, 0, 0, 4, 35, 0, 2]  # algo 66, tile 125, no split-K, custom option 4, stages 35, cluster 2
LTF_WORKSPACE_BYTES = 32 << 20
LTF_CUBLASLT_VERSION = 130101
_LTF = None


def _ltf_ext():
    """ltf's host-only extension."""
    global _LTF
    if _LTF is None:
        _LTF = load_inline(
            name="decode_pooler_bf16_gemm_routerhilo",
            cpp_sources=LTF_CPP_SRC,
            extra_cflags=["-O3", "-std=c++20", "-fno-gnu-unique"],
            extra_ldflags=["-l:libcublasLt.so.13"],
            with_cuda=True,
            with_pytorch_error_handling=False,
            verbose=False,
        )
    return _LTF


def ltf_prepare(st):
    """The 256-token plan on st["pr"] (pooler | router hi | router lo rows, as stored): the pinned cuBLASLt version,
    cuBLASLt's own check of the configuration, and its output bitwise equal to cuBLAS's on a random input."""
    w = st["pr"]
    dev = w.device
    ext = _ltf_ext()
    with torch.cuda.device(dev):
        if ext.version() != LTF_CUBLASLT_VERSION:
            raise RuntimeError(f"ltf: cuBLASLt version {ext.version()} != {LTF_CUBLASLT_VERSION}")
        ctx = ext.Ctx(torch.empty(LTF_WORKSPACE_BYTES, dtype=torch.uint8, device=dev))
        n, k = w.shape
        plan = ext.Plan(ctx, w, LTF_M, n, k)
        if not plan.restore(LTF_CONFIG) or plan.config() != LTF_CONFIG:
            raise RuntimeError(f"ltf: cuBLASLt algo {LTF_CONFIG} for the pooler + router could not be restored")
        lt = {"plan": plan, "ctx": ctx, "n": n, "k": k}
        x = torch.randn((LTF_M, k), device=dev).to(torch.bfloat16)
        if not torch.equal(ltf_run(x, lt), torch.mm(x, w.t(), out_dtype=torch.float32)):
            raise RuntimeError("ltf: the pinned plan's output differs from cuBLAS's")
        torch.cuda.synchronize(dev)
    st["ltf"] = lt


def ltf_run(x, lt):
    """x bf16 [256, k] -> the FP32 [256, n] pooler + router outputs."""
    if x.shape != (LTF_M, lt["k"]) or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 256:
        raise RuntimeError("ltf: needs x as contiguous bf16 [256, k], 256-byte aligned")
    out = torch.empty((LTF_M, lt["n"]), dtype=torch.float32, device=x.device)
    rc = lt["plan"].run(x, out)
    if rc:
        raise RuntimeError(f"ltf: cuBLASLt launch failed: status {rc}")
    return out


def bfp_router32_stream(w):
    """The FP32 router weight [256, 8192] as the fused kernel's stage-major stream [16 stages of 512 k][32 tiles of 8
    rows][8 rows][512 k]: a permutation of the original values (no rounding)."""
    return w.float().reshape(32, 8, 16, 512).permute(2, 0, 1, 3).contiguous()


bfp_SK2_PDL = 0  # decode_layer: set to N > 0 for programmatic dependent launches (N weight stages before the wait)


def bfp_prepare(weights):
    """The sk2 kernels on the five dense matrices: lossless 12-bit streams (router: hi + lo), self-test."""
    dev = weights["qkv_gate"].device
    state = {"dummy": torch.zeros(2, dtype=torch.int32, device=dev)}
    bfp_sk2_prepare(weights, state)
    state["router32"] = bfp_router32_stream(weights["router"])
    bfp__selftest(weights, state)
    torch.cuda.empty_cache()
    return state


def bfp__selftest(weights, state):
    """Each sk2 kernel (bfp_SK2_PICK) once per token bucket on a random input against FP64; a mismatch raises."""
    g = torch.Generator(device=weights["o"].device)
    g.manual_seed(1234)
    for m in (1, 8, 16, 32):
        for layer in ("qkv_gate", "o", "unpooler"):
            w = weights[layer]
            n, k = w.shape
            nn = 1024 if (layer == "unpooler" and m <= 8) else n
            x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
            ref = (x.double() @ w[:nn].double().T).to(torch.bfloat16).double()
            out = bfp__run_sk2(x, layer, m, nn, k, state).double()
            err = ((out - ref).norm() / ref.norm()).item()
            if not err < 5e-3:
                raise RuntimeError(f"bf16 projection {layer} m={m}: relative error {err:.3g}")


def _bfp_prepare(weights, st):
    """The sk2 prepare on the five dense matrices (lossless 12-bit packing, sk2 streams, self-test)."""
    w5 = {k: weights[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
    st["bfp"] = bfp_prepare(w5)
    missing = {c[0] for c in bfp_SK2_CONFIGS} - set(st["bfp"]["sk2"])
    if missing:
        raise RuntimeError(f"bf16 projections: no sk2 stream for {sorted(missing)} (weights not 12-bit packable)")


def c11p_prepare(weights, st):
    """The pooler's c11 pack (proved exact) with the FP32 router stream and the router's partial buffers, verified on
    the GPU with both ring depths: st["c11p"] (one token)."""
    w = weights["pooler"]
    with torch.cuda.device(w.device):
        c = c11p_pack(w)
        c["router32"] = st["bfp"]["router32"]
        c["part"] = torch.zeros(ROUTER_PART_NUMEL, dtype=torch.float32, device=w.device)
        c["cnt"] = torch.zeros(32, dtype=torch.int32, device=w.device)
        for sliding in C11P_STAGES:
            c11p_verify(c, weights, sliding)
        torch.cuda.synchronize(w.device)
    st["c11p"] = c


def c11v_prepare(weights, st):
    """c11v's checks on c11p's pack."""
    with torch.cuda.device(weights["pooler"].device):
        c11v_verify(st["c11p"], weights, st)
        torch.cuda.synchronize()


BFP_PDL_N = 2  # the sk2 / fused kernels: weight stages issued before griddepcontrol.wait (0 = off)
SK2_EARLY = 256  # an sk2 launch's PDL flag: launch_dependents at kernel entry (bfp_SK2_EARLY's configs)


def _bfp_pdl(T, n=None):
    """Their launchers read bfp_SK2_PDL at every launch: same T rule as the glue; n: this launch's weight stages before
    the wait (default BFP_PDL_N)."""
    global bfp_SK2_PDL
    bfp_SK2_PDL = (n or BFP_PDL_N) if _pdl(T) else 0


def _bfp_gemm(st, layer, x, m, n, k, early=False):
    """The sk2 kernel for one projection, m <= 32. early: the next kernel launches at this one's entry."""
    _bfp_pdl(m, BFP_PDL_N | SK2_EARLY if early else None)
    return bfp__run_sk2(x, layer, m, n, k, st["bfp"])


# ====================================================================================================================
# glue: Glue (glue.cu): the residual boundaries o_bf16_addnorm_* / unpooler_bf16_addnorm_* (sliced at T <= 8, cluster at
# 9-32, bulk above) and the routing with the pre-expert norm (router_fp32_topk).
# ====================================================================================================================

GLUE_CPP_SRC = r"""
void o_bf16_addnorm_cluster_bulk_launch(torch::Tensor a, torch::Tensor stream, torch::Tensor gate, torch::Tensor g_pre,
                                        torch::Tensor s1, torch::Tensor h, bool pdl);
void o_bf16_addnorm_sliced_launch(torch::Tensor a, torch::Tensor stream, torch::Tensor gate, torch::Tensor g_pre,
                                  torch::Tensor gate2, torch::Tensor c, torch::Tensor tail, torch::Tensor h,
                                  torch::Tensor hr, bool pdl);
void unpooler_bf16_addnorm_sliced_launch(torch::Tensor f, torch::Tensor c, torch::Tensor tail, torch::Tensor gate,
                                         torch::Tensor g_post, torch::Tensor g_next, torch::Tensor s2, torch::Tensor h,
                                         bool pdl);
void unpooler_bf16_addnorm_sliced_pdl_launch(torch::Tensor f, torch::Tensor c, torch::Tensor tail, torch::Tensor gate,
                                             torch::Tensor g_post, torch::Tensor g_next, torch::Tensor s2,
                                             torch::Tensor h);
void router_fp32_topk_partials_launch(torch::Tensor pooled, torch::Tensor part, torch::Tensor bias, torch::Tensor g_pre,
                                      torch::Tensor local_start, torch::Tensor ids, torch::Tensor wts,
                                      torch::Tensor lids, torch::Tensor x, bool pdl);
void router_fp32_topk_logits_launch(torch::Tensor pooled, torch::Tensor logits, torch::Tensor bias, torch::Tensor g_pre,
                                    torch::Tensor local_start, torch::Tensor ids, torch::Tensor wts, torch::Tensor lids,
                                    torch::Tensor x, bool pdl);
void router_fp32_topk_cat_launch(torch::Tensor p, torch::Tensor bias, torch::Tensor g_pre, torch::Tensor local_start,
                                 torch::Tensor ids, torch::Tensor wts, torch::Tensor lids, torch::Tensor x, bool pdl);
void unpooler_bf16_addnorm_cluster_bulk_launch(torch::Tensor f, torch::Tensor s1, torch::Tensor gate,
                                               torch::Tensor g_post, torch::Tensor g_next, torch::Tensor s2,
                                               torch::Tensor h, bool pdl);
"""


GLUE_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace {
constexpr int H = 8192;
constexpr int DE = 4096;
constexpr int NE = 256;
constexpr int CLUSTER_MAX_T = 32;  // cluster boundaries up to here, bulk boundaries above
constexpr int B1_NC8_MAX_T = 16;   // o_bf16_addnorm_cluster_kernel in clusters of 8 up to here, of 4 above
constexpr float ROUTER_MULT = 0.1767766952966369f;  // the model's router logit multiplier, 1 / sqrt(32)
constexpr int NB = 256;
constexpr int NR = 256;

// Producer outputs: coherent loads after the wait, never .nc.
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// as Triton's tl.sigmoid
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }

// reference residual_coefficients
__device__ __forceinline__ void gate_ab(float g, float& a, float& b) {
  const float w = __fdividef(g, 0.3f);  // 0.3: the model's residual temperature
  b = sigm(w);
  a = sqrtf(fmaxf(sigm(-w) * (1.f + b), 1e-3f));  // 1e-3: the model's residual-gate epsilon
}

__device__ __forceinline__ void ld4(const __nv_bfloat16* p, float* v) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  v[0] = a.x;
  v[1] = a.y;
  v[2] = b.x;
  v[3] = b.y;
}
__device__ __forceinline__ void ld4(const float* p, float* v) {
  const float4 u = *reinterpret_cast<const float4*>(p);
  v[0] = u.x;
  v[1] = u.y;
  v[2] = u.z;
  v[3] = u.w;
}
__device__ __forceinline__ void st4(__nv_bfloat16* p, const float* v) {
  __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
  uint2 u;
  u.x = *reinterpret_cast<uint32_t*>(&a);
  u.y = *reinterpret_cast<uint32_t*>(&b);
  *reinterpret_cast<uint2*>(p) = u;
}
__device__ __forceinline__ void st4(float* p, const float* v) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
// s1 between the two cluster / bulk boundaries: FP16 storage, FP32 math
__device__ __forceinline__ void ld4(const __half* p, float* v) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  v[0] = a.x;
  v[1] = a.y;
  v[2] = b.x;
  v[3] = b.y;
}
__device__ __forceinline__ void st4(__half* p, const float* v) {
  __half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
  uint2 u;
  u.x = *reinterpret_cast<uint32_t*>(&a);
  u.y = *reinterpret_cast<uint32_t*>(&b);
  *reinterpret_cast<uint2*>(p) = u;
}

template <int NC, int NT, int W>
struct Cols {
  static constexpr int K = W / (NC * NT * 4);
  static_assert(K * NC * NT * 4 == W, "row split");
  __device__ static int col(int k) { return (int)(blockIdx.x % NC) * (W / NC) + (k * NT + (int)threadIdx.x) * 4; }
};

template <int N>
__device__ __forceinline__ float sumsq(const float* v) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) s += v[i] * v[i];
  return s;
}

// Top 8, lowest index winning ties: each warp's best 8, then 4 threads rank each of the 64.
struct RankTop8 {
  uint2 cand[64];  // (key, expert)
  float cs[64];    // the candidates' unbiased scores
  int oi[8];
  float os[8];
};

__device__ __forceinline__ uint32_t okey(float v) {  // order-preserving float -> uint32 (-0 folded into +0)
  const uint32_t b = __float_as_uint(v + 0.f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ void rank_stage1(RankTop8& s, uint32_t key, float sc) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int r = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const uint32_t kj = __shfl_sync(0xffffffffu, key, j);
    r += (kj > key) || (kj == key && j < lane);
  }
  if (r < 8) {
    s.cand[w * 8 + r] = make_uint2(key, threadIdx.x);
    s.cs[w * 8 + r] = sc;
  }
}

// rotated: the 4 quarters read different banks
__device__ __forceinline__ void rank_stage2(RankTop8& s) {
  const int c = threadIdx.x >> 2, q = threadIdx.x & 3;
  const uint2 me = s.cand[c];
  int r = 0;
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    const uint2 o = s.cand[16 * q + ((d + q) & 15)];
    r += (o.x > me.x) || (o.x == me.x && o.y < me.y);
  }
  r += __shfl_xor_sync(0xffffffffu, r, 1);
  r += __shfl_xor_sync(0xffffffffu, r, 2);
  if (q == 0 && r < 8) {
    s.oi[r] = (int)me.y;
    s.os[r] = s.cs[c];
  }
}

__device__ __forceinline__ void rank_write(const RankTop8& s, int lane, int ls, int* ids, int* lids, float* wts) {
  if (lane < 8) {
    float wsum = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) wsum += s.os[r];
    const int id = s.oi[lane], lid = (id - ls + 256) % 256;
    ids[lane] = id;
    lids[lane] = lid < 32 ? lid : -1;  // -1: another GPU's expert
    wts[lane] = s.os[lane] / (wsum + 1e-15f);
  }
}

// CAT: FP32 rows [pooled | router hi | router lo]. QS: part[e / 8][quarter][token][e % 8], summed in fixed order.
__device__ __forceinline__ float qsum(const float* p, int t, int e) {
  const float* q = p + (e >> 3) * 1024 + t * 8 + (e & 7);
  return ((q[0] + q[256]) + q[512]) + q[768];
}

template <bool CAT, bool QS = false>
__global__ void __launch_bounds__(NR)
    router_fp32_topk_kernel(const void* pin, const float* logits, const float* bias, const __nv_bfloat16* g_pre,
                            const int* local_start, int* ids, float* wts, int* lids, __nv_bfloat16* x_out) {
  static_assert(NR == NE, "router_fp32_topk_kernel: one thread per expert");
  using C = Cols<1, NR, DE>;
  constexpr int E = 4 * C::K;
  __shared__ float red[NR / 32];
  __shared__ RankTop8 rk;
  const int t = blockIdx.x, e = threadIdx.x, lane = threadIdx.x & 31;
  float gp[E];
#pragma unroll
  for (int k = 0; k < C::K; ++k) ld4(g_pre + C::col(k), gp + 4 * k);
#pragma unroll
  for (int i = 0; i < E; ++i) gp[i] += 1.f;
  const float b_e = bias[e];
  const int ls = *local_start;  // an input of the call, not the producer's
  pdl_launch();
  pdl_wait();
  const float* prow = reinterpret_cast<const float*>(pin) + (size_t)t * (DE + 2 * NE);
  float pv[E];
#pragma unroll
  for (int k = 0; k < C::K; ++k) {
    if constexpr (CAT)
      ld4(prow + C::col(k), pv + 4 * k);
    else
      ld4(reinterpret_cast<const __nv_bfloat16*>(pin) + (size_t)t * DE + C::col(k), pv + 4 * k);
  }
  if constexpr (CAT) {
#pragma unroll
    for (int i = 0; i < E; ++i) pv[i] = bf16r(pv[i]);
  }
  const float sc = sigm((CAT  ? prow[DE + e] + prow[DE + NE + e]
                         : QS ? qsum(logits, t, e)
                              : logits[(size_t)t * NE + e]) *
                        ROUTER_MULT);
  rank_stage1(rk, okey(sc + b_e), sc);
  float v = sumsq<E>(pv);
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  rank_stage2(rk);
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < NR / 32; ++w) tot += red[w];
  const float rn = rsqrtf(tot / DE + 1e-5f);
#pragma unroll
  for (int i = 0; i < E; ++i) pv[i] *= rn * gp[i];
#pragma unroll
  for (int k = 0; k < C::K; ++k) st4(x_out + (size_t)t * DE + C::col(k), pv + 4 * k);
  __syncthreads();
  if (threadIdx.x < 32) rank_write(rk, lane, ls, ids + t * 8, lids + t * 8, wts + t * 8);
}

template <int NC, typename... K, typename... A>
void launch(void (*kern)(K...), int tokens, int block, bool pdl, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(tokens * NC);
  cfg.blockDim = dim3(block);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = NC;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = NC > 1 ? 2 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, args...));
}

void check(const torch::Tensor& t, at::ScalarType dt, int64_t numel, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt && t.numel() == numel, "glue: bad ", what);
}

const __nv_bfloat16* bf(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr()); }
__nv_bfloat16* bfw(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr()); }
__half* hw(torch::Tensor& t) { return reinterpret_cast<__half*>(t.data_ptr()); }

__device__ __forceinline__ uint32_t sm32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// Stops NVVM sinking v's math past griddepcontrol.wait.
__device__ __forceinline__ void pin(float& v) { asm volatile("" : "+f"(v)); }

// Phase 0 completes when `bytes` land; the fence publishes the init cluster-wide.
__device__ __forceinline__ void inbox_bar_init(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sm32(bar)) : "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sm32(bar)), "r"(bytes) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// Fixed order (lanes, warps, ranks). Each CTA st.asyncs partials to every rank's inbox, then waits on its own bar:
// no CTA exits before its inbox is full.
template <int NC, int NT, int N>
__device__ __forceinline__ void cluster_sums(float (&v)[N], float (*red)[N], float (*inbox)[N], uint64_t* bar) {
  static_assert(NC * N <= NT, "cluster_sums: one pushing thread per (rank, sum)");
#pragma unroll
  for (int n = 0; n < N; ++n) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v[n] += __shfl_xor_sync(0xffffffffu, v[n], o);
  }
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int n = 0; n < N; ++n) red[threadIdx.x >> 5][n] = v[n];
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  if (threadIdx.x < NC * N) {
    const int r = threadIdx.x / N, n = threadIdx.x % N;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NT / 32; ++w) s += red[w][n];
    uint32_t me, dst, rb;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(me));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sm32(&inbox[me][n])), "r"(r));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(sm32(bar)), "r"(r));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(dst),
                 "r"(__float_as_uint(s)), "r"(rb)
                 : "memory");
  }
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(ok)
                 : "r"(sm32(bar))
                 : "memory");
#pragma unroll
  for (int n = 0; n < N; ++n) {
    float s = 0.f;
#pragma unroll
    for (int r = 0; r < NC; ++r) s += inbox[r][n];
    v[n] = s;
  }
}

template <int NT, int N>
__device__ __forceinline__ void cta_sums(float (&v)[N], float (*red)[NT / 32]) {
#pragma unroll
  for (int n = 0; n < N; ++n) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v[n] += __shfl_xor_sync(0xffffffffu, v[n], o);
  }
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int n = 0; n < N; ++n) red[n][threadIdx.x >> 5] = v[n];
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < N; ++n) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NT / 32; ++w) s += red[n][w];
    v[n] = s;
  }
}

// Sliced (T <= 8): f is 0 past NU, so s2 = alpha2 * s1 there: boundary 1 stores it (c) and its sum of squares
// (tail). One reduction each: the second norm's sum of squares is expanded in the first norm's factor.
// Boundary 2's carry / tail split adapted from alygg77/okc-muse-spark-kernels (Apache License, Version 2.0; derived
// from vjeux/okc-2026, Apache License, Version 2.0); modified (CUDA C++ on this file's helpers and expressions).

constexpr int NU = 1024;     // the unpooler's slice: f columns [0, NU)
constexpr int NS = 256;      // unpooler_bf16_addnorm_sliced_kernel threads per CTA
constexpr int NT2 = H / NU;  // unpooler_bf16_addnorm_sliced_kernel CTAs per token
static_assert(NS * 4 == NU, "unpooler_bf16_addnorm_sliced_kernel: one group of 4 slice columns per thread");

// hr: h before BF16 rounding
template <int NC>
__global__ void __launch_bounds__(NB)
    o_bf16_addnorm_sliced_kernel(const __nv_bfloat16* a_in, const float* stream, const __nv_bfloat16* gate,
                                 const __nv_bfloat16* g_pre, const __nv_bfloat16* gate2, float* c_out, float* tail_out,
                                 __nv_bfloat16* h_out, float* hr_out) {
  using C = Cols<NC, NB, H>;
  constexpr int E = 4 * C::K;
  __shared__ float red[NB / 32][7], in[NC][7];
  __shared__ __align__(8) uint64_t bar;
  const size_t row = (size_t)(blockIdx.x / NC) * H;
  pdl_launch();
  float al[E], be[E], st[E], gw[E], a2[E], a[E];
#pragma unroll
  for (int k = 0; k < C::K; ++k) {  // not written by the producer
    ld4(gate + C::col(k), al + 4 * k);
    ld4(stream + row + C::col(k), st + 4 * k);
    ld4(g_pre + C::col(k), gw + 4 * k);
    ld4(gate2 + C::col(k), a2 + 4 * k);
  }
  float q[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < C::K; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = 4 * k + j;
      float b2;
      gate_ab(al[i], al[i], be[i]);
      gate_ab(a2[i], a2[i], b2);
      gw[i] += 1.f;
      const float u = al[i] * st[i];
      q[1] += u * u;
      if (C::col(k) >= NU) q[4] += a2[i] * a2[i] * (u * u);
    }
  }
  // pairs with the wait in cluster_sums: inbox bars initialised before any push
  if (threadIdx.x == 0) inbox_bar_init(&bar, NC * 7 * 4);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  pdl_wait();  // a: the o projection's output
#pragma unroll
  for (int k = 0; k < C::K; ++k) ld4(a_in + row + C::col(k), a + 4 * k);
#pragma unroll
  for (int k = 0; k < C::K; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = 4 * k + j;
      const float u = al[i] * st[i], y = be[i] * a[i];
      q[0] += a[i] * a[i];
      q[2] += u * y;
      q[3] += y * y;
      if (C::col(k) >= NU) {
        const float w = a2[i] * a2[i];
        q[5] += w * (u * y);
        q[6] += w * (y * y);
      }
    }
  }
  cluster_sums<NC, NB, 7>(q, red, in, &bar);
  const float rn = rsqrtf(q[0] / H + 1e-8f);
  if (blockIdx.x % NC == 0 && threadIdx.x == 0) tail_out[blockIdx.x / NC] = q[4] + 2.f * rn * q[5] + rn * rn * q[6];
  const float rh = rsqrtf((q[1] + 2.f * rn * q[2] + rn * rn * q[3]) / H + 1e-5f);
#pragma unroll
  for (int i = 0; i < E; ++i) a[i] = al[i] * st[i] + be[i] * (a[i] * rn);
#pragma unroll
  for (int k = 0; k < C::K; ++k) {
    float c[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) c[j] = C::col(k) < NU ? a[4 * k + j] : a2[4 * k + j] * a[4 * k + j];
    st4(c_out + row + C::col(k), c);
  }
#pragma unroll
  for (int i = 0; i < E; ++i) a[i] *= rh * gw[i];
#pragma unroll
  for (int k = 0; k < C::K; ++k) {
    st4(hr_out + row + C::col(k), a + 4 * k);
    st4(h_out + row + C::col(k), a + 4 * k);
  }
}

// NT2 CTAs per token each reduce the whole slice; CTA 0 stores it.
__global__ void __launch_bounds__(NS)
    unpooler_bf16_addnorm_sliced_kernel(const __nv_bfloat16* f_in, const float* c, const float* tail,
                                        const __nv_bfloat16* gate, const __nv_bfloat16* g_post,
                                        const __nv_bfloat16* g_next, float* s2_out, __nv_bfloat16* h_out) {
  __shared__ float red[4][NS / 32];
  const int t = blockIdx.x / NT2, tile = blockIdx.x % NT2;
  const int hc = 4 * threadIdx.x, oc = tile * NU + hc;
  const size_t row = (size_t)t * H;
  float al[4], be[4], gp[4], gn[4], f[4], s[4], o[4];
  ld4(gate + hc, al);
  ld4(g_post + hc, gp);
  ld4(g_next + oc, gn);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    gate_ab(al[i], al[i], be[i]);
    gp[i] += 1.f;
    gn[i] += 1.f;
  }
  // as pin()
  asm volatile(""
               : "+f"(al[0]), "+f"(al[1]), "+f"(al[2]), "+f"(al[3]), "+f"(be[0]), "+f"(be[1]), "+f"(be[2]),
                 "+f"(be[3]));
  pdl_launch();
  pdl_wait();  // f; c and tail (boundary 1's) are read after it too
  ld4(f_in + (size_t)t * NU + hc, f);
  ld4(c + row + hc, s);
  if (tile) {
    ld4(c + row + oc, o);
    st4(s2_out + row + oc, o);
  }
  const float tl = tail[t];
  float q[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[i] *= gp[i];
    const float x = al[i] * s[i], y = be[i] * f[i];
    q[0] += f[i] * f[i];
    q[1] += x * x;
    q[2] += x * y;
    q[3] += y * y;
  }
  cta_sums<NS, 4>(q, red);
  const float rn = rsqrtf(q[0] / H + 1e-8f);
#pragma unroll
  for (int i = 0; i < 4; ++i) s[i] = al[i] * s[i] + be[i] * (f[i] * rn);
  if (!tile) {
    st4(s2_out + row + hc, s);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = s[i];
  }
  const float rh = rsqrtf((q[1] + 2.f * rn * q[2] + rn * rn * q[3] + tl) / H + 1e-5f);
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] *= rh * gn[i];
  st4(h_out + row + oc, o);
}

// One token; c, tail read before the wait: the pooler's launch_dependents follows its wait on boundary 1.
__global__ void __launch_bounds__(NS)
    unpooler_bf16_addnorm_sliced_pdl_kernel(const __nv_bfloat16* f_in, const float* c, const float* tail,
                                            const __nv_bfloat16* gate, const __nv_bfloat16* g_post,
                                            const __nv_bfloat16* g_next, float* s2_out, __nv_bfloat16* h_out) {
  __shared__ float red[4][NS / 32];
  const int t = blockIdx.x / NT2, tile = blockIdx.x % NT2;
  const int hc = 4 * threadIdx.x, oc = tile * NU + hc;
  const size_t row = (size_t)t * H;
  float al[4], be[4], gp[4], gn[4], f[4], s[4], o[4];
  ld4(gate + hc, al);
  ld4(g_post + hc, gp);
  ld4(g_next + oc, gn);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    gate_ab(al[i], al[i], be[i]);
    gp[i] += 1.f;
    gn[i] += 1.f;
  }
  asm volatile(""
               : "+f"(al[0]), "+f"(al[1]), "+f"(al[2]), "+f"(al[3]), "+f"(be[0]), "+f"(be[1]), "+f"(be[2]),
                 "+f"(be[3]));
  pdl_launch();
  ld4(c + row + hc, s);
  if (tile) {
    ld4(c + row + oc, o);
    st4(s2_out + row + oc, o);
  }
  const float tl = tail[t];
  pdl_wait();  // f
  ld4(f_in + (size_t)t * NU + hc, f);
  float q[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[i] *= gp[i];
    const float x = al[i] * s[i], y = be[i] * f[i];
    q[0] += f[i] * f[i];
    q[1] += x * x;
    q[2] += x * y;
    q[3] += y * y;
  }
  cta_sums<NS, 4>(q, red);
  const float rn = rsqrtf(q[0] / H + 1e-8f);
#pragma unroll
  for (int i = 0; i < 4; ++i) s[i] = al[i] * s[i] + be[i] * (f[i] * rn);
  if (!tile) {
    st4(s2_out + row + hc, s);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = s[i];
  }
  const float rh = rsqrtf((q[1] + 2.f * rn * q[2] + rn * rn * q[3] + tl) / H + 1e-5f);
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] *= rh * gn[i];
  st4(h_out + row + oc, o);
}

// Cluster (9-32 tokens): launched at the producer's entry, must co-reside with it (room for one 256-thread CTA/SM).
// s1 is held in FP16 (round to nearest) from boundary 1 to boundary 2 here and in the bulk forms; h is formed from
// the FP32 value.

template <int NC>
__global__ void __launch_bounds__(NB)
    o_bf16_addnorm_cluster_kernel(const __nv_bfloat16* a_in, const float* stream, const __nv_bfloat16* gate,
                                  const __nv_bfloat16* g_pre, __half* s1_out, __nv_bfloat16* h_out) {
  using C = Cols<NC, NB, H>;
  constexpr int E = 4 * C::K;
  __shared__ float red[NB / 32][4], in[NC][4];
  __shared__ __align__(8) uint64_t bar;
  const size_t row = (size_t)(blockIdx.x / NC) * H;
  pdl_launch();
  float al[E], be[E], st[E], gw[E], a[E];
#pragma unroll
  for (int k = 0; k < C::K; ++k) {  // not written by the producer
    ld4(gate + C::col(k), al + 4 * k);
    ld4(stream + row + C::col(k), st + 4 * k);
    ld4(g_pre + C::col(k), gw + 4 * k);
  }
  float q[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < E; ++i) {
    gate_ab(al[i], al[i], be[i]);
    gw[i] += 1.f;
    const float u = al[i] * st[i];
    q[1] += u * u;
  }
#pragma unroll
  for (int i = 0; i < E; ++i) {
    pin(al[i]);
    pin(be[i]);
    pin(gw[i]);
  }
  pin(q[1]);
  if (threadIdx.x == 0) inbox_bar_init(&bar, NC * 4 * 4);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  pdl_wait();  // a: the o projection's output
#pragma unroll
  for (int k = 0; k < C::K; ++k) ld4(a_in + row + C::col(k), a + 4 * k);
#pragma unroll
  for (int i = 0; i < E; ++i) {
    const float u = al[i] * st[i], y = be[i] * a[i];
    q[0] += a[i] * a[i];
    q[2] += u * y;
    q[3] += y * y;
  }
  cluster_sums<NC, NB, 4>(q, red, in, &bar);
  const float rn = rsqrtf(q[0] / H + 1e-8f);
  const float rh = rsqrtf((q[1] + 2.f * rn * q[2] + rn * rn * q[3]) / H + 1e-5f);
#pragma unroll
  for (int i = 0; i < E; ++i) a[i] = al[i] * st[i] + be[i] * (a[i] * rn);
#pragma unroll
  for (int k = 0; k < C::K; ++k) st4(s1_out + row + C::col(k), a + 4 * k);
#pragma unroll
  for (int i = 0; i < E; ++i) a[i] *= rh * gw[i];
#pragma unroll
  for (int k = 0; k < C::K; ++k) st4(h_out + row + C::col(k), a + 4 * k);
}

template <int NC>
__global__ void __launch_bounds__(NB)
    unpooler_bf16_addnorm_cluster_kernel(const __nv_bfloat16* f_in, const __half* s1, const __nv_bfloat16* gate,
                                         const __nv_bfloat16* g_post, const __nv_bfloat16* g_next, float* s2_out,
                                         __nv_bfloat16* h_out) {
  using C = Cols<NC, NB, H>;
  constexpr int E = 4 * C::K;
  __shared__ float red[NB / 32][4], in[NC][4];
  __shared__ __align__(8) uint64_t bar;
  const size_t row = (size_t)(blockIdx.x / NC) * H;
  float al[E], be[E], gp[E], gn[E], f[E], s[E];
#pragma unroll
  for (int k = 0; k < C::K; ++k) {
    ld4(gate + C::col(k), al + 4 * k);
    ld4(g_post + C::col(k), gp + 4 * k);
    ld4(g_next + C::col(k), gn + 4 * k);
  }
#pragma unroll
  for (int i = 0; i < E; ++i) {
    gate_ab(al[i], al[i], be[i]);
    gp[i] += 1.f;
    gn[i] += 1.f;
  }
#pragma unroll
  for (int i = 0; i < E; ++i) {
    pin(al[i]);
    pin(be[i]);
    pin(gp[i]);
    pin(gn[i]);
  }
  pdl_launch();
  if (threadIdx.x == 0) inbox_bar_init(&bar, NC * 4 * 4);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // s1 before the wait: every pooler from 9 to 32 tokens triggers its dependents only after its own wait on
  // boundary 1, so s1 is complete when this kernel launches.
#pragma unroll
  for (int k = 0; k < C::K; ++k) ld4(s1 + row + C::col(k), s + 4 * k);
  pdl_wait();  // f: the unpooler's output
#pragma unroll
  for (int k = 0; k < C::K; ++k) ld4(f_in + row + C::col(k), f + 4 * k);
  float q[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < E; ++i) {
    f[i] *= gp[i];
    const float x = al[i] * s[i], y = be[i] * f[i];
    q[0] += f[i] * f[i];
    q[1] += x * x;
    q[2] += x * y;
    q[3] += y * y;
  }
  cluster_sums<NC, NB, 4>(q, red, in, &bar);
  const float rn = rsqrtf(q[0] / H + 1e-8f);
  const float rh = rsqrtf((q[1] + 2.f * rn * q[2] + rn * rn * q[3]) / H + 1e-5f);
#pragma unroll
  for (int i = 0; i < E; ++i) s[i] = al[i] * s[i] + be[i] * (f[i] * rn);
#pragma unroll
  for (int k = 0; k < C::K; ++k) st4(s2_out + row + C::col(k), s + 4 * k);
#pragma unroll
  for (int i = 0; i < E; ++i) s[i] *= rh * gn[i];
#pragma unroll
  for (int k = 0; k < C::K; ++k) st4(h_out + row + C::col(k), s + 4 * k);
}

// Bulk boundaries (T > 32): R rows per CTA by cp.async.bulk. Glue (vjeux/okc-2026, Apache-2.0).
constexpr int NW = 512;
using CW = Cols<1, NW, H>;
constexpr int EW = 4 * CW::K;
constexpr uint32_t ROW32 = H * 4, ROW16 = H * 2;

__device__ __forceinline__ uint2 ldr4(const __nv_bfloat16* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void cvt4(uint2 u, float* v) {
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  v[0] = a.x;
  v[1] = a.y;
  v[2] = b.x;
  v[3] = b.y;
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(sm32(dst)),
      "l"(src), "r"(bytes), "r"(sm32(bar))
      : "memory");
}
// Per row: one T1 row (the FP32 stream or the FP16 s1) and one BF16 row.
template <int R, typename T1>
__device__ __forceinline__ void rows_issue(uint64_t* bar, int t0, int T, T1* s1, const T1* g1, __nv_bfloat16* s16,
                                           const __nv_bfloat16* g16) {
  constexpr uint32_t ROW1 = H * sizeof(T1);
  if (threadIdx.x != 0) return;
#pragma unroll
  for (int r = 0; r < R; ++r) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sm32(bar + r)) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (t0 + r >= T) break;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sm32(bar + r)), "r"(ROW1 + ROW16)
                 : "memory");
    bulk_load(s1 + r * H, g1 + (size_t)(t0 + r) * H, ROW1, bar + r);
    bulk_load(s16 + r * H, g16 + (size_t)(t0 + r) * H, ROW16, bar + r);
  }
}
__device__ __forceinline__ void row_wait(uint64_t* bar) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(ok)
                 : "r"(sm32(bar))
                 : "memory");
}
// Slots alternate: one barrier per sum suffices.
__device__ __forceinline__ float row_sum1(float v, float (*red)[NW / 32], int& slot) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[slot][threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < NW / 32; ++w) s += red[slot][w];
  slot ^= 1;
  return s;
}

// o_bf16_addnorm_cluster_kernel per row
template <int R>
__global__ void __launch_bounds__(NW, 1)
    o_bf16_addnorm_bulk_kernel(const __nv_bfloat16* a_in, const float* stream, const __nv_bfloat16* gate,
                               const __nv_bfloat16* g_pre, __half* s1_out, __nv_bfloat16* h_out, int T) {
  extern __shared__ __align__(128) unsigned char sm[];
  const float* s32 = reinterpret_cast<const float*>(sm);
  const __nv_bfloat16* s16 = reinterpret_cast<const __nv_bfloat16*>(sm + R * ROW32);
  __shared__ __align__(8) uint64_t bar[R];
  __shared__ float red[2][NW / 32];
  int slot = 0;
  const int t0 = R * blockIdx.x;
  uint2 gr[CW::K], wr[CW::K];
#pragma unroll
  for (int k = 0; k < CW::K; ++k) {
    gr[k] = ldr4(gate + CW::col(k));
    wr[k] = ldr4(g_pre + CW::col(k));
  }
  pdl_wait();  // a, stream
  pdl_launch();
  rows_issue<R>(bar, t0, T, (float*)s32, stream, (__nv_bfloat16*)s16, a_in);
  float al[EW], be[EW], gw[EW];
#pragma unroll
  for (int k = 0; k < CW::K; ++k) {
    cvt4(gr[k], al + 4 * k);
    cvt4(wr[k], gw + 4 * k);
  }
#pragma unroll
  for (int i = 0; i < EW; ++i) {
    gate_ab(al[i], al[i], be[i]);
    gw[i] += 1.f;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int t = t0 + r;
    if (t >= T) break;
    const size_t row = (size_t)t * H;
    row_wait(bar + r);
    float a[EW], s[EW];
#pragma unroll
    for (int k = 0; k < CW::K; ++k) {
      ld4(s16 + r * H + CW::col(k), a + 4 * k);
      ld4(s32 + r * H + CW::col(k), s + 4 * k);
    }
    const float rn = rsqrtf(row_sum1(sumsq<EW>(a), red, slot) / H + 1e-8f);
#pragma unroll
    for (int i = 0; i < EW; ++i) s[i] = al[i] * s[i] + be[i] * (a[i] * rn);
#pragma unroll
    for (int k = 0; k < CW::K; ++k) st4(s1_out + row + CW::col(k), s + 4 * k);
    const float rh = rsqrtf(row_sum1(sumsq<EW>(s), red, slot) / H + 1e-5f);
#pragma unroll
    for (int i = 0; i < EW; ++i) s[i] *= rh * gw[i];
#pragma unroll
    for (int k = 0; k < CW::K; ++k) st4(h_out + row + CW::col(k), s + 4 * k);
  }
}

// unpooler_bf16_addnorm_cluster_kernel per row
template <int R>
__global__ void __launch_bounds__(NW, 1)
    unpooler_bf16_addnorm_bulk_kernel(const __nv_bfloat16* f_in, const __half* s1, const __nv_bfloat16* gate,
                                      const __nv_bfloat16* g_post, const __nv_bfloat16* g_next, float* s2_out,
                                      __nv_bfloat16* h_out, int T) {
  extern __shared__ __align__(128) unsigned char sm[];
  const __half* sh = reinterpret_cast<const __half*>(sm);
  const __nv_bfloat16* s16 = reinterpret_cast<const __nv_bfloat16*>(sm + R * ROW16);
  __shared__ __align__(8) uint64_t bar[R];
  __shared__ float red[2][NW / 32];
  int slot = 0;
  const int t0 = R * blockIdx.x;
  uint2 gr[CW::K], pr[CW::K], nr[CW::K];
#pragma unroll
  for (int k = 0; k < CW::K; ++k) {
    gr[k] = ldr4(gate + CW::col(k));
    pr[k] = ldr4(g_post + CW::col(k));
    nr[k] = ldr4(g_next + CW::col(k));
  }
  pdl_wait();  // f, s1
  pdl_launch();
  rows_issue<R>(bar, t0, T, (__half*)sh, s1, (__nv_bfloat16*)s16, f_in);
  float al[EW], be[EW], gp[EW], gn[EW];
#pragma unroll
  for (int k = 0; k < CW::K; ++k) {
    cvt4(gr[k], al + 4 * k);
    cvt4(pr[k], gp + 4 * k);
    cvt4(nr[k], gn + 4 * k);
  }
#pragma unroll
  for (int i = 0; i < EW; ++i) {
    gate_ab(al[i], al[i], be[i]);
    gp[i] += 1.f;
    gn[i] += 1.f;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int t = t0 + r;
    if (t >= T) break;
    const size_t row = (size_t)t * H;
    row_wait(bar + r);
    float f[EW], s[EW];
#pragma unroll
    for (int k = 0; k < CW::K; ++k) {
      ld4(s16 + r * H + CW::col(k), f + 4 * k);
      ld4(sh + r * H + CW::col(k), s + 4 * k);
    }
#pragma unroll
    for (int i = 0; i < EW; ++i) f[i] *= gp[i];
    const float rn = rsqrtf(row_sum1(sumsq<EW>(f), red, slot) / H + 1e-8f);
#pragma unroll
    for (int i = 0; i < EW; ++i) s[i] = al[i] * s[i] + be[i] * (f[i] * rn);
#pragma unroll
    for (int k = 0; k < CW::K; ++k) st4(s2_out + row + CW::col(k), s + 4 * k);
    const float rh = rsqrtf(row_sum1(sumsq<EW>(s), red, slot) / H + 1e-5f);
#pragma unroll
    for (int i = 0; i < EW; ++i) s[i] *= rh * gn[i];
#pragma unroll
    for (int k = 0; k < CW::K; ++k) st4(h_out + row + CW::col(k), s + 4 * k);
  }
}

template <typename F>
void by_rows(int64_t T, F f) {
  if (T > at::cuda::getCurrentDeviceProperties()->multiProcessorCount)
    f(std::integral_constant<int, 2>{});
  else
    f(std::integral_constant<int, 1>{});
}

// ROW1: the first row's bytes (rows_issue)
template <int R, uint32_t ROW1, typename... K, typename... A>
void bulk_launch(void (*kern)(K...), int64_t T, bool pdl, A... args) {
  constexpr int bytes = R * (ROW1 + ROW16);
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((T + R - 1) / R);
  cfg.blockDim = dim3(NW);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, args..., (int)T));
}
}  // namespace

void o_bf16_addnorm_cluster_bulk_launch(torch::Tensor a, torch::Tensor stream, torch::Tensor gate, torch::Tensor g_pre,
                                        torch::Tensor s1, torch::Tensor h, bool pdl) {
  const int64_t T = a.size(0);
  check(a, at::kBFloat16, T * H, "a");
  check(stream, at::kFloat, T * H, "stream");
  check(gate, at::kBFloat16, H, "gate");
  check(g_pre, at::kBFloat16, H, "g_pre");
  check(s1, at::kHalf, T * H, "s1");
  check(h, at::kBFloat16, T * H, "h");
  if (T > CLUSTER_MAX_T) {
    by_rows(T, [&](auto rows) {
      constexpr int R = decltype(rows)::value;
      bulk_launch<R, ROW32>(o_bf16_addnorm_bulk_kernel<R>, T, pdl, bf(a), (const float*)stream.data_ptr(), bf(gate),
                            bf(g_pre), hw(s1), bfw(h));
    });
    return;
  }
  if (T <= B1_NC8_MAX_T)
    launch<8>(o_bf16_addnorm_cluster_kernel<8>, (int)T, NB, pdl, bf(a), (const float*)stream.data_ptr(), bf(gate),
              bf(g_pre), hw(s1), bfw(h));
  else
    launch<4>(o_bf16_addnorm_cluster_kernel<4>, (int)T, NB, pdl, bf(a), (const float*)stream.data_ptr(), bf(gate),
              bf(g_pre), hw(s1), bfw(h));
}

void unpooler_bf16_addnorm_cluster_bulk_launch(torch::Tensor f, torch::Tensor s1, torch::Tensor gate,
                                               torch::Tensor g_post, torch::Tensor g_next, torch::Tensor s2,
                                               torch::Tensor h, bool pdl) {
  const int64_t T = f.size(0);
  check(f, at::kBFloat16, T * H, "f");
  check(s1, at::kHalf, T * H, "s1");
  check(gate, at::kBFloat16, H, "gate");
  check(g_post, at::kBFloat16, H, "g_post");
  check(g_next, at::kBFloat16, H, "g_next");
  check(s2, at::kFloat, T * H, "s2");
  check(h, at::kBFloat16, T * H, "h");
  if (T > CLUSTER_MAX_T) {
    by_rows(T, [&](auto rows) {
      constexpr int R = decltype(rows)::value;
      bulk_launch<R, ROW16>(unpooler_bf16_addnorm_bulk_kernel<R>, T, pdl, bf(f), hw(s1), bf(gate), bf(g_post),
                            bf(g_next), (float*)s2.data_ptr(), bfw(h));
    });
    return;
  }
  launch<8>(unpooler_bf16_addnorm_cluster_kernel<8>, (int)T, NB, pdl, bf(f), hw(s1), bf(gate), bf(g_post),
            bf(g_next), (float*)s2.data_ptr(), bfw(h));
}

static void route_checks(int64_t T, const torch::Tensor& bias, const torch::Tensor& g_pre, const torch::Tensor& ls,
                         const torch::Tensor& ids, const torch::Tensor& wts, const torch::Tensor& lids,
                         const torch::Tensor& x) {
  check(bias, at::kFloat, NE, "bias");
  check(g_pre, at::kBFloat16, DE, "g_pre");
  check(ls, at::kInt, 1, "local_start");
  check(ids, at::kInt, T * 8, "ids");
  check(wts, at::kFloat, T * 8, "wts");
  check(lids, at::kInt, T * 8, "lids");
  check(x, at::kBFloat16, T * DE, "x");
}

void o_bf16_addnorm_sliced_launch(torch::Tensor a, torch::Tensor stream, torch::Tensor gate, torch::Tensor g_pre,
                                  torch::Tensor gate2, torch::Tensor c, torch::Tensor tail, torch::Tensor h,
                                  torch::Tensor hr, bool pdl) {
  const int64_t T = a.size(0);
  TORCH_CHECK(T >= 1 && T <= 8, "glue: the sliced boundaries serve 1-8 tokens");
  check(a, at::kBFloat16, T * H, "a");
  check(stream, at::kFloat, T * H, "stream");
  check(gate, at::kBFloat16, H, "gate");
  check(g_pre, at::kBFloat16, H, "g_pre");
  check(gate2, at::kBFloat16, H, "gate2");
  check(c, at::kFloat, T * H, "c");
  check(tail, at::kFloat, T, "tail");
  check(h, at::kBFloat16, T * H, "h");
  check(hr, at::kFloat, T * H, "hr");
  launch<8>(o_bf16_addnorm_sliced_kernel<8>, (int)T, NB, pdl, bf(a), (const float*)stream.data_ptr(), bf(gate),
            bf(g_pre), bf(gate2), (float*)c.data_ptr(), (float*)tail.data_ptr(), bfw(h), (float*)hr.data_ptr());
}

void unpooler_bf16_addnorm_sliced_launch(torch::Tensor f, torch::Tensor c, torch::Tensor tail, torch::Tensor gate,
                                         torch::Tensor g_post, torch::Tensor g_next, torch::Tensor s2, torch::Tensor h,
                                         bool pdl) {
  const int64_t T = f.size(0);
  TORCH_CHECK(T >= 1 && T <= 8, "glue: the sliced boundaries serve 1-8 tokens");
  check(f, at::kBFloat16, T * NU, "f");
  check(c, at::kFloat, T * H, "c");
  check(tail, at::kFloat, T, "tail");
  check(gate, at::kBFloat16, H, "gate");
  check(g_post, at::kBFloat16, H, "g_post");
  check(g_next, at::kBFloat16, H, "g_next");
  check(s2, at::kFloat, T * H, "s2");
  check(h, at::kBFloat16, T * H, "h");
  launch<1>(unpooler_bf16_addnorm_sliced_kernel, (int)(T * NT2), NS, pdl, bf(f), (const float*)c.data_ptr(),
            (const float*)tail.data_ptr(), bf(gate), bf(g_post), bf(g_next), (float*)s2.data_ptr(), bfw(h));
}

void unpooler_bf16_addnorm_sliced_pdl_launch(torch::Tensor f, torch::Tensor c, torch::Tensor tail, torch::Tensor gate,
                                             torch::Tensor g_post, torch::Tensor g_next, torch::Tensor s2,
                                             torch::Tensor h) {
  const int64_t T = f.size(0);
  TORCH_CHECK(T == 1, "glue: boundary2c serves one token");
  check(f, at::kBFloat16, T * NU, "f");
  check(c, at::kFloat, T * H, "c");
  check(tail, at::kFloat, T, "tail");
  check(gate, at::kBFloat16, H, "gate");
  check(g_post, at::kBFloat16, H, "g_post");
  check(g_next, at::kBFloat16, H, "g_next");
  check(s2, at::kFloat, T * H, "s2");
  check(h, at::kBFloat16, T * H, "h");
  launch<1>(unpooler_bf16_addnorm_sliced_pdl_kernel, (int)(T * NT2), NS, true, bf(f), (const float*)c.data_ptr(),
            (const float*)tail.data_ptr(), bf(gate), bf(g_post), bf(g_next), (float*)s2.data_ptr(), bfw(h));
}

void router_fp32_topk_partials_launch(torch::Tensor pooled, torch::Tensor part, torch::Tensor bias, torch::Tensor g_pre,
                                      torch::Tensor local_start, torch::Tensor ids, torch::Tensor wts,
                                      torch::Tensor lids, torch::Tensor x, bool pdl) {
  const int64_t T = pooled.size(0);
  TORCH_CHECK(T <= 32, "glue: route_q takes at most 32 tokens");
  check(pooled, at::kBFloat16, T * DE, "pooled");
  check(part, at::kFloat, 32 * 4 * 32 * 8, "part");
  route_checks(T, bias, g_pre, local_start, ids, wts, lids, x);
  launch<1>(router_fp32_topk_kernel<false, true>, (int)T, NR, pdl, (const void*)pooled.data_ptr(),
            (const float*)part.data_ptr(), (const float*)bias.data_ptr(), bf(g_pre), (const int*)local_start.data_ptr(),
            (int*)ids.data_ptr(), (float*)wts.data_ptr(), (int*)lids.data_ptr(), bfw(x));
}

void router_fp32_topk_logits_launch(torch::Tensor pooled, torch::Tensor logits, torch::Tensor bias, torch::Tensor g_pre,
                                    torch::Tensor local_start, torch::Tensor ids, torch::Tensor wts, torch::Tensor lids,
                                    torch::Tensor x, bool pdl) {
  const int64_t T = pooled.size(0);
  check(pooled, at::kBFloat16, T * DE, "pooled");
  check(logits, at::kFloat, T * NE, "logits");
  route_checks(T, bias, g_pre, local_start, ids, wts, lids, x);
  launch<1>(router_fp32_topk_kernel<false>, (int)T, NR, pdl, (const void*)pooled.data_ptr(),
            (const float*)logits.data_ptr(), (const float*)bias.data_ptr(), bf(g_pre),
            (const int*)local_start.data_ptr(), (int*)ids.data_ptr(), (float*)wts.data_ptr(), (int*)lids.data_ptr(),
            bfw(x));
}

void router_fp32_topk_cat_launch(torch::Tensor p, torch::Tensor bias, torch::Tensor g_pre, torch::Tensor local_start,
                                 torch::Tensor ids, torch::Tensor wts, torch::Tensor lids, torch::Tensor x, bool pdl) {
  const int64_t T = p.size(0);
  check(p, at::kFloat, T * (DE + 2 * NE), "p");
  route_checks(T, bias, g_pre, local_start, ids, wts, lids, x);
  launch<1>(router_fp32_topk_kernel<true>, (int)T, NR, pdl, (const void*)p.data_ptr(), (const float*)nullptr,
            (const float*)bias.data_ptr(), bf(g_pre), (const int*)local_start.data_ptr(), (int*)ids.data_ptr(),
            (float*)wts.data_ptr(), (int*)lids.data_ptr(), bfw(x));
}
"""
_GLUE = None


def _glue():
    global _GLUE
    if _GLUE is None:
        _GLUE = load_inline(
            name="decode_glue",
            cpp_sources=GLUE_CPP_SRC,
            cuda_sources=GLUE_CUDA_SRC,
            functions=[
                "o_bf16_addnorm_cluster_bulk_launch",
                "o_bf16_addnorm_sliced_launch",
                "router_fp32_topk_partials_launch",
                "router_fp32_topk_logits_launch",
                "router_fp32_topk_cat_launch",
                "unpooler_bf16_addnorm_cluster_bulk_launch",
                "unpooler_bf16_addnorm_sliced_launch",
                "unpooler_bf16_addnorm_sliced_pdl_launch",
            ],
            extra_cflags=["-O3", "-fno-gnu-unique"],
            extra_cuda_cflags=["-O3", "-Xcompiler", "-fno-gnu-unique", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
    return _GLUE


def boundary2c_selftest():
    """unpooler_bf16_addnorm_sliced_pdl (the one-token PDL boundary 2) against unpooler_bf16_addnorm_sliced on random
    rows: bitwise equal."""
    g = torch.Generator(device="cuda").manual_seed(2024)
    glue = _glue()

    def rnd(*shape, dtype):
        return torch.randn(*shape, generator=g, device="cuda").to(dtype)

    f = rnd(1, 1024, dtype=torch.bfloat16)
    c = rnd(1, HIDDEN, dtype=torch.float32)
    tail = rnd(1, dtype=torch.float32).abs()
    gate, g_post, g_next = (rnd(HIDDEN, dtype=torch.bfloat16) for _ in range(3))
    outs = []
    for run in (
        lambda *a: glue.unpooler_bf16_addnorm_sliced_pdl_launch(*a),
        lambda *a: glue.unpooler_bf16_addnorm_sliced_launch(*a, True),
    ):
        s2 = torch.empty((1, HIDDEN), device="cuda", dtype=torch.float32)
        h = torch.empty((1, HIDDEN), device="cuda", dtype=torch.bfloat16)
        run(f, c, tail, gate, g_post, g_next, s2, h)
        torch.cuda.synchronize()
        outs.append((s2, h))
    if not all(torch.equal(x, y) for x, y in zip(*outs)):
        raise RuntimeError("glue: unpooler_bf16_addnorm_sliced_pdl differs from unpooler_bf16_addnorm_sliced")


import torch
from torch.utils.cpp_extension import load_inline


FLAGS = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"]
LAUNCH_ERRORS = {
    -2: "the device query failed",
    -5: "the token count (or split count) is outside the kernel's range",
    -6: "the dynamic shared memory is above the device limit or could not be set",
    -7: "the occupancy query failed",
    -99: "no kernel instance for these arguments",
    -100: "the driver has no cuTensorMapEncodeTiled",
}


def check_launch(what: str, rc: int) -> None:
    """Raises `<what> failed: <meaning>` for a nonzero host launcher return code (LAUNCH_ERRORS)."""
    if rc > 0:
        rt = torch.cuda.cudart()
        raise RuntimeError(f"{what} failed: CUDA error {rc} ({rt.cudaGetErrorString(rt.cudaError(rc))})")
    if rc:
        raise RuntimeError(f"{what} failed: {LAUNCH_ERRORS.get(rc, f'code {rc}')}")


def build(
    name: str,
    cpp: str,
    cuda: str | None,
    functions: list[str] | None,
    extra: tuple[str, ...] = (),
    torch_headers: bool = False,
    **kwargs,
):
    """load_inline with FLAGS (+ extra) under `<name>_<hash of sources and flags>`: two versions of a module loaded in
    one process (a layer board's candidate and control) never share an extension, while identical copies do. name:
    short (the pinned image fails to import modules whose name reaches ~220 characters). cuda None: a host-only C++
    extension (e.g. cuBLASLt glue in a `.cpp` file, `cuda_source(__file__, ".cpp")`). kwargs: passed through (e.g.
    extra_ldflags for a library)."""
    import hashlib

    assert len(name) < 48, name
    key = repr((cpp, cuda, functions, FLAGS, extra, torch_headers, sorted(kwargs.items())))
    name = f"{name}_{hashlib.sha256(key.encode()).hexdigest()[:10]}"
    return load_inline(
        name,
        cpp,
        cuda_sources=cuda,
        functions=functions,
        extra_cuda_cflags=FLAGS + list(extra),
        no_implicit_headers=not torch_headers,
        with_pytorch_error_handling=False,
        verbose=False,
        **kwargs,
    )


LAYOUTS = {
    0: ((4, 4, 2, 2), (0, 3, 2, 4, 5, 6, 1, 7)),
    5: ((4, 2, 4, 2), (0, 3, 2, 6, 4, 5, 1, 7)),
    9: ((2, 4, 2, 2, 2), (0, 3, 2, 5, 4, 6, 7, 1, 8)),
}


def to_i16(v):
    """Unsigned 16-bit patterns (any integer dtype) -> int16 with the same bits."""
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)


def to_i32(v):
    """Unsigned 32-bit patterns (int64) -> int32 with the same bits."""
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)


def units(w, layout=0, dtype=torch.int32):
    """BF16 [n, k] -> [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns (0..65535) in `dtype`, in `layout`
    (module docstring). int64 is what the c11 routes index with."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(dtype) & 65535
    split, perm = LAYOUTS[layout]
    return bits.view(n // 16, 2, 8, k // 64, *split).permute(*perm).reshape(n // 16, k // 64, 32, 32)


def bf16_bytes(v):
    """Units [r, c, 32, 32] -> uint8 [r, c, 2048]: per unit, 4 slabs (values 8i..8i+7 of every lane) of 32 lanes x
    16 bytes, so each 16-byte load of a lane is one 8-value group."""
    r, c = v.shape[:2]
    words = to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)


ORDERS = {
    'v18': ((0, 4, 8, 12, 16, 20, 24, 28), (3, 19, 7, 23, 11, 27, 15, 31)),
    'paired': ((0, 8, 16, 24, 4, 12, 20, 28), (7, 15, 23, 31, 3, 11, 19, 27)),
    'paired_rot': ((0, 8, 16, 24, 4, 12, 20, 28), (7, 15, 23, 31, 11, 19, 27, 3)),
}

DECODE = {
    0: dict(order='v18', table='lut'),
    1: dict(order='v18', table='scale'),
    2: dict(order='paired', table='scale'),
    3: dict(order='paired', table='or_hi16'),
    4: dict(order='paired_rot', table='scale'),
    5: dict(order='paired_rot', table='or_hi16'),
}

ESC_SEQ_LIMIT = (1 << 14) - 1


class FormatError(RuntimeError):
    """A weight the requested packing cannot hold exactly (or a stream that does not fit): no fallback here; a
    route that has an alternative format catches this explicitly."""


def window_base(eh, width=8):
    """Start of the most populated window [base, base + width) of 7-bit exponents (first one on ties)."""
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    return int(torch.stack([hist[b : b + width].sum() for b in range(129 - width)]).argmax())


def _order(order, dev):
    nib, sign = ORDERS[order]
    return torch.tensor(nib, device=dev).long(), torch.tensor(sign, device=dev).long()


def c12_bytes(v, order='v18'):
    """Units [r, c, 32, 32] (int32 patterns) -> (bytes uint8 [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    lo, sign, eh = v & 255, v >> 15, v >> 8 & 127
    base = window_base(eh)
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib, pos = _order(order, v.device)
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    return data, base, (er, ec, el, ev, eh[er, ec, el, ev] ^ base)


def c12_scaled_bytes(v, order='paired_rot', base_round='up'):
    """c12 bytes for an OR-decode kernel: eh decodes as B | d, B = base rounded to a multiple of 8 ('up': every weight
    times 4^(B - base); 'down': times 4^-(base - B)). Zeros stay zero. Returns (bytes, base, B, target, escapes)
    where target holds the scaled patterns (what c12_unpack(bytes, B, escapes) must give) and xor7 = scaled eh ^ B.
    Raises FormatError when a weight has no exact scaled pattern (overflow; denormals or underflow)."""
    data, base, (er, ec, el, ev, _) = c12_bytes(v, order)
    lo, sign, eh = v & 255, v >> 15, v >> 8 & 127
    zero = (eh == 0) & (lo == 0)
    if base_round == 'up':
        b8 = (base + 7) // 8 * 8
        shift = b8 - base
        if b8 > 120 or int(eh.max()) + shift > 126 or (shift and bool(((eh == 0) & (lo != 0)).any())):
            raise FormatError('c12: weights outside the scaled c12 range (no fallback)')
    elif base_round == 'down':
        b8 = base & ~7
        shift = b8 - base
        if shift and bool((~zero & ((v >> 7 & 255) + 2 * shift < 1)).any()):
            raise FormatError('c12: a weight underflows the scaled c12 range (no fallback)')
    else:
        raise ValueError(f'c12: base_round {base_round!r}')
    teh = torch.where(zero, eh, eh + shift)
    return data, base, b8, sign << 15 | teh << 8 | lo, (er, ec, el, ev, teh[er, ec, el, ev] ^ b8)


def c12_unpack(data, base, esc, order='v18'):
    """Inverse of c12_bytes (with base = B and the scaled escapes: of c12_scaled_bytes): int32 units."""
    r, c = data.shape[:2]
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib, pos = _order(order, data.device)
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val


def decode_table(base, table):
    """The kernel's decode constant for window `base` (module docstring)."""
    if table == 'lut':
        t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
        t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
        v = t0 | t1 << 32
        return v - 2**64 if v >= 2**63 else v
    if table == 'scale':
        if not 1 <= base <= 119:
            raise FormatError(f'c12: window base {base} outside the scale decode range (no fallback)')
        scale = 127 + 2 * (base - 64) << 7
        return scale | scale << 16
    if table == 'or_hi16':
        return base << 8 | base << 24
    if table == 'or_bytes':
        return base * 0x01010101
    raise ValueError(f'c12: table {table!r}')


def pack_format(w, fmt, layout=0, order='v18', table='lut'):
    """One matrix in v18-family format `fmt`: 0 BF16, 1 c12, 2 HILO BF16 (FP32 w as BF16 hi + lo), 3 HILO c12.
    c12 is proven exact here (unpack == units). Returns dict: data uint8 [R, C, 2048 or 1536 per matrix], t01/u01
    decode tables (hi, lo), esc (r, c, lane, value, xor7, half; half 1 marks the lo matrix) or None, fmt, n_esc.
    HILO is packed in layout 0 only (as v18 does); another layout raises."""
    if fmt in (2, 3):
        if layout:
            raise ValueError('c12: HILO formats are packed in layout 0 only')
        hi = w.to(torch.bfloat16)
        mats = [units(hi), units((w - hi.float()).to(torch.bfloat16))]
    else:
        mats = [units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = [], [], []
    for h, v in enumerate(mats):
        data, base, esc = c12_bytes(v, order)
        if not torch.equal(c12_unpack(data, base, esc, order), v):
            raise FormatError('c12: packing is not exact (no fallback)')
        parts.append(data)
        tabs.append(decode_table(base, table))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple(torch.cat([e[i] for e in escs]) for i in range(6))
    return {
        'data': torch.cat(parts, dim=-1).contiguous(),
        't01': tabs[0],
        'u01': tabs[-1] if fmt == 3 else 0,
        'esc': esc,
        'fmt': fmt,
        'n_esc': int(esc[0].numel()),
    }


def geometry(R, C, rt, wr, wk, ku, s):
    """Launch geometry for R x C units: gx = R / (wr * rt) CTAs across rows times s along k, nw = wr * wk warps per CTA,
    G = all warps. Warp (wri, wki) of CTA (bx, by) streams tiles (bx * wr + wri) * rt + j (j < rt) over chunks
    (by * wk + wki) * ku + si (si < ku). Returns (gx, nw, G), or None if it does not tile the matrix."""
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return gx, wr * wk, gx * s * wr * wk


def stream(data, esc, *, rt=1, wr=1, wk, ku, s=1, esc_cap=32, warp_major=False, rotate=False):
    """Stream-ordered units and per-warp escape lists for one launch geometry (see geometry).

    wp: the units of data [R, C, B] in step-major order [si][global warp][j] (warp_major: [global warp][si][j]),
    flattened. lists: int32 [G, esc_cap], each warp's escapes sorted by seq = step * rt + j (rotate: the step counted
    from bx % ku, for kernels that start each CTA at a rotated chunk), padded with -1. Entry: seq << 18 | lane << 13 |
    reg << 8 | odd << 7 | xor7 with reg = value // 2 + 16 * half (the lane's 32-bit fragment register; + 16 for the
    HILO lo matrix) and odd = value % 2 (its 16-bit half). esc: (r, c, lane, value, xor7[, half]) or None.
    Raises FormatError if the geometry does not tile data or a warp has more than esc_cap escapes."""
    R, C, B = data.shape
    geo = geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        raise FormatError('c12: geometry does not tile the weight (no fallback)')
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    idx = ((bx * wr + warp % wr) * rt + j) * C + (by * wk + warp // wr) * ku + si
    wp = data.view(R * C, B)[(idx.permute(1, 0, 2) if warp_major else idx).reshape(-1)].contiguous().view(-1)
    lists = torch.full((G, esc_cap), -1, dtype=torch.int32, device=dev)
    if esc is None or not esc[0].numel():
        return wp, lists
    er, ec, el, ev, x7 = esc[:5]
    half = esc[5] if len(esc) > 5 else torch.zeros_like(er)
    bx_e, rem = er // (wr * rt), er % (wr * rt)
    by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
    s_e = rem2 % ku
    g_e = (by_e * gx + bx_e) * nw + rem2 // ku * wr + rem // rt
    seq = ((s_e - bx_e % ku) % ku if rotate else s_e) * rt + rem % rt
    if int(seq.max()) >= ESC_SEQ_LIMIT:
        raise FormatError('c12: escape stream position overflows its entry field (no fallback)')
    most = int(torch.bincount(g_e, minlength=G).max())
    if most > esc_cap:
        raise FormatError(f'c12: a warp has {most} escapes, more than its list holds ({esc_cap}) (no fallback)')
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = g_e[order], seq[order]
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = (
        seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    )
    lists[g_s, rank] = to_i32(entry)
    return wp, lists


_C11_SH = torch.tensor([[0, 4, 8, 12], [16, 20, 24, 28]])


def c11_code_words(c):
    """3-bit codes [R, C, 32 lanes, 32 values] -> code words [R, C, 3, 32] (module docstring)."""
    R, C = c.shape[:2]
    c = c.view(R, C, 32, 4, 2, 4)
    sh = _C11_SH.to(c.device)
    w = [(c[:, :, :, q] << sh).sum((-2, -1)) for q in range(3)]
    for b in range(3):
        w[b] = w[b] | (((c[:, :, :, 3] >> b) & 1) << (sh + 3)).sum((-2, -1))
    return torch.stack(w, 2)


def c11_codes(wd):
    """Inverse of c11_code_words: [R, C, 3, 32] -> [R, C, 32, 32]."""
    R, C = wd.shape[:2]
    sh = _C11_SH.to(wd.device)
    q = [(wd[:, :, j, :, None, None] >> sh) & 7 for j in range(3)]
    q3 = sum((((wd[:, :, b, :, None, None] >> (sh + 3)) & 1) << b) for b in range(3))
    return torch.stack(q + [q3], 3).reshape(R, C, 32, 32)


def c11_slots(dev):
    """(row * 64 + k) of each (lane, value) slot of one 16 x 64 unit, and its inverse."""
    pat = torch.arange(16 * 64, device=dev).view(16, 64)
    mp = pat.view(1, 2, 8, 1, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(32, 32)
    inv = torch.empty(1024, dtype=torch.long, device=dev)
    inv[mp.flatten()] = torch.arange(1024, device=dev)
    return mp, inv


def c11_bytes(v):
    """Units [R, C, 32, 32] (int64 patterns) -> (bytes uint8 [R, C, 1408], base, in-window mask [R, C, 32, 32])."""
    R, C = v.shape[:2]
    eh = v >> 8 & 127
    base = window_base(eh, 4)
    dd = eh - base
    inwin = (dd >= 0) & (dd < 4)
    zero = torch.zeros_like(v)
    code = torch.where(inwin, dd + 4 * (v >> 15), zero)
    lo8 = torch.where(inwin, v & 255, zero).to(torch.uint8)
    wb = to_i32(c11_code_words(code)).contiguous().view(torch.uint8).view(R, C, 384)
    data = torch.cat([lo8[..., :16].reshape(R, C, 512), lo8[..., 16:].reshape(R, C, 512), wb], -1).contiguous()
    return data, base, inwin


def c11_unpack(data, base):
    """Inverse of c11_bytes' main data: int64 units, escaped slots reading W0 (base << 8)."""
    R, C = data.shape[:2]
    lo = torch.cat([data[..., :512].reshape(R, C, 32, 16), data[..., 512:1024].reshape(R, C, 32, 16)], -1).long()
    c = c11_codes(data[..., 1024:].contiguous().view(torch.int32).view(R, C, 3, 32).long() & 4294967295)
    return (c >> 2) << 15 | (base + (c & 3)) << 8 | lo


def c11_table(base):
    """The decode table t0: byte j = base + j."""
    return base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24


def c11_escapes(v, inwin):
    """The escapes of units v: (unit row, unit column, row in the 16 x 64 tile, k in it, pattern), in nonzero order."""
    mp, _ = c11_slots(v.device)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    rk = mp[el, ev]
    return er, ec, rk // 64, rk % 64, v[er, ec, el, ev]


def c11_blob(key, ent, nc, ng, hb, name):
    """Entries (int64) with key = cta * ng + group -> (blobs int32 [nc, words], most entries of a CTA): per CTA the
    u16 group starts, padded to hb bytes, then its entries in group order (stable)."""
    dev = key.device
    order = torch.argsort(key, stable=True)
    key, ent = key[order], ent[order]
    cnt = torch.bincount(key, minlength=nc * ng).view(nc, ng)
    tot = cnt.sum(1)
    ne = int(tot.max())
    starts = torch.cat([torch.zeros(nc, 1, dtype=torch.long, device=dev), cnt.cumsum(1)], 1)
    if ne >= 32768:
        raise RuntimeError(f'{name}: escape blob too large')
    bw = (hb // 4 + ne + 3) // 4 * 4
    blob = torch.zeros(nc, bw, dtype=torch.int32, device=dev)
    hdr = torch.zeros(nc, hb // 2, dtype=torch.int16, device=dev)
    hdr[:, : ng + 1] = starts.to(torch.int16)
    blob[:, : hb // 4] = hdr.view(torch.int32)
    kc_ = key // ng
    pos = (
        torch.arange(key.numel(), device=dev)
        - torch.cat([torch.zeros(1, dtype=torch.long, device=dev), tot.cumsum(0)])[kc_]
    )
    blob[kc_, hb // 4 + pos] = to_i32(ent)
    return blob, ne


def c11_blob_entries(blob, ng, hb, ne, n_esc, name):
    """Inverse of c11_blob, checked (header monotone and within ne, each entry's row pair its group's, n_esc entries
    in all): (cta, group, row, k, pattern) of every entry."""
    nc, dev = blob.shape[0], blob.device
    hd = blob[:, : hb // 4].contiguous().view(torch.int16)[:, : ng + 1].long() & 65535
    gid = torch.arange(ng, device=dev)
    n_g = hd[:, 1:] - hd[:, :-1]
    if not bool((n_g >= 0).all()) or not bool((hd[:, ng] <= ne).all()):
        raise RuntimeError(f'{name}: bad blob header')
    cta_e = torch.arange(nc, device=dev).repeat_interleave(n_g.sum(1))
    grp = gid.repeat(nc).repeat_interleave(n_g.flatten())
    idx = (
        torch.cat([torch.arange(int(t), device=dev) for t in n_g.sum(1).tolist()])
        if ne
        else torch.zeros(0, dtype=torch.long, device=dev)
    )
    e = blob[cta_e, hb // 4 + idx].long() & 4294967295
    erow, ekl, wv = e >> 25 & 15, e >> 16 & 511, e & 65535
    if not bool(((erow & 7) == grp % 8).all()) or int(e.numel()) != n_esc:
        raise RuntimeError(f'{name}: blob entries misgrouped')
    return cta_e, grp, erow, ekl, wv


def c11_restore(val, tile, chunk, row, kc, w):
    """Write patterns w back into units val [R, C, 32, 32] at (tile, chunk, row in the tile, k in the chunk)."""
    _, inv = c11_slots(val.device)
    slot = inv[row * 64 + kc]
    val[tile, chunk, slot // 32, slot % 32] = w


REL_TOL = 0.0025


def onehot(run, w, per_launch, name, out_dtype=torch.bfloat16):
    """Every column of W as a one-hot input, `per_launch` columns per launch: x = e_i must give out = W[:, i] exactly
    (bf16 weights times 1.0, FP32 accumulate: any decode error shows)."""
    n, k = w.shape
    eye = torch.eye(k, dtype=torch.bfloat16, device=w.device)
    got = torch.empty(k, n, dtype=out_dtype, device=w.device)
    for s in range(0, k, per_launch):
        run(eye[s : s + per_launch], got[s : s + per_launch])
    bad = int((got != w.t().to(out_dtype)).sum())
    if bad:
        raise RuntimeError(f"{name}: one-hot check failed ({bad} of {n * k} weights differ)")


def random_rows(run, w, ms, name, seed=11, rel_tol=REL_TOL, row_tol=0.01, spike_tol=0.00025, out_dtype=torch.bfloat16):
    """Random inputs for each m in ms, the last row a spike (one entry 16.0), against an FP64 reference rounded to
    out_dtype (bf16; an FP32 output, e.g. the router's, is compared unrounded): overall relative error <= rel_tol,
    every row <= row_tol (near-zero rows against a tenth of the mean row norm, as the judge does), the spike row
    <= spike_tol; defaults are a quarter of the judge's tolerances."""
    n, k = w.shape
    gen = torch.Generator(device=w.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w.device)
        x[m - 1].zero_()
        x[m - 1, (11 * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = x.double() @ w.double().T
        if out_dtype == torch.bfloat16:
            ref = ref.to(torch.bfloat16).double()
        out = torch.empty((m, n), dtype=out_dtype, device=w.device)
        run(x, out)
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if (
            not bool(torch.isfinite(out).all())
            or float(diff.norm() / ref.norm()) > rel_tol
            or float(rows.max()) > row_tol
            or float(rows[m - 1]) > spike_tol
        ):
            raise RuntimeError(f"{name}: random inputs (m = {m}) outside the verification tolerance")


def esc_lists(esc, thread_of, threads, kc):
    """The c12 escapes (tile, chunk, lane, value, xor7) as per-thread lists: int32 [threads * cap], each sorted by
    stage and padded with -1 (the end marker); cap = a multiple of 4 above the longest list (the cursor loads 4 entries
    at a time). Entry: stage << 17 | lane << 12 | reg << 8 | half << 7 | xor7 with reg = value // 2, half = value % 2.
    thread_of(tile, chunk, lane) -> (slot, stage, key): the decoding thread, the chunk's stage in its range, and the
    key a thread's list is sorted by (the stage, or a value in the same order). kc: k64 chunks per row.
    The kernel applies a thread's escapes of one stage together, so their order is free; argsort leaves it
    implementation-defined, so the sort gets one fixed input order, (tile, chunk, k16 step, lane, value in the step),
    and the lists are reproducible byte for byte."""
    esc = [t.long() for t in esc[:5]]
    o = torch.argsort(((esc[0] * kc + esc[1]) * 4 + esc[3] // 8) * 256 + esc[2] * 8 + esc[3] % 8)
    tile, chunk, lane, value, xor7 = (t[o] for t in esc)
    slot, stage, key = thread_of(tile, chunk, lane)
    o = torch.argsort(slot * 65536 + key)
    slot, ent = slot[o], (stage << 17 | lane << 12 | value // 2 << 8 | value % 2 << 7 | xor7)[o]
    rank = torch.arange(len(slot), device=slot.device) - torch.searchsorted(slot, slot)
    cap = (int(rank.max()) + 1 if len(rank) else 0) // 4 * 4 + 4
    lists = torch.full((threads * cap,), -1, dtype=torch.int32, device=slot.device)
    lists[slot * cap + rank] = ent.int()
    return lists, cap


def check_lists(lists, cap, esc, origin, kc, name):
    """The lists hold exactly the escapes (each once, in its own thread's list); raises otherwise. origin(slot, stage)
    -> (tile, chunk): the inverse of esc_lists' thread_of."""
    idx = (lists != -1).nonzero().flatten()
    e, slot = lists[idx].long(), idx // cap
    lane = slot % 32
    tile, chunk = origin(slot, e >> 17)
    got = torch.stack([tile, chunk, lane, 2 * (e >> 8 & 15) + (e >> 7 & 1), e & 127])
    want = torch.stack([t.long() for t in esc[:5]])

    def ordered(t):
        return t[:, torch.argsort(((t[0] * kc + t[1]) * 32 + t[2]) * 32 + t[3])]

    if not (torch.equal(e >> 12 & 31, lane) and torch.equal(ordered(got), ordered(want))):
        raise RuntimeError(f"{name}: escape lists do not hold the escapes exactly")


def check_c12_kernel(run, w, m, name):
    """GPU check of a c12 kernel that takes exactly m rows, run(x) -> out: every column of W as a one-hot input
    (muse_kernels.verify.onehot, exact), then random rows (plain, with 1% of the columns scaled by 30, plain) against
    an FP64 reference: relative L2 <= 4e-3 and every row <= 8e-3; raises on any failure."""
    k = w.shape[1]
    onehot(lambda x, out: out.copy_(run(x)), w, m, name)
    gen = torch.Generator(device=w.device).manual_seed(1234)
    for scale in (1.0, 30.0, 1.0):
        x = torch.randn((m, k), generator=gen, device=w.device)
        if scale != 1.0:
            x[:, torch.randperm(k, generator=gen, device=w.device)[: k // 100]] *= scale
        x = x.to(torch.bfloat16)
        got, ref = run(x).double(), x.double() @ w.double().t()
        err = float((got - ref).norm() / ref.norm())
        row = float(((got - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
        if not (torch.isfinite(got).all() and err <= 4e-3 and row <= 8e-3):
            raise RuntimeError(f"{name}: random check failed (rel L2 {err:.3e}, worst row {row:.3e})")


def sw128_tiles(w):
    """W [n, k] -> [n / 64 row tiles][k / 64 k tiles][64 rows][64 k], contiguous: in each 64 x 64 tile the 16-byte
    chunk c of row r holds chunk c ^ (r % 8) of that row."""
    n, k = w.shape
    col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(64, device=w.device)[:, None] & 7) * 8
    return (
        w.reshape(n // 64, 64, k // 64, 64)
        .permute(0, 2, 1, 3)
        .gather(-1, col.expand(n // 64, k // 64, 64, 64))
        .contiguous()
    )


def hilo_tiles(w):
    """W fp32 [n, k] -> bf16 [n / 64 row blocks][k / 64 k blocks][hi, lo][64 rows][64 k], viewed as [-1, 64]: the hi
    and lo tiles of each (row block, k block) adjacent, in the order a 2D tensor map of box 64 x 128 (hi rows, then lo
    rows) loads them."""
    n, k = w.shape
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    return (
        torch.stack([p.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3) for p in (hi, lo)], dim=2)
        .contiguous()
        .view(-1, 64)
    )


def build_all(builders: list) -> list:
    """Run the zero-argument callables (e.g. `lambda: qkv1_build(pdl=True)`) concurrently and return their results in
    order; the first failure is re-raised. Threads suffice: load_inline runs nvcc / ninja in subprocesses."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max(1, len(builders))) as ex:
        return [f.result() for f in [ex.submit(b) for b in builders]]


STAGE = 256
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def nibbles(codes):
    """uint8 [..., K/2] -> uint8 [..., K]: one E2M1 code per entry, low nibble first."""
    return torch.stack((codes & 0xF, codes >> 4), -1).reshape(*codes.shape[:-1], codes.shape[-1] * 2)


def pack_nibbles(nib):
    """The inverse of nibbles: uint8 [..., K] (values < 16) -> uint8 [..., K/2]."""
    return (nib[..., 0::2] | (nib[..., 1::2] << 4)).to(torch.uint8)


def dequantize(codes, sf, gs):
    """FP32 [..., K] = e2m1(code) * block scale * tensor scale (sf float8_e4m3fn [..., K/16], gs a scalar)."""
    nib = nibbles(codes).long()
    mag = torch.tensor(E2M1, dtype=torch.float32, device=codes.device)[nib & 7]
    v = torch.where(nib >= 8, -mag, mag)
    k = v.shape[-1]
    v = v.view(*v.shape[:-1], k // 16, 16) * (sf.float() * torch.as_tensor(gs, dtype=torch.float32)).unsqueeze(-1)
    return v.view(*v.shape[:-2], k)


def kperm_pos(k):
    """KPERM position of k inside its stage (int or integer tensor): the formula the kernels use."""
    return ((k >> 2) & 3) * 64 + ((k >> 4) & 3) * 16 + ((k >> 1) & 1) * 8 + (k >> 6) * 2 + (k & 1)


def kperm_src(k, device=None):
    """LongTensor [k]: the original k held by each KPERM position (k a multiple of STAGE)."""
    if k % STAGE:
        raise ValueError(f"KPERM: K = {k} is not a multiple of {STAGE}")
    p = torch.arange(STAGE, device=device)
    lg, j, q, t, e = p >> 6, (p >> 4) & 3, (p >> 3) & 1, (p >> 1) & 3, p & 1
    src = 16 * (4 * t + j) + 4 * lg + 2 * q + e
    return (torch.arange(0, k, STAGE, device=device)[:, None] + src[None, :]).reshape(-1)


def kperm_codes(codes):
    """Packed E2M1 codes uint8 [rows, K/2] -> the same codes with K permuted inside every stage (KPERM), checked
    exact by the inverse (kperm_pos): RuntimeError if any code moved elsewhere."""
    nib = nibbles(codes)
    k = nib.shape[-1]
    out = pack_nibbles(nib[..., kperm_src(k, codes.device)])
    ks = torch.arange(k, device=codes.device)
    if not torch.equal(nibbles(out)[..., ks - ks % STAGE + kperm_pos(ks % STAGE)], nib):
        raise RuntimeError("KPERM: the code permutation is not exact")
    return out


CUH_PTX = r"""// PTX wrappers shared by the kernels; force-inlined (SASS as with private copies).
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define MUSE_DEV __device__ __forceinline__

MUSE_DEV int4 ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

MUSE_DEV uint32_t lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// PDL: x may be the previous kernel's output, so a coherent load, not .nc.
MUSE_DEV uint4 ldx(const void* p) {
  uint4 v;
#ifdef MUSE_PDL
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
  return v;
}

MUSE_DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

MUSE_DEV void mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

MUSE_DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

MUSE_DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

MUSE_DEV bool mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
      " selp.u32 %0, 1, 0, p;\n}"
      : "=r"(ok)
      : "r"(bar)
      : "memory");
  return ok != 0;
}

MUSE_DEV void st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(ra),
               "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar)
               : "memory");
}

MUSE_DEV void add4(float4& a, const float4& b) {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
}

MUSE_DEV float4 shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

__device__ __noinline__ void never(void* p) { asm volatile("trap;"); }

// Never taken (needs m >= 0x7fffffff), unprovable: the loads above issue where written (v18's idiom).
MUSE_DEV void order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never(p);
}"""


CUH_C11 = r"""// c11 decode to mma.sync A fragments. Adapted from v18: its c11 GEMVs' decode.
#pragma once

MUSE_DEV void dec11(uint32_t L0, uint32_t L1, uint32_t sl, uint32_t sh, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t hlo = prmt(T0, T1, sl);
  const uint32_t hhi = prmt(T0, T1, sh);
  a[0] = prmt(L0, hlo, 0x5140u);
  a[1] = prmt(L0, hlo, 0x7362u);
  a[2] = prmt(L1, hhi, 0x5140u);
  a[3] = prmt(L1, hhi, 0x7362u);
}"""


CUH_MEMORY_ORDER = r"""// Loads with cache hints and the global timer; force-inlined.
#pragma once

MUSE_DEV uint32_t ld_nc_noalloc_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

MUSE_DEV uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return t;
}"""


CUH_MBARRIER = r"""// mbarrier init, expect_tx, waits by parity and the init fence; force-inlined.
#pragma once

MUSE_DEV void mbarrier_init(uint32_t b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
MUSE_DEV void mbarrier_arrive_expect_tx(uint32_t b, int n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
MUSE_DEV void mbarrier_wait_parity(uint32_t b, int ph) {
  asm volatile(
      "{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; "
      "@!p bra wait; }" ::"r"(b),
      "r"(ph)
      : "memory");
}
MUSE_DEV void fence_mbarrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }

MUSE_DEV void mbarrier_wait_bounded(uint32_t bar) {
  if (mbar_try(bar)) return;
  const uint64_t t0 = globaltimer();
  while (!mbar_try(bar))
    if (globaltimer() - t0 > 20000000ull) __trap();
}"""


CUH_CLUSTER = r"""// Thread block cluster: rank, mapa and the cluster barrier; force-inlined.
#pragma once

MUSE_DEV uint32_t cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

MUSE_DEV uint32_t mapa_nonvolatile(uint32_t a, int r) {
  uint32_t b;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(a), "r"(r));
  return b;
}

MUSE_DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
MUSE_DEV void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }"""


CUH_COPY_ASYNC = r"""// Bulk asynchronous copies; force-inlined.
#pragma once

MUSE_DEV void cp_async_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}"""


CUH_C12 = r"""// c12 decode to mma.sync A fragments: 'or_bytes' (base B a multiple of 8: B | d) and 'lut' forms.
#pragma once

// L0 / L1: low bytes of values 0-3 / 4-7; C: per byte sign + exponent offset d; T0: B per byte.
MUSE_DEV void dec_or(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) | T0;
  const uint32_t high_high = (rotated & 0x87878787u) | T0;
  a[0] = prmt(L0, low_high, 0x5140u);
  a[1] = prmt(L0, low_high, 0x7362u);
  a[2] = prmt(L1, high_high, 0x5140u);
  a[3] = prmt(L1, high_high, 0x7362u);
}

// 1536 B unit: 16 rows x 64 k, 3 int4 per lane.
MUSE_DEV void decode_or(const int4 (&u)[3], uint32_t (&A)[16], uint32_t T0) {
  dec_or(u[0].x, u[0].y, u[2].x, T0, A + 0);
  dec_or(u[0].z, u[0].w, u[2].y, T0, A + 4);
  dec_or(u[1].x, u[1].y, u[2].z, T0, A + 8);
  dec_or(u[1].z, u[1].w, u[2].w, T0, A + 12);
}

// Escape entry: seq << 18 | lane << 13 | reg << 8 | half << 7 | xor7.
MUSE_DEV void patch(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// 'lut' (v18's o GEMVs): high byte = table T0:T1 (byte d = base + d) permuted by each nibble's offset d, OR its sign.
MUSE_DEV void dec_lut(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = prmt(T0, T1, cm);
  const uint32_t hhi = prmt(T0, T1, cm >> 16);
  a[0] = prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

MUSE_DEV void decode_lut(const int4 (&u)[3], uint32_t (&A)[16], uint32_t T0, uint32_t T1) {
  dec_lut(u[0].x, u[0].y, u[2].x, T0, T1, A + 0);
  dec_lut(u[0].z, u[0].w, u[2].y, T0, T1, A + 4);
  dec_lut(u[1].x, u[1].y, u[2].z, T0, T1, A + 8);
  dec_lut(u[1].z, u[1].w, u[2].w, T0, T1, A + 12);
}"""


CUH_WGMMA = r"""// sm_90a TMA / wgmma / mbarrier helpers; force-inlined (SASS as with private copies).
#pragma once
#include <cuda.h>

MUSE_DEV void mbar_wait_cta(uint32_t b, uint32_t ph) {
  asm volatile(
      "{\n.reg .pred p;\nRW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RW_%=;\n}\n" ::"r"(b),
      "r"(ph)
      : "memory");
}
MUSE_DEV uint32_t mbar_test(uint32_t b, uint32_t ph) {
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r)
               : "r"(b), "r"(ph)
               : "memory");
  return r;
}
MUSE_DEV void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(b) : "memory");
}
MUSE_DEV void mbar_arrive_relaxed(uint32_t b) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" ::"r"(b) : "memory");
}

MUSE_DEV void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], "
      "%4;\n" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
MUSE_DEV void tma_2d(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, "
      "{%2, %3}], [%4], %5;\n" ::"r"(dst),
      "l"((unsigned long long)tm), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}
MUSE_DEV void tma_3d(uint32_t d, const void* map, int row, int kb, uint32_t b, uint64_t p) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0],[%1,{0,%2,%3}],[%4],%5;" ::"r"(d),
      "l"(map), "r"(row), "r"(kb), "r"(b), "l"(p)
      : "memory");
}

MUSE_DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a)
               : "memory");
  return v;
}
MUSE_DEV uint4 lde4(const uint32_t* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// K-major SW128 tiles, 1024 B per 8-row group; LBO 1 for the register-A kernels.
MUSE_DEV uint64_t sw128_desc_lbo1(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
MUSE_DEV uint64_t sw128_desc(uint32_t a) {
  return uint64_t((a & 0x3ffff) >> 4) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}

// No reordering of accumulators / A registers around an async wgmma.
template <int N>
MUSE_DEV void fence_acc(float (&D)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(D[i])::"memory");
}
MUSE_DEV void fence_a(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i])::"memory");
}

// WGMMA_D<R>: operands %0 .. %(R - 1) (others from %R); WGMMA_ACC<R>(D): "+f" D[0 .. R - 1].
#define WGMMA_D16 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define WGMMA_D32 WGMMA_D16 ", %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define WGMMA_D64                                                                    \
  WGMMA_D32                                                                          \
  ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47" \
  ", %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define WGMMA_D48 WGMMA_D32 ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define WGMMA_D80 WGMMA_D64 ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define WGMMA_D96 WGMMA_D80 ", %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define WGMMA_D112 \
  WGMMA_D96        \
  ", %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111"
#define WGMMA_D128                                                                               \
  WGMMA_D64                                                                                      \
  ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"             \
  ", %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"             \
  ", %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111" \
  ", %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
#define WGMMA_ACC4(D, i) "+f"((D)[(i)]), "+f"((D)[(i) + 1]), "+f"((D)[(i) + 2]), "+f"((D)[(i) + 3])
#define WGMMA_ACC16_AT(D, i) WGMMA_ACC4(D, i), WGMMA_ACC4(D, (i) + 4), WGMMA_ACC4(D, (i) + 8), WGMMA_ACC4(D, (i) + 12)
#define WGMMA_ACC16(D) WGMMA_ACC16_AT(D, 0)
#define WGMMA_ACC32(D) WGMMA_ACC16_AT(D, 0), WGMMA_ACC16_AT(D, 16)
#define WGMMA_ACC48(D) WGMMA_ACC32(D), WGMMA_ACC16_AT(D, 32)
#define WGMMA_ACC64(D) WGMMA_ACC32(D), WGMMA_ACC16_AT(D, 32), WGMMA_ACC16_AT(D, 48)
#define WGMMA_ACC80(D) WGMMA_ACC64(D), WGMMA_ACC16_AT(D, 64)
#define WGMMA_ACC96(D) WGMMA_ACC80(D), WGMMA_ACC16_AT(D, 80)
#define WGMMA_ACC112(D) WGMMA_ACC96(D), WGMMA_ACC16_AT(D, 96)
#define WGMMA_ACC128(D) \
  WGMMA_ACC64(D), WGMMA_ACC16_AT(D, 64), WGMMA_ACC16_AT(D, 80), WGMMA_ACC16_AT(D, 96), WGMMA_ACC16_AT(D, 112)

// scd = 0 overwrites D.
MUSE_DEV void wgmma_rs_m64n32(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {" WGMMA_D16
      "}, {%16, %17, %18, %19}, %20, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC16(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n64(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" WGMMA_D32
      "}, {%32, %33, %34, %35}, %36, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC32(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n128(float (&D)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
                               int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" WGMMA_D64
      "}, {%64, %65, %66, %67}, %68, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC64(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n96(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {" WGMMA_D48
      "}, {%48, %49, %50, %51}, %52, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC48(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n160(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {" WGMMA_D80
      "}, {%80, %81, %82, %83}, %84, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC80(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n192(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {" WGMMA_D96
      "}, {%96, %97, %98, %99}, %100, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC96(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n224(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {" WGMMA_D112
      "}, "
      "{%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
      : WGMMA_ACC112(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_ss_m64n32(float* a, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {" WGMMA_D16 "}, %16, %17, 1, 1, 1, 0, 0;"
               : WGMMA_ACC16(a)
               : "l"(da), "l"(db));
}
MUSE_DEV void wgmma_ss_m64n64(float* a, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" WGMMA_D32 "}, %32, %33, 1, 1, 1, 0, 0;"
               : WGMMA_ACC32(a)
               : "l"(da), "l"(db));
}
MUSE_DEV void wgmma_ss_m64n128(float* a, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" WGMMA_D64 "}, %64, %65, 1, 1, 1, 0, 0;"
               : WGMMA_ACC64(a)
               : "l"(da), "l"(db));
}
MUSE_DEV void wgmma_ss_m64n256(float* a, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {" WGMMA_D128 "}, %128, %129, 1, 1, 1, 0, 0;"
               : WGMMA_ACC128(a)
               : "l"(da), "l"(db));
}
MUSE_DEV uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

// c12 (layout 5, 'paired_rot'): H[2q] = hi bytes of values 0-3 of step q, H[2q+1] of 4-7; Tb = base per byte.
MUSE_DEV void hi8(const uint4& c, uint32_t Tb, uint32_t* H) {
  H[0] = (c.x & 0x87878787u) + Tb;
  H[1] = (__funnelshift_r(c.x, c.x, 4) & 0x87878787u) + Tb;
  H[2] = (c.y & 0x87878787u) + Tb;
  H[3] = (__funnelshift_r(c.y, c.y, 4) & 0x87878787u) + Tb;
  H[4] = (c.z & 0x87878787u) + Tb;
  H[5] = (__funnelshift_r(c.z, c.z, 4) & 0x87878787u) + Tb;
  H[6] = (c.w & 0x87878787u) + Tb;
  H[7] = (__funnelshift_r(c.w, c.w, 4) & 0x87878787u) + Tb;
}
MUSE_DEV void prmt_a(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = prmt(q0.x, H[0], 0x5140);
  A[1] = prmt(q0.x, H[0], 0x7362);
  A[2] = prmt(q0.y, H[1], 0x5140);
  A[3] = prmt(q0.y, H[1], 0x7362);
  A[4] = prmt(q0.z, H[2], 0x5140);
  A[5] = prmt(q0.z, H[2], 0x7362);
  A[6] = prmt(q0.w, H[3], 0x5140);
  A[7] = prmt(q0.w, H[3], 0x7362);
  A[8] = prmt(q1.x, H[4], 0x5140);
  A[9] = prmt(q1.x, H[4], 0x7362);
  A[10] = prmt(q1.y, H[5], 0x5140);
  A[11] = prmt(q1.y, H[5], 0x7362);
  A[12] = prmt(q1.z, H[6], 0x5140);
  A[13] = prmt(q1.z, H[6], 0x7362);
  A[14] = prmt(q1.w, H[7], 0x5140);
  A[15] = prmt(q1.w, H[7], 0x7362);
}
// Entry: stage << 17 | lane << 12 | reg << 8 | half << 7 | xor7. asm volatile: never if-converted.
MUSE_DEV void xor8(uint32_t* H, uint32_t nx) {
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

// Host tensor maps (no -lcuda): 0, the CUresult or -100 (no encoder).
using TiledEncoder = decltype(&cuTensorMapEncodeTiled);
[[maybe_unused]] static inline TiledEncoder tiled_encoder() {
  static TiledEncoder encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q) !=
        cudaSuccess)
      encode = nullptr;
  }
  return encode;
}
[[maybe_unused]] static inline int tensor_map_2d(CUtensorMap* m, const void* ptr, CUtensorMapDataType dt, int esz,
                                                 uint64_t inner, uint64_t outer, uint32_t bi, uint32_t bo,
                                                 CUtensorMapL2promotion l2) {
  const TiledEncoder enc = tiled_encoder();
  if (!enc) return -100;
  cuuint64_t dims[2] = {inner, outer};
  cuuint64_t strides[1] = {inner * (uint64_t)esz};
  cuuint32_t box[2] = {bi, bo};
  cuuint32_t es[2] = {1, 1};
  return int(enc(m, dt, 2, (void*)ptr, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// bf16 [rows, 1024] as (64 k, rows, 16 k-chunks).
[[maybe_unused]] static inline int tensor_map_3d(CUtensorMap* tm, const void* ptr, int rows, int box, int bk) {
  const TiledEncoder encode = tiled_encoder();
  if (!encode) return -100;
  uint64_t dims[] = {64, uint64_t(rows), 16}, stride[] = {2048, 128};
  uint32_t b[] = {64, uint32_t(box), uint32_t(bk / 64)}, es[] = {1, 1, 1};
  return int(encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, stride, b, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}"""


CUH_C12_RS = r"""// c12 decode to wgmma register-A high bytes, OR form; force-inlined.
#pragma once

MUSE_DEV void hi8_or(const uint4& c, uint32_t Tb, uint32_t* H) {
  H[0] = (c.x & 0x87878787u) | Tb;
  H[1] = (__funnelshift_r(c.x, c.x, 4) & 0x87878787u) | Tb;
  H[2] = (c.y & 0x87878787u) | Tb;
  H[3] = (__funnelshift_r(c.y, c.y, 4) & 0x87878787u) | Tb;
  H[4] = (c.z & 0x87878787u) | Tb;
  H[5] = (__funnelshift_r(c.z, c.z, 4) & 0x87878787u) | Tb;
  H[6] = (c.w & 0x87878787u) | Tb;
  H[7] = (__funnelshift_r(c.w, c.w, 4) & 0x87878787u) | Tb;
}"""


CUH_WGMMA_RS = r"""// The register-A wgmma by token-tile width; force-inlined.
#pragma once

template <int NT, int R>
MUSE_DEV void wgmma_rs_m64n(float (&D)[R], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t d, int scd) {
  static_assert(R == NT / 2, "accumulators");
  if constexpr (NT == 32)
    wgmma_rs_m64n32(D, a0, a1, a2, a3, d, scd);
  else if constexpr (NT == 64)
    wgmma_rs_m64n64(D, a0, a1, a2, a3, d, scd);
  else if constexpr (NT == 96)
    wgmma_rs_m64n96(D, a0, a1, a2, a3, d, scd);
  else if constexpr (NT == 128)
    wgmma_rs_m64n128(D, a0, a1, a2, a3, d, scd);
  else if constexpr (NT == 160)
    wgmma_rs_m64n160(D, a0, a1, a2, a3, d, scd);
  else if constexpr (NT == 192)
    wgmma_rs_m64n192(D, a0, a1, a2, a3, d, scd);
  else
    wgmma_rs_m64n224(D, a0, a1, a2, a3, d, scd);
}"""


CUH_WGMMA_ACC = r"""// wgmma accumulator fragments: split-K combine via shared memory, bf16 store; force-inlined.
#pragma once

template <int JQ, int JG, int R>
MUSE_DEV void acc_st_shared(const float (&D)[R], uint32_t dst, int t) {
#pragma unroll
  for (int jj = 0; jj < JG; jj++)
    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst + (jj * 128 + t) * 16), "f"(D[4 * (JQ + jj)]),
                 "f"(D[4 * (JQ + jj) + 1]), "f"(D[4 * (JQ + jj) + 2]), "f"(D[4 * (JQ + jj) + 3])
                 : "memory");
}
template <int JQ, int JG, int R>
MUSE_DEV void acc_add_shared(float (&D)[R], uint32_t src, int t) {
#pragma unroll
  for (int jj = 0; jj < JG; jj++) {
    float4 a;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w)
                 : "r"(src + (jj * 128 + t) * 16)
                 : "memory");
    D[4 * (JQ + jj)] += a.x;
    D[4 * (JQ + jj) + 1] += a.y;
    D[4 * (JQ + jj) + 2] += a.z;
    D[4 * (JQ + jj) + 3] += a.w;
  }
}
template <int JO, int JG, int LD, int R>
MUSE_DEV void acc_store_bf16(const float (&D)[R], __nv_bfloat16* out, int lane, float sc) {
  const int g8 = lane >> 2, tq = lane & 3;
  const bool odd = (g8 & 1) != 0;
#pragma unroll
  for (int jj = 0; jj < JG; jj++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float e0 = D[4 * (JO + jj) + 2 * h] * sc, e1 = D[4 * (JO + jj) + 2 * h + 1] * sc;
      const float r = __shfl_xor_sync(0xffffffffu, odd ? e0 : e1, 4);
      const uint32_t pk = odd ? pack_bf16x2(r, e1) : pack_bf16x2(e0, r);
      const int tok = 8 * (JO + jj) + 2 * tq + (odd ? 1 : 0);
      asm volatile("st.global.b32 [%0], %1;\n" ::"l"(out + (size_t)tok * LD + 8 * h), "r"(pk) : "memory");
    }
}"""


CUH_TMA = r"""// TMA helpers of the v18-derived router kernels; force-inlined.
#pragma once
#include <cuda.h>

// 128B-swizzled K-major tile, 1024 B between 8-row groups.
MUSE_DEV uint64_t wgmma_desc(uint32_t a) {
  return (uint64_t)((a & 0x3ffff) >> 4) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
MUSE_DEV void tma_load(uint32_t dst, const void* tm, int k, int r, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(
          dst),
      "l"(tm), "r"(k), "r"(r), "r"(bar)
      : "memory");
}

// Host: BF16 map, box 64 x box, 128B swizzle; 0, the driver's error or -100 (no encoder).
typedef CUresult (*TensorMapEncode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                    const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                    CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int tensor_map(CUtensorMap* tm, int64_t p, int inner, int outer, int box, int promo) {
  static TensorMapEncode enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) !=
            cudaSuccess ||
        !enc)
      return -100;
  }
  cuuint64_t dims[2] = {(uint64_t)inner, (uint64_t)outer}, stride[1] = {(uint64_t)inner * 2};
  cuuint32_t sz[2] = {64, (uint32_t)box}, es[2] = {1, 1};
  const CUtensorMapL2promotion l2 = promo == 64    ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
                                    : promo == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                    : promo == 0   ? CU_TENSOR_MAP_L2_PROMOTION_NONE
                                                   : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  return (int)enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, sz, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}"""


CUH_MMA_STORE = r"""// mma.sync accumulator stores; force-inlined.
#pragma once

MUSE_DEV void mma_store_bf16(__nv_bfloat16* out, int N, int bx, int idx, float4 v, float osc) {
  const int ln = idx & 31, n = idx >> 5, t = n * 8 + 2 * (ln & 3), r0 = bx * 16 + (ln >> 2);
  out[(size_t)t * N + r0] = __float2bfloat16_rn(v.x * osc);
  out[(size_t)(t + 1) * N + r0] = __float2bfloat16_rn(v.y * osc);
  out[(size_t)t * N + r0 + 8] = __float2bfloat16_rn(v.z * osc);
  out[(size_t)(t + 1) * N + r0 + 8] = __float2bfloat16_rn(v.w * osc);
}"""


LOG2E = 1.4426950408889634
NSDIV = 128


def rope_invf(theta, device):
    """RoPE inverse frequencies exactly as the reference builds them (fp32, the 32 pairs of head dim 64); theta 0: the
    kernels apply no rotation (the table is then ones)."""
    t = theta if theta else 1.0
    return (1.0 / (t ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()


COMMON_CUH = r"""// Device helpers shared by b1d, b1h, bds, vc and d1f (all __forceinline__).
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float sig_fast(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * x));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return r;
}
__device__ __forceinline__ void rope_cs2(float invf, int pos, float& sn, float& cs) {
  const float ang = (float)pos * invf;
  const double a = (double)ang, k = rint(a * 0.15915494309189535);
  __sincosf((float)(a - k * 6.283185307179586), &sn, &cs);
}
__device__ __forceinline__ uint32_t e2h(uint32_t two) {
  __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xffff), __NV_E4M3);
  return *(uint32_t*)&r;
}
__device__ __forceinline__ uint32_t pk(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *(uint32_t*)&h;
}
__device__ __forceinline__ uint32_t pk8(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\ncvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\nmov.b32 %0, "
      "{l, h};\n}\n"
      : "=r"(r)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
__device__ __forceinline__ uint32_t f8x4(float a, float b, float c, float d) {
  __nv_fp8_e4m3 fa(a), fb(b), fc(c), fd(d);
  return (uint32_t)fa.__x | ((uint32_t)fb.__x << 8) | ((uint32_t)fc.__x << 16) | ((uint32_t)fd.__x << 24);
}
__device__ __forceinline__ uint64_t gdesc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t gdesc_sw64(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62);
}
template <int ACC>
__device__ __forceinline__ void ss8(float* d, uint64_t da, uint64_t db) {
  if constexpr (ACC == 0)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, 0, 1, 1;\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "l"(da), "l"(db));
  else
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, 1, 1, 1;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "l"(da), "l"(db));
}
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void stsm4t(uint32_t a, const uint32_t* r) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(r[0]), "r"(r[1]),
               "r"(r[2]), "r"(r[3])
               : "memory");
}
__device__ __forceinline__ void st_cp8(uint32_t d, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(g) : "memory");
}
__device__ __forceinline__ uint2 st_ld8(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint4 st_ld16(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a)
               : "memory");
  return v;
}"""


# m = 1 qkv_gate: out bf16 [1, 2304] = x @ W.T, W bf16 [2304, 8192] held in c11, a lossless 11-bit format.
#
# c11 stores each weight as its low byte plus a 3-bit code (sign, 2-bit offset in the matrix's most populated 4-exponent
# window). Out-of-window weights (zeros included) are code 0, which decodes to W0 = 2^(2 base - 127); each CTA's escape
# blob (u16 group starts, then u32 entries w | k << 16 | row << 25), bulk-copied into shared memory, lets each lane add
# -W0 * sum x + sum w * x for its rows. Grid: 144 row tiles x 2 K halves as clusters of 2 CTAs x 8 warps, one 16 x 512
# tile per warp, two chunks in flight (pinned by a never-taken clock branch), byte-permute decode into mma.sync A
# fragments, the escape correction under the loads, FP32 partials reduced in shared memory and pushed rank 1 -> rank 0
# by
# st.async. Bound by the weight stream. Prepare proves the format exact (CPU decode) and checks every one-hot column and
# a
# random input on the GPU.
#
# Adapted from v18: its small-m register-direct mma.sync GEMV (prmt decode, cluster split-K).

qkv_c11_gemv_CUDA = (
    r"""// m = 1 qkv_gate: out bf16 [1, 2304] = x bf16 [1, 8192] @ W.T, W bf16 [2304, 8192] in the
// lossless c11 format. Adapted from v18: its small-m register-direct mma.sync GEMV.
"""
    + CUH_PTX
    + r"""
"""
    + CUH_C11
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""
"""
    + CUH_CLUSTER
    + r"""
"""
    + CUH_COPY_ASYNC
    + r"""

#ifdef MUSE_PDL
// PDL: x read after griddepcontrol.wait, coherent (WFIRST: W and blob copies first); EARLY: launch_dependents earlier.
#endif

// ptx.cuh's never / order_point without the pointer argument (the call is machine code: kept as is).
__device__ __noinline__ void never() { asm volatile("trap;"); }
// Never taken (bb is a multiple of 16), unprovable: the loads above issue where written.
MUSE_DEV void order_point_bb(uint32_t bb) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & bb) == 0x7fffffffu) never();
}
// Bounded (1 s, not ptx.cuh's 20 ms mbar_wait_bounded): a broken transaction count traps instead of hanging.
MUSE_DEV void mbar_wait_1s(uint32_t bar) {
  if (mbar_try(bar)) return;
  uint64_t t0, t1;
  t0 = globaltimer();
  do {
    t1 = globaltimer();
    if (t1 - t0 > 1000000000ull) __trap();  // 1 s: a real hang still traps; no false trap under profiler replay
  } while (!mbar_try(bar));
}

// Escaped weights are stored as zeros and decode to W0 = 2^(2 base - 127); the CTA's blob (u16 starts per (warp, row
// pair), then u32 w | k << 16 | row << 25) adds -W0 sum x + sum w x per row.
__global__ void __launch_bounds__(256)
    qkv_c11_gemv_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                        __nv_bfloat16* __restrict__ out, const unsigned char* __restrict__ blob, uint32_t T0,
                        int blob_bytes) {
  constexpr int NW = 8, KU = 8, NRT = 144, G = NRT * 2 * NW, CH = 88, HB = 144;
  const uint32_t T1 = T0 | 0x80808080u;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar, s_rbar;
  __shared__ float s_recv[16];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x, rank = blockIdx.y;
  const int cta = rank * NRT + rt;
  const int gw = cta * NW + warp;
  float* part = reinterpret_cast<float*>(smem);  // [3][8 K-warps][16 rows]: acc, -W0 sum x, sum w x
  unsigned char* xsm = smem + 1536;              // x slice of this CTA [4096]
  unsigned char* bsm = xsm + 2 * NW * KU * 64;   // escape blob
  const uint32_t bar = smem_u32(&s_bar), rbar = smem_u32(&s_rbar);

  uint4 xs[2];
#ifdef MUSE_PDL
  auto load_x = [&]() {
    // x and out are ours from here (no global write before)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (MUSE_PDL_EARLY == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const __nv_bfloat16* xp = x + (size_t)(rank * NW + warp) * KU * 64 + (lane & 3) * 16 + (lane >> 2) * 64;
    xs[0] = ldx(xp);
    xs[1] = ldx(xp + 8);
  };
  if constexpr (MUSE_PDL_EARLY == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if constexpr (!MUSE_PDL_WFIRST) load_x();
#else
  {
    const __nv_bfloat16* xp = x + (size_t)(rank * NW + warp) * KU * 64 + (lane & 3) * 16 + (lane >> 2) * 64;
    xs[0] = ldx(xp);
    xs[1] = ldx(xp + 8);
  }
#endif
  int4 w[2][3];
  const int4* qp = wp + (size_t)gw * CH + lane;  // bumped by one step's stride per load
  auto load = [&](int s) {
    w[s][0] = ldw(qp);
    w[s][1] = ldw(qp + 32);
    const uint32_t* cw = reinterpret_cast<const uint32_t*>(qp - lane + 64) + lane;
    w[s][2].x = (int)ld_nc_noalloc_u32(cw);
    w[s][2].y = (int)ld_nc_noalloc_u32(cw + 32);
    w[s][2].z = (int)ld_nc_noalloc_u32(cw + 64);
    qp += (size_t)G * CH;
  };
  load(0);
  load(1);
  // Set-up on the last warps, after their loads (late-issuing loads stay late).
  if (tid == 32 * (NW - 1)) {  // escape blob (needed after step 1)
    mbarrier_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n fence.proxy.async.shared::cta;" ::: "memory");
    mbarrier_arrive_expect_tx(bar, (uint32_t)blob_bytes);
    cp_async_bulk(smem_u32(bsm), blob + (size_t)cta * blob_bytes, (uint32_t)blob_bytes, bar);
  }
  if (tid == 32 * (NW - 2) && rank == 0) {  // the cluster push barrier
    mbarrier_init(rbar, 1);
    mbarrier_arrive_expect_tx(rbar, 64u);
    fence_mbarrier_init();
  }
#ifdef MUSE_PDL
  if constexpr (MUSE_PDL_WFIRST) load_x();
#endif
  __syncthreads();
  cluster_arrive_relaxed();

  const uint16_t* hdr = reinterpret_cast<const uint16_t*>(bsm);
  const uint32_t* ent = reinterpret_cast<const uint32_t*>(bsm + HB);
  const int gi = warp * 8 + (lane >> 2);
  float c0 = 0.f, c1 = 0.f, s0 = 0.f, s1 = 0.f;
  auto correct = [&]() {
    mbar_wait_1s(bar);
    const int eb = hdr[gi], ee = hdr[gi + 1];
    const uint16_t* xk = reinterpret_cast<const uint16_t*>(xsm) + warp * KU * 64;
    int i = eb + (lane & 3);
    for (; i + 4 < ee; i += 8) {
      const uint32_t ea = ent[i], eb2 = ent[i + 4];
      const float xa = __uint_as_float((uint32_t)xk[(ea >> 16) & 511u] << 16);
      const float xb = __uint_as_float((uint32_t)xk[(eb2 >> 16) & 511u] << 16);
      const float wa = __uint_as_float(ea << 16), wb = __uint_as_float(eb2 << 16);
      if (ea & (1u << 28)) {
        c1 = fmaf(wa, xa, c1);
        s1 += xa;
      } else {
        c0 = fmaf(wa, xa, c0);
        s0 += xa;
      }
      if (eb2 & (1u << 28)) {
        c1 = fmaf(wb, xb, c1);
        s1 += xb;
      } else {
        c0 = fmaf(wb, xb, c0);
        s0 += xb;
      }
    }
    if (i < ee) {
      const uint32_t ea = ent[i];
      const float xa = __uint_as_float((uint32_t)xk[(ea >> 16) & 511u] << 16);
      const float wa = __uint_as_float(ea << 16);
      if (ea & (1u << 28)) {
        c1 = fmaf(wa, xa, c1);
        s1 += xa;
      } else {
        c0 = fmaf(wa, xa, c0);
        s0 += xa;
      }
    }
#pragma unroll
    for (int d = 1; d <= 2; d <<= 1) {
      c0 += __shfl_xor_sync(0xffffffffu, c0, d);
      c1 += __shfl_xor_sync(0xffffffffu, c1, d);
      s0 += __shfl_xor_sync(0xffffffffu, s0, d);
      s1 += __shfl_xor_sync(0xffffffffu, s1, d);
    }
  };
  auto decode = [&](int s, uint32_t* A) {
    // Quarter q < 3 in word q (3 bits per nibble); quarter 3's bit b in word b's nibble bit 3 (prmt reads bits 0-15).
    const uint32_t C0 = (uint32_t)w[s][2].x, C1 = (uint32_t)w[s][2].y, C2 = (uint32_t)w[s][2].z;
    const uint32_t s3l = ((C0 >> 3) & 0x11111111u) | ((C1 >> 2) & 0x22222222u) | ((C2 >> 1) & 0x44444444u);
    const uint32_t M0 = C0 & 0x77777777u, M1 = C1 & 0x77777777u, M2 = C2 & 0x77777777u;
    dec11(w[s][0].x, w[s][0].y, M0, M0 >> 16, T0, T1, A + 0);
    dec11(w[s][0].z, w[s][0].w, M1, M1 >> 16, T0, T1, A + 4);
    dec11(w[s][1].x, w[s][1].y, M2, M2 >> 16, T0, T1, A + 8);
    dec11(w[s][1].z, w[s][1].w, s3l, s3l >> 16, T0, T1, A + 12);
  };
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};  // two MMA chains (k16 quarters 0-1, 2-3)
  auto bfrag = [&](uint32_t* b, int src) {
    b[0] = __shfl_sync(0xffffffffu, xs[0].x, src);
    b[1] = __shfl_sync(0xffffffffu, xs[0].y, src);
    b[2] = __shfl_sync(0xffffffffu, xs[0].z, src);
    b[3] = __shfl_sync(0xffffffffu, xs[0].w, src);
    b[4] = __shfl_sync(0xffffffffu, xs[1].x, src);
    b[5] = __shfl_sync(0xffffffffu, xs[1].y, src);
    b[6] = __shfl_sync(0xffffffffu, xs[1].z, src);
    b[7] = __shfl_sync(0xffffffffu, xs[1].w, src);
  };
  auto mma4 = [&](const uint32_t* A, const uint32_t* b) {
#pragma unroll
    for (int q = 0; q < 4; ++q) mma(q < 2 ? acc : acc2, A + 4 * q, b[2 * q], b[2 * q + 1]);
  };
  const float W0 = __uint_as_float((T0 & 0xFFu) << 24);
  const int r0 = lane >> 2;
  auto corr_store = [&]() {
    correct();
    if ((lane & 3) == 0) {
      part[128 + warp * 16 + r0] = -W0 * s0;
      part[128 + warp * 16 + r0 + 8] = -W0 * s1;
      part[256 + warp * 16 + r0] = c0;
      part[256 + warp * 16 + r0 + 8] = c1;
    }
  };
  {  // x slice of this warp to smem (the corrections read it)
    uint4* xd = reinterpret_cast<uint4*>(xsm + 2 * (warp * KU * 64 + (lane >> 2) * 64 + (lane & 3) * 16));
    xd[0] = xs[0];
    xd[1] = xs[1];
    __syncwarp();
  }
  // Escape correction after step 1: the first loads' round trips hide its shared-memory loads.
  int src = lane & 3;
#pragma unroll 1
  for (int si = 0; si < KU - 2; si += 2) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      uint32_t A[16];
      decode(s, A);
      load(s);
      order_point_bb((uint32_t)blob_bytes);
      uint32_t b[8];
      bfrag(b, src);
      src += 4;
      mma4(A, b);
    }
    if (si == 0) corr_store();
  }
  {  // step 6
    uint32_t A[16];
    decode(0, A);
    uint32_t b[8];
    bfrag(b, src);
    src += 4;
    mma4(A, b);
  }
  {  // step 7
    uint32_t A[16];
    decode(1, A);
    uint32_t b[8];
    bfrag(b, src);
    mma4(A, b);
  }
#ifdef MUSE_PDL
  if constexpr (MUSE_PDL_EARLY == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#pragma unroll
  for (int c = 0; c < 4; ++c) acc[c] += acc2[c];
  if ((lane & 3) == 0) {
    part[warp * 16 + r0] = acc[0];
    part[warp * 16 + r0 + 8] = acc[2];
  }
  __syncthreads();
  if (warp == 0) {
    // halves by one xor (exact on one-hot rows)
    const int l = lane & 15, h = lane >> 4;
    const float* pp = part + h * 64 + l;
    float p = (pp[0] + pp[16]) + (pp[32] + pp[48]);
    float ca = (pp[128] + pp[144]) + (pp[160] + pp[176]);
    float cb = (pp[256] + pp[272]) + (pp[288] + pp[304]);
    p += __shfl_xor_sync(0xffffffffu, p, 16);
    ca += __shfl_xor_sync(0xffffffffu, ca, 16);
    cb += __shfl_xor_sync(0xffffffffu, cb, 16);
    const float v = (p + ca) + cb;
    cluster_wait();
    if (rank != 0) {
      if (lane < 16)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(
                         mapa(smem_u32(&s_recv[l]), 0)),
                     "f"(v), "r"(mapa(rbar, 0))
                     : "memory");
      return;
    }
    mbar_wait_1s(rbar);
    if (lane < 16) out[rt * 16 + l] = __float2bfloat16_rn(v + s_recv[l]);
  } else {
    cluster_wait();
  }
}

int qkv_c11_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t blob, int64_t t0, int blob_bytes, int64_t stream) {
  const int sm = 1536 + 8192 + blob_bytes;
  static int set = 0;
  if (sm > set) {
    if (cudaFuncSetAttribute(qkv_c11_gemv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess)
      return -6;
    set = sm;
  }
  cudaLaunchConfig_t lc = {};
#ifdef MUSE_PDL
  cudaLaunchAttribute at[2];
#else
  cudaLaunchAttribute at[1];
#endif
  lc.gridDim = dim3(144, 2, 1);
  lc.blockDim = dim3(256, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = 2;
  at[0].val.clusterDim.z = 1;
  lc.attrs = at;
  lc.numAttrs = 1;
#ifdef MUSE_PDL
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  lc.numAttrs = 2;
#endif
  cudaLaunchKernelEx(&lc, qkv_c11_gemv_kernel, reinterpret_cast<const int4*>(wp),
                     reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out),
                     reinterpret_cast<const unsigned char*>(blob), (uint32_t)t0, blob_bytes);
  return (int)cudaGetLastError();
}
"""
)
qkv_c11_gemv_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int qkv_c11_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t blob, int64_t t0, "
    "int blob_bytes, int64_t stream);\n"
)
qkv_c11_gemv_ext = build("qkv_c11_gemv", qkv_c11_gemv_CPP, qkv_c11_gemv_CUDA, ["qkv_c11_gemv_launch"])

qkv_c11_gemv_NRT, qkv_c11_gemv_S, qkv_c11_gemv_NW, qkv_c11_gemv_KU, qkv_c11_gemv_HB = 144, 2, 8, 8, 144
qkv_c11_gemv_G = qkv_c11_gemv_NRT * qkv_c11_gemv_S * qkv_c11_gemv_NW


def qkv_c11_gemv_pack(w):
    """c11: stream-ordered data (escapes stored as code 0 = W0) + per-CTA escape blobs; proved exact."""
    v = units(w, dtype=torch.int64)
    R, C = v.shape[:2]
    dev = v.device
    data, base, inwin = c11_bytes(v)
    nc = R * qkv_c11_gemv_S
    # escapes -> per-CTA blobs, grouped by (warp, row pair g = row & 7)
    er, ec, row, kc, ev = c11_escapes(v, inwin)
    cta = (ec // (qkv_c11_gemv_NW * qkv_c11_gemv_KU)) * R + er
    warp = (ec // qkv_c11_gemv_KU) % qkv_c11_gemv_NW
    kl = (ec % qkv_c11_gemv_KU) * 64 + kc
    blob, ne = c11_blob(
        cta * 64 + warp * 8 + (row & 7), ev | kl << 16 | row << 25, nc, 64, qkv_c11_gemv_HB, "qkv_c11_gemv"
    )
    # exactness proof: escaped slots read W0; with the blob decoded back == W
    val = c11_unpack(data, base)
    if not bool((val[~inwin] == base << 8).all()):
        raise RuntimeError("qkv_c11_gemv: escaped slots do not decode to W0")
    cta_e, grp, erow, ekl, wv = c11_blob_entries(blob, 64, qkv_c11_gemv_HB, ne, int((~inwin).sum()), "qkv_c11_gemv")
    c11_restore(
        val, cta_e % R, ((cta_e // R) * qkv_c11_gemv_NW + grp // 8) * qkv_c11_gemv_KU + ekl // 64, erow, ekl % 64, wv
    )
    if not torch.equal(val, v):
        raise RuntimeError("qkv_c11_gemv: pack is not exact")
    g = torch.arange(qkv_c11_gemv_G, device=dev)
    rt_g, ch_g = (
        (g // qkv_c11_gemv_NW) % R,
        ((g // (qkv_c11_gemv_NW * R)) * qkv_c11_gemv_NW + g % qkv_c11_gemv_NW) * qkv_c11_gemv_KU,
    )
    flat = data.view(R * C, 1408)
    wp = torch.cat([flat[rt_g * C + ch_g + si].reshape(-1) for si in range(qkv_c11_gemv_KU)]).contiguous()
    return {"wp": wp, "blob": blob.contiguous(), "blob_bytes": blob.shape[1] * 4, "t0": c11_table(base)}


def qkv_c11_gemv_run(state, x, out):
    rc = state["ext"].qkv_c11_gemv_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["blob"].data_ptr(),
        state["t0"],
        state["blob_bytes"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("qkv_c11_gemv launch", rc)
    return out


def qkv_c11_gemv_verify(state, w):
    """Every column as a one-hot input must reproduce W exactly; random inputs within a quarter of the tolerance."""
    n, k = w.shape
    onehot(lambda x, out: qkv_c11_gemv_run(state, x, out), w, 1, "qkv_c11_gemv")
    # not verify.random_rows: its last row is the spike (at m = 1 no random row)
    gen = torch.Generator(device=w.device).manual_seed(11)
    x = torch.randn((1, k), generator=gen, device=w.device).to(torch.bfloat16)
    out = qkv_c11_gemv_run(state, x, torch.empty(1, n, dtype=torch.bfloat16, device=w.device))
    ref = x.double() @ w.double().T
    err = float((out.double() - ref).norm() / ref.norm())
    if err > REL_TOL or not bool(torch.isfinite(out.float()).all()):
        raise RuntimeError(f"qkv_c11_gemv verify: random rel err {err:.5f}")


def qkv_c11_gemv_prepare(weights):
    w = weights["qkv_gate"]
    if w.shape != (2304, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("qkv_c11_gemv: needs the qkv_gate weight as CUDA bf16 [2304, 8192]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = qkv_c11_gemv_pack(w)
        state["ext"] = qkv_c11_gemv_ext
        qkv_c11_gemv_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-begin
def qkv_c11_gemv_build_pdl(early=False, w_first=False):
    """The PDL extension alone (buildable in a layer's own build step, also on a CPU box)."""
    return build(
        "qkv_c11_gemv_pdl",
        qkv_c11_gemv_CPP,
        qkv_c11_gemv_CUDA,
        ["qkv_c11_gemv_launch"],
        extra=("-DMUSE_PDL", f"-DMUSE_PDL_EARLY={int(early)}", f"-DMUSE_PDL_WFIRST={int(w_first)}"),
    )


def qkv_c11_gemv_prepare_pdl(weights, early=False, w_first=False):
    """PDL form for a layer board (attention, next, is PDL-launched): launch_dependents after the k loop (`early`
    1 / True: at entry; 2: right after this kernel's griddepcontrol.wait, so a dependent may read state written before
    this kernel; attention's wait still covers this whole grid). x is read after the wait with coherent loads; `w_first`
    issues the W chunks and escape blob before it."""
    ext_pdl = qkv_c11_gemv_build_pdl(early, w_first)
    w = weights["qkv_gate"]
    state = qkv_c11_gemv_prepare(weights)
    with torch.cuda.device(w.device):
        state["ext"] = ext_pdl
        qkv_c11_gemv_verify(state, w.contiguous())
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-end


def qkv_c11_gemv_kernel_fn(data, state):
    x = data["x"]
    if x.shape != (1, 8192) or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise RuntimeError("qkv_c11_gemv: needs x as contiguous bf16 [1, 8192], 16-byte aligned")
    return qkv_c11_gemv_run(state, x, torch.empty((1, 2304), device=x.device, dtype=torch.bfloat16))


# m = 1-8 qkv_gate: out bf16 [m, 2304] = x @ W.T, W bf16 [2304, 8192] held in c12, a lossless 12-bit format.
#
# c12 (muse_kernels.formats.c12): low byte, sign and a 3-bit offset in an 8-wide exponent window, with XOR escapes
# patched
# into the A registers from per-warp lists (one entry per lane, found by one ballot per chunk). Grid: 144 row tiles x 4
# K
# quarters as clusters of 4 CTAs x 4 warps (one wave), one 16 x 512 tile per warp whose 8 chunks are contiguous in the
# stream (power-of-two strides camp DRAM partitions), two chunks in flight pinned by a never-taken clock branch,
# byte-permute decode into mma.sync A fragments, two accumulator chains. Split-K: each rank owns a quarter of the
# outputs
# and receives the others' FP32 partials by st.async; one warp tree-reduces them. Bound by the weight stream. Prepare
# proves the format exact (CPU decode) and checks random inputs at m = 2 and 7 on the GPU. m < 8 runs in the first m
# rows
# of a persistent [8, 8192] input, so a state serves one stream at a time.
#
# Adapted from v18: its qkv8 route (c12 packing, escape lists, register-direct GEMV, cluster split-K).

qkv_c12_gemv_CUDA = (
    r"""// m = 8 qkv_gate: out bf16 [8, 2304] = x bf16 [8, 8192] @ W.T, W bf16 [2304, 8192] in the
// lossless c12 format. Adapted from v18: its qkv8 GEMV.
"""
    + CUH_PTX
    + r"""
"""
    + CUH_C12
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""
"""
    + CUH_CLUSTER
    + r"""

#ifdef MUSE_PDL
// PDL: launch_dependents after the k loop; W and escapes load before griddepcontrol.wait.
#endif

// c12 decode 5: the masked high byte + T0 (base in both high bytes) is sign | exponent.
MUSE_DEV void dec_add_masked(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
  a[0] = prmt(L0, C, 0x5140u);
  a[1] = prmt(L0, C, 0x7362u);
  a[2] = prmt(L1, hi, 0x5140u);
  a[3] = prmt(L1, hi, 0x7362u);
#pragma unroll
  for (int q = 0; q < 4; ++q) a[q] = (a[q] & 0x87ff87ffu) + T0;
}
MUSE_DEV void decode_add_masked(const int4 (&w)[3], uint32_t (&A)[16], uint32_t T0) {
  dec_add_masked(w[0].x, w[0].y, w[2].x, T0, A + 0);
  dec_add_masked(w[0].z, w[0].w, w[2].y, T0, A + 4);
  dec_add_masked(w[1].x, w[1].y, w[2].z, T0, A + 8);
  dec_add_masked(w[1].z, w[1].w, w[2].w, T0, A + 12);
}
template <int CN, int CK, int WK, int KU, int S>
__global__ void __launch_bounds__(WK * 32, 5)
    qkv_c12_gemv_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                        __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, uint32_t T0) {
  constexpr int m = 8, N = CN, K = CK, NL = 3, NW = WK, GX = CN / 16, CH = NL * 32;
  constexpr int OWN = 32 / S, P = S * WK, H = 32 / OWN;
  static_assert(S * WK * KU * 64 == K && KU % 2 == 0 && 32 % S == 0 && P % H == 0, "geometry");
  extern __shared__ __align__(16) float4 recv[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bx = blockIdx.x, by = blockIdx.y;
  const int gw = (by * GX + bx) * NW + warp;
  const uint32_t bar = smem_u32(&s_bar);
  const int4* wq = wp + lane + (size_t)CH * gw * KU;
  const __nv_bfloat16* x0 = x + (size_t)(by * WK + warp) * KU * 64 + (lane & 3) * 16 + (size_t)(lane >> 2) * K;
  int4 w[2][NL];
  uint4 xv[2][2];
#ifdef MUSE_PDL
  if constexpr (MUSE_PDL_EARLY == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  auto load_w = [&](int slot, int c) {
#pragma unroll
    for (int l = 0; l < NL; ++l) w[slot][l] = ldw(wq + (size_t)c * CH + l * 32);
  };
  auto load_x = [&](int slot, int c) {
    xv[slot][0] = ldx(x0 + c * 64);
    xv[slot][1] = ldx(x0 + c * 64 + 8);
  };
  auto load = [&](int slot, int c) {
    load_w(slot, c);
    load_x(slot, c);
  };
  load_w(0, 0);
  load_w(1, 1);
  const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);
  // Pins the W loads before the wait; blockDim.x, not m: ptxas deletes an order point it can prove never taken.
  order_point((int)blockDim.x, out);
  // x and out are ours from here (no global write before)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (MUSE_PDL_EARLY == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  load_x(0, 0);
  load_x(1, 1);
#else
  auto load = [&](int slot, int c) {
#pragma unroll
    for (int l = 0; l < NL; ++l) w[slot][l] = ldw(wq + (size_t)c * CH + l * 32);
    xv[slot][0] = ldx(x0 + c * 64);
    xv[slot][1] = ldx(x0 + c * 64 + 8);
  };
  load(0, 0);
  load(1, 1);
  const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);
#endif
  order_point(m, out);
  const uint32_t rank = cluster_ctarank();
  if (tid == 0) mbarrier_init(bar, 1);
  __syncthreads();
  if (tid == 0) {
    mbarrier_arrive_expect_tx(bar, (uint32_t)((S - 1) * NW * 512 / S));
    fence_mbarrier_init();
  }
  cluster_arrive_relaxed();
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int i = 0; i < KU; i += 2) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int c = i + s;
      uint32_t A[16];
      decode_add_masked(w[s], A, T0);
      const uint32_t b[8] = {xv[s][0].x, xv[s][0].y, xv[s][0].z, xv[s][0].w,
                             xv[s][1].x, xv[s][1].y, xv[s][1].z, xv[s][1].w};
      if (c + 2 < KU) load(s, c + 2);
      order_point(m, out);
      // Ballot: one chunk's escape broadcasts are independent, not a chain.
      uint32_t mk = __ballot_sync(0xffffffffu, (my_e >> 18) == (uint32_t)c);
      while (mk) {
        const int k = __ffs(mk) - 1;
        mk &= mk - 1;
        const uint32_t ent = __shfl_sync(0xffffffffu, my_e, k);
        if (lane == (int)((ent >> 13) & 31u)) patch(A, ent);
      }
      mma(acc, A + 0, b[0], b[1]);
      mma(acc2, A + 4, b[2], b[3]);
      mma(acc, A + 8, b[4], b[5]);
      mma(acc2, A + 12, b[6], b[7]);
    }
  }
#ifdef MUSE_PDL
  if constexpr (MUSE_PDL_EARLY == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  // Slot idx = t * 8 + g (token pair t, row g); rank r owns [r * OWN, (r + 1) * OWN).
  cluster_wait();
  {
    const int idx = (lane & 3) * 8 + (lane >> 2), owner = idx / OWN;
    float4* dst = recv + (size_t)((int)rank * WK + warp) * OWN + idx % OWN;
    const float4 v = make_float4(acc[0] + acc2[0], acc[1] + acc2[1], acc[2] + acc2[2], acc[3] + acc2[3]);
    if (rank == (uint32_t)owner)
      *dst = v;
    else
      st_async4(mapa(smem_u32(dst), owner), v, mapa(bar, owner));
  }
  __syncthreads();
  if (warp) return;
  const int sl = lane % OWN, h = lane / OWN;
  mbarrier_wait_bounded(bar);
  float4 v = recv[h * OWN + sl];
#pragma unroll
  for (int p = 1; p < P / H; ++p) add4(v, recv[(h + p * H) * OWN + sl]);
#pragma unroll
  for (int o = OWN; o < 32; o <<= 1) add4(v, shfl_xor4(v, o));
  if (h == 0) {
    const int idx = (int)rank * OWN + sl, g = idx & 7, t = idx >> 3, r0 = bx * 16 + g;
    out[(size_t)(2 * t) * N + r0] = __float2bfloat16_rn(v.x);
    out[(size_t)(2 * t + 1) * N + r0] = __float2bfloat16_rn(v.y);
    out[(size_t)(2 * t) * N + r0 + 8] = __float2bfloat16_rn(v.z);
    out[(size_t)(2 * t + 1) * N + r0 + 8] = __float2bfloat16_rn(v.w);
  }
}

int qkv_c12_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t01, int64_t stream) {
  constexpr int CN = 2304, WK = 4, KU = 8, S = 4;
  auto kern = qkv_c12_gemv_kernel<CN, 8192, WK, KU, S>;
  cudaLaunchConfig_t lc = {};
#ifdef MUSE_PDL
  cudaLaunchAttribute at[2];
#else
  cudaLaunchAttribute at[1];
#endif
  lc.gridDim = dim3(CN / 16, S, 1);
  lc.blockDim = dim3(WK * 32, 1, 1);
  lc.dynamicSmemBytes = (size_t)WK * 512;
  lc.stream = (cudaStream_t)stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = S;
  at[0].val.clusterDim.z = 1;
  lc.attrs = at;
  lc.numAttrs = 1;
#ifdef MUSE_PDL
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  lc.numAttrs = 2;
#endif
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), (uint32_t)t01);
  return (int)cudaGetLastError();
}
"""
)

qkv_c12_gemv_SHAPES = {(m, "qkv_gate") for m in range(1, 9)}
qkv_c12_gemv_M, qkv_c12_gemv_N, qkv_c12_gemv_K = 8, 2304, 8192
qkv_c12_gemv_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int qkv_c12_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t01, int64_t stream);\n"
)
qkv_c12_gemv_ext = build("qkv_c12_gemv", qkv_c12_gemv_CPP, qkv_c12_gemv_CUDA, ["qkv_c12_gemv_launch"])


def qkv_c12_gemv_pack(w):
    """c12 (decode 5) proved exact in pack_format; stream ordered [warp][chunk], per-warp escape lists."""
    pk = pack_format(w, 1, 0, **DECODE[5])
    wp, lists = stream(pk["data"], pk["esc"], rt=1, wr=1, wk=4, ku=8, s=4, warp_major=True)
    return {"wp": wp, "esc": lists, "t01": pk["t01"]}


def qkv_c12_gemv_run(state, x, out):
    rc = state["ext"].qkv_c12_gemv_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["esc"].data_ptr(),
        state["t01"],
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    check_launch("qkv_c12_gemv launch", rc)
    return out


def qkv_c12_gemv_run_padded(state, x):
    """m < M: run on the state's M-row input holding x in its first m rows; return those rows."""
    m = x.shape[0]
    state["xpad"][:m].copy_(x)
    out = torch.empty((qkv_c12_gemv_M, qkv_c12_gemv_N), dtype=torch.bfloat16, device=x.device)
    return qkv_c12_gemv_run(state, state["xpad"], out)[:m]


def qkv_c12_gemv_prepare(weights):
    w = weights["qkv_gate"]
    if w.shape != (2304, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("qkv_c12_gemv: needs the qkv_gate weight as CUDA bf16 [2304, 8192]")
    with torch.cuda.device(w.device):
        state = qkv_c12_gemv_pack(w)
        state["ext"] = qkv_c12_gemv_ext
        qkv_c12_gemv_run(
            state,
            torch.zeros((8, 8192), dtype=torch.bfloat16, device=w.device),
            torch.empty((8, 2304), dtype=torch.bfloat16, device=w.device),
        )  # warm-up: the kernel loads before timing
        state["xpad"] = torch.zeros((qkv_c12_gemv_M, qkv_c12_gemv_K), dtype=torch.bfloat16, device=w.device)
        # m = 2 and 7 through the padded input
        random_rows(lambda x, out: out.copy_(qkv_c12_gemv_run_padded(state, x)), w, (2, 7), "qkv_c12_gemv")
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-begin
def qkv_c12_gemv_build_pdl(early=False):
    """The PDL extension alone (buildable in a layer's own build step, also on a CPU box)."""
    return build(
        "qkv_c12_gemv_pdl",
        qkv_c12_gemv_CPP,
        qkv_c12_gemv_CUDA,
        ["qkv_c12_gemv_launch"],
        extra=("-DMUSE_PDL", f"-DMUSE_PDL_EARLY={int(early)}"),
    )


def qkv_c12_gemv_prepare_pdl(weights, early=False):
    """PDL form for a layer board (attention, next, is PDL-launched): launch_dependents after the k loop (`early`
    1 / True: at entry; 2: right after this kernel's griddepcontrol.wait, so a dependent may read state written before
    this kernel; attention's wait still covers this whole grid). W chunks 0-1 and the escape list load before the wait,
    x after it with coherent loads."""
    ext_pdl = qkv_c12_gemv_build_pdl(early)
    w = weights["qkv_gate"]
    state = qkv_c12_gemv_prepare(weights)
    with torch.cuda.device(w.device):
        state["ext"] = ext_pdl
        qkv_c12_gemv_run(
            state,
            torch.zeros((8, 8192), dtype=torch.bfloat16, device=w.device),
            torch.empty((8, 2304), dtype=torch.bfloat16, device=w.device),
        )
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-end


def qkv_c12_gemv_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "qkv_gate") not in qkv_c12_gemv_SHAPES
        or x.shape[1] != qkv_c12_gemv_K
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("qkv_c12_gemv: needs x as contiguous bf16 [1 to 8, 8192], 16-byte aligned")
    if x.shape[0] < qkv_c12_gemv_M:
        return qkv_c12_gemv_run_padded(state, x)
    return qkv_c12_gemv_run(state, x, torch.empty((8, 2304), device=x.device, dtype=torch.bfloat16))


# m = 1-32 qkv_gate: out bf16 [m, 2304] = x @ W.T, W bf16 [2304, 8192] held in c12, a lossless 12-bit format.
#
# c12 (muse_kernels.formats.c12, unit layout 5 = m64nNk16 wgmma A fragments): low byte, sign and a 3-bit offset in an
# 8-wide exponent window, with XOR escapes from per-thread lists. Swap-AB (out.T = W x.T): 36 row blocks of 64 x K split
# 3, a cluster of 3 CTAs per row block (108 CTAs, one per SM). A producer warpgroup streams W by bulk copies through a
# 12 x 6 KB ring (L2 evict_first) and x by 2D TMA through a 20 x 4 KB SW128 ring (evict_last), each issuing a full ring
# before the CTA barrier; 4 math warpgroups take alternate k64 stages, decode by LOP3 + IADD + PRMT into wgmma A
# registers
# (x the smem B operand) and accumulate in FP32. Combine: warpgroups 1-3 hand partials to warpgroup 0 through shared
# memory, which st.async-pushes each slot another rank owns into that rank's receive buffer; the owner waits on its own
# mbarrier (exactly its bytes), sums the 3 ranks in a fixed order and stores BF16, with no cluster barrier after the
# mainloop. Prepare proves the packed buffers exact (CPU decode of the kernel's arithmetic) and checks one-hot rows over
# every k and random rows on the GPU. m < 32: x's tensor map has m rows (TMA zero-fills the rest).
#
# Adapted from chenwainuo/okc: its "rq" kernel (12-bit pack, decode, swap-AB register-A wgmma, producer).

qkv_c12_gemm_CUDA = (
    r"""// m = 32 qkv_gate: out bf16 [32, 2304] = x bf16 [32, 8192] @ W.T, W bf16 [2304, 8192] in the
// lossless c12 format. Adapted from chenwainuo/okc: its c12 format, decode and register-A wgmma mainloop.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
"""
    + CUH_PTX
    + r"""
"""
    + CUH_WGMMA
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""
"""
    + CUH_CLUSTER
    + r"""
#ifdef MUSE_PDL
// PDL: launch_dependents after the k loop; W ring and escapes load before griddepcontrol.wait, x (TMA only) after.
#endif

// x's ring is the deeper one: each warpgroup holds its x slot until its next step.
constexpr int N = 2304, K = 8192, M = 32, NB = 36, KC = 128, KS = 3, STW = 12, STX = 20, NWG = 4;
constexpr int NT = 128 * (NWG + 1), PW = 4 * NWG;  // threads; first producer warp
constexpr int XB = 4096, WB = 6144;                // per k64 stage: x tile 32 tok x 64 k (SW128), W 64 rows x 64 k c12
constexpr int RW = 44;                             // receive buffer row: thread slots per (source, chunk), >= 43 owned
constexpr int SMEM = 1024 + STX * XB + STW * WB + 8192 * NWG + 16 * (STW + STX) + 16;
static_assert(KC / KS > STX && KC / KS > STW, "one ring of loads before the CTA barrier");
static_assert((KS - 1) * 4 * RW * 16 <= 8192 && 128 / KS + 1 <= RW, "receive buffer");

struct GemmParams {
  const uint8_t* W;     // packed [NB 64-row blocks][KC][4 tiles][1536]
  const uint32_t* esc;  // per-thread escape lists [KS][NB][NWG WGs][4 warps][32 lanes][cap], sentinel ~0 terminated
  __nv_bfloat16* out;   // [M][N]
  int cap;
  uint32_t Tb;  // window base byte x 0x01010101
};

__global__ void __cluster_dims__(1, KS, 1) __launch_bounds__(NT, 1)
    qkv_c12_gemm_kernel(const GemmParams p, const __grid_constant__ CUtensorMap tx) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STX * XB, slabA = wring + STW * WB, recv = slabA + 8192 * (NWG - 1),
                 bars = recv + 8192;
  const uint32_t wfull = bars, wempty = bars + 8 * STW, xempty = bars + 16 * STW, xfull = bars + 16 * STW + 8 * STX,
                 rbar = bars + 16 * (STW + STX);
#ifdef MUSE_PDL
  if constexpr (MUSE_PDL_EARLY == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y;  // cluster (1, KS, 1): cluster rank == ks
  const int s0 = ks * KC / KS, KCS = (ks + 1) * KC / KS - s0;
  const int g = (warp >> 2) % NWG, w = warp & 3;
  const int tlo = ks * 128 / KS, thi = (ks + 1) * 128 / KS;  // thread slots of the 64 x 32 tile this rank owns
  const uint32_t* el = p.esc + (size_t)(((((ks * NB + nb) * NWG + g) * 4 + w) * 32 + lane)) * p.cap;
  const uint8_t* const wsrc = p.W + ((size_t)nb * KC + s0) * WB;
  uint4 E = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < PW) E = lde4(el);
  // One ring of loads before the CTA barrier (no empty-slot wait before the ring wraps).
  uint64_t wpol = 0, xpol = 0;
  if (tid == PW * 32) {
    for (int i = 0; i < STW; i++) {
      mbarrier_init(wfull + 8 * i, 1);
      mbarrier_init(wempty + 8 * i, 4);
    }
    fence_mbarrier_init();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(wpol));
    for (int s = 0; s < STW; s++) {
      mbarrier_arrive_expect_tx(wfull + 8 * s, WB);
      bulk_load(wring + s * WB, wsrc + (size_t)s * WB, WB, wfull + 8 * s, wpol);
    }
  } else if (tid == (PW + 1) * 32) {
    asm volatile("prefetch.tensormap [%0];\n" ::"l"((unsigned long long)&tx) : "memory");
    for (int i = 0; i < STX; i++) {
      mbarrier_init(xfull + 8 * i, 1);
      mbarrier_init(xempty + 8 * i, 4);
    }
    fence_mbarrier_init();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(xpol));
#ifdef MUSE_PDL
    asm volatile("griddepcontrol.wait;\n" ::: "memory");  // x belongs to this kernel from here
    if constexpr (MUSE_PDL_EARLY == 2) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
    for (int s = 0; s < STX; s++) {
      mbarrier_arrive_expect_tx(xfull + 8 * s, XB);
      tma_2d(xring + s * XB, &tx, (s0 + s) * 64, 0, xfull + 8 * s, xpol);
    }
  } else if (tid == 0) {
    mbarrier_init(rbar, 1);
    // the other ranks' st.async bytes complete this phase
    mbarrier_arrive_expect_tx(rbar, (uint32_t)((KS - 1) * (thi - tlo) * 64));
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();  // waited on before the st.async
  if (warp >= PW) {          // producer WG: W lane (warp PW), x lane (warp PW + 1)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0) {
      int slot = 0, r = 1;
      for (int s = STW; s < KCS; s++) {
        mbar_wait_cta(wempty + 8 * slot, (r & 1) ^ 1);
        mbarrier_arrive_expect_tx(wfull + 8 * slot, WB);
        bulk_load(wring + slot * WB, wsrc + (size_t)s * WB, WB, wfull + 8 * slot, wpol);
        if (++slot == STW) {
          slot = 0;
          r++;
        }
      }
    } else if (warp == PW + 1 && lane == 0) {
      int slot = 0, r = 1;
      for (int s = STX; s < KCS; s++) {
        mbar_wait_cta(xempty + 8 * slot, (r & 1) ^ 1);
        mbarrier_arrive_expect_tx(xfull + 8 * slot, XB);
        tma_2d(xring + slot * XB, &tx, (s0 + s) * 64, 0, xfull + 8 * slot, xpol);
        if (++slot == STX) {
          slot = 0;
          r++;
        }
      }
    }
#ifdef MUSE_PDL
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n");
  uint32_t hs = E.x >> 17;
  int ek = 0;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + w * 1536 + lane * 16;
  const uint64_t xd0 = sw128_desc_lbo1(xring);
  float D[16];
#pragma unroll
  for (int i = 0; i < 16; i++) D[i] = 0.f;
  uint32_t A0[16], A1[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Q0, Q1, Q2;
  auto ldr = [&](int s) {  // W slot released once its 48 B per lane are in registers
    const int slot = s % STW;
    mbar_wait_cta(wfull + 8 * slot, (s / STW) & 1);
    const uint32_t a = wl + slot * WB;
    Q0 = lds128(a);
    Q1 = lds128(a + 512);
    Q2 = lds128(a + 1024);
    // the generic W reads before the slot's async refill
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(wempty + 8 * slot);
  };
  auto dec = [&](int s, uint32_t(&A)[16]) {
    uint32_t H[8];
    hi8(Q2, Tb, H);
    while (__any_sync(0xffffffffu, hs == (uint32_t)s)) {
      if (hs == (uint32_t)s) {
        xor8(H, E.x);
        E.x = E.y;
        E.y = E.z;
        E.z = E.w;
        E.w = ~0u;
        if ((++ek & 3) == 0) E = lde4(el + ek);  // rare: a 5th+ escape in this thread's range
        hs = E.x >> 17;
      }
    }
    prmt_a(Q0, Q1, H, A);
  };
  auto mma = [&](int s, uint32_t(&A)[16]) {  // x full wait only here (the decode needs only W)
    mbar_wait_cta(xfull + 8 * (s % STX), (s / STX) & 1);
    fence_acc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)(((s % STX) * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++)
      wgmma_rs_m64n32(D, A[4 * q], A[4 * q + 1], A[4 * q + 2], A[4 * q + 3], d + 2 * q, (s >= NWG) | (q != 0));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    fence_acc(D);
  };
  auto step = [&](int s, uint32_t(&A)[16], uint32_t(&An)[16]) {
    dec(s, A);
    mma(s, A);
    if (s + NWG < KCS) ldr(s + NWG);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fence_a(An);
    if (s >= NWG) {
      __syncwarp();
      if (lane == 0) mbar_arrive_relaxed(xempty + 8 * ((s - NWG) % STX));
    }
  };
  ldr(g);
  int s = g;
#pragma unroll 1
  for (; s + NWG < KCS; s += 2 * NWG) {
    step(s, A0, A1);
    step(s + NWG, A1, A0);
  }
  if (s < KCS) step(s, A0, A1);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fence_acc(D);
  fence_a(A0);
  fence_a(A1);
#ifdef MUSE_PDL
  if constexpr (MUSE_PDL_EARLY == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // out is ours from here (no global write before)
#endif
  // FP32 combine: WGs 1.. -> WG 0 via smem, then st.async to the owning rank, which waits for exactly its bytes and
  // sums ranks in order. No cluster barrier after the mainloop: a CTA lives until its own receive completes.
  const int tau = tid & 127;
  if (g >= 1) {
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(slabA + (g - 1) * 8192 + (i * 128 + tau) * 16),
                   "f"(D[4 * i]), "f"(D[4 * i + 1]), "f"(D[4 * i + 2]), "f"(D[4 * i + 3])
                   : "memory");
  }
  asm volatile("bar.sync 1, %0;\n" ::"r"(128 * NWG) : "memory");
  if (g != 0) return;
#pragma unroll
  for (int i = 0; i < 4; i++) {
#pragma unroll
    for (int j = 0; j < NWG - 1; j++) {
      float4 v;
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                   : "r"(slabA + j * 8192 + (i * 128 + tau) * 16)
                   : "memory");
      D[4 * i] += v.x;
      D[4 * i + 1] += v.y;
      D[4 * i + 2] += v.z;
      D[4 * i + 3] += v.w;
    }
  }
  cluster_wait();  // every rank's receive barrier is initialised
  int o = 0;
#pragma unroll
  for (int r = 1; r < KS; r++) o += (tau >= r * 128 / KS) ? 1 : 0;
  if (o != ks) {
    const int olo = o * 128 / KS, j = ks < o ? ks : ks - 1;  // source index j skips the owner
    const uint32_t rb = mapa(recv, o), rr = mapa(rbar, o);
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(
                       rb + ((j * 4 + i) * RW + tau - olo) * 16),
                   "f"(D[4 * i]), "f"(D[4 * i + 1]), "f"(D[4 * i + 2]), "f"(D[4 * i + 3]), "r"(rr)
                   : "memory");
    return;
  }
  mbarrier_wait_parity(rbar, 0);
  float a[16];
#pragma unroll
  for (int k = 0; k < KS; k++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float4 v;
      if (k == ks) {
        v = make_float4(D[4 * i], D[4 * i + 1], D[4 * i + 2], D[4 * i + 3]);
      } else {
        const int j = k < ks ? k : k - 1;
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "r"(recv + ((j * 4 + i) * RW + tau - tlo) * 16)
                     : "memory");
      }
      if (k == 0) {
        a[4 * i] = v.x;
        a[4 * i + 1] = v.y;
        a[4 * i + 2] = v.z;
        a[4 * i + 3] = v.w;
      } else {
        a[4 * i] += v.x;
        a[4 * i + 1] += v.y;
        a[4 * i + 2] += v.z;
        a[4 * i + 3] += v.w;
      }
    }
  }
  const int g8 = lane >> 2, t = lane & 3;
  __nv_bfloat16* const ob = p.out + nb * 64 + 16 * w + g8;
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const __nv_bfloat16 b = __float2bfloat16_rn(a[4 * j + 2 * h + e]);
        asm volatile("st.global.b16 [%0], %1;\n" ::"l"(ob + (size_t)(8 * j + 2 * t + e) * N + 8 * h),
                     "h"(*(const unsigned short*)&b)
                     : "memory");
      }
}

torch::Tensor qkv_c12_gemm_launch(torch::Tensor x, torch::Tensor W, torch::Tensor esc, int64_t cap, int64_t Tb) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= M &&
                  x.size(1) == K && x.is_contiguous(),
              "x");
  TORCH_CHECK(W.numel() == (int64_t)NB * KC * WB && W.scalar_type() == torch::kUInt8 && W.is_contiguous(), "W");
  TORCH_CHECK(cap >= 4 && cap % 4 == 0 && esc.numel() == (int64_t)KS * NB * NWG * 4 * 32 * cap &&
                  esc.scalar_type() == torch::kInt32,
              "esc");
  TORCH_CHECK(((uintptr_t)x.data_ptr()) % 16 == 0 && ((uintptr_t)W.data_ptr()) % 16 == 0 &&
                  ((uintptr_t)esc.data_ptr()) % 16 == 0,
              "align");
  auto out = torch::empty({M, N}, x.options());
  // Box rows past m read as zeros (TMA OOB fill); the first m of M rows are returned.
  CUtensorMap tx;
  TORCH_CHECK(tensor_map_2d(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, x.size(0), 64, M,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B) == 0,
              "tensor map encode failed");
  GemmParams p;
  p.W = (const uint8_t*)W.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.cap = (int)cap;
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(
        cudaFuncSetAttribute(qkv_c12_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess,
        "smem attr");
    attr = true;
  }
#ifdef MUSE_PDL
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(NB, KS);
  lc.blockDim = dim3(NT);
  lc.dynamicSmemBytes = SMEM;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = la;
  lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, qkv_c12_gemm_kernel, p, tx);  // the cluster shape (1, KS, 1) is the kernel's __cluster_dims__
#else
  qkv_c12_gemm_kernel<<<dim3(NB, KS), dim3(NT), SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx);
#endif
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
  return out.narrow(0, 0, x.size(0));
}
"""
)

qkv_c12_gemm_SHAPES = {(m, "qkv_gate") for m in range(1, 33)}
qkv_c12_gemm_CPP = (
    "torch::Tensor qkv_c12_gemm_launch(torch::Tensor x, torch::Tensor W, torch::Tensor esc, "
    "int64_t cap, int64_t Tb);"
)
qkv_c12_gemm_ext = build(
    "qkv_c12_gemm", qkv_c12_gemm_CPP, qkv_c12_gemm_CUDA, ["qkv_c12_gemm_launch"], torch_headers=True
)

qkv_c12_gemm_N, qkv_c12_gemm_K, qkv_c12_gemm_M = 2304, 8192, 32
qkv_c12_gemm_NWG = 4  # math warpgroups per CTA (stage s goes to WG s mod NWG)
qkv_c12_gemm_NB, qkv_c12_gemm_KC, qkv_c12_gemm_KS = qkv_c12_gemm_N // 64, qkv_c12_gemm_K // 64, 3
qkv_c12_gemm_S0 = tuple(ks * qkv_c12_gemm_KC // qkv_c12_gemm_KS for ks in range(qkv_c12_gemm_KS + 1))


def qkv_c12_gemm_thread_of(tile, chunk, lane):
    """(thread slot, stage, sort key = the stage) of the math thread decoding (16-row tile, k64 chunk, lane): warp
    tile % 4 of warpgroup stage % NWG of CTA (tile // 4, the chunk's K split)."""
    s0 = torch.tensor(qkv_c12_gemm_S0, device=chunk.device, dtype=torch.long)
    ks = torch.searchsorted(s0, chunk, right=True) - 1
    u = chunk - s0[ks]
    return (
        (((ks * qkv_c12_gemm_NB + tile // 4) * qkv_c12_gemm_NWG + u % qkv_c12_gemm_NWG) * 4 + tile % 4) * 32 + lane,
        u,
        u,
    )


def qkv_c12_gemm_unpack(lay, B, arr, cap):
    """Independent decode mirroring the kernel's arithmetic (LOP3 + IADD + PRMT, list XORs) -> BF16 bits as int32
    [N, K]."""
    T = qkv_c12_gemm_N // 16
    dev = lay.device
    words = (
        lay.permute(0, 2, 1, 3).reshape(T, qkv_c12_gemm_KC, 3, 32, 16).contiguous().view(torch.int32).long()
        & 0xFFFFFFFF
    )
    C = words[:, :, 2]  # [T, KC, 32, 4 steps]
    Tb = B * 0x01010101
    hl = ((C & 0x87878787) + Tb) & 0xFFFFFFFF
    rot = ((C >> 4) | (C << 28)) & 0xFFFFFFFF
    hh = ((rot & 0x87878787) + Tb) & 0xFFFFFFFF
    sh = 8 * torch.arange(4, device=dev)
    hi = torch.cat(((hl[..., None] >> sh) & 255, (hh[..., None] >> sh) & 255), -1)  # [T, KC, 32, 4, 8]
    L = words[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, qkv_c12_gemm_KC, 32, 4, 2)  # step q = 2 plane + word pair
    lo = torch.cat(((L[..., 0:1] >> sh) & 255, (L[..., 1:2] >> sh) & 255), -1)  # [T, KC, 32, 4, 8]
    ent = arr.long() & 0xFFFFFFFF
    idx = (ent != 0xFFFFFFFF).nonzero().flatten()
    if len(idx):
        e = ent[idx]
        slot = idx // cap
        ln, wt, gg = slot % 32, (slot // 32) % 4, (slot // 128) % qkv_c12_gemm_NWG
        nb = (slot // (128 * qkv_c12_gemm_NWG)) % qkv_c12_gemm_NB
        ks = slot // (128 * qkv_c12_gemm_NWG * qkv_c12_gemm_NB)
        u, lne, reg, half, xr = e >> 17, (e >> 12) & 31, (e >> 8) & 15, (e >> 7) & 1, e & 127
        if not torch.equal(lne, ln):
            raise RuntimeError("qkv_c12_gemm: escape entry lane mismatch")
        s0 = torch.tensor(qkv_c12_gemm_S0, device=dev, dtype=torch.long)
        if bool((u >= s0[ks + 1] - s0[ks]).any()) or not torch.equal(u % qkv_c12_gemm_NWG, gg):
            raise RuntimeError("qkv_c12_gemm: escape stage outside its K split or warpgroup")
        t_ = nb * 4 + wt
        c_ = s0[ks] + u
        q_, v_ = reg // 4, 2 * (reg % 4) + half
        flat = (((t_ * qkv_c12_gemm_KC + c_) * 32 + ln) * 4 + q_) * 8 + v_
        hi = hi.reshape(-1)
        hi[flat] ^= xr
        hi = hi.view(T, qkv_c12_gemm_KC, 32, 4, 8)
    val = (hi << 8) | lo  # [T, KC, lane, q, v]
    W = val.permute(0, 1, 3, 2, 4).reshape(T, qkv_c12_gemm_KC, 4, 8, 4, 2, 2, 2)  # T, c, q, g, t, kh, half, e
    return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(qkv_c12_gemm_N, qkv_c12_gemm_K).to(torch.int32)


def qkv_c12_gemm_pack(w):
    """c12 layout 5 as [NB][KC][4 tiles][1536 B], escape lists and decode table; proved exact by unpack."""
    data, B, esc = c12_bytes(units(w, 5), "paired_rot")
    lay = data.view(qkv_c12_gemm_NB, 4, qkv_c12_gemm_KC, 1536).permute(0, 2, 1, 3).contiguous()
    arr, cap = esc_lists(
        esc, qkv_c12_gemm_thread_of, qkv_c12_gemm_KS * qkv_c12_gemm_NB * qkv_c12_gemm_NWG * 4 * 32, qkv_c12_gemm_KC
    )
    if not torch.equal(qkv_c12_gemm_unpack(lay, B, arr, cap), w.view(torch.int16).to(torch.int32) & 0xFFFF):
        raise RuntimeError("qkv_c12_gemm: 12-bit pack is not bit-exact")
    return {"lay": lay, "esc": arr, "cap": cap, "Tb": B * 0x01010101}


def qkv_c12_gemm_run(x, state):
    return state["ext"].qkv_c12_gemm_launch(x, state["lay"], state["esc"], state["cap"], state["Tb"])


def qkv_c12_gemm_verify(state, w):
    """One-hot rows over every k (exact) and random rows (plain, with outliers) against FP64 (check_c12_kernel), then at
    m = 17 and 25; raises on failure."""
    check_c12_kernel(lambda x: qkv_c12_gemm_run(x, state), w, qkv_c12_gemm_M, "qkv_c12_gemm")
    random_rows(lambda x, out: out.copy_(qkv_c12_gemm_run(x, state)), w, (17, 25), "qkv_c12_gemm")


def qkv_c12_gemm_prepare(weights):
    w = weights["qkv_gate"]
    if w.shape != (qkv_c12_gemm_N, qkv_c12_gemm_K) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("qkv_c12_gemm: needs the qkv_gate weight as CUDA bf16 [2304, 8192]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = qkv_c12_gemm_pack(w)
        state["ext"] = qkv_c12_gemm_ext
        qkv_c12_gemm_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-begin
def qkv_c12_gemm_build_pdl(early=False):
    """The PDL extension alone (buildable in a layer's own build step, also on a CPU box)."""
    return build(
        "qkv_c12_gemm_pdl",
        qkv_c12_gemm_CPP,
        qkv_c12_gemm_CUDA,
        ["qkv_c12_gemm_launch"],
        torch_headers=True,
        extra=("-DMUSE_PDL", f"-DMUSE_PDL_EARLY={int(early)}"),
    )


def qkv_c12_gemm_prepare_pdl(weights, early=False):
    """PDL form for a layer board (attention, next, is PDL-launched): the math warpgroups issue launch_dependents after
    the k loop (`early` 1 / True: every thread at entry; 2: right after this kernel's griddepcontrol.wait, so a
    dependent may read state written before this kernel; attention's wait still covers this whole grid). The escape
    lists and the full W ring go out before the wait; the x TMA lane waits before its first load, the math warpgroups
    before the combine."""
    ext_pdl = qkv_c12_gemm_build_pdl(early)
    w = weights["qkv_gate"]
    state = qkv_c12_gemm_prepare(weights)
    with torch.cuda.device(w.device):
        state["ext"] = ext_pdl
        qkv_c12_gemm_verify(state, w.contiguous())
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-end


def qkv_c12_gemm_kernel_fn(data, state):
    if (data["x"].shape[0], "qkv_gate") not in qkv_c12_gemm_SHAPES:
        raise RuntimeError("qkv_c12_gemm: needs m = 1 to 32")
    # qkv_c12_gemm_launch checks x (contiguous CUDA bf16 [<= 32, 8192], 16-byte aligned)
    return qkv_c12_gemm_run(data["x"], state)


# m = 1-128 qkv_gate: out bf16 [m, 2304] = x @ W.T on the BF16 weight W [2304, 8192] as given (no copy, no reformat).
#
# 36 row groups of 64 W rows x K split 3 = 108 CTAs (one wave), each row group a cluster of 3. A producer thread streams
# 64 x 64 W tiles and 128 x 64 x tiles by 2D TMA (128-byte swizzle; W evict_first, x evict_last) into an 8-stage ring;
# the
# consumer warpgroup runs swapped m64n128k16 wgmma (W rows as M, tokens as N), 2 groups in flight. The 3 FP32 partials
# of
# a row group meet on chip: each 8-token block has an owner CTA, the other two st.async their partials into its shared
# memory, and the owner sums them, packs BF16 (stmatrix.trans) and stores 16-byte rows. Bound by the W stream. Below 128
# tokens the x box has m rows (out-of-bounds box rows are slow); tile rows past m feed only output rows that are not
# stored.
#
# Adapted from v18: its qkvbig route, qb_kernel<NR=64, G=36, TM=128, S=3, ST=8, PIPE=539, RED=5>.

qkv_bf16_gemm_CUDA = (
    r"""// m <= 128 qkv_gate: out bf16 [m, 2304] = x bf16 [m, 8192] @ W.T on the plain row-major BF16
// weight [2304, 8192]. Adapted from v18: its qb_kernel.
"""
    + CUH_PTX
    + r"""
"""
    + CUH_WGMMA
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""
"""
    + CUH_CLUSTER
    + r"""

// Not wgmma.cuh's tma_2d: the map pointer goes in uncast, which ptxas schedules differently.
MUSE_DEV void tma_2d_uncast(uint32_t p, const void* tm, int k, int r, uint32_t b, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0],[%1,{%2,%3}],[%4],%5;" ::"r"(p),
      "l"(tm), "r"(k), "r"(r), "r"(b), "l"(policy)
      : "memory");
}

// Swapped wgmma (W rows = M), K split 3: rank j % 3 sums token block j's st.async partials in a fixed order. stamps
// (null) keeps v18's parameter offsets. MB: tile rows past m keep stale smem, reaching only tokens past m.
template <bool MB>
__global__ __launch_bounds__(256) void qkv_bf16_gemm_kernel(const __grid_constant__ CUtensorMap tw,
                                                            const __grid_constant__ CUtensorMap tx, __nv_bfloat16* out,
                                                            int m, unsigned long long* stamps) {
#ifdef MUSE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  // v18's parameters for this shape
  constexpr int NR = 64, G = 36, TM = 128, S = 3, ST = 8;
  constexpr int LR = 2304 / G, WB = NR * 128, XB = TM * 128, SB = WB + XB;
  constexpr int NV = NR * TM / 4, OWN = ((NV / 128 + S - 1) / S) * 128;
  constexpr int RB = ST * SB + ST * 16, RECV = RB + 16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, lane = tid & 31, rank = blockIdx.x % S, group = blockIdx.x / S;
  const int tok = blockIdx.y * TM, row = group * 2304 / G;
  const int kb = 128 * rank / S, nkb = 128 * (rank + 1) / S - kb, own = ((NV / 128 + S - 1 - rank) / S) * 128;
  const uint32_t base = smem_u32(sm), bars = base + ST * SB, empty = bars + ST * 8, rb = base + RB;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load = [&](int i) {
    const int stage = i % ST;
    mbarrier_arrive_expect_tx(bars + stage * 8, LR * 128 + (MB ? m * 128 : XB));
    tma_2d_uncast(base + stage * SB, &tw, (kb + i) * 64, group * LR, bars + stage * 8, pw);
    tma_2d_uncast(base + stage * SB + WB, &tx, (kb + i) * 64, tok, bars + stage * 8, px);
  };
  if (tid == 128) {
#pragma unroll
    for (int i = 0; i < ST; i++) {
      mbarrier_init(bars + i * 8, 1);
      mbarrier_init(empty + i * 8, 4);
    }
    mbarrier_init(rb, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int i = 0; i < ST; i++)
      if (i < nkb) load(i);
  }
  __syncthreads();
  if (tid == 128) {
    mbarrier_arrive_expect_tx(rb, (S - 1) * own * 16);
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();
  if (tid >= 128) {
    if (tid == 128)
      for (int i = ST; i < nkb; i++) {
        mbarrier_wait_parity(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
        load(i);
      }
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  float a[(TM / 64) * (NR / 2)];
#pragma unroll
  for (int h = 0; h < TM / 64; h++)
#pragma unroll
    for (int j = 0; j < NR / 2; j++) asm volatile("mov.b32 %0, 0;" : "=f"(a[h * (NR / 2) + j]));
#pragma unroll 1
  for (int i = 0; i < nkb; i++) {
    const int stage = i % ST;
    mbarrier_wait_parity(bars + stage * 8, (i / ST) & 1);
#pragma unroll
    for (int h = 0; h < TM / 64; h++)
#pragma unroll
      for (int j = 0; j < NR / 2; j++) asm volatile("" : "+f"(a[h * (NR / 2) + j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) {
      uint64_t dx = sw128_desc(base + stage * SB + WB + (k / 4) * XB + (k % 4) * 32),
               dw = sw128_desc(base + stage * SB + (k / 4) * WB + (k % 4) * 32);
      wgmma_ss_m64n128(a, dw, dx);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(2) : "memory");
#pragma unroll
    for (int h = 0; h < TM / 64; h++)
#pragma unroll
      for (int j = 0; j < NR / 2; j++) asm volatile("" : "+f"(a[h * (NR / 2) + j])::"memory");
    int done = i - 2;  // the stage whose wgmma group has retired: its slot goes back to the producer
    if (done >= 0 && done + ST < nkb) {
      if (lane == 0) mbar_arrive(empty + (done % ST) * 8);
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < TM / 8; j++) {
    int dst = j % S, local = (j / S) * 128 + tid, slot = rank - (rank > dst);
    if (dst != rank)
      st_async4(mapa_nonvolatile(base + RECV + (slot * OWN + local) * 16, dst),
                make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]), mapa_nonvolatile(rb, dst));
  }
  mbarrier_wait_parity(rb, 0);
#pragma unroll
  for (int j = 0; j < TM / 8; j++)
    if (j % S == rank) {
      float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int r = 0; r < S; r++) {
        float4 z = r == rank ? make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3])
                             : *(float4*)(sm + RECV + ((r - (r > rank)) * OWN + (j / S) * 128 + tid) * 16);
        sum.x += z.x;
        sum.y += z.y;
        sum.z += z.z;
        sum.w += z.w;
      }
      a[4 * j] = sum.x;
      a[4 * j + 1] = sum.y;
      a[4 * j + 2] = sum.z;
      a[4 * j + 3] = sum.w;
    }
  asm volatile("bar.sync 1,128;" ::: "memory");
#pragma unroll
  for (int j = 0; j < TM / 8; j++)
    if (j % S == rank) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]),
                     hi = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
      int rr = (tid / 32) * 16 + ((tid % 16) / 8) * 8, cc = 8 * j + tid % 8;
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" ::"r"(base + 2 * (cc * 72 + rr)),
                   "r"(*(uint32_t*)&lo), "r"(*(uint32_t*)&hi)
                   : "memory");
    }
  asm volatile("bar.sync 1,128;" ::: "memory");
  for (int q = tid; q < (own / 128) * 64; q += 128) {
    int token = (rank + (q / 64) * S) * 8 + (q / 8) % 8, rr = (q % 8) * 8;
    if (tok + token < m)
      *(uint4*)(out + (tok + token) * 2304 + row + rr) = *(uint4*)((__nv_bfloat16*)sm + token * 72 + rr);
  }
}
int qkv_bf16_gemm_launch(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  constexpr int G = 36, S = 3, TM = 128,
                bytes = 8 * (64 + 128) * 128 + 8 * 16 + 16 + (S - 1) * 768 * 16;  // ring, barriers, receive buffer
  static bool ready = false;
  if (!ready) {
    for (auto k : {qkv_bf16_gemm_kernel<false>, qkv_bf16_gemm_kernel<true>}) {
      cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
      if (e != cudaSuccess) return (int)e;
      e = cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      if (e != cudaSuccess) return (int)e;
    }
    ready = true;
  }
  const bool mb = m < TM;  // below 128 tokens: one token block and an x box of m rows
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G * S, (m + TM - 1) / TM);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
#ifdef MUSE_PDL
  cudaLaunchAttribute attr[2] = {};
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
#else
  cudaLaunchAttribute attr[1] = {};
#endif
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {S, 1, 1};
  cfg.attrs = attr;
  cfg.numAttrs = sizeof(attr) / sizeof(attr[0]);
  CUtensorMap tw, tx;
  int e = tensor_map_2d(&tw, (const void*)w, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 8192, G * 64, 64, 64,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  if (e) return e;
  e = tensor_map_2d(&tx, (const void*)x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 8192, m, 64, mb ? m : TM,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  if (e) return e;
  return int(cudaLaunchKernelEx(&cfg, mb ? qkv_bf16_gemm_kernel<true> : qkv_bf16_gemm_kernel<false>, tw, tx,
                                (__nv_bfloat16*)out, m, (unsigned long long*)nullptr));
}
"""
)

qkv_bf16_gemm_SHAPES = {(m, "qkv_gate") for m in range(1, 129)}
qkv_bf16_gemm_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int qkv_bf16_gemm_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
qkv_bf16_gemm_ext = build("qkv_bf16_gemm", qkv_bf16_gemm_CPP, qkv_bf16_gemm_CUDA, ["qkv_bf16_gemm_launch"])


def qkv_bf16_gemm_run(x, w, e):
    out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
    rc = e.qkv_bf16_gemm_launch(
        w.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream
    )
    check_launch("qkv_bf16_gemm launch", rc)
    return out


def qkv_bf16_gemm_prepare(weights):
    w = weights["qkv_gate"]
    if w.shape != (2304, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("qkv_bf16_gemm: needs the qkv_gate weight as CUDA bf16 [2304, 8192]")
    if torch.cuda.get_device_capability(w.device) != (9, 0) or "H200" not in torch.cuda.get_device_name(w.device):
        raise RuntimeError("qkv_bf16_gemm: tuned for an H200")
    with torch.cuda.device(w.device):
        state = {"W": w.contiguous(), "ext": qkv_bf16_gemm_ext}  # the weight itself: the kernel reads it row-major
        qkv_bf16_gemm_run(
            torch.zeros((128, 8192), dtype=torch.bfloat16, device=w.device), state["W"], qkv_bf16_gemm_ext
        )  # warm-up
        # random rows on the m-row x box
        random_rows(
            lambda x, out: out.copy_(qkv_bf16_gemm_run(x, state["W"], qkv_bf16_gemm_ext)), w, (33, 127), "qkv_bf16_gemm"
        )
        torch.cuda.synchronize(w.device)
    return state


def qkv_bf16_gemm_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "qkv_gate") not in qkv_bf16_gemm_SHAPES
        or x.shape[1] != 8192
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.device != state["W"].device
        or x.data_ptr() % 16
    ):
        raise RuntimeError(
            "qkv_bf16_gemm: needs x as contiguous bf16 [1 to 128, 8192] on the weight's device, " "16-byte aligned"
        )
    return qkv_bf16_gemm_run(x, state["W"], state["ext"])


# muse-pdl-begin
def qkv_bf16_gemm_build_pdl():
    return build(
        "qkv_bf16_gemm_pdl", qkv_bf16_gemm_CPP, qkv_bf16_gemm_CUDA, ["qkv_bf16_gemm_launch"], extra=("-DMUSE_PDL",)
    )


def qkv_bf16_gemm_prepare_pdl(weights):
    """PDL form: griddepcontrol.wait at entry, then launch_dependents; otherwise the plain kernel."""
    state = qkv_bf16_gemm_prepare(weights)
    w = state["W"]
    with torch.cuda.device(w.device):
        state["ext"] = qkv_bf16_gemm_build_pdl()
        qkv_bf16_gemm_run(torch.zeros((128, 8192), dtype=torch.bfloat16, device=w.device), w, state["ext"])
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-end


# m = 129-256 qkv_gate, pooler and unpooler: out bf16 [m, n] = x @ W.T with cuBLASLt (BF16 operands, FP32 compute),
# each on one fixed algo configuration rather than cuBLASLt's heuristic pick.
#
# The configs (algo 66, a per-layer tile and custom option) come from v18's cuBLASLt search on H200 with cuBLASLt
# 13.1.1;
# prepare restores them (deterministic, no search), accepts each only if cuBLASLt validates it with FP32 accumulation
# and
# no TF32, and raises on another cuBLASLt version. qkv_gate runs on W as stored (column-major descriptors), pooler and
# unpooler row-major on a transposed copy, the layout their configs were found for. One handle and a 128 MiB workspace
# serve all three plans. m < 256 runs the m = 256 plan in the first m rows of a persistent input per layer, so a state
# serves one stream at a time.
#
# Adapted from v18: its cuBLASLt plans.

bf16_cublaslt_gemm_HOST_CPP = r"""// m = 256 qkv_gate / pooler / unpooler: out bf16 = x @ W.T through cuBLASLt plans
// restored from fixed algo configs. Host C++ only (built as the extension's C++ source; no device code). Adapted
// from v18: its cuBLASLt plans.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <memory>
#include <vector>

#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)

// Namespaced: another extension may bind classes of the same names.
namespace bf16_cublaslt_gemm {
using AlgoConfig = std::array<int64_t, 9>;

// AlgoConfig fields: algo id, tile, split-K, reduction, swizzle, custom, stages, inner, cluster (the last two 16-bit).
AlgoConfig config_of(const cublasLtMatmulAlgo_t& a) {
  AlgoConfig c{};
  for (int i = 0; i < 9; ++i) {
    size_t written = 0;
    if (i >= 7) {
      uint16_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &value, sizeof(value),
                                           &written);
      c[i] = value;
    } else {
      uint32_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &value, sizeof(value),
                                           &written);
      c[i] = value;
    }
  }
  return c;
}

bool set_config(cublasLtMatmulAlgo_t& a, int attr, int value) {
  if (attr >= 7) {
    uint16_t v = value;
    return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) ==
           CUBLAS_STATUS_SUCCESS;
  }
  uint32_t v = value;
  return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) ==
         CUBLAS_STATUS_SUCCESS;
}

struct LtContext {
  cublasLtHandle_t handle = nullptr;
  torch::Tensor workspace;
  explicit LtContext(torch::Tensor ws) : workspace(ws) {
    c10::cuda::CUDAGuard guard(ws.device());
    LT_OK(cublasLtCreate(&handle));
  }
  ~LtContext() {
    if (handle) cublasLtDestroy(handle);
  }
};

// FP32 compute, no fast accumulation. layout bit 0: row-major (x as A), else the weight as A; >= 2: weight [k, n].
struct LtPlan {
  std::shared_ptr<LtContext> context;
  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, d_layout = nullptr;
  torch::Tensor weight;
  int m, n, k, layout;
  cublasLtMatmulAlgo_t algo{};
  size_t workspace = 0;

  LtPlan(std::shared_ptr<LtContext> ctx, torch::Tensor w, int rows, int cols, int inner, int variant)
      : context(ctx), weight(w), m(rows), n(cols), k(inner), layout(variant) {
    c10::cuda::CUDAGuard guard(w.device());
    LT_OK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    int8_t fast = 0;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
    bool is_row = layout % 2;
    bool is_packed = layout >= 2;
    cublasOperation_t trans_a = !is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t trans_b = is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    if (is_row) {
      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, m, k, k));
      LT_OK(
          cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, is_packed ? k : n, is_packed ? n : k, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, m, n, n));
      cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
      for (auto d : {a_layout, b_layout, d_layout})
        LT_OK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    } else {
      LT_OK(
          cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, is_packed ? n : k, is_packed ? k : n, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, n, m, n));
    }
    cublasLtEpilogue_t e = CUBLASLT_EPILOGUE_DEFAULT;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
  }

  ~LtPlan() {
    if (operation) cublasLtMatmulDescDestroy(operation);
    if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
    if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
    if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
  }

  // Accepted only with FP32 (or no) split-K reduction, FP32 accumulation, no TF32, cuBLASLt-validated.
  bool restore(std::vector<int64_t> values) {
    TORCH_CHECK(values.size() == 9, "expected nine cuBLASLt configuration fields");
    cublasLtMatmulAlgo_t a{};
    if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                               CUDA_R_16BF, values[0], &a) != CUBLAS_STATUS_SUCCESS)
      return false;
    for (int i = 1; i < 9; ++i) {
      if (!set_config(a, i, values[i]) && values[i] != 0) return false;
    }
    AlgoConfig c = config_of(a);
    if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
    if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
    uint64_t flags = 0;
    size_t written = 0;
    if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags),
                                          &written) != CUBLAS_STATUS_SUCCESS)
      return false;
    if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
      return false;
    // Algo 66 reports INPUT_16F even for BF16 descriptors (cuBLASLt 13): only TF32 is rejected.
    if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) return false;
    cublasLtMatmulHeuristicResult_t result{};
    if (cublasLtMatmulAlgoCheck(context->handle, operation, a_layout, b_layout, d_layout, d_layout, &a, &result) !=
        CUBLAS_STATUS_SUCCESS)
      return false;
    if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > size_t(context->workspace.numel()))
      return false;
    algo = a;
    workspace = result.workspaceSize;
    return true;
  }

  std::vector<int64_t> config() const {
    AlgoConfig c = config_of(algo);
    return std::vector<int64_t>(c.begin(), c.end());
  }

  int run(torch::Tensor x, torch::Tensor out) {
    const float alpha = 1.0f, beta = 0.0f;
    const void* a = layout % 2 ? x.data_ptr() : weight.data_ptr();
    const void* b = layout % 2 ? weight.data_ptr() : x.data_ptr();
    return int(cublasLtMatmul(context->handle, operation, &alpha, a, a_layout, b, b_layout, &beta, out.data_ptr(),
                              d_layout, out.data_ptr(), d_layout, &algo, context->workspace.data_ptr(), workspace,
                              at::cuda::getCurrentCUDAStream(x.get_device())));
  }
};
}  // namespace bf16_cublaslt_gemm
using namespace bf16_cublaslt_gemm;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("version", []() { return cublasLtGetVersion(); });
  // module_local: two builds of this extension may load side by side.
  pybind11::class_<LtContext, std::shared_ptr<LtContext>>(m, "Context", pybind11::module_local())
      .def(pybind11::init<torch::Tensor>());
  pybind11::class_<LtPlan, std::shared_ptr<LtPlan>>(m, "Plan", pybind11::module_local())
      .def(pybind11::init<std::shared_ptr<LtContext>, torch::Tensor, int, int, int, int>())
      .def("restore", &LtPlan::restore)
      .def("config", &LtPlan::config)
      .def("run", &LtPlan::run);
}
"""

bf16_cublaslt_gemm_SHAPES = {(m, layer) for m in range(129, 257) for layer in ("qkv_gate", "pooler", "unpooler")}
bf16_cublaslt_gemm_BAND_CHECKS = {"pooler": (161, 200)}
bf16_cublaslt_gemm_M = 256
bf16_cublaslt_gemm_WORKSPACE_BYTES = 128 << 20  # v18's workspace size, the one its configs were found with
bf16_cublaslt_gemm_CUBLASLT_VERSION = 130101
# layer -> (layout, algo config fields 0-8); layout 0: column-major on W [n, k], 3: row-major on W.T [k, n].
bf16_cublaslt_gemm_PLANS = {
    "qkv_gate": (0, [66, 124, 1, 0, 0, 0, 35, 0, 2]),
    "pooler": (3, [66, 18, 1, 0, 0, 0, 35, 0, 2]),
    "unpooler": (3, [66, 20, 1, 0, 0, 4, 35, 0, 2]),
}
# Host C++ only; cuBLASLt linked by soname.
bf16_cublaslt_gemm_ext = build(
    "bf16_cublaslt_gemm",
    bf16_cublaslt_gemm_HOST_CPP,
    None,
    None,
    torch_headers=True,
    with_cuda=True,
    extra_cflags=["-O3", "-std=c++20", "-fno-gnu-unique"],
    extra_ldflags=["-l:libcublasLt.so.13"],
)


def bf16_cublaslt_gemm_pack(layer, w):
    """The matrix the plan multiplies: W (layout 0) or a contiguous W.T (layout 3)."""
    return w.t().contiguous() if bf16_cublaslt_gemm_PLANS[layer][0] >= 2 else w


def bf16_cublaslt_gemm_plan(context, layer, w):
    layout, config = bf16_cublaslt_gemm_PLANS[layer]
    n, k = w.shape
    p = bf16_cublaslt_gemm_ext.Plan(context, bf16_cublaslt_gemm_pack(layer, w), bf16_cublaslt_gemm_M, n, k, layout)
    if not p.restore(config) or p.config() != config:
        raise RuntimeError(f"bf16_cublaslt_gemm: cuBLASLt algo {config} for {layer} could not be restored")
    return {"plan": p, "n": n, "k": k}


def bf16_cublaslt_gemm_run(x, st):
    out = torch.empty((bf16_cublaslt_gemm_M, st["n"]), dtype=torch.bfloat16, device=x.device)
    rc = st["plan"].run(x, out)
    if rc:
        raise RuntimeError(f"bf16_cublaslt_gemm: cuBLASLt launch failed: status {rc}")
    return out


def bf16_cublaslt_gemm_run_padded(x, st):
    """m < M: the M-row plan on the layer's M-row input holding x in its first m rows; those rows."""
    m = x.shape[0]
    st["xpad"][:m].copy_(x)
    return bf16_cublaslt_gemm_run(st["xpad"], st)[:m]


def bf16_cublaslt_gemm_prepare(weights):
    device = weights["qkv_gate"].device
    with torch.cuda.device(device):
        if torch.cuda.get_device_capability(device) != (9, 0):
            raise RuntimeError("bf16_cublaslt_gemm: needs sm_90")
        if bf16_cublaslt_gemm_ext.version() != bf16_cublaslt_gemm_CUBLASLT_VERSION:
            raise RuntimeError(
                f"bf16_cublaslt_gemm: cuBLASLt version {bf16_cublaslt_gemm_ext.version()} != "
                f"{bf16_cublaslt_gemm_CUBLASLT_VERSION}"
            )
        workspace = torch.empty(bf16_cublaslt_gemm_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        context = bf16_cublaslt_gemm_ext.Context(workspace)
        layers = {}
        for layer in bf16_cublaslt_gemm_PLANS:
            w = weights[layer]
            if w.dtype != torch.bfloat16 or not w.is_cuda or w.device != device:
                raise RuntimeError(f"bf16_cublaslt_gemm: needs the {layer} weight as CUDA bf16 on {device}")
            layers[layer] = bf16_cublaslt_gemm_plan(context, layer, w.contiguous())
            bf16_cublaslt_gemm_run(
                torch.zeros((bf16_cublaslt_gemm_M, w.shape[1]), dtype=torch.bfloat16, device=device), layers[layer]
            )  # warm-up
            layers[layer]["xpad"] = torch.zeros((bf16_cublaslt_gemm_M, w.shape[1]), dtype=torch.bfloat16, device=device)
            # band m through the padded input
            if layer in bf16_cublaslt_gemm_BAND_CHECKS:
                st, ms = layers[layer], bf16_cublaslt_gemm_BAND_CHECKS[layer]
                random_rows(
                    lambda x, out, st=st: out.copy_(bf16_cublaslt_gemm_run_padded(x, st)), w, ms, "bf16_cublaslt_gemm"
                )
        torch.cuda.synchronize(device)
    return {"workspace": workspace, "context": context, "layers": layers}


def bf16_cublaslt_gemm_kernel_fn(data, state):
    x, st = data["x"], state["layers"][data["config"]["layer"]]
    if (
        (x.shape[0], data["config"]["layer"]) not in bf16_cublaslt_gemm_SHAPES
        or x.shape[1] != st["k"]
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 256
    ):
        raise RuntimeError("bf16_cublaslt_gemm: needs x as contiguous bf16 [m in its band, k], 256-byte aligned")
    if x.shape[0] < bf16_cublaslt_gemm_M:
        return bf16_cublaslt_gemm_run_padded(x, st)
    return bf16_cublaslt_gemm_run(x, st)


# m = 1-128 o: out bf16 [m, 8192] = x @ W.T on the BF16 weight W [8192, 1024] (re-laid out once, values unchanged).
#
# 128 CTAs x 256 threads (one wave), CTA t computing output columns 64t..64t+63 for all 128 tokens. A producer thread
# streams W by bulk copy and x by 3D TMA into a 4-stage ring of 48 KB (k128 per stage); each stage lands as two k64
# parts
# with their own mbarrier, so the wgmma starts on part 0 while part 1 is in flight, and the previous stage's slot is
# released mid-stage, once part 0's wgmma group has retired it. W is packed stage-major in the 128-byte TMA swizzle, so
# all CTAs read one contiguous 2 MB span at a time. The consumer warpgroup runs m64n128k16 wgmma (W = A, x = B) into
# FP32
# and stores BF16 through shared memory (stmatrix.trans) as 16-byte rows. Bound by the W + x stream. Below 128 tokens
# the x box has m rows (out-of-bounds box rows are slow); tile rows past m feed only output rows that are not stored.
#
# Adapted from v18: its ol_projection<128, 128, 4, 3, 1, 1, 1> and weight swizzle-pack.

o_bf16_gemm_halfstage_CUDA = (
    r"""// m <= 128 o: out bf16 [m, 8192] = x bf16 [m, 1024] @ W.T, W bf16 [8192, 1024]
// pre-swizzled, stage-major. Adapted from v18: its ol_projection.
"""
    + CUH_PTX
    + r"""
"""
    + CUH_WGMMA
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""

// A stage lands as 2 k-parts with their own mbarrier: the wgmma starts on part 0 while part 1 is in flight. tw
// (unread), dbg (null) keep the parameter offsets. MB: tile rows past m keep stale smem, reaching only tokens past m.
template <bool MB>
__global__ __launch_bounds__(256) void o_bf16_gemm_halfstage_kernel(const __grid_constant__ CUtensorMap tw,
                                                                    const __grid_constant__ CUtensorMap tx,
                                                                    const uint8_t* w, __nv_bfloat16* out, int m,
                                                                    long long* dbg) {
#ifdef MUSE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  constexpr int BN = 128, BK = 128, ST = 4, HV = 2, T = 128, R_ = 64, CT = 128;
  constexpr int AB = 64 * BK * 2, SB = (64 + T) * BK * 2, IT = 1024 / BK, TH = 256;
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int KP = BK / 64 / HV, PB = SB / HV, WP = AB / HV;
  uint32_t base = smem_u32(sm), full = base + ST * SB, empty = full + ST * HV * 8;
  int tid = threadIdx.x, nt = blockIdx.x, mt = blockIdx.y;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load = [&](int i) {
    int s = i % ST;
#pragma unroll
    for (int h = 0; h < HV; h++) {
      uint32_t fb = full + (s * HV + h) * 8;
      mbarrier_arrive_expect_tx(fb, MB ? WP + m * 128 : PB);
      // W is stage-major: all CTAs' current stage is one contiguous 2 MB span.
      const uint8_t* src = w + ((long)i * (8192 / R_) + nt) * AB + h * WP;
      bulk_load(base + s * SB + h * WP, src, WP, fb, pw);
      tma_3d(base + s * SB + AB + h * KP * T * 128, &tx, mt * T, i * (BK / 64) + h * KP, fb, px);
    }
  };
  if (tid == CT) {
#pragma unroll
    for (int s = 0; s < ST; s++) {
#pragma unroll
      for (int h = 0; h < HV; h++) mbarrier_init(full + (s * HV + h) * 8, 1);
      mbarrier_init(empty + s * 8, 1);
    }
    fence_mbarrier_init();
#pragma unroll
    for (int i = 0; i < ST; i++) load(i);
  }
  __syncthreads();
  if (tid >= CT) {
    if (tid == CT) {
#pragma unroll 1
      for (int i = ST; i < IT; i++) {
        mbar_wait_cta(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
        load(i);
      }
    }
  } else {
    float a[BN / 2];
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j])::"memory");
#pragma unroll 1
    for (int i = 0; i < IT; i++) {
      int s = i % ST;
      mbar_wait_cta(full + (s * HV) * 8, (i / ST) & 1);
#pragma unroll
      for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < BK / 16; kk++) {
        if (kk > 0 && kk % (BK / 16 / HV) == 0) {
          // Part 0 is its own commit group: after wait_group 1 the previous stage is done and its slot freed. The
          // wgmma.fence after the mid-stage wait keeps ptxas from serializing the wgmmas.
          asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
          asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
          for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
          if (i >= 1 && i - 1 + ST < IT && tid % 128 == 0 && kk == BK / 16 / HV)
            mbar_arrive(empty + ((i - 1) % ST) * 8);
          mbar_wait_cta(full + (s * HV + kk / (BK / 16 / HV)) * 8, (i / ST) & 1);
          asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        }
        uint64_t aw = sw128_desc(base + s * SB + (kk / 4) * 8192 + (kk % 4) * 32);
        uint64_t ax = sw128_desc(base + s * SB + AB + (kk / 4) * T * 128 + (tid / 128) * BN * 128 + (kk % 4) * 32);
        wgmma_ss_m64n128(a, aw, ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
      for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
    asm volatile("bar.sync 1,%0;" ::"n"(CT) : "memory");
#pragma unroll
    for (int j = 0; j < BN / 8; j++) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]);
      __nv_bfloat162 hi = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
      int rb = ((tid % 128) / 32) * 16 + ((tid % 16) / 8) * 8, cb = (tid / 128) * BN + 8 * j + (tid % 8);
      uint32_t d = base + 2 * (cb * 72 + rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" ::"r"(d), "r"(*(uint32_t*)&lo),
                   "r"(*(uint32_t*)&hi)
                   : "memory");
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int q = tid; q < T * (R_ / 8); q += TH) {  // kept rolled (4 trips per thread)
    int token = q / (R_ / 8), row = (q % (R_ / 8)) * 8;
    if (mt * T + token < m) {
      uint4 v = *(uint4*)((__nv_bfloat16*)sm + token * 72 + row);
      __nv_bfloat16* dst = out + (long)(mt * T + token) * 8192 + nt * R_ + row;
      *(uint4*)dst = v;
    }
  }
}

int o_bf16_gemm_halfstage_launch(int64_t x, int64_t w, int64_t out, int m, int64_t stream) {
  constexpr int SMEM = 4 * ((64 + 128) * 128 * 2 + 8 * 2 + 8);  // ring + barriers (> the 18 KB epilogue tile)
  static bool configured = false;
  if (!configured) {
    for (auto k : {o_bf16_gemm_halfstage_kernel<false>, o_bf16_gemm_halfstage_kernel<true>}) {
      int rc = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
      if (rc) return rc;
    }
    configured = true;
  }
  const bool mb = m < 128;  // below 128 tokens: one token block and an x box of m rows
  auto kern = mb ? o_bf16_gemm_halfstage_kernel<true> : o_bf16_gemm_halfstage_kernel<false>;
  CUtensorMap tw, tx;
  int rc = tensor_map_3d(&tw, (void*)w, 8192, 64, 128);
  if (rc) return rc;
  rc = tensor_map_3d(&tx, (void*)x, m, mb ? m : 128, 64);
  if (rc) return rc;
#ifdef MUSE_PDL
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128, (m + 127) / 128);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1] = {};
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return int(cudaLaunchKernelEx(&cfg, kern, tw, tx, (const uint8_t*)w, (__nv_bfloat16*)out, m, (long long*)nullptr));
#else
  kern<<<dim3(128, (m + 127) / 128), 256, SMEM, (cudaStream_t)stream>>>(tw, tx, (const uint8_t*)w, (__nv_bfloat16*)out,
                                                                        m, nullptr);
  return int(cudaGetLastError());
#endif
}
"""
)

o_bf16_gemm_halfstage_SHAPES = {(m, "o") for m in range(1, 129)}
o_bf16_gemm_halfstage_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int o_bf16_gemm_halfstage_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
o_bf16_gemm_halfstage_ext = build(
    "o_bf16_gemm_halfstage", o_bf16_gemm_halfstage_CPP, o_bf16_gemm_halfstage_CUDA, ["o_bf16_gemm_halfstage_launch"]
)


def o_bf16_gemm_halfstage_pack(w):
    """W [8192, 1024] -> [8 stages][128 tiles][2 k-blocks][64 rows][64 k], 128-byte swizzled 64 x 64 blocks."""
    return sw128_tiles(w).reshape(128, 8, 2, 64, 64).permute(1, 0, 2, 3, 4).contiguous()


def o_bf16_gemm_halfstage_run(x, W, e):
    out = torch.empty((x.shape[0], 8192), dtype=torch.bfloat16, device=x.device)
    rc = e.o_bf16_gemm_halfstage_launch(
        x.data_ptr(), W.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream
    )
    check_launch("o_bf16_gemm_halfstage launch", rc)
    return out


def o_bf16_gemm_halfstage_check(W, w, e):
    """Random rows against FP64 (relative L2 and per element), then at m = 33 and 127; raises on failure."""
    g = torch.Generator(device=w.device).manual_seed(1234)
    for _ in range(3):
        x = torch.randn((128, 1024), generator=g, device=w.device, dtype=torch.float32).to(torch.bfloat16)
        out, ref = o_bf16_gemm_halfstage_run(x, W, e).double(), x.double() @ w.double().T
        err = float((out - ref).norm() / ref.norm())
        rms = ref.square().mean(dim=1, keepdim=True).sqrt()
        # Margins inside the judge's 1%: an exact-weight GEMM errs only by FP32 sum order and BF16 output.
        bad = int(((out - ref).abs() > 0.01 * ref.abs() + 0.01 * rms).sum())
        if not torch.isfinite(out).all() or err > 5e-3 or bad:
            raise RuntimeError(f"o_bf16_gemm_halfstage: check failed (rel L2 {err:.3e}, {bad} elements off)")
    random_rows(lambda x, out: out.copy_(o_bf16_gemm_halfstage_run(x, W, e)), w, (33, 127), "o_bf16_gemm_halfstage")


def o_bf16_gemm_halfstage_prepare(weights):
    w = weights["o"]
    if w.shape != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("o_bf16_gemm_halfstage: needs the o weight as CUDA bf16 [8192, 1024]")
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        raise RuntimeError("o_bf16_gemm_halfstage: needs compute capability 9.0")
    with torch.cuda.device(w.device):
        state = {"W": o_bf16_gemm_halfstage_pack(w.contiguous()), "ext": o_bf16_gemm_halfstage_ext}
        o_bf16_gemm_halfstage_check(state["W"], w, o_bf16_gemm_halfstage_ext)
        torch.cuda.synchronize(w.device)
    return state


def o_bf16_gemm_halfstage_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "o") not in o_bf16_gemm_halfstage_SHAPES
        or x.shape[1] != 1024
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.device != state["W"].device
        or x.data_ptr() % 16
    ):
        raise RuntimeError(
            "o_bf16_gemm_halfstage: needs x as contiguous bf16 [1 to 128, 1024] on the weight's "
            "device, 16-byte aligned"
        )
    return o_bf16_gemm_halfstage_run(x, state["W"], state["ext"])


# muse-pdl-begin
def o_bf16_gemm_halfstage_build_pdl():
    return build(
        "o_bf16_gemm_halfstage_pdl",
        o_bf16_gemm_halfstage_CPP,
        o_bf16_gemm_halfstage_CUDA,
        ["o_bf16_gemm_halfstage_launch"],
        extra=("-DMUSE_PDL",),
    )


def o_bf16_gemm_halfstage_prepare_pdl(weights):
    """PDL form: griddepcontrol.wait at entry, then launch_dependents; otherwise the plain kernel."""
    state = o_bf16_gemm_halfstage_prepare(weights)
    with torch.cuda.device(state["W"].device):
        state["ext"] = o_bf16_gemm_halfstage_build_pdl()
        o_bf16_gemm_halfstage_check(state["W"], weights["o"], state["ext"])
        torch.cuda.synchronize(state["W"].device)
    return state


# muse-pdl-end


# Pooler for m = 1-224 tokens: out bf16 [m, 4096] = x @ W.T, W bf16 [4096, 8192] held losslessly in 12 bits per value.
#
# W is packed once in c12 (muse_kernels.formats.c12, layout 5, 'paired_rot'): low byte, sign and a 3-bit offset in an
# 8-wide exponent window [B, B + 8), with XOR escapes from per-thread lists. The decode ORs the offset onto a code base
# C
# (a multiple of 8 near B), one LOP3 per 4 values, so it multiplies w * 4^(C - B) exactly and the epilogue scales the
# FP32
# sums by 4^(B - C). Prepare proves the packing bit-exact on the CPU and the kernel on the GPU (one-hot rows over every
# k
# at m = 128, random rows at both ends of every other build). Bound by the W stream, read once for all tokens and stored
# stage-major, so all CTAs read one contiguous span at a time.
#
# One template over the token tile NT (wgmma N 32 .. 224; VARIANTS picks the smallest holding m). 64 row blocks of 64
# rows x K split 2 = 128 CTAs (one wave), each K pair a cluster of 2. A k128 stage is one 12 KB W copy and two
# NT x 64 x tiles; warpgroup g takes k64 chunk g of every stage, so both share the ring slots in lockstep
# (4 W + 4 x up to 160 tokens, 3 + 3 above). One producer lane issues the first ring in consumption order, then a W lane
# and an x lane refill it. The math warpgroups decode W into wgmma A registers (LOP3 + PRMT, escape XORs from a
# per-thread
# cursor) and run swap-AB m64nNTk16 register-A wgmma, x the SW128 smem B operand; nothing that can wait sits between a
# stage's wgmma issue and the next decode, and the unrolled mainloop makes ring slots, barrier addresses and descriptor
# offsets compile-time. The 4 FP32 partials of a row block (2 warpgroups x 2 CTAs) combine on chip: each warpgroup owns
# a
# token quarter, sibling parts go through shared memory and the partner CTA's by st.async, and each owner stores BF16
# from
# registers in a fixed addition order (deterministic). Above 128 tokens the combine buffers alias the x ring, behind a
# cluster barrier. x's TMA box has m rows (out-of-bounds rows are slow; m = 128 uses a full box); tile rows past m feed
# only output rows that are not returned.
#
# Adapted from chenwainuo/okc: its RS128 kernel (12-bit format, decode, register-A swap-AB mainloop, producer).

pooler_c12_gemm_tile_CUDA = (
    r"""// pooler, m <= 224: out bf16 [m, 4096] = x bf16 [m, 8192] @ W.T, W in the lossless
// 12-bit c12 format, K split 2 over a cluster pair, one template over the token tile. Adapted from chenwainuo/okc:
// its RS128 kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <utility>
"""
    + CUH_PTX
    + r"""
"""
    + CUH_WGMMA
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""
"""
    + CUH_CLUSTER
    + r"""

"""
    + CUH_C12_RS
    + r"""
"""
    + CUH_WGMMA_RS
    + r"""
"""
    + CUH_WGMMA_ACC
    + r"""

constexpr int N = 4096, K = 8192, NB = 64, KC = 128, KS = 2, KCS = KC / KS / 2, WB = 12288;
// NT = wgmma N (4 quarters of 8-token groups); chunk g of a k128 stage goes to math WG g. AL (NT > 128): the combine
// buffers alias the x ring.
template <int NT>
struct TileCfg {
  static constexpr int STX = NT <= 160 ? 4 : 3, STW = STX;
  static constexpr int U = STX == 4 ? 4 : 6;  // the mainloop's unroll: a multiple of the ring depths and of 2
  static constexpr bool AL = NT > 128;
  static constexpr int XB = NT * 256, XH = XB / 2;  // x: one warpgroup's tile of a stage
  static constexpr int JG = NT / 32;                // 8-token groups per quarter
  static constexpr int RR = NT * 128, RL = NT * 256, QB = RR / 2;
  static constexpr int SMEM = 1024 + STX * XB + STW * WB + (AL ? 0 : RR + RL) + 8 * (2 * STW + 2 * STX) + 16;
  static_assert(NT % 32 == 0 && NT <= 224, "token tile");
  static_assert(U % STX == 0 && U % STW == 0 && U % 2 == 0 && KCS % 2 == 0, "the mainloop is unrolled by U");
  static_assert(RR + RL <= STX * XB && SMEM <= 232448, "smem");
};

struct GemmParams {
  const uint8_t* W;     // packed, stage-major [KCS][KS][NB][2 chunks][4 tiles][1536]
  const uint32_t* esc;  // per-thread escape lists [KS][NB][8 warps][32 lanes][cap], sentinel ~0 terminated
  __nv_bfloat16* out;   // [NT][N]
  int cap;
  uint32_t Tb;   // code base byte C x 0x01010101 (C a multiple of 8: OR = add)
  float sc;      // 2^(-2 (C - B)): undoes the exponent offset of the decoded weights
  uint32_t xtx;  // bytes of one x stage when the x box has m rows (2 m 128)
};

// Combine: token quarter 2 ks + g is owned by WG g of CTA ks. A thread sends to the same thread index of the owner
// (identical fragment layout), so each owner thread reads back exactly its own entries.
template <int JQ, int JG, int R>
MUSE_DEV void acc_st_async(const float (&D)[R], uint32_t rdst, uint32_t rbar, int t) {
#pragma unroll
  for (int jj = 0; jj < JG; jj++)
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(
                     rdst + (jj * 128 + t) * 16),
                 "f"(D[4 * (JQ + jj)]), "f"(D[4 * (JQ + jj) + 1]), "f"(D[4 * (JQ + jj) + 2]), "f"(D[4 * (JQ + jj) + 3]),
                 "r"(rbar)
                 : "memory");
}
// Own quarter QO, help quarter QH (the partner's WG g owns it), sibling's SO / SH. Help: + sibling part, CTA sum to the
// partner by st.async; own: + sibling part, + partner's sum. Fixed order: (P(ks,g) + P(ks,1-g)) + (P(1-ks,g) + ...).
template <int QO, int QH, int SO, int SH, int NT, int R>
MUSE_DEV void splitk_combine(float (&D)[R], uint32_t lsib, uint32_t lme, uint32_t rme, uint32_t rbme, uint32_t rr,
                             uint32_t rb, __nv_bfloat16* out, int t, int lane, float sc) {
  constexpr int JG = TileCfg<NT>::JG, QB = TileCfg<NT>::QB;
  acc_st_shared<JG * SH, JG>(D, lsib + QB, t);
  asm volatile("bar.sync 1, 256;\n" ::: "memory");  // both warpgroups' help-quarter parts are in smem
  cluster_wait();                                   // the partner's receive barriers are initialised
  acc_add_shared<JG * QH, JG>(D, lme + QB, t);
  acc_st_async<JG * QH, JG>(D, rr, rb, t);
  acc_st_shared<JG * SO, JG>(D, lsib, t);  // own-quarter parts off the send path
  asm volatile("bar.sync 2, 256;\n" ::: "memory");
  acc_add_shared<JG * QO, JG>(D, lme, t);
  mbarrier_wait_parity(rbme, 0);
  acc_add_shared<JG * QO, JG>(D, rme, t);
  acc_store_bf16<JG * QO, JG, N>(D, out, lane, sc);
}

// Both math WGs share each stage's W and x slot (lockstep). RB: an x box of m rows; tile rows past m keep stale smem,
// which reaches only output rows past m.
template <int NT, bool RB>
__global__ void __cluster_dims__(1, KS, 1) __launch_bounds__(384, 1)
    pooler_c12_gemm_tile_kernel(const GemmParams p, const __grid_constant__ CUtensorMap tx) {
  using T = TileCfg<NT>;
  constexpr int STX = T::STX, STW = T::STW, U = T::U, XB = T::XB, XH = T::XH, RR = T::RR, RL = T::RL;
#ifdef MUSE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STX * XB, rrem = T::AL ? xring : wring + STW * WB, rloc = rrem + RR,
                 bars = T::AL ? wring + STW * WB : rloc + RL;
  const uint32_t wfull = bars, wempty = wfull + 8 * STW, xfull = wempty + 8 * STW, xempty = xfull + 8 * STX,
                 rbar = xempty + 8 * STX;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y, c0k = ks * KCS * 2;  // first k64 chunk of this CTA
  const uint32_t* el = p.esc + (size_t)((((ks * NB + nb) * 8 + (warp & 7)) * 32 + lane)) * p.cap;
  uint4 E = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < 8) E = lde4(el);
  // First ring before the CTA barrier, W / x interleaved by stage.
  const uint8_t* const wsrc = p.W + ((size_t)ks * NB + nb) * WB;  // stage-major W: [stage][ks][nb][12 KB]
  uint64_t pol = 0;
  const bool wlane = tid == 8 * 32, xlane = tid == 9 * 32;
  if (wlane) {
    for (int i = 0; i < STW; i++) {
      mbarrier_init(wfull + 8 * i, 1);
      mbarrier_init(wempty + 8 * i, 8);
    }
    for (int i = 0; i < STX; i++) {
      mbarrier_init(xfull + 8 * i, 1);
      mbarrier_init(xempty + 8 * i, 8);
    }
    fence_mbarrier_init();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    uint64_t xp;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(xp));
    static_assert(STW == STX, "the first ring is issued in (W, x) stage pairs");
    for (int s = 0; s < STX; s++) {
      mbarrier_arrive_expect_tx(wfull + 8 * s, WB);
      bulk_load(wring + s * WB, wsrc + (size_t)s * KS * NB * WB, WB, wfull + 8 * s, pol);
      mbarrier_arrive_expect_tx(xfull + 8 * s, RB ? p.xtx : XB);
      tma_2d(xring + s * XB, &tx, (c0k + 2 * s) * 64, 0, xfull + 8 * s, xp);
      tma_2d(xring + s * XB + XH, &tx, (c0k + 2 * s + 1) * 64, 0, xfull + 8 * s, xp);
    }
  } else if (xlane) {
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  } else if (tid == 0) {
    for (int i = 0; i < 2; i++) {
      mbarrier_init(rbar + 8 * i, 1);
      // the partner WG i's st.async bytes complete this phase
      mbarrier_arrive_expect_tx(rbar + 8 * i, RR / 2);
    }
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();  // waited on before the st.async
  if (warp >= 8) {           // producer WG: W lane (warp 8), x lane (warp 9)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (wlane || xlane) {
      const int n = wlane ? STW : STX;
      int slot = 0, r = 1;
      for (int s = n; s < KCS; s++) {
        if (wlane) {
          mbar_wait_cta(wempty + 8 * slot, (r & 1) ^ 1);
          mbarrier_arrive_expect_tx(wfull + 8 * slot, WB);
          bulk_load(wring + slot * WB, wsrc + (size_t)s * KS * NB * WB, WB, wfull + 8 * slot, pol);
        } else {
          mbar_wait_cta(xempty + 8 * slot, (r & 1) ^ 1);
          mbarrier_arrive_expect_tx(xfull + 8 * slot, RB ? p.xtx : XB);
          tma_2d(xring + slot * XB, &tx, (c0k + 2 * s) * 64, 0, xfull + 8 * slot, pol);
          tma_2d(xring + slot * XB + XH, &tx, (c0k + 2 * s + 1) * 64, 0, xfull + 8 * slot, pol);
        }
        if (++slot == n) {
          slot = 0;
          r++;
        }
      }
    }
    if constexpr (T::AL) {  // the second cluster phase (below the mainloop): arrive before exiting
      __syncwarp();
      cluster_wait();
      cluster_arrive_relaxed();
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = __shfl_sync(0xffffffffu, warp >> 2, 0);  // provably warp-uniform
  uint32_t hs = E.x >> 17;
  int ek = 0;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;  // [g][tile][1536]: warp = 4 g + tile
  const uint32_t wf = wfull, we = wempty, xf = xfull, xe = xempty;
  const uint64_t xd0 = sw128_desc_lbo1(xring + g * XH);
  float D[NT / 2];
  uint32_t A0[16], A1[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Qa[3], Qb[3];
  auto ldq = [&](int slot, uint32_t ph, uint4(&Q)[3], bool wait) {
    if (wait) mbar_wait_cta(wf + 8 * slot, ph);
    const uint32_t a = wl + slot * WB;
    Q[0] = lds128(a);
    Q[1] = lds128(a + 512);
    Q[2] = lds128(a + 1024);
    // the generic W reads before the slot's async refill
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(we + 8 * slot);
  };
  auto dec = [&](int s, const uint4(&Q)[3], uint32_t(&A)[16]) {
    uint32_t H[8];
    hi8_or(Q[2], Tb, H);
    while (__any_sync(0xffffffffu, hs == (uint32_t)s)) {
      if (hs == (uint32_t)s) {
        xor8(H, E.x);
        E.x = E.y;
        E.y = E.z;
        E.z = E.w;
        E.w = ~0u;
        if ((++ek & 3) == 0) E = lde4(el + ek);  // rare: a 5th+ escape in this thread's range
        hs = E.x >> 17;
      }
    }
    prmt_a(Q[0], Q[1], H, A);
  };
  auto mma = [&](int slot, uint32_t ph, bool first, uint32_t(&A)[16], uint32_t xok) {
    if (!xok) mbar_wait_cta(xf + 8 * slot, ph);
    fence_acc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++)
      wgmma_rs_m64n<NT>(D, A[4 * q], A[4 * q + 1], A[4 * q + 2], A[4 * q + 3], d + 2 * q, !first || q != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    fence_acc(D);
  };
  auto xrel = [&](int slot) {
    __syncwarp();
    if (lane == 0) mbar_arrive_relaxed(xe + 8 * slot);
  };
  // Nothing waits between a wgmma issue and the next decode: barriers are tested, not waited.
  uint32_t wok = 0;
  // stage U r + i + k: slot (i + k) % S, phase (U / S r + (i + k) / S) & 1 (U a multiple of S)
  auto ph = [&](int S, int r, int ik) { return (uint32_t)(U / S * r + ik / S) & 1u; };
  auto step = [&](int r, int i, uint4(&Qt)[3], uint4(&Qo)[3], uint32_t(&At)[16], uint32_t(&Ao)[16]) {
    const int t = U * r + i;
    const uint32_t p0 = ph(STX, r, i), p1 = ph(STW, r, i + 1), p2 = ph(STW, r, i + 2);
    const uint32_t xok = mbar_test(xf + 8 * (i % STX), p0);
    dec(t, Qt, At);
    const bool ldn = t >= 1 && t + 1 < KCS;
    if (ldn && wok != 0) ldq((i + 1) % STW, p1, Qo, false);
    mma(i % STX, p0, t == 0, At, xok);
    if (ldn && wok == 0) ldq((i + 1) % STW, p1, Qo, true);
    wok = (t + 2 < KCS) ? mbar_test(wf + 8 * ((i + 2) % STW), p2) : 1u;
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fence_a(Ao);
    if (t > 0) xrel((i + STX - 1) % STX);
  };
  auto steps = [&]<int... I>(int r, std::integer_sequence<int, I...>) {
    ((step(r, 2 * I, Qa, Qb, A0, A1), step(r, 2 * I + 1, Qb, Qa, A1, A0)), ...);
  };
  ldq(0, 0, Qa, true);
  ldq(1, 0, Qb, true);
#pragma unroll 1
  for (int r = 0; r < KCS / U; r++) steps(r, std::make_integer_sequence<int, U / 2>{});
  if constexpr (KCS % U != 0) steps(KCS / U, std::make_integer_sequence<int, KCS % U / 2>{});  // the last 2 stages
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fence_acc(D);
  fence_a(A0);
  fence_a(A1);
  if constexpr (T::AL) {
    // Buffers alias the x ring: the cluster phase tells the partner (before its st.async), bar 3 the sibling WG, that
    // this WG's math is past it.
    cluster_wait();
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("bar.sync 3, 256;\n" ::: "memory");
  }
  {
    const int t = tid & 127;
    const uint32_t rr = mapa(rrem + g * T::QB, (uint32_t)(ks ^ 1)), rb = mapa(rbar + 8 * g, (uint32_t)(ks ^ 1));
    __nv_bfloat16* const ob = p.out + nb * 64 + 16 * (warp & 3) + ((lane >> 2) & ~1);
    const uint32_t lsib = rloc + (1 - g) * (RL / 2), lme = rloc + g * (RL / 2), rme = rrem + g * T::QB,
                   rbme = rbar + 8 * g;
    switch (2 * ks + g) {
      case 0:
        splitk_combine<0, 2, 1, 3, NT>(D, lsib, lme, rme, rbme, rr, rb, ob, t, lane, p.sc);
        break;
      case 1:
        splitk_combine<1, 3, 0, 2, NT>(D, lsib, lme, rme, rbme, rr, rb, ob, t, lane, p.sc);
        break;
      case 2:
        splitk_combine<2, 0, 3, 1, NT>(D, lsib, lme, rme, rbme, rr, rb, ob, t, lane, p.sc);
        break;
      default:
        splitk_combine<3, 1, 2, 0, NT>(D, lsib, lme, rme, rbme, rr, rb, ob, t, lane, p.sc);
    }
  }
}

template <int NT, bool RB>
void launch_instance(const GemmParams& p, const CUtensorMap& tx) {
#ifdef MUSE_PDL
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NB, KS);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = TileCfg<NT>::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[1] = {};
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = la;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, pooler_c12_gemm_tile_kernel<NT, RB>, p, tx) == cudaSuccess, "launch failed");
#else
  pooler_c12_gemm_tile_kernel<NT, RB>
      <<<dim3(NB, KS), dim3(384), TileCfg<NT>::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx);
#endif
}
template <int NT, bool RB>
void set_smem_attr() {
  TORCH_CHECK(cudaFuncSetAttribute(pooler_c12_gemm_tile_kernel<NT, RB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   TileCfg<NT>::SMEM) == cudaSuccess,
              "smem attr");
}
#define TILE_INSTANCES(X) \
  X(32, true) X(64, true) X(96, true) X(128, false) X(128, true) X(160, true) X(192, true) X(224, true)

void pooler_c12_gemm_tile_setup(){
#define SET_SMEM_ATTR(nt, rb) set_smem_attr<nt, rb>();
    TILE_INSTANCES(SET_SMEM_ATTR)
#undef SET_SMEM_ATTR
}

torch::Tensor pooler_c12_gemm_tile_launch(torch::Tensor x, torch::Tensor W, torch::Tensor esc, int64_t cap, int64_t Tb,
                                          double sc, int64_t nt, bool rb) {
  const int64_t m = x.size(0);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && m >= 1 && m <= nt &&
                  (rb || m == nt) && x.size(1) == K && x.is_contiguous(),
              "x");
  TORCH_CHECK(W.numel() == (int64_t)NB * KC * WB / 2 && W.scalar_type() == torch::kUInt8 && W.is_contiguous(), "W");
  TORCH_CHECK(
      cap >= 4 && cap % 4 == 0 && esc.numel() == (int64_t)KS * NB * 8 * 32 * cap && esc.scalar_type() == torch::kInt32,
      "esc");
  TORCH_CHECK(((uintptr_t)x.data_ptr()) % 16 == 0 && ((uintptr_t)W.data_ptr()) % 16 == 0 &&
                  ((uintptr_t)esc.data_ptr()) % 16 == 0,
              "align");
  // rows past m (stale smem with an m-row box) are not returned
  auto out = torch::empty({nt, N}, x.options());
  CUtensorMap tx;
  TORCH_CHECK(tensor_map_2d(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, m, 64, rb ? m : nt,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B) == 0,
              "tensor map encode failed");
  GemmParams p;
  p.W = (const uint8_t*)W.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.cap = (int)cap;
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  p.sc = (float)sc;
  p.xtx = (uint32_t)(m * 256);
  bool done = false;
#define LAUNCH_CASE(n, b)         \
  if (nt == n && rb == b) {       \
    launch_instance<n, b>(p, tx); \
    done = true;                  \
  }
  TILE_INSTANCES(LAUNCH_CASE)
#undef LAUNCH_CASE
  TORCH_CHECK(done, "no instance for this token tile");
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
  return out.narrow(0, 0, m);
}
"""
)

pooler_c12_gemm_tile_SHAPES = {(m, "pooler") for m in range(1, 225)}
# (m_lo, m_hi, token tile NT, x box of m rows)
pooler_c12_gemm_tile_VARIANTS = [
    (1, 32, 32, True),
    (33, 64, 64, True),
    (65, 96, 96, True),
    (97, 127, 128, True),
    (128, 128, 128, False),
    (129, 160, 160, True),
    (161, 192, 192, True),
    (193, 224, 224, True),
]
pooler_c12_gemm_tile_N, pooler_c12_gemm_tile_K, pooler_c12_gemm_tile_M = 4096, 8192, 128
# 64-row blocks, k64 chunks, K split 2; k64 chunks per CTA (stage u // 2, warpgroup u % 2)
pooler_c12_gemm_tile_NB = pooler_c12_gemm_tile_N // 64
pooler_c12_gemm_tile_KC, pooler_c12_gemm_tile_KS = pooler_c12_gemm_tile_K // 64, 2
pooler_c12_gemm_tile_KCC = pooler_c12_gemm_tile_KC // pooler_c12_gemm_tile_KS
pooler_c12_gemm_tile_CPP = (
    "torch::Tensor pooler_c12_gemm_tile_launch(torch::Tensor x, torch::Tensor W, "
    "torch::Tensor esc, int64_t cap, int64_t Tb, double sc, int64_t nt, bool rb);\n"
    "void pooler_c12_gemm_tile_setup();"
)
pooler_c12_gemm_tile_ext = build(
    "pooler_c12_gemm_tile",
    pooler_c12_gemm_tile_CPP,
    pooler_c12_gemm_tile_CUDA,
    ["pooler_c12_gemm_tile_launch", "pooler_c12_gemm_tile_setup"],
    torch_headers=True,
)


def pooler_c12_gemm_tile_thread_of(tile, chunk, lane):
    """(thread slot, stage, sort key = the chunk within the CTA) of the math thread decoding
    (16-row tile, k64 chunk, lane): warp 4 * g + tile % 4 of CTA (tile // 4, chunk // KCC), g = the chunk's
    warpgroup."""
    u = chunk % pooler_c12_gemm_tile_KCC
    return (
        ((chunk // pooler_c12_gemm_tile_KCC * pooler_c12_gemm_tile_NB + tile // 4) * 8 + 4 * (u % 2) + tile % 4) * 32
        + lane,
        u // 2,
        u,
    )


def pooler_c12_gemm_tile_origin(slot, stage):
    """(tile, chunk) of a thread slot's escape at a stage: the inverse of thread_of."""
    warp, nb, ks = slot // 32 % 8, slot // 256 % pooler_c12_gemm_tile_NB, slot // (256 * pooler_c12_gemm_tile_NB)
    return nb * 4 + warp % 4, ks * pooler_c12_gemm_tile_KCC + 2 * stage + warp // 4


def pooler_c12_gemm_tile_code_base(v):
    """(window base B, code base C): C is the multiple of 8 nearest B (lower on a tie) keeping every nonzero exponent in
    1 .. 254 after the shift by 2 (C - B); raises on Inf / NaN / subnormal weights or if none."""
    base = window_base(v >> 8 & 127)
    ex, nz = v >> 7 & 255, (v & 0x7FFF) != 0
    if bool(((ex == 255) | ((ex == 0) & nz)).any()):
        raise RuntimeError(
            "pooler_c12_gemm_tile: Inf / NaN / subnormal weights: the exponent offset cannot represent " "them"
        )
    emin, emax = int(ex[nz].min()), int(ex[nz].max())
    kl, kh = -((emin - 1) // 2), (254 - emax) // 2
    cand = [c for c in range(0, 121, 8) if kl <= c - base <= kh]
    if not cand:
        raise RuntimeError("pooler_c12_gemm_tile: exponent range too wide for a code base")
    return base, min(cand, key=lambda c: abs(c - base))


def pooler_c12_gemm_tile_pack(w):
    """W bf16 [N, K] -> state: W c12 stage-major uint8 [KCC / 2][KS][NB][2 chunks][4 tiles][1536], escape lists, cap, Tb
    (C in every byte), sc = 4^(B - C)."""
    v = units(w, 5)
    base, cb = pooler_c12_gemm_tile_code_base(v)
    data, base, cb2, target, esc = c12_scaled_bytes(v, "paired_rot", "up" if cb > base else "down")
    if cb2 != cb or not torch.equal(c12_unpack(data, cb, esc, "paired_rot"), target):
        raise RuntimeError("pooler_c12_gemm_tile: c12 packing is not exact")
    lists, cap = esc_lists(
        esc,
        pooler_c12_gemm_tile_thread_of,
        pooler_c12_gemm_tile_KS * pooler_c12_gemm_tile_NB * 8 * 32,
        pooler_c12_gemm_tile_KC,
    )
    check_lists(lists, cap, esc, pooler_c12_gemm_tile_origin, pooler_c12_gemm_tile_KC, "pooler_c12_gemm_tile")
    W = (
        data.view(pooler_c12_gemm_tile_NB, 4, pooler_c12_gemm_tile_KS, pooler_c12_gemm_tile_KCC // 2, 2, 1536)
        .permute(3, 2, 0, 4, 1, 5)
        .contiguous()
    )
    return {"W": W, "esc": lists, "cap": cap, "Tb": decode_table(cb, "or_bytes"), "sc": 2.0 ** (-2 * (cb - base))}


def pooler_c12_gemm_tile_variant(m):
    """(token tile, x box of m rows) of the build that serves m tokens."""
    for lo, hi, nt, rb in pooler_c12_gemm_tile_VARIANTS:
        if lo <= m <= hi:
            return nt, rb
    raise RuntimeError(f"pooler_c12_gemm_tile: no build for m = {m}")


def pooler_c12_gemm_tile_run(x, state):
    nt, rb = pooler_c12_gemm_tile_variant(x.shape[0])
    return state["ext"].pooler_c12_gemm_tile_launch(
        x, state["W"], state["esc"], state["cap"], state["Tb"], state["sc"], nt, rb
    )


def pooler_c12_gemm_tile_check(state, w):
    """At m = 128 one-hot rows over every k (exact) and random rows (plain, with outliers) against FP64
    (check_c12_kernel); then random rows at both ends of every other build; raises on failure."""
    check_c12_kernel(lambda x: pooler_c12_gemm_tile_run(x, state), w, pooler_c12_gemm_tile_M, "pooler_c12_gemm_tile")
    ms = [m for lo, hi, nt, rb in pooler_c12_gemm_tile_VARIANTS if rb for m in (lo, hi)]
    random_rows(lambda x, out: out.copy_(pooler_c12_gemm_tile_run(x, state)), w, ms, "pooler_c12_gemm_tile")


def pooler_c12_gemm_tile_prepare(weights):
    w = weights["pooler"]
    if w.shape != (pooler_c12_gemm_tile_N, pooler_c12_gemm_tile_K) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("pooler_c12_gemm_tile: needs the pooler weight as CUDA bf16 [4096, 8192]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = pooler_c12_gemm_tile_pack(w)
        state["ext"] = pooler_c12_gemm_tile_ext
        pooler_c12_gemm_tile_ext.pooler_c12_gemm_tile_setup()
        pooler_c12_gemm_tile_check(state, w)
        torch.cuda.synchronize(w.device)
    return state


def pooler_c12_gemm_tile_kernel_fn(data, state):
    if (data["x"].shape[0], "pooler") not in pooler_c12_gemm_tile_SHAPES:
        raise RuntimeError("pooler_c12_gemm_tile: needs m = 1 to 224")
    # pooler_c12_gemm_tile_launch checks x: contiguous CUDA bf16 [m, 8192], 16-byte aligned
    return pooler_c12_gemm_tile_run(data["x"], state)


# muse-pdl-begin
def pooler_c12_gemm_tile_build_pdl():
    return build(
        "pooler_c12_gemm_tile_pdl",
        pooler_c12_gemm_tile_CPP,
        pooler_c12_gemm_tile_CUDA,
        ["pooler_c12_gemm_tile_launch", "pooler_c12_gemm_tile_setup"],
        extra=("-DMUSE_PDL",),
        torch_headers=True,
    )


def pooler_c12_gemm_tile_prepare_pdl(weights):
    """PDL form: griddepcontrol.wait at entry, then launch_dependents; otherwise the plain kernel."""
    state = pooler_c12_gemm_tile_prepare(weights)
    w = weights["pooler"].contiguous()
    with torch.cuda.device(w.device):
        state["ext"] = pooler_c12_gemm_tile_build_pdl()
        state["ext"].pooler_c12_gemm_tile_setup()
        pooler_c12_gemm_tile_check(state, w)
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-end


# m = 9-128 unpooler: out bf16 [m, 8192] = x @ W.T, W bf16 [8192, 4096] held losslessly in 12 bits per value.
#
# W is packed once in c12 (muse_kernels.formats.c12, layout 5, 'paired_rot'): low byte, sign and a 3-bit offset in an
# 8-wide exponent window [B, B + 8), with XOR escapes from per-thread lists. The decode ORs the offset onto a code base
# C
# (a multiple of 8 near B), one LOP3 per 4 values (no IADD), so it multiplies w * 4^(C - B) exactly and the epilogue
# scales the FP32 sums by 4^(B - C). Prepare proves the packing bit-exact on the CPU and the kernel on the GPU
# (one-hot rows over every k). Bound by the W stream, 25% smaller than BF16.
#
# 64 row blocks of 128 rows x K split 2 = 128 CTAs (one wave), each K pair a cluster of 2. A producer warpgroup streams
# W
# blocks (bulk copies) and x tiles (2D TMA) through 4 + 4 ring slots, one lane issuing the first ring in consumption
# order. The math warpgroups decode W into wgmma A registers (LOP3 + PRMT, escape XORs from a per-thread cursor) and run
# swap-AB m64n128k16 register-A wgmma, x the SW128 smem B operand; nothing that can wait sits between a stage's wgmma
# issue and the next decode (barriers are tested, not waited, where data may be in flight), and the unrolled mainloop
# makes ring slots, barrier addresses and descriptor offsets compile-time. Token split: CTA 0 takes k64 chunks 0 .. 30
# for
# all 128 tokens, CTA 1 chunks 63 .. 33, and both take the 2 middle chunks for their own 64 tokens only (m64n64 wgmma;
# the
# second W read is an L2 hit). The partner's token half is final before the middle chunks, so it crosses DSMEM
# (st.async from the accumulators) while they run; each CTA then adds the half it received in FP32 and stores BF16
# through
# a swizzled smem tile as 16 B coalesced stores. W is stored block-major in CTA read order. m < 128: x's tensor map has
# m
# rows (TMA zero-fills the rest).
#
# Adapted from chenwainuo/okc: its RS128 kernel (12-bit format, decode, register-A swap-AB mainloop, producer).

unpooler_c12_gemm_splitk_CUDA = (
    r"""// m = 128 unpooler: out bf16 [128, 8192] = x bf16 [128, 4096] @ W.T, W in the
// lossless 12-bit c12 format, K split 2 over a cluster pair. Adapted from chenwainuo/okc: its RS128 kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <utility>
"""
    + CUH_PTX
    + r"""
"""
    + CUH_WGMMA
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""
"""
    + CUH_CLUSTER
    + r"""
"""
    + CUH_C12_RS
    + r"""

constexpr int N = 8192, K = 4096, M = 128, NB = 64, KC = 64, KS = 2, STW = 4, STX = 4;
constexpr int TS = 2, F = (KC - TS) / 2, NS = F + TS;  // token split: F full + TS boundary stages (TS: fewest allowed)
constexpr int HT = M / KS;                             // tokens per K-split owner (64)
constexpr int XB = 16384, WB = 12288;  // per k64 stage: x tile 128 tok x 64 k (SW128), W 128 rows x 64 k c12
constexpr int RB = HT * 128 * 4;
constexpr int SMEM = 1024 + STX * XB + STW * WB + RB + 16384 + 16 * (STW + STX) + 32;  // + BF16 output staging
static_assert(RB == 2 * 16384, "receive buffer: one 16 KB part per warpgroup");
static_assert(TS >= 2 && TS % 2 == 0 && STW == STX, "token split: even boundary chunks");

struct GemmParams {
  const uint8_t* W;     // packed, block-major [F * KS + TS][NB][8 tiles][1536] (the pack's block order)
  const uint32_t* esc;  // per-thread escape lists [KS][NB][8 warps][32 lanes][cap], sentinel ~0 terminated
  __nv_bfloat16* out;   // [M][N]
  int cap;
  uint32_t Tb;  // code base byte C x 0x01010101 (C a multiple of 8: OR = add)
  float sc;     // 2^(-2 (C - B)): undoes the exponent offset of the decoded weights
};
MUSE_DEV void mbar_arrive_n(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(n) : "memory");
}
MUSE_DEV void mbar_arrive_relaxed_n(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(n) : "memory");
}

// Receive layout [g][jj][thread]: each thread reads back exactly its own entries.
template <int JP>
MUSE_DEV void send_partials(const float (&D)[64], uint32_t rrecv, uint32_t rbar, int tid) {
#pragma unroll
  for (int jj = 0; jj < 8; jj++)
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(
                     rrecv + (tid >> 7) * 16384 + (jj * 128 + (tid & 127)) * 16),
                 "f"(D[4 * (JP + jj)]), "f"(D[4 * (JP + jj) + 1]), "f"(D[4 * (JP + jj) + 2]), "f"(D[4 * (JP + jj) + 3]),
                 "r"(rbar)
                 : "memory");
}
// Staging: 16 B chunk c of token row tok at c ^ (tok & 7), conflict-free writes and reads.
MUSE_DEV void combine_store(float (&D)[64], uint32_t recv, uint32_t stg, __nv_bfloat16* out, int tid, int lane, int g,
                            uint32_t rbar, float sc) {
  const int t = lane & 3, w = (tid >> 5) & 3;
  const bool odd = ((lane >> 2) & 1) != 0;
  mbarrier_wait_parity(rbar, 0);
#pragma unroll
  for (int jj = 0; jj < 8; jj++) {
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"(recv + g * 16384 + (jj * 128 + (tid & 127)) * 16)
                 : "memory");
    D[4 * jj] += v.x;
    D[4 * jj + 1] += v.y;
    D[4 * jj + 2] += v.z;
    D[4 * jj + 3] += v.w;
  }
  const uint32_t tile = stg + g * 8192;
#pragma unroll
  for (int jj = 0; jj < 8; jj++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float e0 = D[4 * jj + 2 * h] * sc, e1 = D[4 * jj + 2 * h + 1] * sc;  // exact (power of 2)
      const float r = __shfl_xor_sync(0xffffffffu, odd ? e0 : e1, 4);
      const uint32_t pk = odd ? pack_bf16x2(r, e1) : pack_bf16x2(e0, r);
      const int tok = 8 * jj + 2 * t + (odd ? 1 : 0);
      const int wd = (8 * w + ((lane >> 3) & 3) + 4 * h) ^ ((tok & 7) << 2);
      asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(tile + tok * 128 + wd * 4), "r"(pk) : "memory");
    }
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(1 + g) : "memory");
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int i = (tid & 127) + 128 * k, tok = i >> 3, c = i & 7;
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(tile + tok * 128 + ((c ^ (tok & 7)) << 4))
                 : "memory");
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(out + (size_t)tok * N + 8 * c), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w)
                 : "memory");
  }
}

// Token split: CTA 0 takes chunks 0 .. F - 1, CTA 1 the last F; both compute the TS boundary chunks for their own 64
// tokens, while the partner-half partials (final after stage F - 1) cross DSMEM.
__global__ void __cluster_dims__(1, KS, 1) __launch_bounds__(384, 1)
    unpooler_c12_gemm_splitk_kernel(const GemmParams p, const __grid_constant__ CUtensorMap tx) {
#ifdef MUSE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STX * XB, bars = wring + STW * WB;
  const uint32_t recv = bars, stg = bars + RB, wfull = stg + 16384, wempty = wfull + 8 * STW, xempty = wfull + 16 * STW,
                 xfull = xempty + 8 * STX, rbar = xfull + 8 * STX;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y;
  const uint32_t* el = p.esc + (size_t)((((ks * NB + nb) * 8 + (warp & 7)) * 32 + lane)) * p.cap;
  uint4 E = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < 8) E = lde4(el);
  const uint8_t* const wsrc = p.W + (size_t)nb * WB;                    // + block * NB * WB
  auto kx = [&](int st) { return (ks && st < F) ? KC - 1 - st : st; };  // k64 chunk of stage st
  auto wiss = [&](int st, int slot, uint64_t pol) {
    const int blk = st < F ? st * KS + ks : F * KS + (st - F);
    mbarrier_arrive_expect_tx(wfull + 8 * slot, WB);
    bulk_load(wring + slot * WB, wsrc + (size_t)blk * NB * WB, WB, wfull + 8 * slot, pol);
  };
  auto xiss = [&](int st, int slot, uint64_t pol) {
    if (st < F) {
      mbarrier_arrive_expect_tx(xfull + 8 * slot, XB);
      tma_2d(xring + slot * XB, &tx, kx(st) * 64, 64 * ks, xfull + 8 * slot, pol);
      tma_2d(xring + slot * XB + XB / 2, &tx, kx(st) * 64, 64 * (ks ^ 1), xfull + 8 * slot, pol);
    } else {
      mbarrier_arrive_expect_tx(xfull + 8 * slot, XB / 2);
      tma_2d(xring + slot * XB, &tx, kx(st) * 64, 64 * ks, xfull + 8 * slot, pol);
    }
  };
  // First ring before the CTA barrier, W / x interleaved by stage.
  uint64_t wpol = 0, xpol = 0;
  if (tid == 8 * 32) {
    for (int i = 0; i < STW; i++) {
      mbarrier_init(wfull + 8 * i, 1);
      mbarrier_init(wempty + 8 * i, 8);
    }
    for (int i = 0; i < STX; i++) {
      mbarrier_init(xfull + 8 * i, 1);
      mbarrier_init(xempty + 8 * i, 8);
    }
    fence_mbarrier_init();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(wpol));
    uint64_t xp;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(xp));
    for (int st = 0; st < STW; st++) {
      wiss(st, st, wpol);
      xiss(st, st, xp);
    }
  } else if (tid == 9 * 32) {
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(xpol));
  } else if (tid == 0) {
    for (int i = 0; i < 2; i++) {  // one receive barrier per warpgroup: the partner's WG i sends 16 KB
      mbarrier_init(rbar + 8 * i, 1);
      mbarrier_arrive_expect_tx(rbar + 8 * i, RB / 2);
    }
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();  // waited on before the st.async
  if (warp >= 8) {           // producer WG: W lane (warp 8), x lane (warp 9)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 8 && lane == 0) {
      int slot = 0, r = 1;
      for (int s = STW; s < NS; s++) {
        mbar_wait_cta(wempty + 8 * slot, (r & 1) ^ 1);
        wiss(s, slot, wpol);
        if (++slot == STW) {
          slot = 0;
          r++;
        }
      }
    } else if (warp == 9 && lane == 0) {
      int slot = 0, r = 1;
      for (int s = STX; s < NS; s++) {
        mbar_wait_cta(xempty + 8 * slot, (r & 1) ^ 1);
        xiss(s, slot, xpol);
        if (++slot == STX) {
          slot = 0;
          r++;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = __shfl_sync(0xffffffffu, warp >> 2, 0);  // provably warp-uniform
  uint32_t hs = E.x >> 17;
  int ek = 0;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = sw128_desc_lbo1(xring);
  float D[64];
  uint32_t A0[16], A1[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Qa[3], Qb[3];
  auto ldq = [&](int slot, uint32_t ph, uint4(&Q)[3], bool wait) {
    if (wait) mbar_wait_cta(wfull + 8 * slot, ph);
    const uint32_t a = wl + slot * WB;
    Q[0] = lds128(a);
    Q[1] = lds128(a + 512);
    Q[2] = lds128(a + 1024);
    // the generic W reads before the slot's async refill
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive_n(wempty + 8 * slot, 1u);
  };
  auto dec = [&](int s, const uint4(&Q)[3], uint32_t(&A)[16]) {
    uint32_t H[8];
    hi8_or(Q[2], Tb, H);
    while (__any_sync(0xffffffffu, hs == (uint32_t)s)) {
      if (hs == (uint32_t)s) {
        xor8(H, E.x);
        E.x = E.y;
        E.y = E.z;
        E.z = E.w;
        E.w = ~0u;
        if ((++ek & 3) == 0) E = lde4(el + ek);  // rare: a 5th+ escape in this thread's range
        hs = E.x >> 17;
      }
    }
    prmt_a(Q[0], Q[1], H, A);
  };
  auto mma = [&](int slot, uint32_t ph, bool first, uint32_t(&A)[16], uint32_t xok, bool half) {
    if (!xok) mbar_wait_cta(xfull + 8 * slot, ph);
    fence_acc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);
    if (half) {  // boundary stage: own 64 tokens only (the n64 D fragment is D[0..31], columns 0..63 of the n128 one)
#pragma unroll
      for (int q = 0; q < 4; q++) wgmma_rs_m64n64(D, A[4 * q], A[4 * q + 1], A[4 * q + 2], A[4 * q + 3], d + 2 * q, 1);
    } else {
#pragma unroll
      for (int q = 0; q < 4; q++)
        wgmma_rs_m64n128(D, A[4 * q], A[4 * q + 1], A[4 * q + 2], A[4 * q + 3], d + 2 * q, !first || q != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    fence_acc(D);
  };
  auto xrel = [&](int slot) {
    __syncwarp();
    if (lane == 0) mbar_arrive_relaxed_n(xempty + 8 * slot, 1u);
  };
  // Nothing waits between wgmma issues and the decode (barriers tested). Stage 4 r + C + k: slot (C + k) & 3, phase
  // (r + (C + k) / 4) & 1.
  uint32_t wf = 0;
  auto step = [&]<int C, bool LOOP>(uint32_t r, uint4(&Qt)[3], uint4(&Qo)[3], uint32_t(&At)[16], uint32_t(&Ao)[16],
                                    bool half) {
    const int t = 4 * (int)r + C;
    const uint32_t p0 = (r + (C >> 2)) & 1u, p1 = (r + ((C + 1) >> 2)) & 1u, p2 = (r + ((C + 2) >> 2)) & 1u;
    const uint32_t xf = mbar_test(xfull + 8 * (C & 3), p0);
    dec(t, Qt, At);
    const bool ldn = LOOP || (C >= 1 && C + 1 < NS);
    if (ldn && wf != 0) ldq((C + 1) & 3, p1, Qo, false);
    mma(C & 3, p0, !LOOP && C == 0, At, xf, half);
    if (ldn && wf == 0) ldq((C + 1) & 3, p1, Qo, true);
    wf = (LOOP || C + 2 < NS) ? mbar_test(wfull + 8 * ((C + 2) & 3), p2) : 1u;
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fence_a(Ao);
    if (LOOP || C > 0) xrel((C + 3) & 3);
  };
  ldq(0, 0, Qa, true);
  ldq(1, 0, Qb, true);
  static_assert(F == 31 && STW == 4 && STX == 4, "the unrolled schedule: stage 0, 7 x 4 stages (1 .. 28), 29, 30");
  step.template operator()<0, false>(0u, Qa, Qb, A0, A1, false);
#pragma unroll 1
  for (uint32_t r = 0; r < 7; r++) {  // stages 4 r + 1 .. 4 r + 4
    step.template operator()<1, true>(r, Qb, Qa, A1, A0, false);
    step.template operator()<2, true>(r, Qa, Qb, A0, A1, false);
    step.template operator()<3, true>(r, Qb, Qa, A1, A0, false);
    step.template operator()<4, true>(r, Qa, Qb, A0, A1, false);
  }
  step.template operator()<29, false>(0u, Qb, Qa, A1, A0, false);
  step.template operator()<30, false>(0u, Qa, Qb, A0, A1, false);
  // The partner's half (D[32..63]) is final once stage F - 1 retires: sent during the boundary stages.
  __nv_bfloat16* const ob = p.out + (size_t)(64 * ks) * N + nb * 128 + 64 * g;
  cluster_wait();  // the partner's receive barrier is initialised
  const uint32_t rrecv = mapa(recv, ks ^ 1), rrbar = mapa(rbar + 8 * g, ks ^ 1);
  auto bstep = [&]<int B>() {
    constexpr int s = F + B;
    if constexpr (s % 2 == 0)
      step.template operator()<s, false>(0u, Qa, Qb, A0, A1, true);
    else
      step.template operator()<s, false>(0u, Qb, Qa, A1, A0, true);
    if constexpr (B == 0) send_partials<8>(D, rrecv, rrbar, tid);  // all 32 KB at once
  };
  [&]<int... Bs>(std::integer_sequence<int, Bs...>) {
    (bstep.template operator()<Bs>(), ...);
  }(std::make_integer_sequence<int, TS>{});
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fence_acc(D);
  fence_a(A0);
  fence_a(A1);
  combine_store(D, recv, stg, ob, tid, lane, g, rbar + 8 * g, p.sc);
}

torch::Tensor unpooler_c12_gemm_splitk_launch(torch::Tensor x, torch::Tensor W, torch::Tensor esc, int64_t cap,
                                              int64_t Tb, double sc) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= M &&
                  x.size(1) == K && x.is_contiguous(),
              "x");
  TORCH_CHECK(W.numel() == (int64_t)(F * KS + TS) * NB * WB && W.scalar_type() == torch::kUInt8 && W.is_contiguous(),
              "W");
  TORCH_CHECK(
      cap >= 4 && cap % 4 == 0 && esc.numel() == (int64_t)KS * NB * 8 * 32 * cap && esc.scalar_type() == torch::kInt32,
      "esc");
  TORCH_CHECK(((uintptr_t)x.data_ptr()) % 16 == 0 && ((uintptr_t)W.data_ptr()) % 16 == 0 &&
                  ((uintptr_t)esc.data_ptr()) % 16 == 0,
              "align");
  auto out = torch::empty({M, N}, x.options());
  // Box rows past m read as zeros (TMA out-of-bounds fill); the first m rows are returned.
  CUtensorMap tx;
  TORCH_CHECK(tensor_map_2d(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, x.size(0), 64, M / 2,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B) == 0,
              "tensor map encode failed");
  GemmParams p;
  p.W = (const uint8_t*)W.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.cap = (int)cap;
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  p.sc = (float)sc;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(unpooler_c12_gemm_splitk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     SMEM) == cudaSuccess,
                "smem attr");
    attr = true;
  }
#ifdef MUSE_PDL
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NB, KS);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[1] = {};
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = la;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, unpooler_c12_gemm_splitk_kernel, p, tx) == cudaSuccess, "launch failed");
#else
  unpooler_c12_gemm_splitk_kernel<<<dim3(NB, KS), dim3(384), SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx);
#endif
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
  return out.narrow(0, 0, x.size(0));
}
"""
)

# m <= 8: the output is this GPU's 1024-row slice
unpooler_c12_gemm_splitk_SHAPES = {(m, "unpooler") for m in range(9, 129)}
unpooler_c12_gemm_splitk_N, unpooler_c12_gemm_splitk_K, unpooler_c12_gemm_splitk_M = 8192, 4096, 128
unpooler_c12_gemm_splitk_NB = unpooler_c12_gemm_splitk_N // 128
unpooler_c12_gemm_splitk_KC = unpooler_c12_gemm_splitk_K // 64
unpooler_c12_gemm_splitk_KS, unpooler_c12_gemm_splitk_TS = 2, 2
# full stages per CTA, then TS boundary stages
unpooler_c12_gemm_splitk_F = (unpooler_c12_gemm_splitk_KC - unpooler_c12_gemm_splitk_TS) // 2
unpooler_c12_gemm_splitk_CPP = (
    "torch::Tensor unpooler_c12_gemm_splitk_launch(torch::Tensor x, torch::Tensor W, "
    "torch::Tensor esc, int64_t cap, int64_t Tb, double sc);"
)
unpooler_c12_gemm_splitk_ext = build(
    "unpooler_c12_gemm_splitk",
    unpooler_c12_gemm_splitk_CPP,
    unpooler_c12_gemm_splitk_CUDA,
    ["unpooler_c12_gemm_splitk_launch"],
    torch_headers=True,
)


def unpooler_c12_gemm_splitk_blocks():
    """k64 chunk of each W block in kernel order: [F][KS] full stages (CTA 0 reads chunk s at stage s, CTA 1 chunk
    KC - 1 - s), then the TS boundary chunks F .. KC - 1 - F (both CTAs, stage = chunk)."""
    full = [
        s if ks == 0 else unpooler_c12_gemm_splitk_KC - 1 - s
        for s in range(unpooler_c12_gemm_splitk_F)
        for ks in range(unpooler_c12_gemm_splitk_KS)
    ]
    return full + list(range(unpooler_c12_gemm_splitk_F, unpooler_c12_gemm_splitk_F + unpooler_c12_gemm_splitk_TS))


# A boundary chunk's escapes are listed in both CTAs; an entry carries tile + T ks (ks: the CTA decoding it).
unpooler_c12_gemm_splitk_T = unpooler_c12_gemm_splitk_N // 16


def unpooler_c12_gemm_splitk_thread_of(tile, chunk, lane):
    """(thread slot, stage, sort key = the stage) of the math thread decoding (listed 16-row tile, k64 chunk, lane):
    warp tile % 8 of CTA (tile % T // 8, ks); CTA 1 runs its full chunks downward."""
    u = torch.where(
        (tile >= unpooler_c12_gemm_splitk_T) & (chunk >= unpooler_c12_gemm_splitk_F + unpooler_c12_gemm_splitk_TS),
        unpooler_c12_gemm_splitk_KC - 1 - chunk,
        chunk,
    )
    return tile * 32 + lane, u, u


def unpooler_c12_gemm_splitk_origin(slot, st):
    """(listed tile, chunk) of a thread slot's escape at a stage: the inverse of thread_of."""
    tile = slot // 32
    return tile, torch.where(
        (tile >= unpooler_c12_gemm_splitk_T) & (st < unpooler_c12_gemm_splitk_F),
        unpooler_c12_gemm_splitk_KC - 1 - st,
        st,
    )


def unpooler_c12_gemm_splitk_code_base(v):
    """(window base B, code base C): C is the multiple of 8 nearest B (lower on a tie) keeping every nonzero exponent in
    1 .. 254 after the shift by 2 (C - B); raises on Inf / NaN / subnormal weights or if none."""
    base = window_base(v >> 8 & 127)
    ex, nz = v >> 7 & 255, (v & 0x7FFF) != 0
    if bool(((ex == 255) | ((ex == 0) & nz)).any()):
        raise RuntimeError(
            "unpooler_c12_gemm_splitk: Inf / NaN / subnormal weights: the exponent offset cannot " "represent them"
        )
    emin, emax = int(ex[nz].min()), int(ex[nz].max())
    kl, kh = -((emin - 1) // 2), (254 - emax) // 2
    cand = [c for c in range(0, 121, 8) if kl <= c - base <= kh]
    if not cand:
        raise RuntimeError("unpooler_c12_gemm_splitk: exponent range too wide for a code base")
    return base, min(cand, key=lambda c: abs(c - base))


def unpooler_c12_gemm_splitk_pack(w):
    """W bf16 [N, K] -> state: W c12 block-major uint8 [F * KS + TS][NB][8 tiles][1536] (blocks()), escape lists, cap,
    Tb (C in every byte), sc = 4^(B - C)."""
    v = units(w, 5)
    base, cb = unpooler_c12_gemm_splitk_code_base(v)
    data, base, cb2, target, esc = c12_scaled_bytes(v, "paired_rot", "up" if cb > base else "down")
    if cb2 != cb or not torch.equal(c12_unpack(data, cb, esc, "paired_rot"), target):
        raise RuntimeError("unpooler_c12_gemm_splitk: c12 packing is not exact")
    tile, chunk, lane, value, xor7 = esc
    cov = (
        chunk < unpooler_c12_gemm_splitk_F + unpooler_c12_gemm_splitk_TS,
        chunk >= unpooler_c12_gemm_splitk_F,
    )  # the chunks CTA 0 / CTA 1 decode
    listed = (
        torch.cat([tile[c] + unpooler_c12_gemm_splitk_T * ks for ks, c in enumerate(cov)]),
        torch.cat([chunk[c] for c in cov]),
        torch.cat([lane[c] for c in cov]),
        torch.cat([value[c] for c in cov]),
        torch.cat([xor7[c] for c in cov]),
    )
    lists, cap = esc_lists(
        listed,
        unpooler_c12_gemm_splitk_thread_of,
        unpooler_c12_gemm_splitk_KS * unpooler_c12_gemm_splitk_NB * 8 * 32,
        unpooler_c12_gemm_splitk_KC,
    )
    check_lists(
        lists, cap, listed, unpooler_c12_gemm_splitk_origin, unpooler_c12_gemm_splitk_KC, "unpooler_c12_gemm_splitk"
    )
    W = (
        data.view(unpooler_c12_gemm_splitk_NB, 8, unpooler_c12_gemm_splitk_KC, 1536)
        .permute(2, 0, 1, 3)[torch.tensor(unpooler_c12_gemm_splitk_blocks(), device=data.device)]
        .contiguous()
    )
    return {"W": W, "esc": lists, "cap": cap, "Tb": decode_table(cb, "or_bytes"), "sc": 2.0 ** (-2 * (cb - base))}


def unpooler_c12_gemm_splitk_run(x, state):
    return state["ext"].unpooler_c12_gemm_splitk_launch(
        x, state["W"], state["esc"], state["cap"], state["Tb"], state["sc"]
    )


def unpooler_c12_gemm_splitk_check(state, w):
    """One-hot rows over every k (exact) and random rows (plain, with outliers) against FP64 (check_c12_kernel), then at
    m = 89 and 110; raises on failure."""
    check_c12_kernel(
        lambda x: unpooler_c12_gemm_splitk_run(x, state), w, unpooler_c12_gemm_splitk_M, "unpooler_c12_gemm_splitk"
    )
    random_rows(
        lambda x, out: out.copy_(unpooler_c12_gemm_splitk_run(x, state)), w, (89, 110), "unpooler_c12_gemm_splitk"
    )


def unpooler_c12_gemm_splitk_prepare(weights):
    w = weights["unpooler"]
    if (
        w.shape != (unpooler_c12_gemm_splitk_N, unpooler_c12_gemm_splitk_K)
        or w.dtype != torch.bfloat16
        or not w.is_cuda
    ):
        raise RuntimeError("unpooler_c12_gemm_splitk: needs the unpooler weight as CUDA bf16 [8192, 4096]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = unpooler_c12_gemm_splitk_pack(w)
        state["ext"] = unpooler_c12_gemm_splitk_ext
        unpooler_c12_gemm_splitk_check(state, w)
        torch.cuda.synchronize(w.device)
    return state


def unpooler_c12_gemm_splitk_kernel_fn(data, state):
    if (data["x"].shape[0], "unpooler") not in unpooler_c12_gemm_splitk_SHAPES:
        raise RuntimeError("unpooler_c12_gemm_splitk: needs m = 9 to 128")
    # unpooler_c12_gemm_splitk_launch checks x: contiguous CUDA bf16 [<= 128, 4096], 16-byte aligned
    return unpooler_c12_gemm_splitk_run(data["x"], state)


# muse-pdl-begin
def unpooler_c12_gemm_splitk_build_pdl():
    return build(
        "unpooler_c12_gemm_splitk_pdl",
        unpooler_c12_gemm_splitk_CPP,
        unpooler_c12_gemm_splitk_CUDA,
        ["unpooler_c12_gemm_splitk_launch"],
        extra=("-DMUSE_PDL",),
        torch_headers=True,
    )


def unpooler_c12_gemm_splitk_prepare_pdl(weights):
    """PDL form: griddepcontrol.wait at entry, then launch_dependents; otherwise the plain kernel."""
    state = unpooler_c12_gemm_splitk_prepare(weights)
    w = weights["unpooler"].contiguous()
    with torch.cuda.device(w.device):
        state["ext"] = unpooler_c12_gemm_splitk_build_pdl()
        unpooler_c12_gemm_splitk_check(state, w)
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-end


# m = 1-128 router: out fp32 [m, 256] = x @ W.T on W fp32 [256, 8192] held as SGLang's BF16 hi + lo split
# (hi = bf16(W), lo = bf16(W - hi)), FP32 accumulate.
#
# 32 x 2 CTAs x 128 threads in 8-CTA clusters: CTA (row block, rank, token tile) owns 64 rows x 64 tokens and the 1024-k
# slice `rank`. One thread drives an 8-stage TMA ring (128B-swizzled 64 x 64 hi, lo and x tiles); the warpgroup runs two
# wgmma m64n64k16 per k16 step (hi, lo) into one FP32 accumulator. Split-K partials go to their owner CTA by st.async
# (no global atomics, no second launch).
#
# Adapted from v18: its routerwide kernel.

router_hilo_gemm_cluster_tokentile_CUDA = (
    r"""// m = 128 router: out fp32 [128, 256] = x bf16 [128, 8192] @ W.T, W fp32
// [256, 8192] as BF16 hi + lo (TMA + wgmma). Adapted from v18: its routerwide kernel.
"""
    + CUH_PTX
    + r"""
"""
    + CUH_TMA
    + r"""
"""
    + CUH_WGMMA
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""
"""
    + CUH_CLUSTER
    + r"""

// out = x (hi + lo), FP32 accumulators; cluster rank = K slice, each rank owns 1/8 of the outputs (st.async partials).
template <int BN, int S, int ST, int SW, int RED, int PIPE>
__global__ __launch_bounds__(128) void router_hilo_gemm_cluster_tokentile_kernel(const __grid_constant__ CUtensorMap tw,
                                                                                 const __grid_constant__ CUtensorMap tx,
                                                                                 float* out, int m) {
#ifdef MUSE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  constexpr int NR = SW ? 64 : BN, TM = SW ? BN : 64;
  constexpr int WB = NR * 128, XB = TM * 128, SB = WB * 2 + XB;
  constexpr int NF = 64 * BN, NV = NF / 4, OWN = NV / S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, rank = blockIdx.x % S;
  const int row = blockIdx.x / S * NR, tok = blockIdx.y * TM;
  const uint32_t base = smem_u32(sm), bars = base + ST * SB, rb = (bars + ST * 8 + 15) & ~15u;
  const uint32_t recv = rb + 16;
  const int kb = rank * (128 / S);
  auto load = [&](int i) {
    const int st = i % ST;
    const uint32_t b = bars + st * 8, d = base + st * SB;
    mbarrier_arrive_expect_tx(b, SB);
    tma_load(d, &tw, 0, ((row / NR) * 128 + kb + i) * NR * 2, b);
    tma_load(d + 2 * WB, &tx, (kb + i) * 64, tok, b);
  };
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < ST; i++) mbarrier_init(bars + i * 8, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int i = 0; i < ST && i < 128 / S; i++) load(i);
    mbarrier_init(rb, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbarrier_arrive_expect_tx(rb, (S - 1) * OWN * 16);
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();
  float acc[BN / 2];
#pragma unroll
  for (int j = 0; j < BN / 2; j++) asm volatile("mov.b32 %0, 0;" : "=f"(acc[j]));
  int prev = 0;
#pragma unroll 1
  for (int i = 0; i < 128 / S; i++) {
    const int st = i % ST;
    mbarrier_wait_parity(bars + st * 8, (i / ST) & 1);
    const uint32_t w = base + st * SB, x = w + 2 * WB;
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint64_t dx = wgmma_desc(x + q * 32), dh = wgmma_desc(w + q * 32), dl = wgmma_desc(w + WB + q * 32);
      wgmma_ss_m64n64(acc, dh, dx);
      wgmma_ss_m64n64(acc, dl, dx);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    if (i > 0 && prev + ST < 128 / S && tid == 0) load(prev + ST);
    prev = i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  auto emit = [&](int v, float4 z) {
    const int t = v % 128, j = v / 128, ln = t & 31, wr = t >> 5;
    const int ar = wr * 16 + (ln >> 2), bc = j * 8 + (ln & 3) * 2;
    const float vv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int a = ar + (c / 2) * 8, b = bc + (c & 1);
      const int tr = tok + b, wc = row + a;
      if (tr < m) out[tr * 256 + wc] = vv[c];
    }
  };
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < BN / 8; j++) {
    const int v = j * 128 + tid, dst = v / OWN, local = v % OWN;
    const float4 val = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    const uint32_t addr = recv + (rank * OWN + local) * 16;
    if (dst == rank)
      *(float4*)(sm + (addr - base)) = val;
    else
      st_async4(mapa_nonvolatile(addr, dst), val, mapa_nonvolatile(rb, dst));
  }
  __syncthreads();
  mbarrier_wait_parity(rb, 0);
  for (int t = tid; t < OWN; t += 128) {
    float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int r = 0; r < S; r++) add4(sum, *(float4*)(sm + recv - base + (r * OWN + t) * 16));
    emit(rank * OWN + t, sum);
  }
}

template <int BN, int S, int ST, int SW, int RED, int PIPE, int WP = 256, int XP = 256>
int launch_instance(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  constexpr int NR = SW ? 64 : BN, TM = SW ? BN : 64;
  constexpr int bytes = ST * (2 * NR + TM) * 128 + ST * 8 * ((PIPE & 2) ? 2 : 1) + 48 + (RED >= 1 ? 64 * BN * 4 : 0);
  auto fn = router_hilo_gemm_cluster_tokentile_kernel<BN, S, ST, SW, RED, PIPE>;
  static bool configured = false;
  if (!configured) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return (int)e;
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return (int)e;
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(256 / NR * S, (m + TM - 1) / TM, 1);
  cfg.blockDim = dim3((PIPE & 2) ? 256 : 128);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
#ifdef MUSE_PDL
  cudaLaunchAttribute attr[1];
#else
  cudaLaunchAttribute attr[1];
#endif
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {S, 1, 1};
  if (S > 1) {
    cfg.attrs = attr;
    cfg.numAttrs = sizeof(attr) / sizeof(attr[0]);
  }
  CUtensorMap tw, tx;
  int e = tensor_map(&tw, w, 64, 256 * 128 * 2, NR * 2, WP);
  if (e) return e;
  e = tensor_map(&tx, x, 8192, m, TM, XP);
  if (e) return e;
  cudaError_t err = cudaLaunchKernelEx(&cfg, fn, tw, tx, (float*)out, m);
  return err == cudaSuccess ? 0 : (int)err;
}
// 8 ring stages: the most 24 KiB stages that fit the 227 KiB opt-in.
int router_hilo_gemm_cluster_tokentile_launch(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  return launch_instance<64, 8, 8, 1, 2, 1, 64, 64>(w, x, out, m, stream);
}
"""
)

router_hilo_gemm_cluster_tokentile_SHAPES = {(m, "router") for m in range(1, 129)}
router_hilo_gemm_cluster_tokentile_CPP = (
    "#include <stdint.h>\n#include <pybind11/pybind11.h>\n"
    "int router_hilo_gemm_cluster_tokentile_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
router_hilo_gemm_cluster_tokentile_ext = build(
    "router_hilo_gemm_cluster_tokentile",
    router_hilo_gemm_cluster_tokentile_CPP,
    router_hilo_gemm_cluster_tokentile_CUDA,
    ["router_hilo_gemm_cluster_tokentile_launch"],
)


def router_hilo_gemm_cluster_tokentile_run(x, packed, e):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    rc = e.router_hilo_gemm_cluster_tokentile_launch(
        packed.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream(x.device).cuda_stream
    )
    check_launch("router_hilo_gemm_cluster_tokentile launch", rc)
    return out


def router_hilo_gemm_cluster_tokentile_prepare(weights):
    w = weights["router"]
    if w.shape != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        raise RuntimeError("router_hilo_gemm_cluster_tokentile: needs the router weight as CUDA fp32 [256, 8192]")
    with torch.cuda.device(w.device):
        state = {"packed": hilo_tiles(w), "ext": router_hilo_gemm_cluster_tokentile_ext}
        x0 = torch.zeros((128, 8192), dtype=torch.bfloat16, device=w.device)
        router_hilo_gemm_cluster_tokentile_run(x0, state["packed"], router_hilo_gemm_cluster_tokentile_ext)  # warm-up
        torch.cuda.synchronize(w.device)
    return state


def router_hilo_gemm_cluster_tokentile_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "router") not in router_hilo_gemm_cluster_tokentile_SHAPES
        or x.shape[1] != 8192
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError(
            "router_hilo_gemm_cluster_tokentile: needs x as contiguous bf16 [1 to 128, 8192], 16-byte " "aligned"
        )
    return router_hilo_gemm_cluster_tokentile_run(x, state["packed"], state["ext"])


# muse-pdl-begin


def router_hilo_gemm_cluster_tokentile_build_pdl_trigger():
    return build(
        "router_hilo_gemm_cluster_tokentile_pdl_trigger",
        router_hilo_gemm_cluster_tokentile_CPP,
        router_hilo_gemm_cluster_tokentile_CUDA,
        ["router_hilo_gemm_cluster_tokentile_launch"],
        extra=("-DMUSE_PDL", "-DMUSE_PDL_NOATTR"),
    )


def router_hilo_gemm_cluster_tokentile_prepare_pdl_trigger(weights):
    """The PDL kernel launched without the PDL attribute: it starts after its producer finishes
    (the wait returns at once), and its trigger still lets the next kernel launch early."""
    state = router_hilo_gemm_cluster_tokentile_prepare(weights)
    w = state["packed"]
    with torch.cuda.device(w.device):
        state["ext"] = router_hilo_gemm_cluster_tokentile_build_pdl_trigger()
        router_hilo_gemm_cluster_tokentile_run(
            torch.zeros((128, 8192), dtype=torch.bfloat16, device=w.device), w, state["ext"]
        )
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-end


# Unpooler for m = 9-160 tokens: out bf16 [m, 8192] = x @ W.T, W bf16 [8192, 4096] held losslessly in 12 bits per
# value (m <= 8 runs unpooler_bf16_gemv / unpooler_c12_gemv_splitk: there the output is this GPU's 1024-row slice).
#
# W is packed once in c12 (muse_kernels.formats.c12, layout 5, 'paired_rot'): low byte, sign and a 3-bit offset in an
# 8-wide exponent window [B, B + 8), with XOR escapes from per-thread lists. The decode ORs the offset onto a code base
# C
# (a multiple of 8 near B), one LOP3 per 4 values, so it multiplies w * 4^(C - B) exactly and the epilogue scales the
# FP32
# sums by 4^(B - C). Prepare proves the packing bit-exact on the CPU and the kernel on the GPU (one-hot rows over every
# k
# at m = 128, random rows at both ends of every build). Bound by the W stream, read once for all tokens and stored
# stage-major, so all CTAs read one contiguous span at a time.
#
# One template over the token tile NT (wgmma N 64 .. 160; VARIANTS picks the smallest holding m). 128 row blocks of 64
# rows = 128 CTAs (one wave), each over the whole K. A k128 stage is one 12 KB W copy and two NT x 64 x tiles; warpgroup
# g
# takes k64 chunk g of every stage, so both share the ring slots in lockstep (4 W + 4 x). One producer lane issues the
# first ring in consumption order, then a W lane and an x lane refill it. The math warpgroups decode W into wgmma A
# registers (LOP3 + PRMT, escape XORs from a per-thread cursor) and run swap-AB m64nNTk16 register-A wgmma, x the SW128
# smem B operand; nothing that can wait sits between a stage's wgmma issue and the next decode, and the unrolled
# mainloop
# makes ring slots, barrier addresses and descriptor offsets compile-time. The 2 FP32 partials of a row block
# (one per warpgroup) combine through the x ring once both are past the mainloop: each warpgroup owns a token half and
# stores BF16 from registers in a fixed addition order (deterministic). x's TMA box has m rows
# (out-of-bounds rows are slow); tile rows past m feed only output rows that are not returned.
#
# Adapted from chenwainuo/okc: its RS128 kernel (12-bit format, decode, register-A swap-AB mainloop, producer).

unpooler_c12_gemm_tile_CUDA = (
    r"""// unpooler, m <= 160: out bf16 [m, 8192] = x bf16 [m, 4096] @ W.T, W in the lossless
// 12-bit c12 format, one template over the token tile. Adapted from chenwainuo/okc: its RS128 kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <utility>
"""
    + CUH_PTX
    + r"""
"""
    + CUH_WGMMA
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""
"""
    + CUH_C12_RS
    + r"""
"""
    + CUH_WGMMA_RS
    + r"""
"""
    + CUH_WGMMA_ACC
    + r"""

constexpr int N = 8192, K = 4096, NB = 128, KC = 64, KCS = KC / 2, WB = 12288;
// NT = wgmma N (2 halves of 8-token groups); chunk g of a k128 stage goes to math WG g.
template <int NT>
struct TileCfg {
  static constexpr int STX = 4, STW = 4;
  static constexpr int U = 4;                       // the mainloop's unroll: a multiple of the ring depths and of 2
  static constexpr int XB = NT * 256, XH = XB / 2;  // x: one warpgroup's tile of a stage
  static constexpr int JG = NT / 16;                // 8-token groups per half
  static constexpr int RL = NT * 256;               // receive: [owner g][JG][128 thr] float4
  static constexpr int SMEM = 1024 + STX * XB + STW * WB + 8 * (2 * STW + 2 * STX) + 16;
  static_assert(NT % 32 == 0 && NT <= 160, "token tile");
  static_assert(KCS % U == 0, "the mainloop is unrolled by U");
  static_assert(RL <= STX * XB && SMEM <= 232448, "smem");
};

struct GemmParams {
  const uint8_t* W;     // packed, stage-major [KCS][NB][2 chunks][4 tiles][1536]
  const uint32_t* esc;  // per-thread escape lists [NB][8 warps][32 lanes][cap], sentinel ~0 terminated
  __nv_bfloat16* out;   // [NT][N]
  int cap;
  uint32_t Tb;   // code base byte C x 0x01010101 (C a multiple of 8: OR = add)
  float sc;      // 2^(-2 (C - B)): undoes the exponent offset of the decoded weights
  uint32_t xtx;  // bytes of one x stage (the x box has m rows: 2 m 128)
};

// Fixed order per element: P(g) + P(1 - g).
template <int HO, int NT, int R>
MUSE_DEV void splitk_combine(float (&D)[R], uint32_t lsib, uint32_t lme, __nv_bfloat16* out, int t, int lane,
                             float sc) {
  constexpr int JG = TileCfg<NT>::JG;
  acc_st_shared<JG * (1 - HO), JG>(D, lsib, t);
  asm volatile("bar.sync 1, 256;\n" ::: "memory");  // both warpgroups' parts are in smem
  acc_add_shared<JG * HO, JG>(D, lme, t);
  acc_store_bf16<JG * HO, JG, N>(D, out, lane, sc);
}

// Both math WGs share each stage's W and x slot (lockstep). The x box has m rows; tile rows past m keep stale smem,
// which reaches only output rows past m.
template <int NT>
__global__ void __launch_bounds__(384, 1)
    unpooler_c12_gemm_tile_kernel(const GemmParams p, const __grid_constant__ CUtensorMap tx) {
  using T = TileCfg<NT>;
  constexpr int STX = T::STX, STW = T::STW, U = T::U, XB = T::XB, XH = T::XH, RL = T::RL;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STX * XB, rloc = xring, bars = wring + STW * WB;
  const uint32_t wfull = bars, wempty = wfull + 8 * STW, xfull = wempty + 8 * STW, xempty = xfull + 8 * STX;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x;
  const uint32_t* el = p.esc + (size_t)(((nb * 8 + (warp & 7)) * 32 + lane)) * p.cap;
  uint4 E = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < 8) E = lde4(el);
  // First ring before the CTA barrier, W / x interleaved by stage.
  const uint8_t* const wsrc = p.W + (size_t)nb * WB;  // stage-major W: [stage][nb][12 KB]
  uint64_t pol = 0;
  const bool wlane = tid == 8 * 32, xlane = tid == 9 * 32;
  if (wlane) {
    for (int i = 0; i < STW; i++) {
      mbarrier_init(wfull + 8 * i, 1);
      mbarrier_init(wempty + 8 * i, 8);
    }
    for (int i = 0; i < STX; i++) {
      mbarrier_init(xfull + 8 * i, 1);
      mbarrier_init(xempty + 8 * i, 8);
    }
    fence_mbarrier_init();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    uint64_t xp;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(xp));
    static_assert(STW == STX, "the first ring is issued in (W, x) stage pairs");
    for (int s = 0; s < STX; s++) {
      mbarrier_arrive_expect_tx(wfull + 8 * s, WB);
      bulk_load(wring + s * WB, wsrc + (size_t)s * NB * WB, WB, wfull + 8 * s, pol);
      mbarrier_arrive_expect_tx(xfull + 8 * s, p.xtx);
      tma_2d(xring + s * XB, &tx, 2 * s * 64, 0, xfull + 8 * s, xp);
      tma_2d(xring + s * XB + XH, &tx, (2 * s + 1) * 64, 0, xfull + 8 * s, xp);
    }
  } else if (xlane) {
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  }
  __syncthreads();
  if (warp >= 8) {  // producer WG: W lane (warp 8), x lane (warp 9)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (wlane || xlane) {
      const int n = wlane ? STW : STX;
      int slot = 0, r = 1;
      for (int s = n; s < KCS; s++) {
        if (wlane) {
          mbar_wait_cta(wempty + 8 * slot, (r & 1) ^ 1);
          mbarrier_arrive_expect_tx(wfull + 8 * slot, WB);
          bulk_load(wring + slot * WB, wsrc + (size_t)s * NB * WB, WB, wfull + 8 * slot, pol);
        } else {
          mbar_wait_cta(xempty + 8 * slot, (r & 1) ^ 1);
          mbarrier_arrive_expect_tx(xfull + 8 * slot, p.xtx);
          tma_2d(xring + slot * XB, &tx, 2 * s * 64, 0, xfull + 8 * slot, pol);
          tma_2d(xring + slot * XB + XH, &tx, (2 * s + 1) * 64, 0, xfull + 8 * slot, pol);
        }
        if (++slot == n) {
          slot = 0;
          r++;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = __shfl_sync(0xffffffffu, warp >> 2, 0);  // provably warp-uniform
  uint32_t hs = E.x >> 17;
  int ek = 0;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;  // [g][tile][1536]: warp = 4 g + tile
  const uint32_t wf = wfull, we = wempty, xf = xfull, xe = xempty;
  const uint64_t xd0 = sw128_desc_lbo1(xring + g * XH);
  float D[NT / 2];
  uint32_t A0[16], A1[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Qa[3], Qb[3];
  auto ldq = [&](int slot, uint32_t ph, uint4(&Q)[3], bool wait) {
    if (wait) mbar_wait_cta(wf + 8 * slot, ph);
    const uint32_t a = wl + slot * WB;
    Q[0] = lds128(a);
    Q[1] = lds128(a + 512);
    Q[2] = lds128(a + 1024);
    // the generic W reads before the slot's async refill
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(we + 8 * slot);
  };
  auto dec = [&](int s, const uint4(&Q)[3], uint32_t(&A)[16]) {
    uint32_t H[8];
    hi8_or(Q[2], Tb, H);
    while (__any_sync(0xffffffffu, hs == (uint32_t)s)) {
      if (hs == (uint32_t)s) {
        xor8(H, E.x);
        E.x = E.y;
        E.y = E.z;
        E.z = E.w;
        E.w = ~0u;
        if ((++ek & 3) == 0) E = lde4(el + ek);  // rare: a 5th+ escape in this thread's range
        hs = E.x >> 17;
      }
    }
    prmt_a(Q[0], Q[1], H, A);
  };
  auto mma = [&](int slot, uint32_t ph, bool first, uint32_t(&A)[16], uint32_t xok) {
    if (!xok) mbar_wait_cta(xf + 8 * slot, ph);
    fence_acc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++)
      wgmma_rs_m64n<NT>(D, A[4 * q], A[4 * q + 1], A[4 * q + 2], A[4 * q + 3], d + 2 * q, !first || q != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    fence_acc(D);
  };
  auto xrel = [&](int slot) {
    __syncwarp();
    if (lane == 0) mbar_arrive_relaxed(xe + 8 * slot);
  };
  // Nothing waits between a wgmma issue and the next decode (barriers tested). Stage U r + i + k: slot (i + k) % S,
  // phase (U / S r + (i + k) / S) & 1.
  uint32_t wok = 0;
  auto ph = [&](int S, int r, int ik) { return (uint32_t)(U / S * r + ik / S) & 1u; };
  auto step = [&](int r, int i, uint4(&Qt)[3], uint4(&Qo)[3], uint32_t(&At)[16], uint32_t(&Ao)[16]) {
    const int t = U * r + i;
    const uint32_t p0 = ph(STX, r, i), p1 = ph(STW, r, i + 1), p2 = ph(STW, r, i + 2);
    const uint32_t xok = mbar_test(xf + 8 * (i % STX), p0);
    dec(t, Qt, At);
    const bool ldn = t >= 1 && t + 1 < KCS;
    if (ldn && wok != 0) ldq((i + 1) % STW, p1, Qo, false);
    mma(i % STX, p0, t == 0, At, xok);
    if (ldn && wok == 0) ldq((i + 1) % STW, p1, Qo, true);
    wok = (t + 2 < KCS) ? mbar_test(wf + 8 * ((i + 2) % STW), p2) : 1u;
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fence_a(Ao);
    if (t > 0) xrel((i + STX - 1) % STX);
  };
  auto steps = [&]<int... I>(int r, std::integer_sequence<int, I...>) {
    ((step(r, 2 * I, Qa, Qb, A0, A1), step(r, 2 * I + 1, Qb, Qa, A1, A0)), ...);
  };
  ldq(0, 0, Qa, true);
  ldq(1, 0, Qb, true);
#pragma unroll 1
  for (int r = 0; r < KCS / U; r++) steps(r, std::make_integer_sequence<int, U / 2>{});
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fence_acc(D);
  fence_a(A0);
  fence_a(A1);
  // The combine reuses the x ring: bar 2 = the sibling WG is past its mainloop.
  asm volatile("bar.sync 2, 256;\n" ::: "memory");
  {
    const int t = tid & 127;
    __nv_bfloat16* const ob = p.out + nb * 64 + 16 * (warp & 3) + ((lane >> 2) & ~1);
    const uint32_t lsib = rloc + (1 - g) * (RL / 2), lme = rloc + g * (RL / 2);
    if (g == 0)
      splitk_combine<0, NT>(D, lsib, lme, ob, t, lane, p.sc);
    else
      splitk_combine<1, NT>(D, lsib, lme, ob, t, lane, p.sc);
  }
}

template <int NT>
void launch_instance(const GemmParams& p, const CUtensorMap& tx) {
  unpooler_c12_gemm_tile_kernel<NT>
      <<<dim3(NB), dim3(384), TileCfg<NT>::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx);
}
template <int NT>
void set_smem_attr() {
  TORCH_CHECK(cudaFuncSetAttribute(unpooler_c12_gemm_tile_kernel<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   TileCfg<NT>::SMEM) == cudaSuccess,
              "smem attr");
}
#define TILE_INSTANCES(X) X(64) X(96) X(128) X(160)

void unpooler_c12_gemm_tile_setup(){
#define SET_SMEM_ATTR(nt) set_smem_attr<nt>();
    TILE_INSTANCES(SET_SMEM_ATTR)
#undef SET_SMEM_ATTR
}

torch::Tensor unpooler_c12_gemm_tile_launch(torch::Tensor x, torch::Tensor W, torch::Tensor esc, int64_t cap,
                                            int64_t Tb, double sc, int64_t nt) {
  const int64_t m = x.size(0);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && m >= 1 && m <= nt &&
                  x.size(1) == K && x.is_contiguous(),
              "x");
  TORCH_CHECK(W.numel() == (int64_t)NB * KC * WB / 2 && W.scalar_type() == torch::kUInt8 && W.is_contiguous(), "W");
  TORCH_CHECK(
      cap >= 4 && cap % 4 == 0 && esc.numel() == (int64_t)NB * 8 * 32 * cap && esc.scalar_type() == torch::kInt32,
      "esc");
  TORCH_CHECK(((uintptr_t)x.data_ptr()) % 16 == 0 && ((uintptr_t)W.data_ptr()) % 16 == 0 &&
                  ((uintptr_t)esc.data_ptr()) % 16 == 0,
              "align");
  // rows past m (stale smem) are not returned
  auto out = torch::empty({nt, N}, x.options());
  CUtensorMap tx;
  TORCH_CHECK(tensor_map_2d(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, m, 64, m,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B) == 0,
              "tensor map encode failed");
  GemmParams p;
  p.W = (const uint8_t*)W.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.cap = (int)cap;
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  p.sc = (float)sc;
  p.xtx = (uint32_t)(m * 256);
  bool done = false;
#define LAUNCH_CASE(n)         \
  if (nt == n) {               \
    launch_instance<n>(p, tx); \
    done = true;               \
  }
  TILE_INSTANCES(LAUNCH_CASE)
#undef LAUNCH_CASE
  TORCH_CHECK(done, "no instance for this token tile");
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
  return out.narrow(0, 0, m);
}
"""
)

unpooler_c12_gemm_tile_SHAPES = {(m, "unpooler") for m in range(9, 161)}
# (m_lo, m_hi, token tile NT)
unpooler_c12_gemm_tile_VARIANTS = [(9, 64, 64), (65, 96, 96), (97, 128, 128), (129, 160, 160)]
unpooler_c12_gemm_tile_N, unpooler_c12_gemm_tile_K, unpooler_c12_gemm_tile_M = 8192, 4096, 128
# 64-row blocks, k64 chunks (stage u // 2, warpgroup u % 2)
unpooler_c12_gemm_tile_NB, unpooler_c12_gemm_tile_KC = unpooler_c12_gemm_tile_N // 64, unpooler_c12_gemm_tile_K // 64
unpooler_c12_gemm_tile_CPP = (
    "torch::Tensor unpooler_c12_gemm_tile_launch(torch::Tensor x, torch::Tensor W, "
    "torch::Tensor esc, int64_t cap, int64_t Tb, double sc, int64_t nt);\nvoid unpooler_c12_gemm_tile_setup();"
)
unpooler_c12_gemm_tile_ext = build(
    "unpooler_c12_gemm_tile",
    unpooler_c12_gemm_tile_CPP,
    unpooler_c12_gemm_tile_CUDA,
    ["unpooler_c12_gemm_tile_launch", "unpooler_c12_gemm_tile_setup"],
    torch_headers=True,
)


def unpooler_c12_gemm_tile_thread_of(unpooler_c12_gemm_tile_tile, chunk, lane):
    """(thread slot, stage, sort key = the chunk) of the math thread decoding (16-row tile, k64 chunk, lane): warp
    4 * g + tile % 4 of CTA tile // 4, g = the chunk's warpgroup."""
    return (
        ((unpooler_c12_gemm_tile_tile // 4) * 8 + 4 * (chunk % 2) + unpooler_c12_gemm_tile_tile % 4) * 32 + lane,
        chunk // 2,
        chunk,
    )


def unpooler_c12_gemm_tile_origin(slot, stage):
    """(tile, chunk) of a thread slot's escape at a stage: the inverse of thread_of."""
    warp, nb = slot // 32 % 8, slot // 256
    return nb * 4 + warp % 4, 2 * stage + warp // 4


def unpooler_c12_gemm_tile_code_base(v):
    """(window base B, code base C): C is the multiple of 8 nearest B (lower on a tie) keeping every nonzero exponent in
    1 .. 254 after the shift by 2 (C - B); raises on Inf / NaN / subnormal weights or if none."""
    base = window_base(v >> 8 & 127)
    ex, nz = v >> 7 & 255, (v & 0x7FFF) != 0
    if bool(((ex == 255) | ((ex == 0) & nz)).any()):
        raise RuntimeError(
            "unpooler_c12_gemm_tile: Inf / NaN / subnormal weights: the exponent offset cannot " "represent them"
        )
    emin, emax = int(ex[nz].min()), int(ex[nz].max())
    kl, kh = -((emin - 1) // 2), (254 - emax) // 2
    cand = [c for c in range(0, 121, 8) if kl <= c - base <= kh]
    if not cand:
        raise RuntimeError("unpooler_c12_gemm_tile: exponent range too wide for a code base")
    return base, min(cand, key=lambda c: abs(c - base))


def unpooler_c12_gemm_tile_pack(w):
    """W bf16 [N, K] -> state: W c12 stage-major uint8 [KC / 2][NB][2 chunks][4 tiles][1536], escape lists, cap, Tb
    (C in every byte), sc = 4^(B - C)."""
    v = units(w, 5)
    base, cb = unpooler_c12_gemm_tile_code_base(v)
    data, base, cb2, target, esc = c12_scaled_bytes(v, "paired_rot", "up" if cb > base else "down")
    if cb2 != cb or not torch.equal(c12_unpack(data, cb, esc, "paired_rot"), target):
        raise RuntimeError("unpooler_c12_gemm_tile: c12 packing is not exact")
    lists, cap = esc_lists(
        esc, unpooler_c12_gemm_tile_thread_of, unpooler_c12_gemm_tile_NB * 8 * 32, unpooler_c12_gemm_tile_KC
    )
    check_lists(lists, cap, esc, unpooler_c12_gemm_tile_origin, unpooler_c12_gemm_tile_KC, "unpooler_c12_gemm_tile")
    W = (
        data.view(unpooler_c12_gemm_tile_NB, 4, unpooler_c12_gemm_tile_KC // 2, 2, 1536)
        .permute(2, 0, 3, 1, 4)
        .contiguous()
    )
    return {"W": W, "esc": lists, "cap": cap, "Tb": decode_table(cb, "or_bytes"), "sc": 2.0 ** (-2 * (cb - base))}


def unpooler_c12_gemm_tile_tile(m):
    """The token tile of the build that serves m tokens."""
    for lo, hi, nt in unpooler_c12_gemm_tile_VARIANTS:
        if lo <= m <= hi:
            return nt
    raise RuntimeError(f"unpooler_c12_gemm_tile: no build for m = {m}")


def unpooler_c12_gemm_tile_run(x, state):
    nt = unpooler_c12_gemm_tile_tile(x.shape[0])
    return state["ext"].unpooler_c12_gemm_tile_launch(
        x, state["W"], state["esc"], state["cap"], state["Tb"], state["sc"], nt
    )


def unpooler_c12_gemm_tile_check(state, w):
    """At m = 128 one-hot rows over every k (exact) and random rows (plain, with outliers) against FP64
    (check_c12_kernel); then random rows at both ends of every build; raises on failure."""
    check_c12_kernel(
        lambda x: unpooler_c12_gemm_tile_run(x, state), w, unpooler_c12_gemm_tile_M, "unpooler_c12_gemm_tile"
    )
    ms = [m for lo, hi, nt in unpooler_c12_gemm_tile_VARIANTS for m in (lo, hi)]
    random_rows(lambda x, out: out.copy_(unpooler_c12_gemm_tile_run(x, state)), w, ms, "unpooler_c12_gemm_tile")


def unpooler_c12_gemm_tile_prepare(weights):
    w = weights["unpooler"]
    if w.shape != (unpooler_c12_gemm_tile_N, unpooler_c12_gemm_tile_K) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("unpooler_c12_gemm_tile: needs the unpooler weight as CUDA bf16 [8192, 4096]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = unpooler_c12_gemm_tile_pack(w)
        state["ext"] = unpooler_c12_gemm_tile_ext
        unpooler_c12_gemm_tile_ext.unpooler_c12_gemm_tile_setup()
        unpooler_c12_gemm_tile_check(state, w)
        torch.cuda.synchronize(w.device)
    return state


def unpooler_c12_gemm_tile_kernel_fn(data, state):
    if (data["x"].shape[0], "unpooler") not in unpooler_c12_gemm_tile_SHAPES:
        raise RuntimeError("unpooler_c12_gemm_tile: needs m = 9 to 160")
    # unpooler_c12_gemm_tile_launch checks x: contiguous CUDA bf16 [m, 4096], 16-byte aligned
    return unpooler_c12_gemm_tile_run(data["x"], state)


o_bf16_gemm_CUDA = (
    r"""// m = 256 o: out bf16 [256, 8192] = x bf16 [256, 1024] @ W.T, W bf16 [8192, 1024] pre-swizzled
// in 64 x 64 tiles. Adapted from v18: its rl_early_projection.
"""
    + CUH_PTX
    + r"""
"""
    + CUH_WGMMA
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""

constexpr int BN = 256, BK = 64, ST = 5, T = BN, R = 64;
constexpr int AB = 64 * BK * 2, SB = (64 + T) * BK * 2, IT = 1024 / BK;
constexpr int CT = 128, TH = CT + 128;

__global__ __launch_bounds__(TH) void o_bf16_gemm_kernel(const __grid_constant__ CUtensorMap tw,
                                                         const __grid_constant__ CUtensorMap tx, const uint8_t* w,
                                                         __nv_bfloat16* out, int m) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base = smem_u32(sm), full = base + ST * SB, empty = full + ST * 8;
  int tid = threadIdx.x, nt = blockIdx.x, mt = blockIdx.y;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load = [&](int i) {
    int s = i % ST;
    mbarrier_arrive_expect_tx(full + s * 8, SB);
    const uint8_t* src = w + ((long)nt * IT + i) * AB;
    bulk_load(base + s * SB, src, AB, full + s * 8, pw);
    tma_3d(base + s * SB + AB, &tx, mt * T, i * (BK / 64), full + s * 8, px);
  };
  if (tid == CT) {
#pragma unroll
    for (int s = 0; s < ST; s++) {
      mbarrier_init(full + s * 8, 1);
      mbarrier_init(empty + s * 8, 1);
    }
    fence_mbarrier_init();
  }
  __syncthreads();
  if (tid == CT) {
#pragma unroll
    for (int i = 0; i < ST && i < IT; i++) load(i);
  }
  if (tid >= CT) {
    if (tid == CT) {
#pragma unroll 1
      for (int i = ST; i < IT; i++) {
        mbar_wait_cta(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
        load(i);
      }
    }
  } else {
    float a[BN / 2];
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j])::"memory");
#pragma unroll 1
    for (int i = 0; i < IT; i++) {
      int s = i % ST;
      mbar_wait_cta(full + s * 8, (i / ST) & 1);
#pragma unroll
      for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < BK / 16; kk++) {
        uint64_t aw = sw128_desc(base + s * SB + (kk / 4) * 8192 + (kk % 4) * 32);
        uint64_t ax = sw128_desc(base + s * SB + AB + (kk / 4) * T * 128 + (tid / 128) * BN * 128 + (kk % 4) * 32);
        wgmma_ss_m64n256(a, aw, ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
      for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
      int done = i - 1;
      if (done >= 0 && done + ST < IT && tid % 128 == 0) mbar_arrive(empty + (done % ST) * 8);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
    asm volatile("bar.sync 1,%0;" ::"n"(CT) : "memory");
#pragma unroll
    for (int j = 0; j < BN / 8; j++) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]);
      __nv_bfloat162 hi = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
      int rb = ((tid % 128) / 32) * 16 + ((tid % 16) / 8) * 8, cb = (tid / 128) * BN + 8 * j + (tid % 8);
      uint32_t d = base + 2 * (cb * 72 + rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" ::"r"(d), "r"(*(uint32_t*)&lo),
                   "r"(*(uint32_t*)&hi)
                   : "memory");
    }
  }
  __syncthreads();
  for (int q = tid; q < T * (R / 8); q += TH) {
    int token = q / (R / 8), row = (q % (R / 8)) * 8;
    if (mt * T + token < m)
      *(uint4*)(out + (long)(mt * T + token) * 8192 + nt * R + row) = *(uint4*)((__nv_bfloat16*)sm + token * 72 + row);
  }
}

int o_bf16_gemm_launch(int64_t x, int64_t w, int64_t out, int m, int64_t stream) {
  constexpr int SMEM = ST * (SB + 16);
  static_assert(T * 72 * 2 <= SMEM);
  auto fn = o_bf16_gemm_kernel;
  static bool configured = false;
  if (!configured) {
    int rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (rc) return rc;
    configured = true;
  }
  CUtensorMap tw, tx;
  int rc = tensor_map_3d(&tw, (void*)w, 8192, 64, BK);
  if (rc) return rc;
  rc = tensor_map_3d(&tx, (void*)x, m, T, BK);
  if (rc) return rc;
  fn<<<dim3(8192 / R, (m + T - 1) / T), TH, SMEM, (cudaStream_t)stream>>>(tw, tx, (const uint8_t*)w,
                                                                          (__nv_bfloat16*)out, m);
  return int(cudaGetLastError());
}
"""
)

o_bf16_gemm_SHAPES = {(m, "o") for m in range(1, 257)}
o_bf16_gemm_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int o_bf16_gemm_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
o_bf16_gemm_ext = build("o_bf16_gemm", o_bf16_gemm_CPP, o_bf16_gemm_CUDA, ["o_bf16_gemm_launch"])


def o_bf16_gemm_pack(w):
    """W [n, k] -> 64 x 64 tiles in (row tile, k tile) order in the 128-byte swizzle, flattened to [n, k]."""
    n, k = w.shape
    return sw128_tiles(w).reshape(n, k)


def o_bf16_gemm_run(x, wp):
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = o_bf16_gemm_ext.o_bf16_gemm_launch(
        x.data_ptr(), wp.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream(x.device).cuda_stream
    )
    check_launch("o_bf16_gemm launch", rc)
    return out


def o_bf16_gemm_prepare(weights):
    w = weights["o"]
    if w.shape != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("o_bf16_gemm: needs the o weight as CUDA bf16 [8192, 1024]")
    with torch.cuda.device(w.device):
        state = {"wp": o_bf16_gemm_pack(w.contiguous())}
        o_bf16_gemm_run(torch.zeros((256, 1024), dtype=torch.bfloat16, device=w.device), state["wp"])
        torch.cuda.synchronize(w.device)
    return state


def o_bf16_gemm_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "o") not in o_bf16_gemm_SHAPES
        or x.shape[1] != 1024
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("o_bf16_gemm: needs x as contiguous bf16 [1 to 256, 1024], 16-byte aligned")
    return o_bf16_gemm_run(x, state["wp"])


# m = 16 qkv_gate: out bf16 [16, 2304] = x @ W.T, W bf16 [2304, 8192] held in c12, a lossless 12-bit format. The
# decode layer's form at m = 16: W and x one chunk ahead in registers, decode and MMA per chunk, escapes patched on the
# 8 high-byte words by the owning lane (predicated, no divergent branch), no order point inside the loop.
#
# c12 (muse_kernels.formats.c12): low byte, sign and a 3-bit offset in an 8-wide exponent window, with XOR escapes from
# per-warp lists. The window base is rounded up to a multiple of 8, so the decode is one LOP3 (base | offset) per half
# and
# two byte permutes per register; each decoded weight is the true one times 4^(rounded - base), exactly, undone by one
# FP32 multiply at the store. Grid: 144 row tiles x 4 K quarters as clusters of 4 CTAs x 4 warps
# (5 CTAs per SM, one wave), one 16 x 512 tile per warp, fully unrolled, mma.sync from registers; FP32 split-K partials
# go
# to their owner rank by st.async and its warp 0 tree-reduces them. Prepare proves the format exact (CPU decode) and
# checks every one-hot column and random rows on the GPU.
#
# Adapted from v18: its c12 packing, escape lists and register-direct GEMV with cluster split-K.

qkv_c12_gemv_or_ahead_CUDA = (
    r"""// m = 16 qkv_gate: out bf16 [16, 2304] = x bf16 [16, 8192] @ W.T, W bf16 [2304, 8192]
// in the lossless c12 format. Adapted from v18: its c12 GEMV.
"""
    + CUH_PTX
    + r"""
"""
    + CUH_MEMORY_ORDER
    + r"""
"""
    + CUH_MBARRIER
    + r"""
"""
    + CUH_CLUSTER
    + r"""
"""
    + CUH_MMA_STORE
    + r"""

#ifdef MUSE_PDL
// PDL: launch_dependents after the k loop; W and escapes load before griddepcontrol.wait.
#endif

// T0 = the window base rounded up to a multiple of 8, so base + d = base | d: one LOP3 per high-byte word.
MUSE_DEV void hi_words(const int4 (&u)[3], uint32_t (&H)[8], uint32_t T0) {
  const uint32_t C[4] = {(uint32_t)u[2].x, (uint32_t)u[2].y, (uint32_t)u[2].z, (uint32_t)u[2].w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uint32_t rot;
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rot) : "r"(C[q]));
    H[2 * q] = (C[q] & 0x87878787u) | T0;
    H[2 * q + 1] = (rot & 0x87878787u) | T0;
  }
}
MUSE_DEV void lo_merge(const uint32_t (&L)[8], const uint32_t (&H)[8], uint32_t (&A)[16]) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    A[4 * q + 0] = prmt(L[2 * q], H[2 * q], 0x5140u);
    A[4 * q + 1] = prmt(L[2 * q], H[2 * q], 0x7362u);
    A[4 * q + 2] = prmt(L[2 * q + 1], H[2 * q + 1], 0x5140u);
    A[4 * q + 3] = prmt(L[2 * q + 1], H[2 * q + 1], 0x7362u);
  }
}
// Escape entry: seq << 18 | lane << 13 | reg << 8 | half << 7 | xor7; patched in high-byte word reg >> 1 (predicated).
MUSE_DEV void patch(uint32_t (&H)[8], uint32_t e, bool mine) {
  const uint32_t wi = (e >> 9) & 7u;
  const uint32_t xr = mine ? (e & 0x7Fu) << (8 * (((e >> 7) & 1u) | ((e >> 7) & 2u))) : 0u;
#pragma unroll
  for (int r = 0; r < 8; ++r)
    if (wi == (uint32_t)r) H[r] ^= xr;
}
template <int CN, int CK, int WK, int KU, int S>
__global__ void __launch_bounds__(WK * 32, 5)
    qkv_c12_gemv_or_ahead_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                 __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, uint32_t T0,
                                 float osc, int om) {
  // om = 16 at run time: a compile-time m lets ptxas delete the order points.
  constexpr int N = CN, K = CK, NL = 3, NW = WK, GX = CN / 16, CH = NL * 32, G = GX * S * NW;
  constexpr int NI = 64, OWN = NI / S, P = S * WK, H = 32 / OWN;
  constexpr size_t SS = (size_t)G * CH;
  static_assert(S * WK * KU * 64 == K && NI % S == 0 && OWN <= 32 && P % H == 0, "geometry");
  extern __shared__ __align__(16) float4 recv[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bx = blockIdx.x, by = blockIdx.y;
  const int gw = (by * GX + bx) * NW + warp;
  const uint32_t bar = smem_u32(&s_bar);
  const int4* wq = wp + lane + (size_t)CH * gw;
  const __nv_bfloat16* x0 = x + (size_t)(by * WK + warp) * KU * 64 + (lane & 3) * 16 + (size_t)(lane >> 2) * K;
  int4 w[NL];
  uint4 xv[2][2];
#ifdef MUSE_PDL
  if constexpr (MUSE_PDL_EARLY == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  auto load_w = [&](int c) {
#pragma unroll
    for (int l = 0; l < NL; ++l) w[l] = ldw(wq + (size_t)c * SS + l * 32);
  };
  auto load_x = [&](int c) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      xv[n][0] = ldx(x0 + (size_t)n * 8 * K + c * 64);
      xv[n][1] = ldx(x0 + (size_t)n * 8 * K + c * 64 + 8);
    }
  };
  auto load = [&](int c) {
    load_w(c);
    load_x(c);
  };
  load_w(0);
  const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);
  order_point(om, out);  // the W loads issue before the wait (ptxas would hoist the wait over them)
  // x and out are ours from here (no global write before)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (MUSE_PDL_EARLY == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  load_x(0);
#else
  auto load = [&](int c) {
#pragma unroll
    for (int l = 0; l < NL; ++l) w[l] = ldw(wq + (size_t)c * SS + l * 32);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      xv[n][0] = ldx(x0 + (size_t)n * 8 * K + c * 64);
      xv[n][1] = ldx(x0 + (size_t)n * 8 * K + c * 64 + 8);
    }
  };
  load(0);
  const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);
#endif
  order_point(om, out);
  const uint32_t rank = cluster_ctarank();
  if (tid == 0) mbarrier_init(bar, 1);
  __syncthreads();
  if (tid == 0) {
    mbarrier_arrive_expect_tx(bar, (uint32_t)((S - 1) * NW * OWN * 16));
    fence_mbarrier_init();
  }
  cluster_arrive_relaxed();
  float acc[2][4];
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
#pragma unroll
  for (int c = 0; c < KU; ++c) {
    uint32_t H[8], A[16];
    hi_words(w, H, T0);
    const uint32_t L[8] = {(uint32_t)w[0].x, (uint32_t)w[0].y, (uint32_t)w[0].z, (uint32_t)w[0].w,
                           (uint32_t)w[1].x, (uint32_t)w[1].y, (uint32_t)w[1].z, (uint32_t)w[1].w};
    const uint32_t b[2][8] = {
        {xv[0][0].x, xv[0][0].y, xv[0][0].z, xv[0][0].w, xv[0][1].x, xv[0][1].y, xv[0][1].z, xv[0][1].w},
        {xv[1][0].x, xv[1][0].y, xv[1][0].z, xv[1][0].w, xv[1][1].x, xv[1][1].y, xv[1][1].z, xv[1][1].w}};
    if (c + 1 < KU) load(c + 1);
    if ((nxt >> 18) == (uint32_t)c) {
      do {
        patch(H, nxt, lane == (int)((nxt >> 13) & 31u));
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
      } while ((nxt >> 18) == (uint32_t)c);
    }
    lo_merge(L, H, A);
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
      for (int n = 0; n < 2; ++n) mma(acc[n], A + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
  }
#ifdef MUSE_PDL
  if constexpr (MUSE_PDL_EARLY == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  // Slot idx = n * 32 + lane; rank r owns [r * OWN, (r + 1) * OWN).
  cluster_wait();
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int idx = n * 32 + lane, owner = idx / OWN;
    float4* dst = recv + (size_t)((int)rank * WK + warp) * OWN + idx % OWN;
    const float4 v = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
    if (rank == (uint32_t)owner)
      *dst = v;
    else
      st_async4(mapa(smem_u32(dst), owner), v, mapa(bar, owner));
  }
  __syncthreads();
  if (warp) return;
  const int sl = lane % OWN, h = lane / OWN;
  mbarrier_wait_bounded(bar);
  float4 v = recv[h * OWN + sl];
#pragma unroll
  for (int p = 1; p < P / H; ++p) add4(v, recv[(h + p * H) * OWN + sl]);
#pragma unroll
  for (int o = OWN; o < 32; o <<= 1) add4(v, shfl_xor4(v, o));
  if (h == 0) mma_store_bf16(out, N, bx, (int)rank * OWN + sl, v, osc);
}

int qkv_c12_gemv_or_ahead_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t0, double osc,
                                 int64_t stream) {
  constexpr int CN = 2304, WK = 4, S = 4;
  auto kern = qkv_c12_gemv_or_ahead_kernel<CN, 8192, WK, 8, S>;
  cudaLaunchConfig_t lc = {};
#ifdef MUSE_PDL
  cudaLaunchAttribute at[2];
#else
  cudaLaunchAttribute at[1];
#endif
  lc.gridDim = dim3(CN / 16, S, 1);
  lc.blockDim = dim3(WK * 32, 1, 1);
  lc.dynamicSmemBytes = (size_t)WK * 64 * 16;
  lc.stream = (cudaStream_t)stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = S;
  at[0].val.clusterDim.z = 1;
  lc.attrs = at;
  lc.numAttrs = 1;
#ifdef MUSE_PDL
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  lc.numAttrs = 2;
#endif
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), (uint32_t)t0,
                     (float)osc, 16);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
"""
)
qkv_c12_gemv_or_ahead_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int qkv_c12_gemv_or_ahead_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t0, "
    "double osc, int64_t stream);\n"
)
qkv_c12_gemv_or_ahead_ext = build(
    "qkv_c12_gemv_or_ahead", qkv_c12_gemv_or_ahead_CPP, qkv_c12_gemv_or_ahead_CUDA, ["qkv_c12_gemv_or_ahead_launch"]
)

qkv_c12_gemv_or_ahead_N, qkv_c12_gemv_or_ahead_K = 2304, 8192
qkv_c12_gemv_or_ahead_WK, qkv_c12_gemv_or_ahead_KU, qkv_c12_gemv_or_ahead_S = 4, 8, 4


def qkv_c12_gemv_or_ahead_pack(w):
    """c12 with the OR-decode's rounded window, proved exact, in the kernel's stream order and escape lists."""
    data, base, bp, target, esc = c12_scaled_bytes(units(w), 'paired_rot', 'up')
    if not torch.equal(c12_unpack(data, bp, esc, 'paired_rot'), target):
        raise RuntimeError('qkv_c12_gemv_or_regring: c12 packing is not exact')
    wp, lists = stream(data, esc, wk=qkv_c12_gemv_or_ahead_WK, ku=qkv_c12_gemv_or_ahead_KU, s=qkv_c12_gemv_or_ahead_S)
    return {'wp': wp, 'esc': lists, 't0': decode_table(bp, 'or_bytes'), 'osc': 2.0 ** (-2 * (bp - base))}


def qkv_c12_gemv_or_ahead_run(state, x, out):
    rc = state['ext'].qkv_c12_gemv_or_ahead_launch(
        state['wp'].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state['esc'].data_ptr(),
        state['t0'],
        state['osc'],
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if rc:
        raise RuntimeError(f'qkv_c12_gemv_or_regring launch failed: rc={rc}')
    return out


def qkv_c12_gemv_or_ahead_verify(state, w):
    """One-hot over every column (16 per launch, exact), then three random inputs with a spike row against FP64 at a
    quarter of the judge's tolerances."""
    launch = lambda x, out: qkv_c12_gemv_or_ahead_run(state, x, out)
    onehot(launch, w, 16, "qkv_c12_gemv_or_regring")
    random_rows(launch, w, (16, 16, 16), "qkv_c12_gemv_or_regring")


def qkv_c12_gemv_or_ahead_prepare(weights):
    w = weights['qkv_gate']
    if w.shape != (qkv_c12_gemv_or_ahead_N, qkv_c12_gemv_or_ahead_K) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError('qkv_c12_gemv_or_regring: needs the qkv_gate weight as CUDA bf16 [2304, 8192]')
    with torch.cuda.device(w.device):
        state = qkv_c12_gemv_or_ahead_pack(w)
        state['ext'] = qkv_c12_gemv_or_ahead_ext
        qkv_c12_gemv_or_ahead_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-begin
def qkv_c12_gemv_or_ahead_build_pdl(early=False):
    """The PDL extension alone (buildable in a layer's own build step, also on a CPU box)."""
    return build(
        "qkv_c12_gemv_or_ahead_pdl",
        qkv_c12_gemv_or_ahead_CPP,
        qkv_c12_gemv_or_ahead_CUDA,
        ["qkv_c12_gemv_or_ahead_launch"],
        extra=("-DMUSE_PDL", f"-DMUSE_PDL_EARLY={int(early)}"),
    )


def qkv_c12_gemv_or_ahead_prepare_pdl(weights, early=False):
    """PDL form for a layer board (attention, next, is PDL-launched): launch_dependents after the k loop (`early`
    1 / True: at entry; 2: right after this kernel's griddepcontrol.wait, so a dependent may read state written before
    this kernel; attention's wait still covers this whole grid). Chunk 0's W and the escape list load before the wait, x
    after it with coherent loads."""
    ext_pdl = qkv_c12_gemv_or_ahead_build_pdl(early)
    w = weights['qkv_gate']
    state = qkv_c12_gemv_or_ahead_prepare(weights)
    with torch.cuda.device(w.device):
        state['ext'] = ext_pdl
        qkv_c12_gemv_or_ahead_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


# muse-pdl-end


def qkv_c12_gemv_or_ahead_kernel_fn(data, state):
    x = data['x']
    if x.shape != (16, qkv_c12_gemv_or_ahead_K) or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise RuntimeError('qkv_c12_gemv_or_regring: needs x as contiguous bf16 [16, 8192]')
    return qkv_c12_gemv_or_ahead_run(
        state, x, torch.empty((16, qkv_c12_gemv_or_ahead_N), device=x.device, dtype=torch.bfloat16)
    )


# ==== moe: m>=1 moe ====
# Routed experts of Muse Spark's MoE layer on H200 (NVFP4 W4A16, top-8 of 256 experts, 32 local under EP8): out bf16
# [M, 4096] = sum over each token's local routes of topk_weights x RMSNorm((1 + post_norm_w) x SwiGLU(x @ w13^T) @
# w2^T), one persistent CUDA kernel (moe.cu) per launch, compiled per token-count band (VARIANTS).
#
# Pipeline: every CTA (one per SM) routes the tokens into per-expert jobs, runs phase A (gate_up GEMM, SwiGLU into a
# bf16 intermediate) and phase B (down GEMM and the post-norm sums of squares) over cost-balanced work units, then a
# final pass applies RMSNorm and the route weights and sums each token's routes. The time is the NVFP4 weight stream at
# HBM rate; the in-register decode keeps pace with it.
#
# Numerics: the weights are only repacked, never requantized (bit and byte permutations, K permuted inside each 256-K
# stage, block scales as a lossless 5-bit code with an escape, decoded back and compared at pack). Codes x block scales
# are decoded to BF16 and multiplied with BF16 activations on tensor cores with FP32 accumulation; the global scale is
# applied in FP32; the gate_up and down outputs are rounded to BF16 where SGLang keeps BF16; RMSNorm and the weighted
# sum are FP32. The PRMT scale decode is exact only for scale bytes 0x08..0x7E; prepare selects the LUT builds
# otherwise.
#
# Entry points: `prepare(weights, local_start, count)` -> state, `run(state, x, ids, wts, out)`, judge's `kernel_fn`.
#
# Adapted from vjeux/okc-2026 (Apache-2.0).

moe_CUDA = (
    r"""// MoE routed experts, NVFP4 W4A16, H200 (sm_90a): out bf16 [M, 4096] = sum over each token's local
// top-8 routes of topk_w x RMSNorm((1 + post_norm_w) * SwiGLU(x @ w13^T) @ w2^T), one persistent kernel per
// launch (one CTA per SM).
// Adapted from vjeux/okc-2026 (Apache-2.0).
// Terms. Route: a topk_ids entry whose expert is local; entry: a route's row in the per-expert lists. Job: one
// expert's routes, or a slice (skinny <= 8 tokens, fat <= 64). Unit: a job x a block of weight rows x full K, the
// tile scheduler's work item; stage: a unit's 256-K slice. Phase A: inter = SwiGLU(x @ w13^T) (gate_up, bf16);
// phase B: ybuf = inter @ w2^T (down) and each route's sum of squares ss; final pass: RMSNorm, topk_w, sum per token.
// Builds by M: tiny 1-4, tiny2 5-8, mid 9-16 are WS (mma.sync from a shared-memory weight ring; a helper warp issues
// the TMA copies and runs the epilogues, a stager warp copies x / inter rows into shared memory); d32 17-63 and
// vb2 >= 64 are WGS (TMA producer warps feed four RS-wgmma consumer warpgroups of 64 rows each; stream-K over
// cost-weighted stage ranges, a split unit's partials added in fp32 and finished by a designated share).
// Sync. Rings: per slot a full mbarrier (TMA complete_tx) and an empty one (its consumers' arrivals); WS partial
// buffers: ready / free mbarriers between the compute warps and the helper. Named barriers 1-15 (MOE_BAR_*; a
// moe_skinny_entry caller may move them): CTA_SYNC over the compute warps, WS_JOIN over every role warp. Across
// CTAs, a phase-A unit's epilogue stores are released into doneA[job] (WGS: doneAs[job][stage], 8 = ready) and
// phase B acquire-polls that count before it reads inter. Grid barrier: arrivals on ctr[4 + (gen & 1)], the last
// arriver bumps the generation ctr[3]; d32 / vb2 also count doneB per job so the final pass waits per job.
// PDL: griddepcontrol.wait before the first read of inputs or scratch; launch_dependents before the grid barrier.
// Scratch is zeroed once by prepare; each launch zeroes what the next needs (the other ss copy and barrier counter
// at its start, doneA and the pool counters after the grid barrier), so one call runs at a time per state.
// Buffers (CHUNK_TOKENS = 384 tokens, <= 3072 entries per launch): x [M][4096] bf16; inter [entry][4096] bf16; ybuf
// [entry][4096] fp32; ss [entry] fp32, two copies by gen & 1; WGS: xA / xB [WGS_XROWS][4096] bf16 in wgmma B layout
// and fix-up partials [phase][WGS_SLOTS][4][WGS_FIXW] fp32 after ybuf. Weights: moe.py's lossless repacks.


#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
"""
    + CUH_PTX
    + r"""
"""
    + CUH_WGMMA
    + r"""
#ifndef MOE_FINAL_COLS
#define MOE_FINAL_COLS 1
#endif
#ifndef MOE_PREROUTE_UNITS
#define MOE_PREROUTE_UNITS 3
#endif
#define FAST1_ON (MOE_PREROUTE_UNITS > 0 && MOE_SKINNY_ONLY)
#ifndef MOE_PREFETCH_B_FAT
#define MOE_PREFETCH_B_FAT 1
#endif
#ifndef MOE_FAT_COST_BIG_B
#define MOE_FAT_COST_BIG_B MOE_FAT_COST_BIG_A
#endif
#ifndef MOE_DYN_UNITS
#define MOE_DYN_UNITS 4
#endif
#define SKDYN (!MOE_SKINNY_ONLY)
constexpr int FAT_TOKENS = 64;
constexpr int SKINNY_TOKENS = 8;
#ifndef MOE_SPLIT_JOBS
#define MOE_SPLIT_JOBS 0
#endif
#ifndef MOE_SKINNY_ONLY
#define MOE_SKINNY_ONLY 0
#endif
#ifndef MOE_WARPS
#define MOE_WARPS 8
#endif
#ifndef MOE_EARLY_UNITS
#define MOE_EARLY_UNITS 1
#endif
#ifndef MOE_PREFETCH_B
#define MOE_PREFETCH_B 1
#endif
constexpr int FAT_COST = 40;
#ifndef MOE_FAT_COST_BIG_A
#define MOE_FAT_COST_BIG_A 40
#endif
#ifndef MOE_HELPER_WARP
#define MOE_HELPER_WARP 0
#endif
#ifndef MOE_WGMMA
#define MOE_WGMMA 0
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef MOE_UNIFORM_WARP
#define MOE_UNIFORM_WARP 1
#endif
#if MOE_UNIFORM_WARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#define MOE_L2_HINTS 1
#ifndef MOE_PRMT_SCALES
#define MOE_PRMT_SCALES 0
#endif
#ifndef MOE_FINAL_PREFETCH
#define MOE_FINAL_PREFETCH 0
#endif
constexpr int HELPER_PART_BUFS =
    4;
#ifndef MOE_HELPER_NO_REFILL
#define MOE_HELPER_NO_REFILL 0
#endif

#define MOE_SSDCOLS 4
#define MOE_SSDFACTOR 0

#ifndef MOE_JSB
#define MOE_JSB 0
#endif
#define MOE_HGS 0
#ifndef MOE_SACQ
#define MOE_SACQ 0
#endif
#define MOE_FWEARLY 0
#define MOE_EXACT1 0
#ifndef MOE_S0WAIT
#define MOE_S0WAIT 0
#endif
#ifndef MOE_EPISS
#define MOE_EPISS 0
#endif
#ifndef MOE_WPDRY
#define MOE_WPDRY 0
#endif
#ifndef MOE_BFIN
#define MOE_BFIN 0
#endif
#ifndef MOE_NOGBAR
#define MOE_NOGBAR 0
#endif
#ifndef MOE_KPERM
#define MOE_KPERM 0
#endif
#ifndef MOE_KPERM_XLOAD
#define MOE_KPERM_XLOAD 0
#endif
#ifndef MOE_XBP
#define MOE_XBP 0
#endif
#ifndef MOE_GENWARP
#define MOE_GENWARP 0
#endif
#ifndef MOE_GENLATE
#define MOE_GENLATE 0
#endif
#ifndef MOE_WRANGES
#define MOE_WRANGES 0
#endif
#ifndef MOE_GBALLOT
#define MOE_GBALLOT 0
#endif
#ifndef MOE_WARMEND
#define MOE_WARMEND 0
#endif
#ifndef MOE_SCPAIR
#define MOE_SCPAIR 0
#endif
#ifndef MOE_ACC2
#define MOE_ACC2 0
#endif
#ifndef MOE_EARLYRF
#define MOE_EARLYRF 0
#endif
#ifndef MOE_CSPLIT
#define MOE_CSPLIT 0
#endif
#ifndef MOE_HSLIM
#define MOE_HSLIM 0
#endif
#ifndef MOE_RWARP
#define MOE_RWARP 0
#endif
#ifndef MOE_G2
#define MOE_G2 0
#endif
#ifndef MOE_G2BULK
#define MOE_G2BULK 0
#endif
#ifndef MOE_ENTRY
#define MOE_ENTRY 0
#endif
#if MOE_ENTRY
#define MOE_SOFF 0
#endif
#ifndef MOE_SSDET
#define MOE_SSDET 0
#endif
#ifndef MOE_GS
#define MOE_GS 0
#endif
#ifndef MOE_SCZR
#define MOE_SCZR 0
#endif
#ifndef MOE_SCZ
#define MOE_SCZ 0
#endif
#ifndef MOE_ADISP
#define MOE_ADISP 0
#endif
#ifndef MOE_YBP
#define MOE_YBP 0
#endif
#ifndef MOE_RELW
#define MOE_RELW 0
#endif
#ifndef MOE_EBAR
#define MOE_EBAR 0
#endif
#ifndef MOE_EPIF
#define MOE_EPIF 0
#endif
#ifndef MOE_NOPF
#define MOE_NOPF 0
#endif
#ifndef MOE_FULL1
#define MOE_FULL1 0
#endif
#ifndef MOE_BOOK
#define MOE_BOOK 0
#endif
#ifndef MOE_BPRE
#define MOE_BPRE 0
#endif
#ifndef MOE_FINW
#define MOE_FINW 0
#endif
#ifndef MOE_FINSS
#define MOE_FINSS 0
#endif
#ifndef MOE_FINSM
#define MOE_FINSM 0
#endif
#ifndef MOE_XROT
#define MOE_XROT 0
#endif
#ifndef MOE_CTAB
#define MOE_CTAB 0
#endif
#define MOE_FXW 0
#define MOE_FXWU 0
#ifndef MOE_FLSLIM
#define MOE_FLSLIM 0
#endif
#ifndef MOE_L2HW
#define MOE_L2HW 0
#endif
#ifndef MOE_SLIM
#define MOE_SLIM 0
#endif
#ifndef MOE_VSLIM
#define MOE_VSLIM 0
#endif
#ifndef MOE_VROW
#define MOE_VROW 0
#endif
#ifndef MOE_GTOK
#define MOE_GTOK 0
#endif
#ifndef MOE_GREL
#define MOE_GREL 0
#endif
#ifndef MOE_RTE
#define MOE_RTE 0
#endif
#ifndef MOE_WEARLY
#define MOE_WEARLY 0
#endif
#ifndef MOE_WRG
#define MOE_WRG 0
#endif
#ifndef MOE_FINR
#define MOE_FINR 0
#endif
namespace okc {
struct MoeMegaCfg {
  static constexpr int warps = MOE_WARPS;
  static constexpr bool prmt_scales = MOE_PRMT_SCALES;
  static constexpr bool final_cols = MOE_FINAL_COLS;
  static constexpr bool compact_start = MOE_SLIM;
  static constexpr bool l2_hints = MOE_L2_HINTS;
  static constexpr bool l2_hints_weights_only = MOE_L2HW;
  static constexpr bool skinny_only = MOE_SKINNY_ONLY;
  static constexpr bool split_jobs = MOE_SPLIT_JOBS;
  static constexpr bool helper_warp = MOE_HELPER_WARP;
  static constexpr bool helper_no_refill = MOE_HELPER_NO_REFILL;
  static constexpr bool final_prefetch = MOE_FINAL_PREFETCH;
  static constexpr bool preroute_issue = MOE_PREROUTE_UNITS > 0 && MOE_SKINNY_ONLY;
  static constexpr bool dyn_tail = !MOE_SKINNY_ONLY;
  static constexpr bool scale_pairs = MOE_SCPAIR;
  static constexpr bool two_acc_chains = MOE_ACC2;
  static constexpr bool early_refill = MOE_EARLYRF;
  static constexpr bool boundary_cost = MOE_CSPLIT;
  static constexpr bool helper_shifts = MOE_HSLIM;
  static constexpr bool refill_warp = MOE_RWARP;
  static constexpr bool fixed_order_ss = MOE_SSDET;
  static constexpr bool final_inv_norm = MOE_SSDFACTOR;
  static constexpr int final_cols_per_thread = MOE_SSDCOLS;
  static constexpr bool skinny_entry = MOE_ENTRY;
  static constexpr bool strided_producer = MOE_JSB;
  static constexpr bool helper_gscale = MOE_HGS;
  static constexpr bool producer_acquire = MOE_SACQ;
  static constexpr bool route_weights_early = MOE_FWEARLY;
  static constexpr bool exact_m1 = MOE_EXACT1;
  static constexpr bool two_groups = MOE_G2;
  static constexpr bool group_bulk_copies = MOE_G2BULK;
  static constexpr bool wgmma = MOE_WGMMA;
  static constexpr bool kperm = MOE_KPERM;
  static constexpr bool kperm_at_loads = MOE_KPERM_XLOAD;
  static constexpr bool xb_pair_stores = MOE_XBP;
  static constexpr bool gscale_smem = MOE_GS;
  static constexpr bool one_full_barrier = MOE_FULL1;
  static constexpr bool no_proxy_fence = MOE_NOPF;
  static constexpr bool finisher_regs = MOE_BFIN;
  static constexpr bool finisher_prefetch = MOE_BPRE;
  static constexpr bool stage0_wait = MOE_S0WAIT;
  static constexpr bool epilogue_ss = MOE_EPISS;
  static constexpr bool producer_dry_final = MOE_WPDRY;
  static constexpr bool no_grid_barrier = MOE_NOGBAR;
  static constexpr bool gen_last_warp = MOE_GENWARP;
  static constexpr bool warp_ranges = MOE_WRANGES;
  static constexpr bool gather_ballot = MOE_GBALLOT;
  static constexpr bool a_unit_order = MOE_ADISP;
  static constexpr bool scale_codes5 = MOE_SCZ;
  static constexpr bool x_empty_rotated = MOE_XROT;
  static constexpr bool d32_cost_row = MOE_CTAB;
  static constexpr bool fixup_warp = MOE_FXW;
  static constexpr bool fixup_releases = MOE_FXWU;
  static constexpr bool compact_flush = MOE_FLSLIM;
  static constexpr bool warm_warp = MOE_WARMEND;
  static constexpr bool y_pairs = MOE_YBP;
  static constexpr bool gen_late = MOE_GENLATE;
  static constexpr bool warm_releases = MOE_RELW;
  static constexpr bool end_barrier_red = MOE_EBAR;
  static constexpr bool epilogue_once = MOE_EPIF;
  static constexpr bool stage_bookkeeping = MOE_BOOK;
  static constexpr bool final_w_early = MOE_FINW;
  static constexpr bool final_ss_slots = MOE_FINSS;
  static constexpr bool final_w_smem = MOE_FINSM;
  static constexpr bool gather_by_token = MOE_GTOK;
  static constexpr bool gather_release_warm = MOE_GREL;
  static constexpr bool weights_early = MOE_WEARLY;
  static constexpr bool warp_ranges_or_cta = MOE_WRG;
  static constexpr bool routing_bases = MOE_RTE;
  static constexpr bool per_job_ready = MOE_FINR;
  static constexpr bool vb2_cost_rows = MOE_VROW;
  static constexpr bool vb2_compact_start = MOE_VSLIM;
  static constexpr bool any_wgs_feature =
      d32_cost_row || x_empty_rotated || gather_by_token || gather_release_warm || routing_bases || weights_early ||
      warp_ranges_or_cta || per_job_ready || final_w_smem || final_w_early || final_ss_slots || one_full_barrier ||
      stage_bookkeeping || no_proxy_fence || finisher_prefetch || epilogue_once || end_barrier_red || stage0_wait ||
      epilogue_ss || producer_dry_final || finisher_regs || no_grid_barrier || kperm || gen_last_warp || gen_late ||
      warp_ranges || gather_ballot || warm_warp || y_pairs || gscale_smem || warm_releases || a_unit_order ||
      scale_codes5 || fixup_warp || vb2_cost_rows || fixup_releases || vb2_compact_start || compact_flush;
};

static_assert(!MoeMegaCfg::any_wgs_feature || MoeMegaCfg::wgmma, "these MOE_* features are changes of the WGS build");
static_assert(!MoeMegaCfg::strided_producer ||
                  (MoeMegaCfg::skinny_only && MoeMegaCfg::helper_warp && MoeMegaCfg::helper_no_refill &&
                   MoeMegaCfg::preroute_issue && !MoeMegaCfg::split_jobs && !MoeMegaCfg::boundary_cost &&
                   !MoeMegaCfg::early_refill && !MoeMegaCfg::dyn_tail),
              "MOE_JSB is a change of the tiny build's WS ring (FAST1 preissue, static split)");
static_assert(!MoeMegaCfg::producer_acquire || MoeMegaCfg::strided_producer,
              "MOE_SACQ is a change of MOE_JSB's stager");
static_assert(!MoeMegaCfg::skinny_entry ||
                  (MoeMegaCfg::skinny_only && MoeMegaCfg::helper_warp && !MoeMegaCfg::split_jobs &&
                   (MoeMegaCfg::strided_producer || MoeMegaCfg::two_groups) && !MoeMegaCfg::exact_m1),
              "MOE_ENTRY: the tiny / tiny2 builds' body (JSB or G2 ring, M from Params)");
static_assert(!MoeMegaCfg::helper_gscale || MoeMegaCfg::strided_producer,
              "MOE_HGS is a change of MOE_JSB's helper warp");
static_assert(!(MoeMegaCfg::scale_pairs || MoeMegaCfg::early_refill || MoeMegaCfg::boundary_cost ||
                MoeMegaCfg::helper_shifts) ||
                  MoeMegaCfg::helper_warp,
              "MOE_SCPAIR / MOE_EARLYRF / MOE_CSPLIT / MOE_HSLIM are changes of the skinny ring with the helper warp "
              "(MOE_HELPER_WARP)");
static_assert(MoeMegaCfg::final_cols_per_thread == 4 ||
                  (MoeMegaCfg::final_inv_norm && MoeMegaCfg::fixed_order_ss && MoeMegaCfg::helper_warp &&
                   MoeMegaCfg::skinny_only && MoeMegaCfg::final_cols && MoeMegaCfg::final_prefetch &&
                   !MoeMegaCfg::wgmma),
              "MOE_SSDCOLS: final-only inverse SSDET skinny column pass");
static_assert(!MoeMegaCfg::group_bulk_copies || (MoeMegaCfg::two_groups && MoeMegaCfg::split_jobs),
              "MOE_G2BULK is a change of mid's G2 stager");
static_assert(!MoeMegaCfg::two_groups ||
                  (MoeMegaCfg::refill_warp && MoeMegaCfg::skinny_only && MoeMegaCfg::preroute_issue &&
                   MoeMegaCfg::split_jobs == MoeMegaCfg::boundary_cost && !MoeMegaCfg::dyn_tail),
              "MOE_G2 is a change of the tiny2 / mid builds' WS ring with the refill warp (FAST1 preissue, static "
              "split)");
static_assert(!MoeMegaCfg::refill_warp || (MoeMegaCfg::helper_warp && MoeMegaCfg::helper_no_refill &&
                                           !MoeMegaCfg::strided_producer && !MoeMegaCfg::early_refill),
              "MOE_RWARP: the WS ring's refills by a refill warp (thread 0's refill path without JSB / EARLYRF)");
static_assert(!MoeMegaCfg::final_inv_norm || MoeMegaCfg::fixed_order_ss,
              "MOE_SSDFACTOR needs SSDET routewarp mapping and both SSDET callers");
static_assert(!MoeMegaCfg::fixed_order_ss ||
                  (MoeMegaCfg::helper_warp && MoeMegaCfg::skinny_only && MoeMegaCfg::final_cols &&
                   MoeMegaCfg::final_prefetch && MoeMegaCfg::warps == 8),
              "MOE_SSDET: the skinny ring with the helper warp (MOE_HELPER_WARP, tiny builds) and the column final "
              "pass, 8 warps");
static_assert(!MoeMegaCfg::boundary_cost || (MoeMegaCfg::split_jobs && !MoeMegaCfg::dyn_tail),
              "MOE_CSPLIT replaces the static split of the SPLIT (mid) build's FAST1 preissue, helper ranges and "
              "run_phase");
static_assert(MoeMegaCfg::epilogue_ss == MoeMegaCfg::no_grid_barrier,
              "MOE_EPISS's final pass waits on MOE_NOGBAR's doneB counts (and MOE_NOGBAR has no other final pass)");
static_assert(!MoeMegaCfg::producer_dry_final || MoeMegaCfg::epilogue_ss, "MOE_WPDRY runs MOE_EPISS's final pass dry");
static_assert(MoeMegaCfg::y_pairs == MoeMegaCfg::warm_warp,
              "MOE_WARMEND's final pass reads MOE_YBP's bf16 pair rows (and MOE_YBP has no other reader)");
static_assert(!(MoeMegaCfg::kperm_at_loads || MoeMegaCfg::xb_pair_stores || MoeMegaCfg::scale_codes5) ||
                  MoeMegaCfg::kperm,
              "MOE_KPERM_XLOAD / MOE_XBP / MOE_SCZ are forms of MOE_KPERM");
static_assert(!(MoeMegaCfg::gen_last_warp && MoeMegaCfg::gen_late),
              "MOE_GENWARP and MOE_GENLATE move the same generation read");
static_assert(!(MoeMegaCfg::warm_warp && (MoeMegaCfg::no_grid_barrier || MoeMegaCfg::producer_dry_final)),
              "MOE_WARMEND keeps the grid barrier, in its own end");
static_assert(!MoeMegaCfg::end_barrier_red || MoeMegaCfg::warm_warp, "MOE_EBAR is a change of MOE_WARMEND's wgs_end");
static_assert(!MoeMegaCfg::epilogue_once ||
                  (MoeMegaCfg::xb_pair_stores && MoeMegaCfg::y_pairs && MoeMegaCfg::gscale_smem),
              "MOE_EPIF is a form of the MOE_XBP / MOE_YBP epilogues with MOE_GS's scales");
static_assert(!(MoeMegaCfg::final_w_early || MoeMegaCfg::final_ss_slots) ||
                  (MoeMegaCfg::warm_warp && MoeMegaCfg::y_pairs),
              "MOE_FINW / MOE_FINSS are changes of MOE_WARMEND's final pass (YBP rows)");
static_assert(!MoeMegaCfg::final_ss_slots || (MoeMegaCfg::epilogue_once && MoeMegaCfg::final_w_early),
              "MOE_FINSS's epilogue is a form of MOE_EPIF's; its final pass keeps MOE_FINW's early norm-weight load");
static_assert(!MoeMegaCfg::final_w_smem || MoeMegaCfg::final_ss_slots, "MOE_FINSM is a form of MOE_FINSS's epilogue");
static_assert(!MoeMegaCfg::finisher_prefetch || MoeMegaCfg::finisher_regs,
              "MOE_BPRE prefetches MOE_BFIN's designated finisher's partials");
static_assert(!MoeMegaCfg::warm_releases || MoeMegaCfg::warm_warp,
              "MOE_RELW's releases run in MOE_WARMEND's warm warp");
static_assert(!MoeMegaCfg::compact_start || MoeMegaCfg::prmt_scales,
              "MOE_SLIM drops the LUT fill: a build with the PRMT scale decode");
static_assert(!MoeMegaCfg::vb2_compact_start || (MoeMegaCfg::wgmma && MoeMegaCfg::prmt_scales &&
                                                 MoeMegaCfg::routing_bases && !MoeMegaCfg::compact_start),
              "MOE_VSLIM: vb2's start (RTE routing, PRMT scale decode), instead of MOE_SLIM");
static_assert(!(MoeMegaCfg::compact_flush &&
                (MoeMegaCfg::fixup_warp || MoeMegaCfg::warm_releases || MoeMegaCfg::epilogue_once)),
              "MOE_FLSLIM: d32's layer-form flush (no fix-up / warm-warp releases; phase B's finisher in wgs_seg)");
static_assert(!MoeMegaCfg::fixup_releases || (MoeMegaCfg::fixup_warp && MoeMegaCfg::a_unit_order),
              "MOE_FXWU's releases run in MOE_FXW's fix-up warp, in MOE_ADISP's piece order");
static_assert(!MoeMegaCfg::gather_by_token || (MoeMegaCfg::kperm_at_loads && MoeMegaCfg::final_w_smem &&
                                               MoeMegaCfg::warm_warp && !MoeMegaCfg::gather_ballot),
              "MOE_GTOK is a form of the KPERM_XLOAD gather with MOE_FINSM's table (vb2)");
static_assert(!MoeMegaCfg::gather_release_warm || (MoeMegaCfg::gather_by_token && MoeMegaCfg::warm_releases),
              "MOE_GREL moves MOE_GTOK's releases into MOE_RELW's warm warp");
static_assert(!MoeMegaCfg::routing_bases || (MoeMegaCfg::wgmma && MoeMegaCfg::gen_late), "MOE_RTE: vb2's routing");
static_assert(!MoeMegaCfg::weights_early || (MoeMegaCfg::warm_warp && MoeMegaCfg::gscale_smem),
              "MOE_WEARLY: vb2's weights producer");
static_assert(!(MoeMegaCfg::warp_ranges_or_cta && MoeMegaCfg::warp_ranges), "MOE_WRG is MOE_WRANGES with a fallback");
static_assert(!MoeMegaCfg::per_job_ready ||
                  (MoeMegaCfg::final_ss_slots && MoeMegaCfg::end_barrier_red && MoeMegaCfg::gen_late),
              "MOE_FINR is a change of MOE_FINSS / MOE_EBAR's end (vb2)");

constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ull, L2_EVICT_LAST = 0x14F0000000000000ull;
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  if constexpr (MoeMegaCfg::l2_hints && !MoeMegaCfg::l2_hints_weights_only) {
    asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)),
                 "l"(L2_EVICT_LAST)
                 : "memory");
  } else {
    *a = v;
  }
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  if constexpr (MoeMegaCfg::l2_hints && !MoeMegaCfg::l2_hints_weights_only) {
    asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(L2_EVICT_LAST) : "memory");
  } else {
    *a = v;
  }
}

constexpr int HIDDEN_SIZE = 4096, INTERMEDIATE_SIZE = 4096;
constexpr int TOP_K = 8, NUM_LOCAL_EXPERTS = 32;
static_assert(TOP_K == 8, "a token's routes: route r = 8 token + k (>> 3, & 7), one 8-lane group per token");
static_assert(NUM_LOCAL_EXPERTS == 32, "32-bit expert masks, lane = local expert / job (d32: one job per expert)");
static_assert(HIDDEN_SIZE == INTERMEDIATE_SIZE,
              "one unit / stage size for both phases (K = HIDDEN_SIZE in phase A, INTERMEDIATE_SIZE in phase B)");
constexpr int NW = MOE_WARPS, NT = NW * 32;
constexpr int NTL = NT + (MOE_WGMMA         ? (MOE_WARMEND || MOE_FXW ? 96 : 64)
                          : MOE_HELPER_WARP ? (MOE_G2                 ? 96
                                               : MOE_JSB || MOE_RWARP ? 64
                                                                      : 32)
                                            : 0);
constexpr int NRB = MOE_HELPER_WARP ? HELPER_PART_BUFS : 2;
#define MOE_BAR_CTA 1
#define MOE_BAR_JOIN 2
#define MOE_BAR_RFL 14
#define MOE_BAR_HLP 15
#define MOE_BAR_WG0 3
#define MOE_BAR_ROUTED 7
#define MOE_BAR_GTOK_REL 8
#define MOE_BAR_RANGES 9
#define MOE_BAR_DRY 10
#define MOE_BAR_END 11
#define MOE_BAR_RELEASE 12
#define MOE_BAR_GTOK 13
#define MOE_STR_(x) #x
#define MOE_STR(x) MOE_STR_(x)
#if MOE_HELPER_WARP || MOE_WGMMA
#define CTA_SYNC() asm volatile("bar.sync " MOE_STR(MOE_BAR_CTA) ", %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("barrier.sync " MOE_STR(MOE_BAR_JOIN) ", %0;\n" ::"n"(NTL) : "memory")
#define WS_ARRIVE() asm volatile("barrier.arrive " MOE_STR(MOE_BAR_JOIN) ", %0;\n" ::"n"(NTL) : "memory")
#define HLP_SYNC() asm volatile("bar.sync " MOE_STR(MOE_BAR_HLP) ", 32;\n" ::: "memory")
#define RFL_SYNC() asm volatile("bar.sync " MOE_STR(MOE_BAR_RFL) ", 32;\n" ::: "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;
constexpr int RED_W = 4;
constexpr int RB_A = 2 * INTERMEDIATE_SIZE / 16, RB_B = HIDDEN_SIZE / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) {
  const int d = G * MOE_DYN_UNITS;
  return SKDYN ? (d < nS ? d : nS) : 0;
}
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(MOE_FAT_PIPELINE_STAGES <= 7 && MOE_PIPELINE_STAGES <= 5, "barrier slots");
constexpr int MMAX = 384, MAX_ROUTED_ROWS = MMAX * TOP_K, JMAX = NUM_LOCAL_EXPERTS + MAX_ROUTED_ROWS / FAT_TOKENS + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const uint4* wA;
  const uint4* sA;
  const float* gsA;
  const uint4* wB;
  const uint4* sB;
  const float* gsB;
  const uint32_t* lut;
  const __nv_bfloat16* normw;
  const unsigned char* wAf;
  const unsigned char* wBf;
  const unsigned char* wAu;
  const unsigned char* wBu;
  const unsigned char* wAn;
  const unsigned char* wBn;
  const unsigned char* wAs;
  const unsigned char* wBs;
  __nv_bfloat16* xA;
  __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  uint32_t zero;
  const __nv_bfloat16* x;
  const int* topk_ids;
  const float* topk_w;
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

struct MoeMegaSharedStorage {
  uint32_t lut[256];
#if !MOE_WGMMA
  float red[NRB][NW][32][RED_W];
#else
  float red[1][1][1][RED_W];
#endif
#if MOE_HELPER_WARP
  uint64_t wse[8], wsrf[8], wsre[8];
#if MOE_G2
  int wsr[8];
  uint64_t gxful, gxemp;
  int gxsw[NW];
#else
  int wsr[4];
#endif
#if MOE_JSB
  uint64_t xful[2], xemp[2];
  int jcred;
#endif
#endif
#if MOE_WGMMA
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
#if MOE_WGMMA
  int wgr[4];
#if MOE_EPISS
  float fw[8];
#endif
#if MOE_NOGBAR
  int* fl;
#endif
  float gsc[2][32];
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
  int uslot[8];
  int dync[JMAX];
#if MOE_SSDET
  float ssd[8];
#endif
  signed char eid[MAX_ROUTED_ROWS];
  short ent[MAX_ROUTED_ROWS];
  short pos[MAX_ROUTED_ROWS];
};

__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p)
    --q;
  else if ((q + 1) * G <= p)
    ++q;
  return q;
}
constexpr int CSW_A = 3, CSW_B = 5;
__device__ __forceinline__ int cpos(int b, int lg, int sw) {
  const int jc = (4 << lg) + sw;
  int k = __float2int_rz((float)b * __fdividef(1.f, (float)jc));
  if (k * jc > b)
    --k;
  else if ((k + 1) * jc <= b)
    ++k;
  return (k << lg) + min((b - k * jc) >> 2, 1 << lg);
}
__device__ __forceinline__ int csplit(int nj, int lg, int sw, int c, int G, float rG) {
  if (nj == 0) return 0;
  return cpos(muldiv_g(nj * ((4 << lg) + sw) - sw, c, G, rG), lg, sw);
}
__device__ __forceinline__ void g2_csplit(int nj, int c, int G, float rG, int* r) {
  constexpr int JCA = (4 << RB_A_LOG) + CSW_A, JCB = (4 << RB_B_LOG) + CSW_B;
  const int je = (nj + 1) >> 1;
  const int a0 = csplit(nj, RB_A_LOG, CSW_A, c, G, rG), a1 = csplit(nj, RB_A_LOG, CSW_A, c + 1, G, rG);
  r[0] = csplit(je, RB_A_LOG, CSW_A, c, G, rG);
  r[1] = csplit(je, RB_A_LOG, CSW_A, c + 1, G, rG);
  r[2] = (je << RB_A_LOG) + a0 - r[0];
  r[3] = (je << RB_A_LOG) + a1 - r[1];
  r[4] = csplit(je, RB_B_LOG, CSW_B, c, G, rG);
  r[5] = csplit(je, RB_B_LOG, CSW_B, c + 1, G, rG);
  int b0, b1;
  if (((nj - je) << RB_B_LOG) >= 2 * G) {
    const int tot = nj * (JCA + JCB) - CSW_B;
    b0 = cpos(muldiv_g(tot, c, G, rG) - ((a0 >> RB_A_LOG) * JCA + 4 * (a0 & (RB_A - 1))), RB_B_LOG, CSW_B);
    b1 = cpos(muldiv_g(tot, c + 1, G, rG) - ((a1 >> RB_A_LOG) * JCA + 4 * (a1 & (RB_A - 1))), RB_B_LOG, CSW_B);
  } else {
    b0 = csplit(nj, RB_B_LOG, CSW_B, c, G, rG);
    b1 = csplit(nj, RB_B_LOG, CSW_B, c + 1, G, rG);
  }
  r[6] = (je << RB_B_LOG) + b0 - r[4];
  r[7] = (je << RB_B_LOG) + b1 - r[5];
}
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t mul_bf16x2_lo(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t mul_bf16x2_hi(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma_m16n8k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                             uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
extern __shared__ __align__(16) unsigned char smem_raw[];
#if MOE_ENTRY
#define MOE_SMEM (smem_raw + MOE_SOFF)
static_assert(MOE_SOFF % 128 == 0, "MOE_SOFF: MoeMegaSharedStorage's and the ring's alignment");
#else
#define MOE_SMEM smem_raw
#endif
__device__ __forceinline__ float* ss_cur();
constexpr size_t FINSM_OFF = (offsetof(MoeMegaSharedStorage, eid) + 15) & ~(size_t)15;
static_assert(!MoeMegaCfg::final_w_smem || FINSM_OFF + 8192 <= offsetof(MoeMegaSharedStorage, pos),
              "MOE_FINSM: the pair table fits S.eid + S.ent");
__device__ __forceinline__ uint32_t* finsm_tab() { return reinterpret_cast<uint32_t*>(smem_raw + FINSM_OFF); }
#if MOE_SSDET
__device__ __forceinline__ float* ssd_part(const Params& p) {
  return p.ybuf + (size_t)(MAX_ROUTED_ROWS - 8) * HIDDEN_SIZE;
}
static_assert(16 * 8 * RB_B <= 8 * HIDDEN_SIZE, "MOE_SSDET slots: 128 routes of RB_B");
#endif
__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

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

__device__ void early_issue(const Params& p, MoeMegaSharedStorage& S);
__device__ void route(const Params& p, MoeMegaSharedStorage& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if MOE_WGMMA
  {
    constexpr int LPT = (MAX_ROUTED_ROWS / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#if MOE_EPISS
    const int tkw = blockIdx.x >> 2;
    const float fwv = (tid >= NT - 8 && tkw < p.M) ? __ldg(p.topk_w + tkw * 8 + (tid & 7)) : 0.f;
    if (tid >= NT - 8) S.fw[tid & 7] = fwv;
#endif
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
#if MOE_SLIM
#pragma unroll 1
#else
#pragma unroll 8
#endif
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
#if MOE_SLIM || MOE_VSLIM
#pragma unroll 1
#endif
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
    for (int w = 0; w < NW; ++w) {
      c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0;
      tot += c[w];
    }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      S.wc[w][lane] = o2;
      o2 += c[w];
    }
    static_assert(!MoeMegaCfg::split_jobs || MoeMegaCfg::skinny_only, "MOE_SPLIT_JOBS: skinny-only (tiny-style) build");
    const int nfj = MoeMegaCfg::split_jobs ? 0 : tot > SKINNY_TOKENS ? (tot + FAT_TOKENS - 1) / FAT_TOKENS : 0;
    const int nsj = MoeMegaCfg::split_jobs              ? (tot + SKINNY_TOKENS - 1) / SKINNY_TOKENS
                    : (tot > 0 && tot <= SKINNY_TOKENS) ? 1
                                                        : 0;
#if MOE_SLIM && MOE_SKINNY_ONLY
    int si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) si += v2;
    }
    const int nfTot = 0, nsTot = __shfl_sync(0xffffffffu, si, 31);
    int sj = si - nsj;
#else
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) {
        fi += v1;
        si += v2;
      }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
#if MOE_VSLIM
#pragma unroll 1
#endif
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane;
      S.jS[fj + q] = off + q * FAT_TOKENS;
      S.jC[fj + q] = min(FAT_TOKENS, tot - q * FAT_TOKENS);
    }
#endif
    if constexpr (MoeMegaCfg::split_jobs) {
      for (int q = 0; q < nsj; ++q) {
        S.jE[sj + q] = lane;
        S.jS[sj + q] = off + q * SKINNY_TOKENS;
        S.jC[sj + q] = min(SKINNY_TOKENS, tot - q * SKINNY_TOKENS);
      }
    } else if (nsj) {
      S.jE[sj] = lane;
      S.jS[sj] = off;
      S.jC[sj] = tot;
    }
    if (lane == 0) {
      S.njF = nfTot;
      S.njS = nsTot;
    }
    __syncwarp();
#if MOE_RTE
    {
      const int nj = nfTot + nsTot;
      int carry = 0;
#pragma unroll 1
      for (int j0 = 0; j0 < nj; j0 += 32) {
        const int j = j0 + lane;
        const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
        int incl = v;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int t = __shfl_up_sync(0xffffffffu, incl, d);
          if (lane >= d) incl += t;
        }
        if (j < nj) S.jrow[j] = carry + incl - v;
        carry += __shfl_sync(0xffffffffu, incl, 31);
      }
      if (lane == 0) S.jrow[nj] = carry;
    }
#endif
    if constexpr (!MoeMegaCfg::wgmma && !(MoeMegaCfg::compact_start && MoeMegaCfg::skinny_only)) {
      int pos = 0;
      for (int key = FAT_TOKENS / 8; key >= 1; --key) {
        for (int f0 = 0; f0 < nfTot; f0 += 32) {
          const int f = f0 + lane;
          const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
          const unsigned bal = __ballot_sync(0xffffffffu, m);
          if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
          pos += __popc(bal);
        }
      }
    }
  }
  CTA_SYNC();
#if MOE_RTE
  __threadfence_block();
  asm volatile("barrier.arrive " MOE_STR(MOE_BAR_ROUTED) ", %0;\n" ::"n"(NT + (MOE_WARMEND ? 64 : 32)) : "memory");
#endif
  early_issue(p, S);
#if MOE_SLIM || MOE_VSLIM
#pragma unroll 1
#endif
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

__device__ __forceinline__ float probe_q(float v) { return v; }
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc,
                                      const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = bf16r(r[h] * gsc), up = bf16r(r[2 + h] * gsc);
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * INTERMEDIATE_SIZE + col), __float2bfloat16(probe_q(v)));
    }
  }
}
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc,
                                      const float* r, float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = bf16r(r[h] * gsc) * w0, v1 = bf16r(r[2 + h] * gsc) * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HIDDEN_SIZE + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HIDDEN_SIZE + n0 + 8), v1);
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

constexpr int FAT_MB0 = 5, MMA_MBARS = FAT_MB0 + 7;
constexpr int UNIT_CODES = 16 * HIDDEN_SIZE / 2, UNIT_SC = 16 * HIDDEN_SIZE / 16,
              UNIT_BYTES = UNIT_CODES + UNIT_SC;

#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::
          "r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void bulk_load_nohint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void bulk_load_weights(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  bulk_load(dst, src, bytes, bar, L2_EVICT_FIRST);
}

__device__ __forceinline__ void ring_copy(const unsigned char* src, unsigned char* slot, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES)
               : "memory");
  bulk_load_weights(smem_u32(slot), src, UNIT_BYTES, smem_u32(bar));
}

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const MoeMegaSharedStorage& S, int v, unsigned char* slot,
                                           uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
  if constexpr (MoeMegaCfg::early_refill) {
    ring_copy(src, slot, bar);
  } else {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES)
                 : "memory");
    bulk_load_weights(smem_u32(slot), src, UNIT_BYTES, smem_u32(bar));
  }
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const MoeMegaSharedStorage& S, int v,
                                               unsigned char* slot, uint64_t* bar) {
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
}

template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const MoeMegaSharedStorage& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = (MoeMegaCfg::exact_m1 && p.M == 1 ? 1 : S.jC[j]), st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB)
        row = p.inter + (size_t)(st + r) * INTERMEDIATE_SIZE;
      else
        row = p.x + (size_t)(S.ent[st + r] >> 3) * HIDDEN_SIZE;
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

#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, MoeMegaSharedStorage& S, int v0, int v1, unsigned char* ring,
                            uint64_t* bars, int& seq, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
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
  const bool cpf = MOE_PREFETCH_B && !PB && cpf_ok;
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
    if (v >= nSall) {
      exh = true;
      pend = -2;
      return -1;
    }
    pend = atomicAdd(pctr, 1);
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj);
      jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) {
      ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = v;
    } else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < MOE_PIPELINE_STAGES; ++i) {
      const int sl = (seq0 + i) % MOE_PIPELINE_STAGES;
      if (i < nU) {
        ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
        ++snext;
      } else
        refill(sl);
    }
  if (nU < MOE_PIPELINE_STAGES) CTA_SYNC();
  uint4 x0[2 * NCH];
  int curj = -1;
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % MOE_PIPELINE_STAGES] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg));
    nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;
    } else {
      v = S.uslot[(seq0 + i) % MOE_PIPELINE_STAGES];
      if (v < 0 || (!PB && (v & BFLAG))) break;
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % MOE_PIPELINE_STAGES];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg));
      nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      if (PB) {
        if (lane == 0) {
          while (ld_acquire_gpu(p.doneA + j) < RB_A) __nanosleep(64);
        }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int sl = (seq0 + i) % MOE_PIPELINE_STAGES;
    const uint32_t par = (uint32_t)(((seq0 + i) / MOE_PIPELINE_STAGES) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    uint4 sc;
    if constexpr (MoeMegaCfg::warps == 16) {
      const uint2 sc2 =
          *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
      sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
    } else {
      sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w), sw = swd >> ((c & 1) * 16);
      const uint32_t sg = MoeMegaCfg::prmt_scales ? SCDK(swd, (c & 1) * 2, k16) : S.lut[sw & 0xff],
                     sg8 = MoeMegaCfg::prmt_scales ? SCDK(swd, (c & 1) * 2 + 1, k16) : S.lut[(sw >> 8) & 0xff];
#define MULG(r) mul_bf16x2((r), sg)
#define MULG8(r) mul_bf16x2((r), sg8)
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x,     x0[2 * c].y,     x0[2 * c].z,     x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_m16n8k16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
      }
    }
#undef MULG
#undef MULG8
    acc[0] += acc2[0];
    acc[1] += acc2[1];
    acc[2] += acc2[2];
    acc[3] += acc2[3];
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      if (i + MOE_PIPELINE_STAGES < nU) {
        ring_issue<PB>(p, S, v + MOE_PIPELINE_STAGES, ring + sl * UNIT_BYTES, bars + sl);
        ++snext;
      } else
        refill(sl);
    }
    if (tid < 64) {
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
          const float gt = bf16r(s0 * gsc), up = bf16r(s1 * gsc);
          st_keep_bf16(p.inter + ((size_t)(st + tk) * INTERMEDIATE_SIZE + rb * 8 + gg),
                       __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = bf16r(s0 * gsc) * nwc0, v1f = bf16r(s1 * gsc) * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HIDDEN_SIZE + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HIDDEN_SIZE + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0;
    nwc1 = nwn1;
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
        if (k) {
          atomicAdd(p.doneA + jj, k);
          S.dync[jj] = 0;
        }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif

constexpr int NSF = MOE_FAT_PIPELINE_STAGES;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (PB ? p.wBf : p.wAf) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES)
                 : "memory");
    bulk_load_weights(smem_u32(slot), src, UNIT_BYTES, smem_u32(bar));
  }
}

__device__ __forceinline__ uint64_t wgmma_desc_noswizzle(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

template <int NTT>
__device__ __forceinline__ void fat_compute(const MoeMegaSharedStorage& S, const unsigned char* slot,
                                            const __nv_bfloat16* xs, int warp, int lane,
                                            float (&acc0)[FAT_TOKENS / 8][4], float (&acc1)[FAT_TOKENS / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
    const uint32_t sg0 = MoeMegaCfg::prmt_scales ? SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2) : S.lut[sw0 & 0xff],
                   sg80 = MoeMegaCfg::prmt_scales ? SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1)
                                                  : S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = MoeMegaCfg::prmt_scales ? SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2) : S.lut[sw1 & 0xff],
                   sg81 = MoeMegaCfg::prmt_scales ? SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1)
                                                  : S.lut[(sw1 >> 8) & 0xff];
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
        a0[h][0] = mul_bf16x2(r0, sg0);
        a0[h][1] = mul_bf16x2(r1, sg80);
        a0[h][2] = mul_bf16x2(r2, sg0);
        a0[h][3] = mul_bf16x2(r3, sg80);
        if constexpr (MoeMegaCfg::warps == 8) {
          dq4((&w1.x)[s2], r0, r1, r2, r3);
          a1[h][0] = mul_bf16x2(r0, sg1);
          a1[h][1] = mul_bf16x2(r1, sg81);
          a1[h][2] = mul_bf16x2(r2, sg1);
          a1[h][3] = mul_bf16x2(r3, sg81);
        }
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_m16n8k16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
        if constexpr (MoeMegaCfg::warps == 8)
          mma_m16n8k16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
        mma_m16n8k16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
        if constexpr (MoeMegaCfg::warps == 8)
          mma_m16n8k16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
      }
    }
  }
}

template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, MoeMegaSharedStorage& S, __nv_bfloat16* xbuf, int nF,
                                           int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + FAT_MB0;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HIDDEN_SIZE / KS;
  int u = blockIdx.x;
  (void)ctr;
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) {
    const int jq = uu / UBS;
    ub = uu - jq * UBS;
    j = S.forder[jq];
  };
  auto wait_A = [&](int j) {
    if (PB) {
      if (tid == 0) {
        while (ld_acquire_gpu(p.doneA + j) < UB_A) __nanosleep(64);
      }
      CTA_SYNC();
    }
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
      if (PB)
        xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * INTERMEDIATE_SIZE + c * 8;
      else
        xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HIDDEN_SIZE + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FAT_TOKENS * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async_16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_async_commit();
  };
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;
  int xq = 0;
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k)
    fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF);
  wait_A(j);
  prep_x(j);
  stage_xp(0, 0);
  while (true) {
    const int un = u + gridDim.x;
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FAT_TOKENS / 8][4], acc1[FAT_TOKENS / 8][4];
#pragma unroll
    for (int i = 0; i < FAT_TOKENS / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc0[i][k] = 0.f;
        acc1[i][k] = 0.f;
      }
    for (int ks = 0; ks < NKS; ++ks) {
      if (ks + 1 < NKS)
        stage_xp(ks + 1, (xq + 1) & 1);
      else if (un < nF) {
        wait_A(jn);
        prep_x(jn);
        stage_xp(0, (xq + 1) & 1);
      } else
        cp_async_commit();
      cp_async_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
      CTA_SYNC();
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FAT_TOKENS * XP_FT);
      switch (ntc) {
        case 1:
          fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 2:
          fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 3:
          fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 4:
          fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 5:
          fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 6:
          fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 7:
          fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        default:
          fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1);
          break;
      }
      CTA_SYNC();
      ++xq;
      const int kn = ks + NSF;
      if (kn < NKS)
        fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl);
      else if (un < nF)
        fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl);
    }
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FAT_TOKENS / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
          if constexpr (MoeMegaCfg::warps == 8) epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FAT_TOKENS / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
          if constexpr (MoeMegaCfg::warps == 8) {
            epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
            sq0[0] += sq1[0];
            sq0[1] += sq1[1];
          } else {
            (void)sq1;
          }
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un;
    j = jn;
    ub = ubn;
  }
  cp_async_wait<0>();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}

template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, MoeMegaSharedStorage& S, __nv_bfloat16* xbuf, int nF,
                                           int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}

__device__ void early_issue(const Params& p, MoeMegaSharedStorage& S) {
  if constexpr (MoeMegaCfg::preroute_issue || MoeMegaCfg::wgmma) return;
  if (S.njF > 0) {
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  const int n = min(MOE_EARLY_UNITS, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) {
      ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
      S.uslot[i] = v0 + i;
    }
    S.preissued = n > 0 ? n : 0;
  }
}

constexpr int JSB_XP = INTERMEDIATE_SIZE * 2 + 32;
constexpr int JSB_XS = 4 * JSB_XP;
constexpr int G2_XS = 8 * JSB_XP;
#if MOE_HELPER_WARP
static_assert(!MOE_HELPER_WARP || !MOE_COMPUTE_TAIL || MOE_COMPUTE_TAIL_UNITS <= HELPER_PART_BUFS,
              "MOE_COMPUTE_TAIL_UNITS must not exceed HELPER_PART_BUFS");
#if MOE_JSB || MOE_G2
__device__ __forceinline__ int ld_relaxed_gpu(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
#endif
__device__ __forceinline__ int jsb_count(int n, int c, int G, float rG) {
  return c < n ? muldiv_g(n - 1 - c, 1, G, rG) + 1 : 0;
}
__device__ __forceinline__ void jsb_issue(const Params& p, MoeMegaSharedStorage& S, int q, int nA,
                                          unsigned char* ring) {
  const int sl = q % MOE_PIPELINE_STAGES, c = blockIdx.x, G = gridDim.x;
  if (q < nA)
    ring_issue<false>(p, S, c + q * G, ring + sl * UNIT_BYTES, S.bars + sl);
  else
    ring_issue<true>(p, S, c + (q - nA) * G, ring + sl * UNIT_BYTES, S.bars + sl);
}
#if MOE_JSB || MOE_G2
__device__ __forceinline__ void jsb_load_x(const unsigned char* xb, int cnt, int lane, int warp, uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  if (g < cnt) {
    const uint4* src = reinterpret_cast<const uint4*>(xb + g * JSB_XP + warp * 1024 + t * 32);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      x[2 * c] = src[c * 8];
      x[2 * c + 1] = src[c * 8 + 1];
    }
  } else {
#pragma unroll
    for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
  }
}
#endif
__device__ __forceinline__ void ws_issue(const Params& p, MoeMegaSharedStorage& S, int q, int nA, int a0, int b0,
                                         unsigned char* ring);
__device__ void ws_refill(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring);
__device__ void g2_stager(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring);
__device__ void jsb_stager(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring);
#if MOE_G2 && MOE_SPLIT_JOBS
__device__ __forceinline__ void g2_init(MoeMegaSharedStorage& S) {
  mbar_init(&S.gxful, 1);
  mbar_init(&S.gxemp, NW);
  for (int w = 0; w < NW; ++w) S.gxsw[w] = 0;
}
__device__ __forceinline__ void g2_take(MoeMegaSharedStorage& S, const unsigned char* xs, int cnt, int k0, int lane,
                                        int warp, uint4 (&x)[2 * NCH]) {
  const int k = S.gxsw[warp];
  mbar_wait(&S.gxful, (uint32_t)((k + k0) & 1));
  jsb_load_x(xs, cnt, lane, warp, x);
  __syncwarp();
  if (lane == 0) {
    S.gxsw[warp] = k + 1;
    mbar_arrive(smem_u32(&S.gxemp));
  }
}
__device__ __forceinline__ void g2_row(unsigned char* dst, const char* src, int lane) {
#pragma unroll
  for (int c = 0; c < INTERMEDIATE_SIZE * 2 / 512; ++c)
    cp_async_16(dst + c * 512 + lane * 16, src + c * 512 + lane * 16, true);
}
__device__ __forceinline__ void g2_wait_done(const Params& p, int j, int lane) {
  if (lane == 0) {
    while (ld_relaxed_gpu(p.doneA + j) < RB_A) __nanosleep(128);
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  }
  __syncwarp();
}
#endif
#if MOE_G2
struct TwoGroupTileScheduler {
  int a0, nE, a2, nA, b0, nBE, b2, N;
  __device__ __forceinline__ explicit TwoGroupTileScheduler(const MoeMegaSharedStorage& S)
      : a0(S.wsr[0]),
        nE(S.wsr[1] - S.wsr[0]),
        a2(S.wsr[2]),
        nA(nE + S.wsr[3] - S.wsr[2]),
        b0(S.wsr[4]),
        nBE(S.wsr[5] - S.wsr[4]),
        b2(S.wsr[6]),
        N(nA + nBE + S.wsr[7] - S.wsr[6]) {}
  __device__ __forceinline__ int unit(int q, bool& pb) const {
    pb = q >= nA;
    const int r = pb ? q - nA : q, n1 = pb ? nBE : nE;
    return r < n1 ? (pb ? b0 : a0) + r : (pb ? b2 : a2) + r - n1;
  }
};
#endif
#if MOE_SCPAIR && MOE_PRMT_SCALES
#define PRL(r, s) mul_bf16x2_lo(r, s)
#define PRH(r, s) mul_bf16x2_hi(r, s)
#else
#define PRL(r, s) mul_bf16x2(r, s)
#define PRH(r, s) mul_bf16x2(r, s)
#endif
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, MoeMegaSharedStorage& S, int v0, int v1, unsigned char* ring,
                               uint64_t* bars, int& seq, int v2 = 0, int v3 = 0) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
#if MOE_G2
  const int n1 = v1 - v0, nU = n1 + v3 - v2;
  const unsigned char* xs = ring + MOE_PIPELINE_STAGES * UNIT_BYTES;
#if !MOE_SPLIT_JOBS
  const int jlA = njF + ((nU > n1 ? v3 - 1 : v1 - 1) >> RB_A_LOG);
  if (!PB && nU == 0) {
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&S.gxemp));
  }
#endif
#else
  const int nU = v1 - v0;
#endif
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
#if MOE_JSB
  const int G = gridDim.x, c = blockIdx.x;
  const unsigned char* xs = ring + MOE_PIPELINE_STAGES * UNIT_BYTES;
  int xsl = -1;
#endif
  const int wa0 = S.wsr[0], wnA = S.wsr[1] - wa0, wb0 = S.wsr[2], wN = wnA + S.wsr[3] - wb0;
  float lgs = 0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;
  for (int i = 0; i < nU; ++i) {
#if MOE_JSB
    const int v = c + i * G;
#elif MOE_G2
    const int v = i < n1 ? v0 + i : v2 + i - n1;
#else
    const int v = v0 + i;
#endif
    const int j = njF + v / rbs;
    if (PB && warp < MOE_COMPUTE_TAIL_UNITS && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]);
      lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj) {
#if MOE_JSB
      if (PB) {
        ++xsl;
        mbar_wait(S.xful + (xsl & 1), (uint32_t)((xsl >> 1) & 1));
        jsb_load_x(xs + (xsl & 1) * JSB_XS, p.M == 1 ? 1 : S.jC[j], lane, warp, x0);
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(S.xemp + (xsl & 1)));
      } else if (!(p.M == 1 && curj >= 0)) {
        load_x_regs<false>(p, S, j, lane, warp, x0);
      }
      curj = j;
#elif MOE_G2
      curj = j;
#if MOE_SPLIT_JOBS
      if (PB || i > 0)
        g2_take(S, xs, S.jC[j], 0, lane, warp, x0);
      else
        load_x_regs<false>(p, S, j, lane, warp, x0);
#else
      if (PB) {
        const int k = S.gxsw[warp];
        mbar_wait(&S.gxful, (uint32_t)((k + 1) & 1));
        jsb_load_x(xs, S.jC[j], lane, warp, x0);
        __syncwarp();
        if (lane == 0) {
          S.gxsw[warp] = k + 1;
          mbar_arrive(smem_u32(&S.gxemp));
        }
      } else {
        if (i == 0) mbar_wait(&S.gxful, 0u);
        const int g = lane >> 2, st = S.jS[j], cnt = S.jC[j];
        jsb_load_x(xs + (g < cnt ? (S.ent[st + g] >> 3) - g : 0) * JSB_XP, cnt, lane, warp, x0);
        if (j == jlA) {
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_u32(&S.gxemp));
        }
      }
#endif
#else
      curj = j;
      if (PB) {
        if (lane == 0) {
          while (ld_acquire_gpu(p.doneA + j) < RB_A) __nanosleep(64);
        }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
#endif
    }
    const int q = seq0 + i;
    const int sl = q % MOE_PIPELINE_STAGES;
    const int rq = q + MOE_PIPELINE_STAGES;
    const bool rpb = rq >= wnA;
    const int rv = rpb ? wb0 + rq - wnA : wa0 + rq;
    const int re = (tid == 0 && rq < wN) ? S.jE[njF + (rpb ? rv >> RB_B_LOG : rv >> RB_A_LOG)] : 0;
    mbar_wait(bars + sl, (uint32_t)((q / MOE_PIPELINE_STAGES) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
      if constexpr (MoeMegaCfg::refill_warp) {
        if (c == NCH - 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_u32(S.wse + sl));
        }
      }
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w), sw = swd >> ((c & 1) * 16);
      const uint32_t sgp =
          __byte_perm(swd, 0u, 0x4040u | (2u * (c & 1)) | ((2u * (c & 1) + 1u) << 8)) * k16 + 0x5C005C00u;
      const uint32_t sg = !MoeMegaCfg::prmt_scales  ? S.lut[sw & 0xff]
                          : MoeMegaCfg::scale_pairs ? sgp
                                                    : SCDK(swd, (c & 1) * 2, k16),
                     sg8 = !MoeMegaCfg::prmt_scales  ? S.lut[(sw >> 8) & 0xff]
                           : MoeMegaCfg::scale_pairs ? sgp
                                                     : SCDK(swd, (c & 1) * 2 + 1, k16);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x,     x0[2 * c].y,     x0[2 * c].z,     x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_m16n8k16(MoeMegaCfg::two_acc_chains ? ((st & 1) ? acc2 : acc)
                     : st == 0                  ? acc
                     : st == 1                  ? acc2
                     : st == 2                  ? acc3
                                                : acc4,
                     PRL(r0, sg), PRH(r1, sg8), PRL(r2, sg), PRH(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += MoeMegaCfg::two_acc_chains ? acc2[k] : acc2[k] + acc3[k] + acc4[k];
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      if constexpr (MoeMegaCfg::early_refill) {
        if (rq < wN)
          ring_copy(rpb ? p.wBu + ((size_t)re * RB_B + (rv & (RB_B - 1))) * UNIT_BYTES
                        : p.wAu + ((size_t)re * RB_A + (rv & (RB_A - 1))) * UNIT_BYTES,
                    ring + sl * UNIT_BYTES, bars + sl);
      } else if constexpr (MoeMegaCfg::strided_producer) {
        const int nA = S.wsr[0], N = nA + S.wsr[1];
        if (q + MOE_PIPELINE_STAGES < N) jsb_issue(p, S, q + MOE_PIPELINE_STAGES, nA, ring);
      } else if constexpr (!MoeMegaCfg::refill_warp) {
        const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
        if (q + MOE_PIPELINE_STAGES < N) ws_issue(p, S, q + MOE_PIPELINE_STAGES, nA, S.wsr[0], S.wsr[2], ring);
      }
      if (!(MOE_COMPUTE_TAIL && PB && i >= nU - MOE_COMPUTE_TAIL_UNITS)) mbar_arrive(smem_u32(S.wsrf + bb));
    }
  }
  if (PB && warp < MOE_COMPUTE_TAIL_UNITS && warp < nU) {
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
#if MOE_JSB
    const int v = c + ul * G, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
#elif MOE_G2
    const int v = ul < n1 ? v0 + ul : v2 + ul - n1, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
#else
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
#endif
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x;
      sm.y += t.y;
      sm.z += t.z;
      sm.w += t.w;
    }
    const int cnt = (MoeMegaCfg::exact_m1 && p.M == 1 ? 1 : S.jC[j]), st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = bf16r((h ? sm.y : sm.x) * gsc) * nw0, v1f = bf16r((h ? sm.w : sm.z) * gsc) * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HIDDEN_SIZE + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HIDDEN_SIZE + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#if MOE_SSDET
      if (gg == 0 && tk < cnt) st_keep_f32(ssd_part(p) + (size_t)(st + tk) * RB_B + rb, sq);
#else
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
#endif
    }
  }
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, MoeMegaSharedStorage& S, int q, int nA, int a0, int b0,
                                         unsigned char* ring) {
  const int sl = q % MOE_PIPELINE_STAGES;
  if (q < nA)
    ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else
    ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  int hjob = -1;
  float hgs = 0.f;
  HLP_SYNC();
  WS_JOIN();
#if MOE_JSB
  const int nA = S.wsr[0], N = nA + S.wsr[1];
  const int njF = S.njF, c = blockIdx.x, G = gridDim.x;
  if (lane == 0)
    for (int q = S.preissued; q < MOE_PIPELINE_STAGES && q < N; ++q) jsb_issue(p, S, q, nA, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = N - min(MOE_COMPUTE_TAIL_UNITS, N - nA);
  int run = 0;
  for (int q = 0; q < Nh; ++q) {
    const bool PB = q >= nA;
    const int v = c + (PB ? q - nA : q) * G;
#elif MOE_G2
  const TwoGroupTileScheduler sq(S);
  const int nA = sq.nA, N = sq.N;
  const int njF = S.njF;
  if (lane == 0)
#if MOE_SLIM
#pragma unroll 1
#endif
    for (int q = S.preissued; q < MOE_PIPELINE_STAGES && q < N; ++q) {
      bool qb;
      const int v = sq.unit(q, qb);
      if (qb)
        ring_issue<true>(p, S, v, ring + (q % MOE_PIPELINE_STAGES) * UNIT_BYTES, S.bars + q % MOE_PIPELINE_STAGES);
      else
        ring_issue<false>(p, S, v, ring + (q % MOE_PIPELINE_STAGES) * UNIT_BYTES, S.bars + q % MOE_PIPELINE_STAGES);
    }
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = N - min(MOE_COMPUTE_TAIL_UNITS, N - nA);
  for (int q = 0; q < Nh; ++q) {
    bool PB;
    const int v = sq.unit(q, PB);
#else
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < MOE_PIPELINE_STAGES && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (MOE_HELPER_NO_REFILL && MOE_COMPUTE_TAIL) ? N - min(MOE_COMPUTE_TAIL_UNITS, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!MOE_HELPER_NO_REFILL && lane == 0 && q + MOE_PIPELINE_STAGES < N) {
      mbar_wait(S.wse + q % MOE_PIPELINE_STAGES, (uint32_t)((q / MOE_PIPELINE_STAGES) & 1));
      ws_issue(p, S, q + MOE_PIPELINE_STAGES, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
#endif
    const int lg = PB ? RB_B_LOG : RB_A_LOG, rbs = PB ? RB_B : RB_A;
    const int j = njF + (MoeMegaCfg::helper_shifts ? v >> lg : v / rbs);
    const int rb = MoeMegaCfg::helper_shifts ? v & ((1 << lg) - 1) : v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x;
      sm.y += t.y;
      sm.z += t.z;
      sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(S.wsre + bb));
    const int cnt = (MoeMegaCfg::exact_m1 && p.M == 1 ? 1 : S.jC[j]), st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = MoeMegaCfg::helper_gscale ? hgs : p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = bf16r((h ? sm.y : sm.x) * gsc), up = bf16r((h ? sm.w : sm.z) * gsc);
          st_keep_bf16(p.inter + ((size_t)(st + tk) * INTERMEDIATE_SIZE + rb * 8 + gg),
                       __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
#if MOE_JSB
      ++run;
      if (q == nA - 1 || ((v + G) >> RB_A_LOG) != (v >> RB_A_LOG)) {
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) {
          atomicAdd(p.doneA + j, run);
          *reinterpret_cast<volatile int*>(&S.jcred) = j + 1;
        }
        run = 0;
      }
#elif MOE_G2
      if (q == sq.nE - 1 || q == nA - 1) {
        const int a0 = q < sq.nE ? sq.a0 : sq.a2, a1 = a0 + (q < sq.nE ? sq.nE : nA - sq.nE);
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
      const float gsc = MoeMegaCfg::helper_gscale ? hgs : p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = bf16r((h ? sm.y : sm.x) * gsc) * nw0, v1f = bf16r((h ? sm.w : sm.z) * gsc) * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HIDDEN_SIZE + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HIDDEN_SIZE + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#if MOE_SSDET
        if (gg == 0 && tk < cnt) st_keep_f32(ssd_part(p) + (size_t)(st + tk) * RB_B + rb, sq);
#else
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
#endif
      }
    }
  }
  __threadfence();
  WS_ARRIVE();
}
#if MOE_RWARP
__device__ void ws_refill(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring) {
  RFL_SYNC();
  WS_JOIN();
  const TwoGroupTileScheduler sq(S);
  const int N = sq.N;
  const int njF = S.njF;
  const bool l0 = (threadIdx.x & 31) == 0;
  for (int q = 0; q < N; ++q) {
    const int rq = q + MOE_PIPELINE_STAGES;
    const unsigned char* src = nullptr;
    if (l0 && rq < N) {
      bool pb;
      const int v = sq.unit(rq, pb);
      src = pb ? p.wBu + ((size_t)S.jE[njF + (v >> RB_B_LOG)] * RB_B + (v & (RB_B - 1))) * UNIT_BYTES
               : p.wAu + ((size_t)S.jE[njF + (v >> RB_A_LOG)] * RB_A + (v & (RB_A - 1))) * UNIT_BYTES;
    }
    mbar_wait(S.wse + q % MOE_PIPELINE_STAGES, (uint32_t)((q / MOE_PIPELINE_STAGES) & 1));
    if (src != nullptr) ring_copy(src, ring + (q % MOE_PIPELINE_STAGES) * UNIT_BYTES, S.bars + q % MOE_PIPELINE_STAGES);
  }
  WS_ARRIVE();
}
#endif
#if MOE_G2
__device__ void g2_stager(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  unsigned char* xs = ring + MOE_PIPELINE_STAGES * UNIT_BYTES;
#if MOE_SPLIT_JOBS
  WS_JOIN();
  const int njF = S.njF;
  bool own = S.wsr[1] > S.wsr[0] || S.wsr[3] > S.wsr[2];
  int k = 0;
  for (int s = 0; s < 4; ++s) {
    const int lg = s < 2 ? RB_A_LOG : RB_B_LOG, lo = S.wsr[2 * s], hi = S.wsr[2 * s + 1];
    for (int j = njF + (lo >> lg); lo < hi && j <= njF + ((hi - 1) >> lg); ++j) {
      if (own) {
        own = false;
        continue;
      }
      if (k > 0) {
        mbar_wait(&S.gxemp, (uint32_t)((k - 1) & 1));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      const int cnt = S.jC[j], st = S.jS[j];
      if (cnt > 8) __trap();
      if (lane == 0) {
        if (s >= 2) {
          while (ld_relaxed_gpu(p.doneA + j) < RB_A) __nanosleep(128);
          (void)ld_acquire_gpu(p.doneA + j);
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
        }
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(&S.gxful)),
                     "r"(cnt * INTERMEDIATE_SIZE * 2)
                     : "memory");
        for (int r = 0; r < cnt; ++r)
          bulk_load_nohint(smem_u32(xs + r * JSB_XP),
                           s < 2 ? reinterpret_cast<const char*>(p.x + (size_t)(S.ent[st + r] >> 3) * HIDDEN_SIZE)
                                 : reinterpret_cast<const char*>(p.inter + (size_t)(st + r) * INTERMEDIATE_SIZE),
                           INTERMEDIATE_SIZE * 2, smem_u32(&S.gxful));
      }
      __syncwarp();
      ++k;
    }
  }
#else
  if (p.M > 8) __trap();
  for (int t = 0; t < p.M; ++t) {
    const char* src = reinterpret_cast<const char*>(p.x + (size_t)t * HIDDEN_SIZE);
#pragma unroll
    for (int c = 0; c < HIDDEN_SIZE * 2 / 512; ++c)
      cp_async_16(xs + t * JSB_XP + c * 512 + lane * 16, src + c * 512 + lane * 16, true);
  }
  WS_JOIN();
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(&S.gxful)) : "memory");
  const int njF = S.njF;
  int k = 0;
  for (int s = 2; s < 4; ++s) {
    const int lo = S.wsr[2 * s], hi = S.wsr[2 * s + 1];
    for (int j = njF + (lo >> RB_B_LOG); lo < hi && j <= njF + ((hi - 1) >> RB_B_LOG); ++j, ++k) {
      mbar_wait(&S.gxemp, (uint32_t)(k & 1));
      if (lane == 0) {
        while (ld_relaxed_gpu(p.doneA + j) < RB_A) __nanosleep(128);
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      }
      __syncwarp();
      const int cnt = S.jC[j], st = S.jS[j];
      if (cnt > 8) __trap();
      for (int r = 0; r < cnt; ++r) {
        const char* src = reinterpret_cast<const char*>(p.inter + (size_t)(st + r) * INTERMEDIATE_SIZE);
#pragma unroll
        for (int c = 0; c < INTERMEDIATE_SIZE * 2 / 512; ++c)
          cp_async_16(xs + r * JSB_XP + c * 512 + lane * 16, src + c * 512 + lane * 16, true);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(&S.gxful)) : "memory");
    }
  }
#endif
  __syncwarp();
  WS_ARRIVE();
}
#endif
#if MOE_JSB
__device__ void jsb_stager(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring) {
  WS_JOIN();
  const int nB = S.wsr[1];
  if ((threadIdx.x & 31) == 0 && nB > 0) {
    const int c = blockIdx.x, G = gridDim.x, njF = S.njF;
    if (G > RB_B) __trap();
    const int jb0 = njF + (c >> RB_B_LOG), jb1 = njF + ((c + (nB - 1) * G) >> RB_B_LOG);
    unsigned char* xs = ring + MOE_PIPELINE_STAGES * UNIT_BYTES;
    for (int s = 0; s <= jb1 - jb0; ++s) {
      const int j = jb0 + s, b = s & 1;
      if (s >= 2) mbar_wait(S.xemp + b, (uint32_t)(((s - 2) >> 1) & 1));
      while (*reinterpret_cast<volatile int*>(&S.jcred) <= j) __nanosleep(256);
      while (ld_acquire_gpu(p.doneA + j) < RB_A) __nanosleep(128);
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
      const int cnt = p.M == 1 ? 1 : S.jC[j], st = S.jS[j];
      if (cnt > 4) __trap();
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.xful + b)),
                   "r"(cnt * INTERMEDIATE_SIZE * 2)
                   : "memory");
      for (int r = 0; r < cnt; ++r)
        bulk_load_nohint(smem_u32(xs + b * JSB_XS + r * JSB_XP), p.inter + (size_t)(st + r) * INTERMEDIATE_SIZE,
                         INTERMEDIATE_SIZE * 2, smem_u32(S.xful + b));
    }
  }
  __syncwarp();
  WS_ARRIVE();
}
#endif
#endif

template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    const int fc = BIG ? (PB ? MOE_FAT_COST_BIG_B : MOE_FAT_COST_BIG_A) : (PB ? FAT_COST : FAT_COST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
  long long wA = T - (long long)G * fcost(q + 1);
  if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q);
  if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long {
    return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB;
  };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c);
    v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG);
    v1 = muldiv_g(nS, c + 1, G, rG);
  }
}

constexpr int WGS_NX = 3;
constexpr int WGS_NS = 3;
constexpr int WGS_NT = FAT_TOKENS / 8;
constexpr int WGS_PIECE_CODES = 64 * KS / 2,
              WGS_PIECE_RAW =
                  WGS_PIECE_CODES +
                  64 * KS / 16;
constexpr int WGS_PIECE = MOE_SCZ ? 8832 : WGS_PIECE_RAW;
constexpr int WGS_STAGE = 4 * WGS_PIECE;
constexpr int WGS_XS = WGS_NT * 8 * KS * 2;
constexpr int BW_F = 0, BW_E = BW_F + WGS_NS, BX_F = BW_E + WGS_NS, BX_E = BX_F + WGS_NX;
constexpr int WGS_MB_WARM = 20;
static_assert(!MOE_FULL1 || WGS_NS == WGS_NX, "MOE_FULL1: a stage's weights and x slots share an index");
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_BPRE_NT = 4;
constexpr int WGS_PART_TILE = 128 * 16;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
constexpr int WGS_XROWS = MAX_ROUTED_ROWS + 8 * JMAX;
#if MOE_WGMMA
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)MAX_ROUTED_ROWS * HIDDEN_SIZE + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
constexpr int FLAG_COPY0 = 64;
constexpr int FLAG_DONEAS = NUM_LOCAL_EXPERTS, FLAG_DONEB = FLAG_DONEAS + 16 * NUM_LOCAL_EXPERTS,
              FLAG_COPY = FLAG_DONEB + NUM_LOCAL_EXPERTS;
__device__ __forceinline__ int* flag_base(const Params& p) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)MAX_ROUTED_ROWS * HIDDEN_SIZE +
                                (size_t)(2 * WGS_SLOTS - 1) * 4 * WGS_FIXW);
}
#if MOE_NOGBAR
__device__ __forceinline__ int* flags_cur() {
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n"
               : "=l"(v)
               : "r"(smem_u32(&reinterpret_cast<const MoeMegaSharedStorage*>(smem_raw)->fl)));
  return reinterpret_cast<int*>(v);
}
#define WGS_XREADY(p) flags_cur()
#define WGS_DONEAS(p) (flags_cur() + FLAG_DONEAS)
#else
#define WGS_XREADY(p) (p).xready
#define WGS_DONEAS(p) (p).doneAs
#endif
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)MAX_ROUTED_ROWS * HIDDEN_SIZE + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) +
         pb * WGS_SLOTS * 4;
}
constexpr int WGS_CA_ROWS[3][8] = {{112, 135, 140, 158, 173, 185, 200, 207},
                                   {112, 152, 161, 193, 219, 240, 250, 255},
                                   {112, 127, 132, 155, 170, 181, 195, 202}};
constexpr int WGS_CB_ROWS[2][8] = {{100, 104, 115, 123, 132, 144, 156, 174}, {100, 112, 122, 131, 141, 162, 176, 196}};
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr const int (&WGS_CA)[8] = WGS_CA_ROWS[MoeMegaCfg::d32_cost_row ? 1 : MoeMegaCfg::vb2_cost_rows ? 2 : 0];
constexpr const int (&WGS_CB)[8] = WGS_CB_ROWS[MoeMegaCfg::vb2_cost_rows ? 1 : 0];
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
constexpr int WGS_GATHER_BATCH = 8;
constexpr int WGS_DESIGNATED_FIN = 2;
constexpr int WGS_DEFER_GROUP =
    3;
constexpr int WGS_GROUP_STEPS = 2;
__device__ __forceinline__ int kperm_pos(int k) {
  if constexpr (MoeMegaCfg::kperm_at_loads) {
    return ((k >> 2) & 3) * 64 + ((k >> 4) & 3) * 16 + ((k >> 1) & 1) * 8 + (k >> 6) * 2 + (k & 1);
  } else {
    const int t = k >> 6, j = (k >> 4) & 3, lg = (k >> 2) & 3, q = (k >> 1) & 1, e = k & 1;
    return 16 * (4 * lg + j) + 8 * q + 2 * t + e;
  }
}
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
#define WGS_D4 "%0, %1, %2, %3"
#define WGS_D8 WGS_D4 ", %4, %5, %6, %7"
#define WGS_D12 WGS_D8 ", %8, %9, %10, %11"
#define WGS_D20 WGMMA_D16 ", %16, %17, %18, %19"
#define WGS_D24 WGS_D20 ", %20, %21, %22, %23"
#define WGS_D28 WGS_D24 ", %24, %25, %26, %27"
#define WGS_OUT4(D) "=f"((D)[0]), "=f"((D)[1]), "=f"((D)[2]), "=f"((D)[3])
#define WGS_ACC4(D) WGMMA_ACC4(D, 0)
#define WGS_T1(M) M(d[0])
#define WGS_T2(M) WGS_T1(M), M(d[1])
#define WGS_T3(M) WGS_T2(M), M(d[2])
#define WGS_T4(M) WGS_T3(M), M(d[3])
#define WGS_T5(M) WGS_T4(M), M(d[4])
#define WGS_T6(M) WGS_T5(M), M(d[5])
#define WGS_T7(M) WGS_T6(M), M(d[6])
#define WGS_T8(M) WGS_T7(M), M(d[7])
template <int NTT>
struct WgmmaRs;
#define WGS_MMA(NTT, N, DL, AB)                                                                               \
  template <>                                                                                                 \
  struct WgmmaRs<NTT> {                                                                                       \
    static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, \
                                                uint32_t a3, uint64_t desc) {                                 \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" DL "}, " AB ", 0, 1, 1, 0;\n" \
                   : WGS_T##NTT(WGS_OUT4)                                                                     \
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                                          \
    }                                                                                                         \
    static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2,  \
                                               uint32_t a3, uint64_t desc) {                                  \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" DL "}, " AB ", 1, 1, 1, 0;\n" \
                   : WGS_T##NTT(WGS_ACC4)                                                                     \
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                                          \
    }                                                                                                         \
  };
WGS_MMA(1, 8, WGS_D4, "{%4, %5, %6, %7}, %8")
WGS_MMA(2, 16, WGS_D8, "{%8, %9, %10, %11}, %12")
WGS_MMA(3, 24, WGS_D12, "{%12, %13, %14, %15}, %16")
WGS_MMA(4, 32, WGMMA_D16, "{%16, %17, %18, %19}, %20")
WGS_MMA(5, 40, WGS_D20, "{%20, %21, %22, %23}, %24")
WGS_MMA(6, 48, WGS_D24, "{%24, %25, %26, %27}, %28")
WGS_MMA(7, 56, WGS_D28, "{%28, %29, %30, %31}, %32")
WGS_MMA(8, 64, WGMMA_D32, "{%32, %33, %34, %35}, %36")
#undef WGS_MMA
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ __forceinline__ bool wgs_four(int g0, int g1) {
  const int sp = wgs_split(0, g0, g1), lb = (g0 + 15) & ~15;
  return sp > g0 && lb > g0 && sp - lb >= 32;
}
__device__ __forceinline__ bool wgs_next(int pb, int g0, int g1, int& gs, int& ge) {
  const int sp = wgs_split(pb, g0, g1), lb = (g0 + 15) & ~15;
  if (pb == 0 && sp > g0 && lb > g0 && sp - lb >= 32) {
    if (ge == g1) {
      gs = lb;
      ge = sp - 16;
      return true;
    }
    if (ge == sp - 16) {
      gs = g0;
      ge = lb;
      return true;
    }
    if (ge == lb) {
      gs = sp - 16;
      ge = sp;
      return true;
    }
    return false;
  }
  if (ge == g1 && sp > g0) {
    gs = g0;
    ge = sp;
    return true;
  }
  return false;
}
__device__ void wgs_ranges(const Params& p, MoeMegaSharedStorage& S);
#if MOE_WARMEND
__device__ __noinline__ void wgs_end(int tid, bool dry);
struct CombineParams {
  int* ctr;
  int* doneA;
  int* xready;
  int* doneAs;
  const float* ybuf;
  const float* topk_w;
  const __nv_bfloat16* normw;
  __nv_bfloat16* out;
  __nv_bfloat16* inter;
  unsigned long long* dbg;
  int M;
};
constexpr int COMBINE_PARAMS_WORD = 160;
static_assert(COMBINE_PARAMS_WORD * 4 + sizeof(CombineParams) <= 256 * 4, "CombineParams in S.lut");
#endif
constexpr int gtok_stage_off() { return WGS_NS * UNIT_BYTES + (WGS_NX - 1) * WGS_XS; }
constexpr int WGS_GTOKB = 22;
constexpr int X_ROW_BYTES = HIDDEN_SIZE * 2;
static_assert(WGS_NX >= 3 && 4 * X_ROW_BYTES <= WGS_XS, "MOE_GTOK staging: the third x slot, 32 KB");
constexpr int WGS_B7 = NT + (MOE_WARMEND ? 64 : 32);
constexpr int WGS_B9 = 32 + (MOE_GREL ? 32 : 0) + (MOE_WEARLY ? 32 : 0);
__device__ void wgs_wproducer(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring) {
  if (const int l = threadIdx.x & 31; l < p.nloc) {
    S.gsc[0][l] = __ldg(p.gsA + l) * TWO62;
    S.gsc[1][l] = __ldg(p.gsB + l) * TWO62;
  }
  if constexpr (MoeMegaCfg::weights_early) {
    asm volatile("barrier.arrive " MOE_STR(MOE_BAR_JOIN) ", %0;\n" ::"n"(NTL) : "memory");
    asm volatile("barrier.sync " MOE_STR(MOE_BAR_RANGES) ", %0;\n" ::"n"(WGS_B9) : "memory");
  } else {
    WS_JOIN();
  }
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
    int ge = g1;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if constexpr (MoeMegaCfg::a_unit_order) {
        if (gs == ge) wgs_next(pb, g0, g1, gs, ge);
      } else {
        if (gs == g1) gs = g0;
      }
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      if constexpr (MoeMegaCfg::stage0_wait) {
        if (n == 2) wgs_wait(S.bars + BW_F, 0u, 0);
      }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STAGE;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STAGE)
                   : "memory");
      bulk_load_weights(smem_u32(ring + ws * UNIT_BYTES), src, WGS_STAGE, smem_u32(bar));
      if (++ws == WGS_NS) {
        ws = 0;
        wph ^= 1;
      }
    }
  }
  const int b0 = S.wgr[2], b1 = S.wgr[3], u = (b1 - 1) >> 4, s1 = b1 - (u << 4);
  if (b1 > b0 && s1 < 16 && (u << 4) >= b0) {
    const int ntt = (S.jC[u >> 4] + 7) >> 3;
    if (ntt <= WGS_BPRE_NT) {
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 0);
      const int* fc = wgs_cnt(p, 1) + blockIdx.x * 4;
#pragma unroll 1
      for (int w = 0; w < 4; ++w) {
        while (ld_acquire_gpu(fc + w) < 16 - s1) __nanosleep(32);
      }
      uint64_t* bar = S.bars + BW_F + ws;
      const uint32_t bytes = (uint32_t)ntt * (uint32_t)WGS_PART_TILE;
      mbar_arrive(smem_u32(bar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(4u * bytes)
                   : "memory");
#pragma unroll 1
      for (int w = 0; w < 4; ++w)
        bulk_load_nohint(smem_u32(ring + ws * UNIT_BYTES + w * bytes),
                         wgs_fix(p, 1) + (size_t)(blockIdx.x * 4 + w) * WGS_FIXW, bytes, smem_u32(bar));
    }
  }
}
static_assert((sizeof(MoeMegaSharedStorage) + 127) / 128 * 128 + WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS <= 232448,
              "MOE_GS smem");
__device__ __forceinline__ int wgs_stage_at_warp(int lane, int nj, uint32_t pre, uint32_t cs, int pb, uint32_t x) {
  const unsigned m = __ballot_sync(0xffffffffu, lane < nj && pre <= x);
  const int lo = 31 - __clz(m);
  const uint32_t plo = __shfl_sync(0xffffffffu, pre, lo), clo = __shfl_sync(0xffffffffu, cs, lo);
  return (lo << (9 - pb)) + (int)((x - plo) / clo);
}
__device__ __forceinline__ void wgs_ranges_warp(MoeMegaSharedStorage& S) {
  const int lane = threadIdx.x & 31, nj = S.njF + S.njS, c = blockIdx.x, G = gridDim.x;
  const int cnt = lane < nj ? S.jC[lane] : 0;
  const uint32_t ca = lane < nj ? (uint32_t)wgs_cost(0, cnt) : 0u, cb = lane < nj ? (uint32_t)wgs_cost(1, cnt) : 0u;
  uint32_t a = ca << 9, b = cb << 8;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t a2 = __shfl_up_sync(0xffffffffu, a, d), b2 = __shfl_up_sync(0xffffffffu, b, d);
    if (lane >= d) {
      a += a2;
      b += b2;
    }
  }
  const uint32_t pa = a - (ca << 9), pb = b - (cb << 8);
  const uint32_t ta = __shfl_sync(0xffffffffu, a, 31), tb = __shfl_sync(0xffffffffu, b, 31);
  if (lane <= nj) {
    S.wcp[lane] = (int)pa;
    S.wcpB[lane] = (int)pb;
  }
  if (lane == 0) {
    S.wcp[nj] = (int)ta;
    S.wcpB[nj] = (int)tb;
    S.wtot = ta;
    S.wtotB = tb;
  }
  const int a0 = wgs_stage_at_warp(lane, nj, pa, ca, 0, ta * (uint32_t)c / (uint32_t)G);
  const int a1 = wgs_stage_at_warp(lane, nj, pa, ca, 0, c == G - 1 ? ta : ta * (uint32_t)(c + 1) / (uint32_t)G);
  const int b0 = wgs_stage_at_warp(lane, nj, pb, cb, 1, tb * (uint32_t)c / (uint32_t)G);
  const int b1 = wgs_stage_at_warp(lane, nj, pb, cb, 1, c == G - 1 ? tb : tb * (uint32_t)(c + 1) / (uint32_t)G);
  if (lane == 0) {
    S.wgr[0] = a0;
    S.wgr[1] = a1;
    S.wgr[2] = b0;
    S.wgr[3] = b1;
  }
}
__device__ void wgs_xproducer(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring) {
  if constexpr (MoeMegaCfg::gather_by_token) {
    if ((threadIdx.x & 31) == 0) {
      uint64_t* bar = S.bars + WGS_GTOKB;
      mbar_init(bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      const int G = gridDim.x, c = blockIdx.x, T = p.M > c ? (p.M - 1 - c) / G + 1 : 0;
      const uint32_t stg = smem_u32(ring + gtok_stage_off());
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),
                   "r"((uint32_t)(T + 1) * (uint32_t)X_ROW_BYTES)
                   : "memory");
#pragma unroll 1
      for (int h = 0; h < T; ++h)
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 8192, [%2];\n" ::"r"(
                stg + h * X_ROW_BYTES),
            "l"(p.x + (size_t)(c + h * G) * HIDDEN_SIZE), "r"(smem_u32(bar))
            : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 8192, [%2];\n" ::"r"(
                       stg + 3 * X_ROW_BYTES),
                   "l"(p.normw), "r"(smem_u32(bar))
                   : "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive " MOE_STR(MOE_BAR_GTOK) ", %0;\n" ::"n"(NT + 32) : "memory");
  }
  if constexpr (MoeMegaCfg::warm_warp) {
    asm volatile("barrier.sync " MOE_STR(MOE_BAR_ROUTED) ", %0;\n" ::"n"(WGS_B7) : "memory");
  } else {
    asm volatile("bar.sync " MOE_STR(MOE_BAR_ROUTED) ", %0;\n" ::"n"(WGS_B7) : "memory");
  }
#if MOE_WRANGES
  wgs_ranges_warp(S);
#elif MOE_WRG
  if (S.njF + S.njS <= 32)
    wgs_ranges_warp(S);
  else if ((threadIdx.x & 31) == 0)
    wgs_ranges(p, S);
#endif
  __syncwarp();
  if constexpr (MoeMegaCfg::gather_release_warm || MoeMegaCfg::weights_early) {
    asm volatile("barrier.arrive " MOE_STR(MOE_BAR_RANGES) ", %0;\n" ::"n"(WGS_B9) : "memory");
  }
  WS_JOIN();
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
    int ge = g1;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if constexpr (MoeMegaCfg::a_unit_order) {
        if (gs == ge) wgs_next(pb, g0, g1, gs, ge);
      } else {
        if (gs == g1) gs = g0;
      }
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + (xs == WGS_NX - 1 ? 0 : xs + 1), xph ^ 1, 0);
      if constexpr (MoeMegaCfg::warm_warp) {
        if (n == WGS_NX + 1 && !pb) mbar_arrive(smem_u32(S.bars + WGS_MB_WARM));
      }
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HIDDEN_SIZE;
        if (!pb) {
          while (ld_acquire_gpu(WGS_XREADY(p) + j) < npad) __nanosleep(32);
        }
      }
      if (pb) {
        while (ld_acquire_gpu(WGS_DONEAS(p) + j * 16 + st) < 8) __nanosleep(32);
      }
      uint64_t* bar = S.bars + BW_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes)
                   : "memory");
      bulk_load_nohint(smem_u32(xring + xs * WGS_XS), jb + (size_t)st * npad * 256, bytes, smem_u32(bar));
      if (++xs == WGS_NX) {
        xs = 0;
        xph ^= 1;
      }
    }
    if constexpr (MoeMegaCfg::warm_warp) {
      if (!pb && n <= WGS_NX + 1) mbar_arrive(smem_u32(S.bars + WGS_MB_WARM));
    }
  }
  if constexpr (MoeMegaCfg::no_grid_barrier) {
    if (atomicAdd(p.ctr + 4 + (S.gen & 1), 1) == (int)gridDim.x - 1) {
      atomicAdd(p.ctr + 3, 1);
      atomicAdd(flag_base(p), 1);
    }
  }
}
__device__ void wgs_gather(const Params& p, MoeMegaSharedStorage& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  const int lane = tid & 31, jr = lane < nj ? S.jrow[lane] : 0x7fffffff;
  int j = 0;
  static_assert(NT * 8 == HIDDEN_SIZE, "one 16 B chunk per thread per row");
  constexpr int GB = MoeMegaCfg::compact_start ? 2 : WGS_GATHER_BATCH;
  const int kpb = ((tid >> 1) & 3) * 16 + ((tid >> 3) & 3) * 4 + (tid & 1) * 2;
  constexpr bool PSTORE = MoeMegaCfg::kperm && !MoeMegaCfg::kperm_at_loads;
  const uint4 nwv = MoeMegaCfg::final_w_smem ? __ldg(reinterpret_cast<const uint4*>(p.normw) + tid) : uint4{};
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    using DT = std::conditional_t<PSTORE, uint32_t, uint4>;
    DT* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        if constexpr (MoeMegaCfg::gather_ballot)
          j = 31 - __clz(__ballot_sync(0xffffffffu, jr <= q));
        else
          while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          if constexpr (PSTORE) {
            d[k] = reinterpret_cast<DT*>(reinterpret_cast<uint32_t*>(p.xA + (size_t)S.jrow[j] * HIDDEN_SIZE) +
                                         (((tid >> 5) * ntt + (r >> 3)) * 32) * 32 + (r & 7) * 4);
          } else {
            d[k] = reinterpret_cast<DT*>(reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HIDDEN_SIZE) +
                                         ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7)));
          }
          if constexpr (MoeMegaCfg::kperm && MoeMegaCfg::kperm_at_loads) {
            const uint32_t* xr = reinterpret_cast<const uint32_t*>(
                p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HIDDEN_SIZE + (tid >> 5) * 256 + kpb);
            v[k] = make_uint4(__ldg(xr), __ldg(xr + 32), __ldg(xr + 64), __ldg(xr + 96));
          } else {
            v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HIDDEN_SIZE) + tid);
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      if constexpr (PSTORE) {
        if (d[k]) {
          const uint32_t w4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const int kl = kperm_pos((tid & 31) * 8 + 2 * w);
            reinterpret_cast<uint32_t*>(d[k])[(kl >> 3) * 32 + ((kl & 7) >> 1)] = w4[w];
          }
        }
      } else {
        if (d[k]) *reinterpret_cast<uint4*>(d[k]) = v[k];
      }
    }
  }
  CTA_SYNC();
  if constexpr (MoeMegaCfg::final_w_smem) {
    unsigned short* t16 = reinterpret_cast<unsigned short*>(finsm_tab()) + (tid >> 1) * 16 + (tid & 1);
    const uint32_t nw[4] = {nwv.x, nwv.y, nwv.z, nwv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      t16[4 * i] = (unsigned short)(nw[i] & 0xFFFFu);
      t16[4 * i + 2] = (unsigned short)(nw[i] >> 16);
    }
  }
  if constexpr (MoeMegaCfg::gather_ballot) {
    if (tid < 32 && lane < nj) {
      const int lo = max(q0, jr), hi = min(q1, S.jrow[lane + 1]);
      if (lo < hi)
        asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_XREADY(p) + lane), "r"(hi - lo) : "memory");
    }
  } else {
    if (tid == 0) {
      int jj = 0;
      for (int q = q0; q < q1;) {
        while (S.jrow[jj + 1] <= q) ++jj;
        const int e = min(q1, S.jrow[jj + 1]);
        asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_XREADY(p) + jj), "r"(e - q) : "memory");
        q = e;
      }
    }
  }
}
__device__ __forceinline__ int* gtok_rel() {
  return reinterpret_cast<int*>(&reinterpret_cast<MoeMegaSharedStorage*>(smem_raw)->wc[0][0]) + 128;
}
__device__ __forceinline__ void wgs_gather_tok(__nv_bfloat16* xA, int* xready, int M) {
  MoeMegaSharedStorage& S = *reinterpret_cast<MoeMegaSharedStorage*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, nj = S.njF + S.njS, G = gridDim.x;
  const unsigned char* stg = smem_raw + ((sizeof(MoeMegaSharedStorage) + 127) / 128) * 128 + gtok_stage_off();
  const int kw = (tid >> 5) * 128 + ((tid >> 1) & 3) * 8 + ((tid >> 3) & 3) * 2 + (tid & 1);
  asm volatile("bar.sync " MOE_STR(MOE_BAR_GTOK) ", %0;\n" ::"n"(NT + 32) : "memory");
  mbar_wait(S.bars + WGS_GTOKB, 0u);
  int jrec = -1, jinc = 0;
  int qk = -1;
  if (lane < 24) {
    const int t = (int)blockIdx.x + (lane >> 3) * G;
    if (t < M) qk = S.pos[t * 8 + (lane & 7)];
  }
#pragma unroll 1
  for (unsigned vm = __ballot_sync(0xffffffffu, qk >= 0); vm; vm &= vm - 1) {
    const int k = __ffs(vm) - 1, q = __shfl_sync(0xffffffffu, qk, k);
    int js = 0, jc = 0, jr = 0, j = 0;
#pragma unroll 1
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int jj = j0 + lane;
      const int a = jj < nj ? S.jS[jj] : 0x7fffffff, c = jj < nj ? S.jC[jj] : 0, w = jj < nj ? S.jrow[jj] : 0;
      const unsigned bm = __ballot_sync(0xffffffffu, a <= q && q < a + c);
      if (bm) {
        const int l = __ffs(bm) - 1;
        j = j0 + l;
        js = __shfl_sync(0xffffffffu, a, l);
        jc = __shfl_sync(0xffffffffu, c, l);
        jr = __shfl_sync(0xffffffffu, w, l);
        break;
      }
    }
    const int r = q - js, ntt = (jc + 7) >> 3;
    uint4* d = reinterpret_cast<uint4*>(xA + (size_t)jr * HIDDEN_SIZE) +
               ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
    const uint32_t* rw = reinterpret_cast<const uint32_t*>(stg + (k >> 3) * X_ROW_BYTES) + kw;
    *d = make_uint4(rw[0], rw[32], rw[64], rw[96]);
    if (tid == k) {
      jrec = j;
      jinc = r == 0 ? 1 + ntt * 8 - jc : 1;
    }
  }
  if (tid < 24) gtok_rel()[tid] = jrec >= 0 ? (jrec | (jinc << 8)) : -1;
  asm volatile("bar.arrive " MOE_STR(MOE_BAR_GTOK_REL) ", %0;\n" ::"n"(NT + 32) : "memory");
  {
    unsigned short* t16 = reinterpret_cast<unsigned short*>(finsm_tab()) + (tid >> 1) * 16 + (tid & 1);
    const uint4 nwv = *reinterpret_cast<const uint4*>(stg + 3 * X_ROW_BYTES + tid * 16);
    const uint32_t nw[4] = {nwv.x, nwv.y, nwv.z, nwv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      t16[4 * i] = (unsigned short)(nw[i] & 0xFFFFu);
      t16[4 * i + 2] = (unsigned short)(nw[i] >> 16);
    }
  }
}
struct DeferredEpilogue {
  int kind, u, slot, nst;
};
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const MoeMegaSharedStorage& S, int j, int r16, int nt,
                                             const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = S.gsc[0][e];
    if constexpr (MoeMegaCfg::xb_pair_stores) {
      const int kp = kperm_pos(col & 254), odd = g & 1;
      float v[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float gt = bf16r(d4[h] * gsc), up = bf16r(d4[2 + h] * gsc);
        v[h] = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      }
      const float o = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
      const int tk = nt * 8 + 2 * t + odd;
      if (tk < cnt) {
        const __nv_bfloat162 pr = odd ? __floats2bfloat162_rn(o, v[1]) : __floats2bfloat162_rn(v[0], o);
        st_keep_f32(
            reinterpret_cast<float*>(p.xB + (size_t)S.jrow[j] * HIDDEN_SIZE + (kp & 7) +
                                     (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + (kp >> 3)) * 64 + (tk & 7) * 8)),
            __uint_as_float(*reinterpret_cast<const uint32_t*>(&pr)));
      }
    } else {
      const int kl = kperm_pos(col & 255);
      __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HIDDEN_SIZE + (kl & 7);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = nt * 8 + 2 * t + h;
        if (tk < cnt) {
          const float gt = bf16r(d4[h] * gsc), up = bf16r(d4[2 + h] * gsc);
          const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
          st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + (kl >> 3)) * 64 + (tk & 7) * 8),
                       __float2bfloat16(probe_q(v)));
        }
      }
    }
  } else if constexpr (MoeMegaCfg::y_pairs) {
    const int tok0 = nt * 8 + 2 * t;
    const float gsc = S.gsc[1][e];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        const __nv_bfloat162 v = __floats2bfloat162_rn(d4[h] * gsc, d4[2 + h] * gsc);
        st_keep_f32(reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(p.ybuf) +
                                             (size_t)(jst + tk) * HIDDEN_SIZE + r16 * 16 + 2 * g),
                    __uint_as_float(*reinterpret_cast<const uint32_t*>(&v)));
      }
    }
  } else if constexpr (MoeMegaCfg::epilogue_ss) {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = S.gsc[1][e];
    const float w0 = 1.f + __bfloat162float(__ldg(p.normw + n0)), w1 = 1.f + __bfloat162float(__ldg(p.normw + n0 + 8));
    float sq[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      const float va = bf16r(d4[h] * gsc) * w0, vb = bf16r(d4[2 + h] * gsc) * w1;
      sq[h] = va * va + vb * vb;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HIDDEN_SIZE + n0), va);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HIDDEN_SIZE + n0 + 8), vb);
      }
    }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      sq[0] += __shfl_xor_sync(0xffffffffu, sq[0], o);
      sq[1] += __shfl_xor_sync(0xffffffffu, sq[1], o);
    }
    if (g == 0) {
      float* ssb = ss_cur() + jst + tok0;
      if (tok0 < cnt) asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(ssb), "f"(sq[0]) : "memory");
      if (tok0 + 1 < cnt) asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(ssb + 1), "f"(sq[1]) : "memory");
    }
  }
}
__device__ __forceinline__ float* finss_slots(const Params& p) {
  return p.ybuf + (size_t)MAX_ROUTED_ROWS * HIDDEN_SIZE / 2;
}
struct EpilogueParams {
  __nv_bfloat16* base;
  float gsc;
  int cnt, tk0;
  uint32_t wpk;
};
template <bool PB>
__device__ __forceinline__ EpilogueParams wgs_epi_ctx(const Params& p, const MoeMegaSharedStorage& S, int j, int r16) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, cnt = S.jC[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3, kp = kperm_pos(col & 254), tk0 = 2 * t + (g & 1);
    return EpilogueParams{p.xB + (size_t)S.jrow[j] * HIDDEN_SIZE + (kp & 7) +
                              (size_t)((((col >> 8) * ntt) * 32 + (kp >> 3)) * 64 + tk0 * 8),
                          S.gsc[0][e], cnt, tk0, 0u};
  }
  const uint32_t wpk = finsm_tab()[r16 * 8 + g];
  return EpilogueParams{
      reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)(S.jS[j] + 2 * t) * HIDDEN_SIZE + r16 * 16 + 2 * g,
      S.gsc[1][e], cnt, 2 * t, wpk};
}
__device__ __forceinline__ float ex2_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
template <bool PB>
__device__ __forceinline__ void wgs_epi_fast(const Params& p, const EpilogueParams& c, int nt, const float* d4) {
  if (!PB) {
    const int odd = (threadIdx.x >> 2) & 1;
    float v[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float gt = bf16r(d4[h] * c.gsc), up = bf16r(d4[2 + h] * c.gsc);
      v[h] = SILU_DIV(gt, 1.f + ex2_ftz(gt * -1.4426950408889634f)) * up;
    }
    const float o = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    if (nt * 8 + c.tk0 < c.cnt) {
      const __nv_bfloat162 pr = odd ? __floats2bfloat162_rn(o, v[1]) : __floats2bfloat162_rn(v[0], o);
      st_keep_f32(reinterpret_cast<float*>(c.base + nt * 2048),
                  __uint_as_float(*reinterpret_cast<const uint32_t*>(&pr)));
    }
  } else {
    const float w0 = 1.f + __uint_as_float(c.wpk << 16), w1 = 1.f + __uint_as_float(c.wpk & 0xFFFF0000u);
    float sq[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_bfloat162 v = __floats2bfloat162_rn(d4[h] * c.gsc, d4[2 + h] * c.gsc);
      if (nt * 8 + c.tk0 + h < c.cnt)
        st_keep_f32(reinterpret_cast<float*>(c.base + (size_t)(nt * 8 + h) * HIDDEN_SIZE),
                    __uint_as_float(*reinterpret_cast<const uint32_t*>(&v)));
      const float va = __low2float(v) * w0, vb = __high2float(v) * w1;
      sq[h] = va * va + vb * vb;
    }
    const int odd = (threadIdx.x >> 2) & 1;
    float s = odd ? sq[1] : sq[0];
    s += __shfl_xor_sync(0xffffffffu, odd ? sq[0] : sq[1], 4);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    if ((threadIdx.x & 24) == 0 && nt * 8 + c.tk0 + odd < c.cnt)
      st_keep_f32(finss_slots(p) +
                      ((reinterpret_cast<const char*>(c.base) - reinterpret_cast<const char*>(p.ybuf)) >> 5) +
                      odd * 256 + nt * 2048,
                  s);
  }
}
constexpr int WGS_RELB = MOE_BAR_RELEASE, WGS_RELF = MOE_FXWU ? 24 : 21;
__device__ __forceinline__ void wgs_relw_unit(const Params& p, MoeMegaSharedStorage& S, int u) {
  asm volatile("bar.sync %0, %1;\n" ::"n"(WGS_RELB), "n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) {
    mbar_arrive(smem_u32(S.bars + WGS_RELF));
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_DONEAS(p) + (u >> 5) * 16 + ((u & 31) >> 1)),
                 "r"(4)
                 : "memory");
  }
}
__device__ __forceinline__ void wgs_relw(const Params& p, MoeMegaSharedStorage& S) {
#pragma unroll 1
  for (int u = (S.wgr[0] + 15) >> 4, ue = S.wgr[1] >> 4; u < ue; ++u) wgs_relw_unit(p, S, u);
}
constexpr int WGS_FXB = BX_E + WGS_NX;
static_assert(WGS_FXB + 12 <= 24, "MOE_FXW barriers");
constexpr int WGS_FXRB = 2;
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, MoeMegaSharedStorage& S, DeferredEpilogue& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  if constexpr (MoeMegaCfg::warm_releases || MoeMegaCfg::fixup_releases) {
    if (pd.kind == 1) {
      const int k = pd.u - ((S.wgr[0] + 15) >> 4);
      if (k > 0) mbar_wait(S.bars + WGS_RELF, (uint32_t)(k - 1) & 1u);
      asm volatile("bar.arrive %0, %1;\n" ::"n"(WGS_RELB), "n"(NT + 32) : "memory");
      pd.kind = 0;
      return;
    }
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(MOE_BAR_WG0 + wg) : "memory");
#if MOE_FLSLIM
  static_assert(!PB || ((WGS_DESIGNATED_FIN >> 1) & 1), "MOE_FLSLIM: phase B's stage-0 share finishes in wgs_seg");
  if (PB) {
    if (wt == 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_cnt(p, PB) + pd.slot * 4 + wg), "r"(pd.nst)
                   : "memory");
    pd.kind = 0;
    return;
  }
  if (pd.kind == 2) {
#else
  if (pd.kind == 1) {
    if (wt == 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_DONEAS(p) + j * 16 + (ub >> 1)), "r"(1)
                   : "memory");
    pd.kind = 0;
    return;
  }
#endif
    int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
    constexpr bool DF = (WGS_DESIGNATED_FIN >> (PB ? 1 : 0)) & 1;
    if constexpr (DF) {
      if (pd.kind == 2) {
        if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
        pd.kind = 0;
        return;
      }
      if (wt == 0) {
        while (ld_acquire_gpu(fc) < 16 - pd.nst) __nanosleep(32);
      }
      asm volatile("bar.sync %0, 128;\n" ::"r"(MOE_BAR_WG0 + wg) : "memory");
      pd.kind = 0;
    } else {
      if (wt == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
        S.wglast[wg] = old + pd.nst == 16;
      }
      asm volatile("bar.sync %0, 128;\n" ::"r"(MOE_BAR_WG0 + wg) : "memory");
      const bool last = S.wglast[wg];
      pd.kind = 0;
      if (!last) return;
    }
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
    const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
    const EpilogueParams ec = MoeMegaCfg::epilogue_once ? wgs_epi_ctx<PB>(p, S, j, r16) : EpilogueParams{};
    for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
      float4 v[2];
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#if MOE_FLSLIM
#pragma unroll 1
      for (int k = 0; k < 2 && nt0 + k < ntt; ++k) {
        const float4 vk = k ? v[1] : v[0];
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {vk.x, vk.y, vk.z, vk.w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
#else
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        if constexpr (MoeMegaCfg::epilogue_once)
          wgs_epi_fast<PB>(p, ec, nt0 + k, d4);
        else
          wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
#endif
    }
    if (wt == 0) *fc = 0;
#if MOE_FLSLIM
    asm volatile("bar.sync %0, 128;\n" ::"r"(MOE_BAR_WG0 + wg) : "memory");
  }
  if (wt == 0)
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_DONEAS(p) + j * 16 + (ub >> 1)), "r"(1)
                 : "memory");
  pd.kind = 0;
#else
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(MOE_BAR_WG0 + wg) : "memory");
    if (wt == 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_DONEAS(p) + j * 16 + (ub >> 1)), "r"(1)
                   : "memory");
  }
#endif
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring, int u, int s0,
                                        int s1, int slot, int& seq, DeferredEpilogue& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
  const uint32_t sczb = 0x62006200u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  constexpr int GS = WGS_GROUP_STEPS;
  uint32_t af[2][GS][4];
  const uint64_t xd0 = wgmma_desc_noswizzle(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first, int st) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    const uint64_t xd = MoeMegaCfg::stage_bookkeeping ? (uint64_t)(uint32_t)xs * (uint32_t)(WGS_XS >> 4) + xd0
                                                      : xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    uint32_t sgp4[4];
    auto raw_pairs = [&](const uint2 sc) {
#pragma unroll
      for (int js = 0; js < 4; ++js) {
        const uint32_t sb = (uint32_t)(js & 1) * 2u;
        sgp4[js] = __byte_perm(js < 2 ? sc.x : sc.y, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
      }
    };
    if constexpr (MoeMegaCfg::scale_codes5) {
      const uint32_t ow = *reinterpret_cast<const uint32_t*>(pc + WGS_PIECE_CODES + (wp * 32 + lane) * 4);
      const uint32_t ob = pc[8704 + wp * 32 + lane];
      constexpr uint32_t OM = 0x01F001F0u;
      sgp4[0] = (ow & OM) | sczb;
      sgp4[1] = (__funnelshift_r(ow, ow, 5) & OM) | sczb;
      sgp4[2] = (__funnelshift_l(ow, ow, 6) & OM) | sczb;
      sgp4[3] = ((ob * 0x10010u) & 0x00F000F0u) | ((ow * 32u) & 0x01000100u) | sczb;
      const bool esc = sgp4[0] >= 0x63F00000u;
      if (__any_sync(0xffffffffu, esc)) {
#pragma unroll 1
        for (uint32_t once = 0; once <= p.zero; ++once)
          if (esc)
            raw_pairs(__ldg(reinterpret_cast<const uint2*>(
                (PB ? p.wBn : p.wAn) +
                ((size_t)(((S.jE[u >> UBL] << UBL) + (u & ((1 << UBL) - 1))) * 16 + st)) * UNIT_BYTES +
                wg * WGS_PIECE_RAW + WGS_PIECE_CODES + (wp * 32 + lane) * 8)));
      }
    } else {
      raw_pairs(*reinterpret_cast<const uint2*>(pc + WGS_PIECE_CODES + (wp * 32 + lane) * 8));
    }
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if constexpr (MoeMegaCfg::no_proxy_fence) {
        __syncwarp();
        if (lane == 0)
          asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(S.bars + BW_E + ws)), "r"(cwg.w)
                       : "memory");
      } else {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(S.bars + BW_E + ws));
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
          const uint32_t sgp = sgp4[js];
          af[ci & 1][jj][0] = mul_bf16x2_lo(r0, sgp);
          af[ci & 1][jj][1] = mul_bf16x2_hi(r1, sgp);
          af[ci & 1][jj][2] = mul_bf16x2_lo(r2, sgp);
          af[ci & 1][jj][3] = mul_bf16x2_hi(r3, sgp);
        }
        wgmma_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WgmmaRs<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WgmmaRs<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                              xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wgmma_commit();
        wgmma_wait<1>();
        if (ci == 0) {
          if (!FIRST && lane == 0) mbar_arrive(smem_u32(S.bars + BX_E + xs));
        }
        if (FIRST && ci == WGS_DEFER_GROUP && pd.kind) wgs_flush<PB>(p, S, pd);
        if (PB && FIRST && ci == WGS_DEFER_GROUP && slot >= 0 && s0 == 0 && wt == 0)
          S.wglast[wg] = ld_acquire_gpu(wgs_cnt(p, PB) + slot * 4 + wg) >= 16 - (s1 - s0);
      }
    }
    ++seq;
  };
  if constexpr (MoeMegaCfg::stage_bookkeeping) {
    const int seq_end = seq + (s1 - s0);
    stage(std::true_type{}, s0);
#pragma unroll 1
    while (seq < seq_end) stage(std::false_type{}, s1 - (seq_end - seq));
  } else {
    stage(std::true_type{}, s0);
#pragma unroll 1
    for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{}, st);
  }
  wgmma_wait<0>();
  if (lane == 0) mbar_arrive(smem_u32(S.bars + BX_E + seq % WGS_NX));
  if (PB && ((WGS_DESIGNATED_FIN >> 1) & 1) && slot >= 0 && s0 == 0) {
    int* fc = wgs_cnt(p, PB) + slot * 4 + wg;
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
    float4 v[NTT];
    if (NTT <= WGS_BPRE_NT) {
      wgs_wait(S.bars + BW_F + seq % WGS_NS, (uint32_t)(seq / WGS_NS) & 1u, 0);
      const unsigned char* pv = ring + (seq % WGS_NS) * UNIT_BYTES + wg * NTT * WGS_PART_TILE + wt * 16;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) v[nt] = *reinterpret_cast<const float4*>(pv + nt * WGS_PART_TILE);
    } else {
      asm volatile("bar.sync %0, 128;\n" ::"r"(MOE_BAR_WG0 + wg) : "memory");
      if (!S.wglast[wg]) {
        if (wt == 0) {
          while (ld_acquire_gpu(fc) < 16 - (s1 - s0)) __nanosleep(32);
        }
        asm volatile("bar.sync %0, 128;\n" ::"r"(MOE_BAR_WG0 + wg) : "memory");
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) v[nt] = __ldcg(reinterpret_cast<const float4*>(fb + nt * 512));
    }
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
      *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
      d[nt][0] += v[nt].x;
      d[nt][1] += v[nt].y;
      d[nt][2] += v[nt].z;
      d[nt][3] += v[nt].w;
    }
    if (wt == 0) *fc = 0;
  } else if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3])
                   : "memory");
    pd = DeferredEpilogue{(((WGS_DESIGNATED_FIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot,
                          s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
  if constexpr (MoeMegaCfg::epilogue_once) {
    const EpilogueParams ec = wgs_epi_ctx<PB>(p, S, j, r16);
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_fast<PB>(p, ec, nt, d[nt]);
  } else {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  }
  if (!PB) pd = DeferredEpilogue{1, u, -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, MoeMegaSharedStorage& S, unsigned char* ring, int g0, int g1,
                                          int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  DeferredEpilogue pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      if constexpr (MoeMegaCfg::a_unit_order) {
        if (!wgs_next(PB, S.wgr[2 * PB], S.wgr[2 * PB + 1], gs, ge)) break;
      } else {
        const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
        if (ge == a1 && sp > a0) {
          gs = a0;
          ge = sp;
        } else
          break;
      }
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1:
        wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 2:
        wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 3:
        wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 4:
        wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 5:
        wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 6:
        wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 7:
        wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      default:
        wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
#if MOE_NOGBAR
  if (PB) {
    const int lane = threadIdx.x & 31, warp = WARP_IDX(threadIdx.x), u = ((S.wgr[2] + 15) >> 4) + lane;
    asm volatile("bar.sync %0, 128;\n" ::"r"(MOE_BAR_WG0 + (warp >> 2)) : "memory");
    if ((warp & 3) == 0 && u * 16 < S.wgr[3])
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(flags_cur() + FLAG_DONEB + S.jE[u >> 4]), "r"(1)
                   : "memory");
  }
#endif
}
__device__ __forceinline__ void wgs_prefix(MoeMegaSharedStorage& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc;
    S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc;
  S.wcpB[nj] = (int)accB;
  S.wtot = acc;
  S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const MoeMegaSharedStorage& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if ((uint32_t)pre[mid] <= x)
      lo = mid;
    else
      hi = mid;
  }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const MoeMegaSharedStorage& S, int nj, int pb, int c, int G, int& g0,
                                          int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, MoeMegaSharedStorage& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __forceinline__ int wgs_cta_of(const MoeMegaSharedStorage& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] +
                      (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  int c =
      MoeMegaCfg::compact_start ? (int)((xe - 1) * (uint32_t)G / tot) : (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, MoeMegaSharedStorage& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
  if constexpr (MoeMegaCfg::skinny_only) {
    if (nF > 0) __trap();
  } else if (nF > 0) {
    if (BIG)
      fat_stream<PB, true>(p, S, xbuf, nF, ubs);
    else
      fat_stream_ni<PB>(p, S, xbuf, nF, ubs);
  }
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);
#if MOE_JSB
  (void)nSs;
  v0 = 0;
  v1 = S.wsr[PB ? 1 : 0];
#elif MOE_CSPLIT
  (void)nSs;
  v0 = S.wsr[PB ? 2 : 0];
  v1 = S.wsr[PB ? 3 : 1];
#else
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
#endif
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = MOE_PREFETCH_B_FAT || njF == 0;
    }
  }
#if MOE_HELPER_WARP
  (void)cpf;
  (void)cBn;
  if constexpr (MoeMegaCfg::two_groups) {
    (void)v0;
    (void)v1;
    const int s0 = PB ? 4 : 0;
    skinny_ring_ws<PB>(p, S, S.wsr[s0], S.wsr[s0 + 1], reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                       S.wsr[s0 + 2], S.wsr[s0 + 3]);
  } else {
    skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
  }
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq, cpf, cB0, cBn, nS, nSs);
#endif
}

#if MOE_SSDET
__device__ __forceinline__ void ssd_sum(const Params& p, float* ssd, const int* q, float* ssv) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int qw = -1;
#pragma unroll
  for (int s = 0; s < 8; ++s)
    if (s == w) qw = q[s];
  if (qw >= 0) {
    const float4* src = reinterpret_cast<const float4*>(ssd_part(p) + (size_t)qw * RB_B) + lane * 2;
    const float4 a = __ldcg(src), b = __ldcg(src + 1);
    float t = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
#pragma unroll
    for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) ssd[w] = t;
  }
  CTA_SYNC();
#pragma unroll
  for (int s = 0; s < 8; ++s) ssv[s] = q[s] >= 0 ? ssd[s] : 0.f;
}
#endif

__device__ __forceinline__ float* ss_cur() {
#if MOE_WGMMA
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n"
               : "=l"(v)
               : "r"(smem_u32(&reinterpret_cast<const MoeMegaSharedStorage*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const MoeMegaSharedStorage*>(MOE_SMEM)->ssp;
#endif
}
#if MOE_WARMEND
static_assert(MOE_PRMT_SCALES,
              "EW: S.lut (unused with the PRMT scale decode) holds the dry walk's reduction and CombineParams");
__device__ __forceinline__ void ybp_row8(const unsigned char* blk, int h, const float* w1p, float (&v)[8],
                                         bool gmem = false) {
  uint4 a, b;
  if (gmem) {
    a = __ldcg(reinterpret_cast<const uint4*>(blk));
    b = __ldcg(reinterpret_cast<const uint4*>(blk) + 1);
  } else {
    a = reinterpret_cast<const uint4*>(blk)[0];
    b = reinterpret_cast<const uint4*>(blk)[1];
  }
  const uint32_t wd[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int g = 0; g < 8; ++g) v[g] = __uint_as_float(h ? (wd[g] & 0xFFFF0000u) : (wd[g] << 16)) * w1p[g];
}
constexpr int FINR_GEN = 256, FINR_DONEB = FINR_GEN + 8, FINR_COPY = 128;
static_assert(JMAX <= 120 && FINR_DONEB + FINR_COPY + JMAX <= 512, "MOE_FINR: doneB in p.doneA[256, 512)");
__device__ __noinline__ void wgs_end(int tid, bool dry) {
  MoeMegaSharedStorage& S = *reinterpret_cast<MoeMegaSharedStorage*>(smem_raw);
  const CombineParams& ea = *reinterpret_cast<const CombineParams*>(S.lut + COMBINE_PARAMS_WORD);
  float* red = reinterpret_cast<float*>(smem_raw + ((sizeof(MoeMegaSharedStorage) + 127) / 128) * 128);
  const uint32_t bid = dry ? (uint32_t)MOE_BAR_DRY : (uint32_t)MOE_BAR_CTA, bcnt = dry ? 32u : (uint32_t)NT;
#define ESYNC() asm volatile("bar.sync %0, %1;\n" ::"r"(bid), "r"(bcnt) : "memory")
  if (dry) red = reinterpret_cast<float*>(S.lut);
  const uint4 nwr = __ldg(reinterpret_cast<const uint4*>(ea.normw) + tid);
  ESYNC();
  asm volatile("bar.sync %0, %1;\n" ::"r"(dry ? (uint32_t)MOE_BAR_DRY : (uint32_t)MOE_BAR_END),
               "r"(dry ? 32u : (uint32_t)(NT + 32))
               : "memory");
  const int vgen = dry ? 0 : reinterpret_cast<const int*>(&S.wc[0][0])[120];
  int* const doneB = ea.doneA + FINR_DONEB + (vgen & 1) * FINR_COPY;
  if (!dry && tid < 32) {
#pragma unroll 1
    for (int u = ((S.wgr[2] + 15) >> 4) + tid; u * 16 < S.wgr[3]; u += 32)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(doneB + (u >> 4)), "r"(1) : "memory");
    if (tid == 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(ea.ctr + 4 + (S.gen & 1)), "r"(1) : "memory");
  }
  {
    static_assert(HIDDEN_SIZE == NT * 8, "8 columns per thread");
    constexpr int ECAP = 12;
    static_assert((size_t)ECAP * 8192 + (NW * 24 + 24) * 4 <= (size_t)WGS_NS * UNIT_BYTES + (size_t)WGS_NX * WGS_XS,
                  "final pass slices in the ring");
    const int* tab =
        reinterpret_cast<const int*>(&S.wc[0][0]);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    const int T = dry ? 1 : tab[52], E = dry ? 8 : tab[48 + T];
    unsigned char* ring = smem_raw + ((sizeof(MoeMegaSharedStorage) + 127) / 128) * 128;
    unsigned char* cb = dry ? reinterpret_cast<unsigned char*>(S.lut) : ring;
    const int cst = dry ? 0 : 8192, cto = dry ? (tid & 3) * 16 : tid * 16, cbk = cto & ~31;
    float w1p[8];
    {
      const uint32_t nw[4] = {nwr.x, nwr.y, nwr.z, nwr.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w1p[2 * i] = 1.f + __uint_as_float(nw[i] << 16);
        w1p[2 * i + 1] = 1.f + __uint_as_float(nw[i] & 0xFFFF0000u);
      }
    }
    float* red = dry ? reinterpret_cast<float*>(S.lut) + 32 : reinterpret_cast<float*>(ring + (size_t)ECAP * 8192);
#pragma unroll 1
    for (int e = warp; e < E; e += NW) {
      if (!dry && lane == 0) {
        const int* db = doneB + tab[56 + e];
        while (ld_acquire_gpu(db) < 16) __nanosleep(32);
      }
      __syncwarp();
      if (E <= ECAP) {
        const unsigned char* src = reinterpret_cast<const unsigned char*>(
            reinterpret_cast<const __nv_bfloat16*>(ea.ybuf) + (size_t)(dry ? 0 : tab[e]) * HIDDEN_SIZE);
#pragma unroll
        for (int k = 0; k < NT / 32; ++k) {
          const int ck = lane + 32 * k;
          const uint32_t dst = smem_u32(cb + (size_t)e * cst + (dry ? (ck & 3) * 16 : ck * 16));
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src + ck * 16) : "memory");
        }
      }
      const float4* src = reinterpret_cast<const float4*>(ea.ybuf + (size_t)MAX_ROUTED_ROWS * HIDDEN_SIZE / 2 +
                                                          (size_t)(dry ? 0 : tab[e]) * 256) +
                          lane * 2;
      const float4 a = __ldcg(src), b = __ldcg(src + 1);
      float t = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
      if (lane == 0) red[e] = (dry ? 0.f : __int_as_float(tab[24 + e])) * rsqrtf(t * (1.f / HIDDEN_SIZE) + 1e-8f);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    ESYNC();
#pragma unroll 1
    for (int h = 0; h < 3; ++h) {
      if (h < T) {
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
        const int e0 = dry ? 0 : tab[48 + h], e1 = dry ? 8 : tab[48 + h + 1];
#pragma unroll 1
        for (int e = e0; e < e1; ++e) {
          const float r = red[e];
          float v[8];
          const unsigned char* yrow = reinterpret_cast<const unsigned char*>(
              reinterpret_cast<const __nv_bfloat16*>(ea.ybuf) + (size_t)tab[e] * HIDDEN_SIZE);
          ybp_row8((E <= ECAP ? cb + (size_t)e * cst : yrow) + cbk, tid & 1, w1p, v, E > ECAP);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] += r * v[i];
        }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&v);
        }
        __nv_bfloat16* orow = dry ? ea.inter : ea.out + (size_t)(blockIdx.x + h * gridDim.x) * HIDDEN_SIZE;
        *reinterpret_cast<uint4*>(orow + tid * 8) = o;
      }
    }
    if (!dry && (int)blockIdx.x * NT < JMAX * 16) {
      if (tid == 0) {
        const int* bc = ea.ctr + 4 + (S.gen & 1);
        while (ld_acquire_gpu(bc) < (int)gridDim.x) __nanosleep(64);
        if (blockIdx.x == 0) {
          atomicAdd(ea.ctr + 3, 1);
          atomicAdd(ea.doneA + FINR_GEN, 1);
        }
      }
      ESYNC();
      const int G = gridDim.x, i0 = (int)blockIdx.x * NT + tid;
      if (i0 < 2) ea.ctr[i0] = 0;
      if (i0 < JMAX) ea.doneA[FINR_DONEB + ((vgen + 1) & 1) * FINR_COPY + i0] = 0;
#pragma unroll 1
      for (int i = i0; i < JMAX; i += G * NT) ea.xready[i] = 0;
#pragma unroll 1
      for (int i = i0; i < JMAX * 16; i += G * NT) ea.doneAs[i] = 0;
    }
  }
#undef ESYNC
}
#endif

#if MOE_ENTRY
__device__ __forceinline__ void entry_wait(const int* ready, int want) {
  if ((threadIdx.x & 31) == 0)
    while ((int)((unsigned)ld_acquire_gpu(ready) - (unsigned)want) < 0) __nanosleep(32);
  __syncwarp();
}

template <bool BIG, bool READY>
__device__ __forceinline__ void moe_main(Params p, const int* ready, int want) {
#else
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
#endif
  MoeMegaSharedStorage& S = *reinterpret_cast<MoeMegaSharedStorage*>(MOE_SMEM);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(MOE_SMEM + ((sizeof(MoeMegaSharedStorage) + 127) / 128) * 128);
  const int tid = threadIdx.x;
#if MOE_ENTRY
  if constexpr (READY)
    entry_wait(ready, want);
  else
#endif
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if MOE_HELPER_WARP
  if constexpr (MoeMegaCfg::strided_producer) {
    if (tid >= NT + 32) {
      jsb_stager(p, S, reinterpret_cast<unsigned char*>(xbuf));
      return;
    }
  }
  if constexpr (MoeMegaCfg::two_groups) {
    if (tid >= NT + 64) {
      g2_stager(p, S, reinterpret_cast<unsigned char*>(xbuf));
      return;
    }
  }
  if constexpr (MoeMegaCfg::refill_warp) {
    if (tid >= NT + 32) {
      ws_refill(p, S, reinterpret_cast<unsigned char*>(xbuf));
      return;
    }
  }
  if (tid >= NT) {
    ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if MOE_WGMMA
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
#if MOE_WARMEND
    else if (tid < NT + 64)
      wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else {
      asm volatile("barrier.sync " MOE_STR(MOE_BAR_ROUTED) ", %0;\n" ::"n"(WGS_B7) : "memory");
      asm volatile("barrier.arrive " MOE_STR(MOE_BAR_JOIN) ", %0;\n" ::"n"(NTL) : "memory");
      asm volatile("bar.sync " MOE_STR(MOE_BAR_GTOK_REL) ", %0;\n" ::"n"(NT + 32) : "memory");
      if (const int ln = tid & 31; ln < 24) {
        const int v = gtok_rel()[ln];
        if (v >= 0)
          asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_XREADY(p) + (v & 255)), "r"(v >> 8)
                       : "memory");
      }
      asm volatile("barrier.sync " MOE_STR(MOE_BAR_RANGES) ", %0;\n" ::"n"(WGS_B9) : "memory");
      wgs_relw(p, S);
      mbar_wait(S.bars + WGS_MB_WARM, 0);
      wgs_end(tid & 31, true);
      {
        const int ln = tid & 31;
        const char* nwb = reinterpret_cast<const char*>(p.normw);
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(nwb + ln * 128));
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(nwb + 4096 + ln * 128));
      }
      {
        const int ln = tid & 31, G = gridDim.x, c = blockIdx.x;
        const int T = p.M > c ? (p.M - 1 - c) / G + 1 : 0;
        const int h = ln >> 3, tk = c + h * G;
        const int q = (ln < 24 && h < T) ? (int)S.pos[tk * 8 + (ln & 7)] : -1;
        const unsigned bal = __ballot_sync(0xffffffffu, q >= 0);
        int* tab = reinterpret_cast<int*>(&S.wc[0][0]);
        if (q >= 0) {
          const int rk = __popc(bal & ((1u << ln) - 1u));
          tab[rk] = q;
          tab[24 + rk] = __float_as_int(__ldg(p.topk_w + tk * 8 + (ln & 7)));
          {
            int jb = 0;
            const int nj = S.njF + S.njS;
#pragma unroll 1
            for (int jj = 0; jj < nj; ++jj)
              if (S.jS[jj] <= q && q < S.jS[jj] + S.jC[jj]) jb = jj;
            tab[56 + rk] = jb;
          }
        }
        if (ln < 4) tab[48 + ln] = __popc(bal & ((1u << (8 * ln)) - 1u));
        if (ln == 0) tab[52] = T;
        if (ln == 0) tab[120] = *reinterpret_cast<volatile const int*>(p.doneA + FINR_GEN);
        __syncwarp();
        __threadfence_block();
        asm volatile("bar.arrive " MOE_STR(MOE_BAR_END) ", %0;\n" ::"n"(NT + 32) : "memory");
      }
    }
#else
    else
      wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
#endif
#if MOE_WPDRY
    if (tid != NT) return;
  } else {
#else
    return;
  }
#endif
#endif
#if FAST1_ON
    if (tid >= NT - 32) {
      const int ln = tid & 31;
#if MOE_SPLIT_JOBS
      S.fcnt[ln] = 0;
      __syncwarp();
      for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
        const int i = i0 + ln;
        int e = -1;
        if (i < p.M * 8) {
          e = __ldg(p.topk_ids + i) - p.lo;
          if (e < 0 || e >= p.nloc) e = -1;
        }
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
      }
      __syncwarp();
      int jincl = (S.fcnt[ln] + SKINNY_TOKENS - 1) / SKINNY_TOKENS;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, jincl, d);
        if (ln >= d) jincl += v;
      }
      const int njob = __shfl_sync(0xffffffffu, jincl, 31);
      const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
      const float rG1 = __fdividef(1.f, (float)gridDim.x);
      const int njc =
          MoeMegaCfg::two_groups ? (njob + 1) >> 1 : njob;
      const int v01 = MoeMegaCfg::boundary_cost ? csplit(njc, RB_A_LOG, CSW_A, blockIdx.x, gridDim.x, rG1)
                                                : muldiv_g(nS1, blockIdx.x, gridDim.x, rG1);
      const int v11 = MoeMegaCfg::boundary_cost ? csplit(njc, RB_A_LOG, CSW_A, blockIdx.x + 1, gridDim.x, rG1)
                                                : muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
      const int n1 = min(MOE_PREROUTE_UNITS, v11 - v01);
      int fex[MOE_PREROUTE_UNITS > 0 ? MOE_PREROUTE_UNITS : 1];
#pragma unroll
      for (int i = 0; i < MOE_PREROUTE_UNITS; ++i) {
        const int jj = (v01 + i) >> RB_A_LOG;
        fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
      }
#else
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
#if MOE_SLIM
#pragma unroll 1
#endif
      for (int k = 0; k < MMA_MBARS; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < MOE_PIPELINE_STAGES; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) {
        mbar_init(S.wsrf + k, MOE_HELPER_NO_REFILL ? 1 : NW);
        mbar_init(S.wsre + k, 1);
      }
#if MOE_JSB
      for (int k = 0; k < 2; ++k) {
        mbar_init(S.xful + k, 1);
        mbar_init(S.xemp + k, NW);
      }
      S.jcred = 0;
#endif
#if MOE_G2
      mbar_init(&S.gxful, 32);
      mbar_init(&S.gxemp, NW);
      for (int w = 0; w < NW; ++w) S.gxsw[w] = 0;
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) {
      const int e = ev0 - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    if (ln + 32 < E8) {
      const int e = ev1 - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    for (int i = ln + 64; i < E8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
      if (ln == 0) {
#if MOE_SPLIT_JOBS
        for (int k = 0; k < MMA_MBARS; ++k) mbar_init(S.bars + k, 1);
        for (int k = 0; k < MOE_PIPELINE_STAGES; ++k) mbar_init(S.wse + k, NW);
        for (int k = 0; k < NRB; ++k) {
          mbar_init(S.wsrf + k, MOE_HELPER_NO_REFILL ? 1 : NW);
          mbar_init(S.wsre + k, 1);
        }
#if MOE_G2
        g2_init(S);
#endif
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if MOE_SPLIT_JOBS
        const int v0 = v01, n = n1;
#else
#if MOE_JSB
      const int n = min(MOE_PREROUTE_UNITS,
                        jsb_count(__popc(m) * RB_A, blockIdx.x, gridDim.x, __fdividef(1.f, (float)gridDim.x)));
#elif MOE_G2
      const int nS = ((__popc(m) + 1) >> 1) * RB_A;
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(MOE_PREROUTE_UNITS, v1 - v0);
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(MOE_PREROUTE_UNITS, v1 - v0);
#endif
#endif
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if MOE_SPLIT_JOBS
#pragma unroll
        for (int i = 0; i < MOE_PREROUTE_UNITS; ++i) {
          if (i >= n) break;
          const int v = v0 + i;
          const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
#if MOE_JSB
        const int v = blockIdx.x + i * gridDim.x;
#else
        const int v = v0 + i;
#endif
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
          const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
          unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)),
                       "r"(UNIT_BYTES)
                       : "memory");
          bulk_load_weights(smem_u32(slot), src, UNIT_BYTES, smem_u32(S.bars + i));
        }
        S.preissued = n > 0 ? n : 0;
      }
    }
#endif
    if constexpr (!MoeMegaCfg::gather_by_token) {
      for (int li = blockIdx.x * NT + tid; li < p.M * (HIDDEN_SIZE * 2 / 128); li += gridDim.x * NT)
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
    }
    if constexpr (!MoeMegaCfg::compact_start && !MoeMegaCfg::vb2_compact_start) {
      for (int i = tid; i < (MOE_PRMT_SCALES ? 0 : 256); i += NT) {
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
    }
#if MOE_GENLATE
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
#define LAUNCH_GEN gen
#else
#define LAUNCH_GEN S.gen
#endif
    if (tid == 0) {
#if !FAST1_ON
#if MOE_WGMMA
      for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 2 : k < BX_F ? NW : k < BX_E ? 1 : NW);
      if constexpr (MoeMegaCfg::warm_warp) mbar_init(S.bars + WGS_MB_WARM, 1);
      if constexpr (MoeMegaCfg::warm_releases || MoeMegaCfg::fixup_releases) mbar_init(S.bars + WGS_RELF, 1);
#else
    for (int k = 0; k < MMA_MBARS; ++k) mbar_init(S.bars + k, 1);
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      S.preissued = 0;
#endif
      S.seq = 0;
      S.fseq = 0;
#if MOE_WARMEND
      *reinterpret_cast<CombineParams*>(S.lut + COMBINE_PARAMS_WORD) =
          CombineParams{p.ctr, p.doneA, p.xready, p.doneAs, p.ybuf, p.topk_w, p.normw, p.out, p.inter, p.dbg, p.M};
#endif
      S.preissuedB = 0;
      S.xbuf_ptr = xbuf;
#if MOE_GENWARP
    }
    if (tid == NT - 32) {
#endif
#if !MOE_GENLATE
      const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
      S.gen = gen;
      S.ssp = (gen & 1) ? p.ss1 : p.ss;
#endif
#if MOE_NOGBAR
      S.fl = flag_base(p) + FLAG_COPY0 + (*reinterpret_cast<volatile const int*>(flag_base(p)) & 1) * FLAG_COPY;
#endif
    }
    if constexpr (MoeMegaCfg::dyn_tail) {
      for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
    }
    route(p, S);
#if MOE_GENLATE
    if (tid == 0) {
      S.gen = gen;
      S.ssp = (gen & 1) ? p.ss1 : p.ss;
    }
#endif
#if MOE_WGMMA && !MOE_RTE
    __threadfence_block();
    asm volatile("barrier.arrive " MOE_STR(MOE_BAR_ROUTED) ", %0;\n" ::"n"(WGS_B7) : "memory");
#endif
    {
      float* other = (LAUNCH_GEN & 1) ? p.ss : p.ss1;
      for (int i = blockIdx.x * NT + tid; i < MAX_ROUTED_ROWS; i += gridDim.x * NT) other[i] = 0.f;
      if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((LAUNCH_GEN + 1) & 1)] = 0;

#if MOE_NOGBAR
      int* flo = S.fl == flag_base(p) + FLAG_COPY0 ? S.fl + FLAG_COPY : flag_base(p) + FLAG_COPY0;
      if (blockIdx.x * NT + tid < FLAG_COPY) flo[blockIdx.x * NT + tid] = 0;
#endif
#undef LAUNCH_GEN
    }
#if MOE_HELPER_WARP
    if (tid == 0) {
      const int G = gridDim.x, c = blockIdx.x;
      const float rG = __fdividef(1.f, (float)G);
      if constexpr (MoeMegaCfg::boundary_cost && MoeMegaCfg::two_groups) {
        g2_csplit(S.njS, c, G, rG, S.wsr);
      } else if constexpr (MoeMegaCfg::strided_producer) {
        S.wsr[0] = jsb_count(S.njS * RB_A, c, G, rG);
        S.wsr[1] = jsb_count(S.njS * RB_B, c, G, rG);
      } else if constexpr (MoeMegaCfg::two_groups) {
        const int nA = S.njS * RB_A, nB = S.njS * RB_B;
        const int jE = (S.njS + 1) >> 1;
        const int nAE = jE * RB_A, nBE = jE * RB_B;
        S.wsr[0] = muldiv_g(nAE, c, G, rG);
        S.wsr[1] = muldiv_g(nAE, c + 1, G, rG);
        S.wsr[2] = nAE + muldiv_g(nA, c, G, rG) - S.wsr[0];
        S.wsr[3] = nAE + muldiv_g(nA, c + 1, G, rG) - S.wsr[1];
        S.wsr[4] = muldiv_g(nBE, c, G, rG);
        S.wsr[5] = muldiv_g(nBE, c + 1, G, rG);
        const bool tb = nB - nBE >= 2 * G;
        const int bt0 = tb ? muldiv_g(nA + nB, c, G, rG) - muldiv_g(nA, c, G, rG) : muldiv_g(nB, c, G, rG);
        const int bt1 = tb ? muldiv_g(nA + nB, c + 1, G, rG) - muldiv_g(nA, c + 1, G, rG) : muldiv_g(nB, c + 1, G, rG);
        S.wsr[6] = nBE + bt0 - S.wsr[4];
        S.wsr[7] = nBE + bt1 - S.wsr[5];
      } else {
        const int nA = S.njS * RB_A, nB = S.njS * RB_B;
        S.wsr[0] = muldiv_g(nA, c, G, rG);
        S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
        S.wsr[2] = muldiv_g(nB, c, G, rG);
        S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
      }
    }
    WS_JOIN();
#endif
#if MOE_WGMMA
    if constexpr (!MoeMegaCfg::routing_bases) {
      if (tid < 32) {
        const int nj = S.njF + S.njS;
        int carry = 0;
        for (int j0 = 0; j0 < (MoeMegaCfg::compact_start ? 32 : nj); j0 += 32) {
          const int j = j0 + tid;
          const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
          int incl = v;
#pragma unroll
          for (int d = 1; d < 32; d <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, incl, d);
            if (tid >= d) incl += t;
          }
          if (j < nj) S.jrow[j] = carry + incl - v;
          carry += __shfl_sync(0xffffffffu, incl, 31);
        }
        if (tid == 0) S.jrow[nj] = carry;
      }
      CTA_SYNC();
    }
    if constexpr (MoeMegaCfg::gather_by_token)
      wgs_gather_tok(p.xA, WGS_XREADY(p), p.M);
    else
      wgs_gather(p, S);
    WS_JOIN();
    {
      unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
      int seq = 0;
      wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
      wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    }
#else
  run_phase<false, BIG>(p, S, xbuf);
  run_phase<true, BIG>(p, S, xbuf);
#endif
#if MOE_HELPER_WARP
    WS_JOIN();
#endif
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if MOE_FINAL_PREFETCH && MOE_FINAL_COLS && !MOE_WGMMA
    constexpr int FSEGP = HIDDEN_SIZE / (NT * MoeMegaCfg::final_cols_per_thread);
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
#if MOE_WARMEND
    wgs_end(tid, false);
#else
#if !MOE_NOGBAR
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire_gpu(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
  }
#endif
#if MOE_WPDRY
}
#endif
#if MOE_WGMMA
{
  static_assert(HIDDEN_SIZE == NT * 8, "8 columns per thread");
  float* red = reinterpret_cast<float*>(xbuf);
  const int lane = tid & 31, warp = WARP_IDX(tid);
  (void)red;
  (void)warp;
  constexpr int FSG = HIDDEN_SIZE / (NT * 2);
  static_assert(FSG == 4, "4 items per token (S.fw indexing)");
  for (int it = blockIdx.x; it < p.M * FSG; it += gridDim.x) {
    const int tk = it >> 2, col = (it & 3) * (NT * 2) + (tid & (NT - 1)) * 2;
    int qv[8];
    float sv[8], wv[8];
    float2 yv[8];
    const float* ssb = ss_cur();
    if (tid < 8 || tid == NT) {
      const int e = S.eid[tk * 8 + lane];
      if (e >= 0) {
        while (ld_acquire_gpu(flags_cur() + FLAG_DONEB + e) < 64 && tid < NT) __nanosleep(64);
      }
    }
    if (tid < NT) CTA_SYNC();
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      qv[sl] = S.pos[tk * 8 + sl];
      sv[sl] = 1.f;
      wv[sl] = 0.f;
      yv[sl] = make_float2(0.f, 0.f);
      if (qv[sl] >= 0) {
        sv[sl] = __ldcg(ssb + qv[sl]);
        yv[sl] = __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)qv[sl] * HIDDEN_SIZE + col));
        wv[sl] = it == (int)blockIdx.x ? S.fw[sl] : __ldg(p.topk_w + tk * 8 + sl);
      }
    }
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl)
      if (qv[sl] >= 0) {
        const float r = wv[sl] * rsqrtf(sv[sl] * (1.f / HIDDEN_SIZE) + 1e-8f);
        a0 += r * yv[sl].x;
        a1 += r * yv[sl].y;
      }
    __nv_bfloat162 o = __floats2bfloat162_rn(a0, a1);
    if (tid < NT) *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HIDDEN_SIZE + col) = o;
  }
}
#elif MOE_FINAL_COLS
  constexpr int FSEG = HIDDEN_SIZE / (NT * 4);
  int it0 = blockIdx.x;
  if (hasp) {
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#if MOE_SSDET
#pragma unroll
    for (int s = 0; s < 8; ++s)
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HIDDEN_SIZE + col))
                          : make_float4(0.f, 0.f, 0.f, 0.f);
    ssd_sum(p, S.ssd, qvp, ssv);
#else
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HIDDEN_SIZE + col))
                          : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#endif
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HIDDEN_SIZE) + 1e-8f);
        acc.x += r * yv[s].x;
        acc.y += r * yv[s].y;
        acc.z += r * yv[s].z;
        acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HIDDEN_SIZE + col) = o;
  }
  it0 += gridDim.x;
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#if MOE_SSDET
    int qv[8];
    float ssv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) qv[s] = S.pos[tk * 8 + s];
    CTA_SYNC();
    ssd_sum(p, S.ssd, qv, ssv);
#endif
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
#if MOE_SSDET
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(ssv[s] * (1.f / HIDDEN_SIZE) + 1e-8f);
#else
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HIDDEN_SIZE) + 1e-8f);
#endif
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HIDDEN_SIZE + col));
        acc.x += r * v.x;
        acc.y += r * v.y;
        acc.z += r * v.z;
        acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HIDDEN_SIZE + col) = o;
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
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HIDDEN_SIZE) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HIDDEN_SIZE) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x;
          acc[4 * i + 1] += r * v.y;
          acc[4 * i + 2] += r * v.z;
          acc[4 * i + 3] += r * v.w;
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
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HIDDEN_SIZE + tid * 16);
    dst[0] = o[0];
    dst[1] = o[1];
  }
#endif
#endif
  }
#if MOE_ENTRY

  template <bool BIG>
  __global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
    moe_main<BIG, false>(p, nullptr, 0);
  }

  __device__ __forceinline__ void moe_skinny_entry(const Params& p, const int* ready, int want) {
    moe_main<false, true>(p, ready, want);
  }
#endif

}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static size_t okc_smem_bytes() {
#if MOE_ENTRY
  size_t base = MOE_SOFF + ((sizeof(okc::MoeMegaSharedStorage) + 127) / 128) * 128;
#else
  size_t base = ((sizeof(okc::MoeMegaSharedStorage) + 127) / 128) * 128;
#endif
  if constexpr (okc::MoeMegaCfg::wgmma)
    return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
  size_t xa = (size_t)MOE_PIPELINE_STAGES * okc::UNIT_BYTES;
  if constexpr (okc::MoeMegaCfg::strided_producer) xa += 2 * (size_t)okc::JSB_XS;
  if constexpr (okc::MoeMegaCfg::two_groups) xa += (size_t)okc::G2_XS;
  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)FAT_TOKENS * okc::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}

int64_t okc_configure() {
  const int sm = (int)okc_smem_bytes();
  TORCH_CHECK(
      cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess &&
          cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess,
      "moe: cudaFuncSetAttribute (dynamic shared memory) failed");
  int b0 = 0, b1 = 0;
  TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, okc::moe_fused<false>, okc::NTL, sm) == cudaSuccess &&
                  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, okc::moe_fused<true>, okc::NTL, sm) == cudaSuccess,
              "moe: occupancy query failed");
  return b0 < b1 ? b0 : b1;
}

void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  okc::Params p;
  p.wA = (const uint4*)w[0].data_ptr();
  p.sA = (const uint4*)w[1].data_ptr();
  p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr();
  p.sB = (const uint4*)w[4].data_ptr();
  p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr();
  p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr();
  p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr();
  p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) {
    p.wAn = (const unsigned char*)w[12].data_ptr();
    p.wBn = (const unsigned char*)w[13].data_ptr();
  } else {
    p.wAn = p.wAf;
    p.wBn = p.wBf;
  }
  if constexpr (okc::MoeMegaCfg::wgmma) {
    TORCH_CHECK(w.size() > 13, "MOE_WGMMA needs the WGS weight copies (w[12], w[13])");
    TORCH_CHECK((size_t)scratch[1].numel() >=
                    (size_t)okc::MAX_ROUTED_ROWS + (size_t)okc::MAX_ROUTED_ROWS * okc::HIDDEN_SIZE + okc::WGS_FIXF,
                "MOE_WGMMA needs the stream-K fixup area after ybuf (scratch[1])");
    if constexpr (okc::MoeMegaCfg::scale_codes5) {
      TORCH_CHECK(w.size() > 15, "MOE_SCZ needs the scale-coded copies (w[14], w[15])");
      p.wAs = (const unsigned char*)w[14].data_ptr();
      p.wBs = (const unsigned char*)w[15].data_ptr();
    } else {
      p.wAs = (const unsigned char*)w[12].data_ptr();
      p.wBs = (const unsigned char*)w[13].data_ptr();
    }
  } else {
    p.wAs = nullptr;
    p.wBs = nullptr;
  }
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.topk_ids = (const int*)ids.data_ptr();
  p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0);
  p.lo = (int)lo;
  p.nloc = (int)nloc;
  if constexpr (okc::MoeMegaCfg::wgmma)
    TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(),
                "topk_ids must be 16 B aligned and contiguous");
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib;
  p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::MAX_ROUTED_ROWS, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::MAX_ROUTED_ROWS;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
  if constexpr (okc::MoeMegaCfg::wgmma) {
    TORCH_CHECK(
        (size_t)scratch[2].numel() >= ((size_t)okc::MAX_ROUTED_ROWS + 2 * (size_t)okc::WGS_XROWS) * okc::HIDDEN_SIZE,
        "MOE_WGMMA needs xA / xB after inter (scratch[2])");
    p.xA = p.inter + (size_t)okc::MAX_ROUTED_ROWS * okc::HIDDEN_SIZE;
    p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HIDDEN_SIZE;
    p.xready = ib + 8 + 512;
    p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::MAX_ROUTED_ROWS * okc::HIDDEN_SIZE +
                                      (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) +
               2 * okc::WGS_SLOTS * 4;
  } else {
    p.xA = p.xB = nullptr;
    p.xready = nullptr;
    p.doneAs = nullptr;
  }
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = nullptr;
  size_t sm = okc_smem_bytes();
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  {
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
    if (p.M >= FAT_TOKENS)
      cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
    else
      cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
    return;
  }
  if (p.M >= FAT_TOKENS)
    okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
  else
    okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
}
"""
)

moe_HIDDEN = 4096
moe_TOP_K = 8
moe_LOCAL_EXPERTS = 32

moe_CHUNK_TOKENS = 384
moe_EMAX = moe_CHUNK_TOKENS * moe_TOP_K
moe_WGS_SLOTS, moe_WGS_FIXW = 160, 4096
moe_WGS_FIXF = 2 * moe_WGS_SLOTS * 4 * moe_WGS_FIXW + 2 * moe_WGS_SLOTS * 4 + 136 * 16
moe_WGS_XROWS = moe_EMAX + 8 * (32 + moe_EMAX // 32 + 8)

moe_ALL = ("-DMOE_FAT_PIPELINE_STAGES=3",)
moe_NS3 = ("-DMOE_PIPELINE_STAGES=3",)
moe_PRMT = ("-DMOE_PRMT_SCALES=1",)
moe_SKINNY = (
    "-DMOE_WARPS=8",
    "-DMOE_SKINNY_ONLY=1",
    "-DMOE_UNIFORM_WARP=0",
    "-DMOE_HELPER_WARP=1",
    "-DMOE_HELPER_NO_REFILL=1",
    "-DMOE_COMPUTE_TAIL=2",
    "-DMOE_FINAL_PREFETCH=1",
)
moe_TINY = moe_SKINNY + ("-DMOE_PREROUTE_UNITS=2", "-DMOE_L2_HINTS=0", "-DMOE_COMPUTE_TAIL_UNITS=2")
moe_TINY2 = moe_SKINNY + ("-DMOE_PREROUTE_UNITS=2", "-DMOE_PREFETCH_B=0", "-DMOE_COMPUTE_TAIL_UNITS=1")
moe_MID = moe_SKINNY + ("-DMOE_SPLIT_JOBS=1", "-DMOE_PREFETCH_B=0", "-DMOE_COMPUTE_TAIL_UNITS=2", "-DMOE_SCPAIR=1")
moe_MID_LUT = moe_MID + ("-DMOE_PREROUTE_UNITS=4", "-DMOE_PIPELINE_STAGES=4", "-DMOE_EARLYRF=1")
moe_WGS = ("-DMOE_WARPS=16", "-DMOE_PREROUTE_UNITS=0", "-DMOE_WGMMA=1")
moe_MMA = (
    "-DMOE_PREFETCH_B=0",
    "-DMOE_PREFETCH_B_FAT=0",
    "-DMOE_DYN_UNITS=7",
    "-DMOE_EARLY_UNITS=2",
    "-DMOE_FAT_COST_BIG_A=35",
    "-DMOE_FAT_COST_BIG_B=36",
    "-DMOE_FINAL_COLS=0",
)
moe_D32 = (
    "-DMOE_S0WAIT=1",
    "-DMOE_EPISS=1",
    "-DMOE_WPDRY=1",
    "-DMOE_BFIN=1",
    "-DMOE_NOGBAR=1",
    "-DMOE_KPERM=1",
    "-DMOE_GENWARP=1",
    "-DMOE_WRANGES=1",
    "-DMOE_GBALLOT=1",
    "-DMOE_GS=1",
    "-DMOE_ADISP=1",
    "-DMOE_BPRE=1",
    "-DMOE_SCZ=1",
    "-DMOE_NOPF=1",
    "-DMOE_FULL1=1",
    "-DMOE_XROT=1",
    "-DMOE_CTAB=1",
    "-DMOE_SCZR=1",
    "-DMOE_FXW=1",
    "-DMOE_FXWU=1",
    "-DMOE_SLIM=1",
)
moe_VB2 = (
    "-DMOE_WARMEND=1",
    "-DMOE_YBP=1",
    "-DMOE_GENLATE=1",
    "-DMOE_KPERM=1",
    "-DMOE_KPERM_XLOAD=1",
    "-DMOE_XBP=1",
    "-DMOE_RELW=1",
    "-DMOE_GS=1",
    "-DMOE_EBAR=1",
    "-DMOE_EPIF=1",
    "-DMOE_BFIN=1",
    "-DMOE_BPRE=1",
    "-DMOE_NOPF=1",
    "-DMOE_BOOK=1",
    "-DMOE_FULL1=1",
    "-DMOE_FINW=1",
    "-DMOE_FINSS=1",
    "-DMOE_FINSM=1",
    "-DMOE_GTOK=1",
    "-DMOE_GREL=1",
    "-DMOE_WEARLY=1",
    "-DMOE_WRG=1",
    "-DMOE_RTE=1",
    "-DMOE_FINR=1",
    "-DMOE_VROW=1",
    "-DMOE_VSLIM=1",
)
moe_SKINNY_ON = ("-DMOE_HSLIM=1", "-DMOE_SSDET=1")
moe_TINY_ON = moe_SKINNY_ON + (
    "-DMOE_EXACT1=1",
    "-DMOE_JSB=1",
    "-DMOE_FWEARLY=1",
    "-DMOE_HGS=1",
    "-DMOE_SACQ=1",
    "-DMOE_SLIM=1",
)
moe_TINY2_ON = moe_SKINNY_ON + (
    "-DMOE_SSDFACTOR=1",
    "-DMOE_SSDCOLS=2",
    "-DMOE_RWARP=1",
    "-DMOE_G2=1",
    "-DMOE_SLIM=1",
)
moe_MID_ON = (
    "-DMOE_RWARP=1",
    "-DMOE_PIPELINE_STAGES=3",
    "-DMOE_PREROUTE_UNITS=3",
    "-DMOE_G2=1",
    "-DMOE_G2BULK=1",
    "-DMOE_SLIM=1",
)
moe_VARIANTS = (
    (1, 4, "tiny", moe_TINY + moe_NS3 + moe_PRMT + moe_TINY_ON),
    (5, 8, "tiny2", moe_TINY2 + moe_NS3 + moe_PRMT + moe_TINY2_ON),
    (9, 16, "mid", moe_MID + moe_PRMT + ("-DMOE_CSPLIT=1",) + moe_SKINNY_ON + moe_MID_ON),
    (17, 63, "d32", moe_WGS + moe_NS3 + moe_PRMT + moe_D32),
    (64, None, "vb2", moe_WGS + moe_NS3 + moe_PRMT + moe_VB2),
)
moe_VARIANTS_LUT = (
    (1, 4, "tiny_lut", moe_TINY + moe_NS3),
    (5, 8, "tiny2_lut", moe_TINY2 + moe_NS3),
    (9, 16, "mid_lut", moe_MID_LUT),
    (17, None, "mma_lut", moe_MMA + moe_NS3),
)


def moe__bands_ok(rows):
    """Sorted and contiguous from M = 1, the last row open-ended: every M >= 1 lies in exactly one row."""
    return (
        rows[0][0] == 1
        and rows[-1][1] is None
        and all(r[1] is not None and r[0] <= r[1] and r[1] + 1 == n[0] for r, n in zip(rows, rows[1:]))
    )


assert moe__bands_ok(moe_VARIANTS) and moe__bands_ok(moe_VARIANTS_LUT), "moe: band rows not contiguous"
moe_KPERM_BUILDS = {"d32", "vb2"}
moe_SCZ_BASE = 0x60

moe_CPP = (
    "#include <torch/extension.h>\n"
    "void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, "
    "torch::Tensor x, torch::Tensor ids,\n"
    "             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);\n"
    "int64_t okc_configure();\n"
)
moe_FUNCTIONS = ["okc_run", "okc_configure"]


def moe__pdl_flags(pdl):
    if pdl:
        return ("-DMUSE_PDL",)
    return ()


moe_LAYER_OFF = {
    "tiny": (
        "-DMOE_EXACT1=1",
        "-DMOE_HSLIM=1",
        "-DMOE_SSDET=1",
        "-DMOE_FWEARLY=1",
        "-DMOE_HGS=1",
        "-DMOE_SLIM=1",
        "-DMOE_L2_HINTS=0",
    ),
    "tiny_lut": ("-DMOE_L2_HINTS=0",),
    "tiny2": (
        "-DMOE_SSDFACTOR=1",
        "-DMOE_SSDCOLS=2",
    ),
    "mid": ("-DMOE_SLIM=1",),
    "d32": ("-DMOE_FXW=1", "-DMOE_FXWU=1"),
    "vb2": ("-DMOE_NOPF=1",),
}
moe_LAYER_ON = {
    "tiny": (
        "-DMOE_ENTRY=1",
        "-DMOE_L2HW=1",
        "-DMOE_SCPAIR=1",
        "-DMOE_ACC2=1",
    ),
    "tiny_lut": ("-DMOE_L2HW=1",),
    "tiny2": (
        "-DMOE_ENTRY=1",
        "-DMOE_SCPAIR=1",
        "-DMOE_ACC2=1",
    ),
    "d32": ("-DMOE_FLSLIM=1",),
}


def moe__pdl_defines(variant, defines):
    """A build's -D flags in its PDL form (a layer's): VARIANTS' flags minus LAYER_OFF's, plus LAYER_ON's."""
    return tuple(d for d in defines if d not in moe_LAYER_OFF.get(variant, ())) + moe_LAYER_ON.get(variant, ())


def moe_extension(name, defines, *, pdl=False):
    """One build of moe.cu (compile only) under `moe_<name>_<hash>`: every build's ALL flags + `defines`."""
    extra = tuple(defines) + moe_ALL + moe__pdl_flags(pdl)
    return build(f"moe_{name}", moe_CPP, moe_CUDA, moe_FUNCTIONS, extra=extra, torch_headers=True)


def moe_build_defines(variant, pdl=False):
    """A VARIANTS / VARIANTS_LUT row's -D flags in its form (standalone, or a layer's PDL form: LAYER_OFF)."""
    rows = {r[2]: r[3] for r in moe_VARIANTS + moe_VARIANTS_LUT}
    if variant not in rows:
        raise ValueError(f"moe: no build {variant!r} (VARIANTS / VARIANTS_LUT: {sorted(rows)})")
    return moe__pdl_defines(variant, rows[variant]) if pdl else rows[variant]


def moe_build(*, variant, pdl=False):
    """One VARIANTS / VARIANTS_LUT row's extension; pdl: the layer form (griddepcontrol.wait before any input read)."""
    defines = moe_build_defines(variant, pdl)
    return moe_extension(variant, defines, pdl=pdl)


moe__REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


def moe__stored_pos():
    """(register, upper half, code bit) -> bit of the packed word (DQ7 layout: the kernel's dq4 reads register R from
    source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 except the e1 bits
    (rotl 14))."""
    pos = {}
    for R in range(4):
        for up in range(2):
            for b, o in {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}.items():
                pos[(R, up, b)] = (o + (0, 28, 22, 18 if b == 2 else 26)[R]) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


moe__POS = moe__stored_pos()


def moe__split_nibbles(codes, rows):
    c = codes.index_select(0, rows)
    return torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1), c.shape[0]


def moe__scatter_code_bits(word, code, reg, up):
    for b in range(4):
        word |= ((code >> b) & 1) << moe__POS[(reg, up, b)]
    return word


def moe__pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert) in row order `rows` -> int32 words [rb][w][c][g][t][s] (mma.sync order)."""
    nib, R = moe__split_nibbles(codes, rows)
    n = nib.view(R // 16, 2, 8, 8, 8, 4, 4, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(moe__REG_HJ):
        for up in range(2):
            word = moe__scatter_code_bits(word, n[..., h, j0 + up], Rg, up)
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous().view(-1)


def moe__pack_scales(sf, rows):
    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h]."""
    s = sf.view(torch.uint8).index_select(0, rows)
    return s.view(s.shape[0] // 16, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1).contiguous().view(-1)


def moe__fat_order(codes, scales):
    """-> [256-row unit][16 k-stages][32 KB codes [rb16][cc][lane][16 B] + 4 KB scales [rb16][lane][cc][h]]."""
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = (
        codes.view(nub, 16, 8, 2, 4, 32, 4)
        .permute(0, 2, 3, 1, 4, 5, 6)
        .contiguous()
        .view(torch.uint8)
        .view(nub, 16, 32768)
    )
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)


def moe__unit_order(codes, scales):
    """Per 16-row block: its 32 KB of codes, then its 4 KB of scales (one TMA copy per skinny unit)."""
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    return (
        torch.cat([codes.contiguous().view(torch.uint8).view(nblk, 32768), scales.contiguous().view(nblk, 4096)], dim=1)
        .contiguous()
        .view(-1)
    )


def moe__pack_codes_nat(codes, rows):
    """Like _pack_codes with the natural mma k order inside each 16-k step: word (rb, w, c, g, t, s) holds
    k = 64 c + 16 s + 8 q + 2 t + e of rows g (h = 0) / g + 8 (h = 1)."""
    nib, R = moe__split_nibbles(codes, rows)
    n = (
        nib.view(R // 16, 2, 8, 8, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    )
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            word = moe__scatter_code_bits(word, n[..., h, q, up], Rg, up)
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous().view(-1)


def moe__wgs_kperm_copy(codes, sf, rows):
    """The WGS copy of K-permuted codes: [256-row unit][stage (16)][warpgroup q (4)][9216 B]; warpgroup q owns rows
    64 q .. 64 q + 63; codes [grp (4)][warp (4)][lane (32)][4 words] (word (grp, j) = k16 step 16 st + 4 grp + j), then
    scales [warp][g][t][j][h] (lane (warp, 4 g + t) loads its 8 bytes of a stage: scale groups 4 t + j, rows g,
    g + 8)."""
    wn = moe__pack_codes_nat(kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows).view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).reshape(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def moe__rotl32(v, s):
    return ((v << s) | (v >> (32 - s))) & 0xFFFFFFFF


def moe__scz_offsets(word, byte, rotated=False):
    """MOE_SCZ's decode, bit for bit: (word, byte) int64 -> the offsets [..., pair j (4), row g / g + 8 (2)] (pair j's
    offsets land at bits 4-8 / 20-24). rotated (MOE_SCZR, the form moe.cu reads): j = 0 the word, 1 rotr 5, 2 rotl 6,
    3 the byte's nibbles << 4 / << 20 with word bits 3 / 19; else j = 0 word rotr 5, 1 rotr 10, 2 rotl 1, 3 the byte's
    nibbles with word bits 8 / 24."""
    if rotated:
        p = (
            torch.stack(
                (
                    word,
                    moe__rotl32(word, 27),
                    moe__rotl32(word, 6),
                    ((byte * 0x10010) & 0x00F000F0) | ((word << 5) & 0x01000100),
                ),
                -1,
            )
            & 0x01F001F0
        )
    else:
        p = (
            torch.stack(
                (
                    moe__rotl32(word, 27),
                    moe__rotl32(word, 22),
                    (word << 1) & 0xFFFFFFFF,
                    ((byte * 0x10010) & 0x00F000F0) | (word & 0x01000100),
                ),
                -1,
            )
            & 0x01F001F0
        )
    return torch.stack(((p >> 4) & 31, (p >> 20) & 31), -1)


def moe__wgs_scz_copy(kp, rotated=False):
    """MOE_SCZ's copy of a KPERM copy kp (w[12] / w[13] bytes): per (unit, stage, warpgroup) piece 8 KB codes as given,
    then 128 offset words, then 128 offset bytes (lane = warp x 32 + 4 g + t); a lane's 8 scale bytes [j][h] are
    offsets from SCZ_BASE (5 bits each) or, if any is outside SCZ_BASE..0x7E, all 31 (moe.cu reads that record's raw
    bytes from kp). Decoded back and compared with kp's bytes: raises on any difference."""
    pc = kp.view(-1, 9216)
    sc = pc[:, 8192:].reshape(-1, 128, 4, 2).to(torch.int64)
    o = sc - moe_SCZ_BASE
    esc = ((o < 0) | (o > 30)).flatten(2).any(-1)
    o = torch.where(esc[..., None, None], 31, o)
    word = (
        moe__rotl32(o[..., 0, 0], 9)
        | moe__rotl32(o[..., 0, 1], 25)
        | moe__rotl32(o[..., 1, 0], 14)
        | moe__rotl32(o[..., 1, 1], 30)
        | (o[..., 2, 0] << 3)
        | (o[..., 2, 1] << 19)
        | ((o[..., 3, 0] >> 4) << 8)
        | ((o[..., 3, 1] >> 4) << 24)
    )
    byte = (o[..., 3, 0] & 15) | ((o[..., 3, 1] & 15) << 4)
    if rotated:
        word = moe__rotl32(word, 27)
    dec = moe__scz_offsets(word, byte, rotated)
    kesc = dec[..., 0, 1] == 31
    if not (torch.equal(kesc, esc) and torch.equal(torch.where(kesc[..., None, None], sc, dec + moe_SCZ_BASE), sc)):
        raise RuntimeError("moe: the MOE_SCZ scale code does not decode back to the block-scale bytes")
    w32 = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous().view(torch.uint8).view(-1, 512)
    return torch.cat([pc[:, :8192], w32, byte.to(torch.uint8)], dim=1).contiguous().view(-1)


assert all((o << 4) | 0x6200 == ((moe_SCZ_BASE + o) << 4) + 0x5C00 for o in range(31))


def moe__rows(dev):
    """rowsA: gate and up rows interleaved in 8-row groups (the mma row group); rowsB: down rows in order."""
    rb, g = torch.arange(moe_HIDDEN // 8, device=dev), torch.arange(8, device=dev)
    return (
        torch.stack((8 * rb[:, None] + g[None, :], moe_HIDDEN + 8 * rb[:, None] + g[None, :]), 1).reshape(-1),
        torch.arange(moe_HIDDEN, device=dev),
    )


def moe_scales_prmt_exact(weights, local_start, count):
    """True if every block-scale byte of the local experts is a positive normal e4m3 value (0x08..0x7E)."""
    for k in ("w13_sf", "w2_sf"):
        b = weights[k][local_start : local_start + count].contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def moe_pack(weights, local_start, count, *, kperm=True, scz=False, sczr=False):
    """The tensors every build reads, in the launcher's order: w[0..5] packed gate/up codes, scales, global scales,
    packed down codes, scales, global scales; w[6] the e4m3 -> bf16x2 LUT; w[7] post_norm_w (bf16 as given); w[8..9]
    fat order; w[10..11] unit order; with kperm, w[12..13] the K-permuted WGS copies (d32 and vb2: one copy); with
    scz (needs kperm), w[14..15] their MOE_SCZ copies (scale offsets)."""
    dev, lo, cnt = weights["w13"].device, local_start, count
    rowsA, rowsB = moe__rows(dev)
    wA, sA, wB, sB = [], [], [], []
    for e in range(lo, lo + cnt):
        wA.append(moe__pack_codes(weights["w13"][e], rowsA))
        sA.append(moe__pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(moe__pack_codes(weights["w2"][e], rowsB))
        sB.append(moe__pack_scales(weights["w2_sf"][e], rowsB))
    lut = (
        torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float() * 2.0**64
    ).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    w = [
        torch.cat(wA),
        torch.cat(sA),
        weights["w13_gs"][lo : lo + cnt].contiguous(),
        torch.cat(wB),
        torch.cat(sB),
        weights["w2_gs"][lo : lo + cnt].contiguous(),
        (lut | (lut << 16)).to(torch.int32).contiguous(),
        weights["post_norm_w"].contiguous(),
        torch.cat([moe__fat_order(a, b) for a, b in zip(wA, sA)]),
        torch.cat([moe__fat_order(a, b) for a, b in zip(wB, sB)]),
        torch.cat([moe__unit_order(a, b) for a, b in zip(wA, sA)]),
        torch.cat([moe__unit_order(a, b) for a, b in zip(wB, sB)]),
    ]
    if kperm:
        experts = range(lo, lo + cnt)
        w.append(torch.cat([moe__wgs_kperm_copy(weights["w13"][e], weights["w13_sf"][e], rowsA) for e in experts]))
        w.append(torch.cat([moe__wgs_kperm_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in experts]))
    if scz:
        w += [moe__wgs_scz_copy(w[12], sczr), moe__wgs_scz_copy(w[13], sczr)]
    return {"w": w}


def moe__scratch(dev):
    """Persistent scratch, sized for CHUNK_TOKENS (the launcher indexes it): [0] int32: 8 counters + 1024 doneA /
    xready slots + the second ss copy; [1] fp32: ss + ybuf (EMAX x HIDDEN) + the WGS stream-K fix-ups (and d32's
    flags); [2] bf16: inter + WGS xA / xB. Zeroed once: the kernels re-zero what they need between launches."""
    return [
        torch.zeros(8 + 1024 + moe_EMAX, dtype=torch.int32, device=dev),
        torch.zeros(moe_EMAX + moe_EMAX * moe_HIDDEN + moe_WGS_FIXF, dtype=torch.float32, device=dev),
        torch.zeros((moe_EMAX + 2 * moe_WGS_XROWS) * moe_HIDDEN, dtype=torch.bfloat16, device=dev),
    ]


def moe_variant_of(variants, m):
    """The build name of the row holding m."""
    for lo, hi, name, _ in variants:
        if lo <= m and (hi is None or m <= hi):
            return name
    raise ValueError(f"moe: M = {m} is outside SHAPES")


def moe_prepare(weights, local_start, count, *, pdl=False):
    """Build, pack, configure and verify every build this weight set selects; returns the state `run` takes."""
    w13 = weights["w13"]
    if (
        count != moe_LOCAL_EXPERTS
        or local_start < 0
        or local_start + count > w13.shape[0]
        or tuple(w13.shape[1:]) != (2 * moe_HIDDEN, moe_HIDDEN // 2)
        or tuple(weights["w2"].shape[1:]) != (moe_HIDDEN, moe_HIDDEN // 2)
        or weights["post_norm_w"].dtype != torch.bfloat16
        or weights["w13_gs"].dtype != torch.float32
        or weights["w2_gs"].dtype != torch.float32
        or not w13.is_cuda
    ):
        raise ValueError(
            "moe: needs CUDA NVFP4 experts [n, 8192, 2048] / [n, 4096, 2048], fp32 global scales, bf16 "
            f"post_norm_w and {moe_LOCAL_EXPERTS} local experts (SHAPES)"
        )
    dev = w13.device
    prmt = moe_scales_prmt_exact(weights, local_start, count)
    variants = moe_VARIANTS if prmt else moe_VARIANTS_LUT
    names = [r[2] for r in variants]
    with torch.cuda.device(dev):
        exts = build_all([lambda v=v: moe_build(pdl=pdl, variant=v) for v in names])
        grid = torch.cuda.get_device_properties(dev).multi_processor_count
        if "d32" in names and not 64 <= grid < moe_WGS_SLOTS:
            raise RuntimeError(f"moe d32: needs 64 <= SMs < {moe_WGS_SLOTS} (its flags sit in the last fix-up slot)")
        if "vb2" in names and -(-moe_CHUNK_TOKENS // grid) > 3:
            raise RuntimeError("moe vb2: its final pass holds 3 tokens per CTA (needs ceil(CHUNK_TOKENS / SMs) <= 3)")
        for v, ext in zip(names, exts):
            if ext.okc_configure() < 1:
                raise RuntimeError(
                    f"moe {v}: one CTA per SM does not fit (the persistent grid needs every CTA resident)"
                )
        scz = any("-DMOE_SCZ=1" in moe_build_defines(v, pdl) for v in names)
        sczr = any("-DMOE_SCZR=1" in moe_build_defines(v, pdl) for v in names)
        state = moe_pack(weights, local_start, count, kperm=bool(moe_KPERM_BUILDS & set(names)), scz=scz, sczr=sczr)
        state.update(
            ext=dict(zip(names, exts)),
            variants=variants,
            lo=local_start,
            cnt=count,
            grid=grid,
            scratch=moe__scratch(dev),
        )
        moe_verify(state, weights)
        torch.cuda.synchronize(dev)
    return state


def moe_run(state, x, ids, wts, out):
    """out bf16 [M, 4096] for x bf16 [M, 4096], ids int32 / wts fp32 [M, 8] (global expert ids), current stream."""
    M = x.shape[0]
    if (
        x.dtype != torch.bfloat16
        or tuple(x.shape[1:]) != (moe_HIDDEN,)
        or not x.is_contiguous()
        or ids.dtype != torch.int32
        or tuple(ids.shape) != (M, moe_TOP_K)
        or not ids.is_contiguous()
        or ids.data_ptr() & 15
        or wts.dtype != torch.float32
        or tuple(wts.shape) != (M, moe_TOP_K)
        or not wts.is_contiguous()
        or out.dtype != torch.bfloat16
        or tuple(out.shape) != (M, moe_HIDDEN)
        or not out.is_contiguous()
    ):
        raise ValueError(
            "moe.run: x / out bf16 [M, 4096], ids int32 [M, 8] (16 B aligned), wts fp32 [M, 8], contiguous"
        )
    name = moe_variant_of(state["variants"], M)
    ext = state["ext"][name]
    for m0 in range(0, M, moe_CHUNK_TOKENS):
        m1 = min(M, m0 + moe_CHUNK_TOKENS)
        ext.okc_run(
            state["w"],
            state["scratch"],
            x[m0:m1],
            ids[m0:m1],
            wts[m0:m1],
            out[m0:m1],
            state["lo"],
            state["cnt"],
            state["grid"],
        )
    return out


def moe__reference(weights, x, ids, wts, lo, cnt):
    """FP32 reference from the original weights (muse_kernels.formats.nvfp4.dequantize), one expert at a time."""
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xf, w1 = x.float(), 1.0 + weights["post_norm_w"].float()
    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + cnt:
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = xf[tok] @ dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        y = (
            (torch.nn.functional.silu(h[:, :moe_HIDDEN]) * h[:, moe_HIDDEN:])
            @ dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T
            * w1
        )
        out.index_add_(0, tok, y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8) * wts[tok, slot].unsqueeze(1))
    return out


def moe_verify(state, weights, rel_l2=1e-2):
    """Every build of the state, launched once on seeded inputs (M = its row's lower bound, and a 2-slice M for the
    open row), against an FP32 reference from the original weights: rel L2 <= rel_l2 (2/3 of the judge's 1.5e-2)
    over the output and <= 5 x rel_l2 per row (the judge's checks' shape). Raises on a miss."""
    dev, lo, cnt = state["w"][0].device, state["lo"], state["cnt"]
    g = torch.Generator(device=dev).manual_seed(1234)
    for m_lo, m_hi, name, _ in state["variants"]:
        for M in (m_lo,) + ((moe_CHUNK_TOKENS + 16,) if m_hi is None else ()):
            x = torch.randn((M, moe_HIDDEN), generator=g, device=dev).to(torch.bfloat16)
            bias = torch.zeros(weights["w13"].shape[0], device=dev)
            bias[lo : lo + cnt] = 0.75
            top = (torch.rand((M, bias.numel()), generator=g, device=dev) + bias).topk(moe_TOP_K, dim=-1)
            ids = top.indices.to(torch.int32).contiguous()
            wts = (top.values / top.values.sum(-1, keepdim=True)).float().contiguous()
            out = moe_run(state, x, ids, wts, torch.empty((M, moe_HIDDEN), dtype=torch.bfloat16, device=dev))
            ref = moe__reference(weights, x, ids, wts, lo, cnt)
            err = (out.float() - ref).norm() / ref.norm().clamp_min(1e-30)
            row = ((out.float() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-30))[ref.norm(dim=-1) > 0]
            if not (err <= rel_l2 and (row.numel() == 0 or row.max() <= 5 * rel_l2)):
                raise RuntimeError(
                    f"moe {name} (M = {M}): rel L2 {float(err):.3g}, worst row "
                    f"{float(row.max()) if row.numel() else 0:.3g} (limit {rel_l2:g})"
                )


# ==== b1d_c3: decode 1|sliding ====
# decode 1|sliding: gated GQA attention of one request (q_len 1, 16 query / 2 KV heads of 64, page size 1, a sliding
# window of at most 2048 keys) over the FP8 KV cache, the new token's K / V written to the cache, RMSNorm and the
# sigmoid gate: bf16 out [1, 1, 1024].
#
# How: two 16-CTA clusters (one graph node), cluster hk = KV head hk with its 8 query heads (the KV heads share
# nothing). Rank s of a cluster takes 1/16 of the window (at most 128 keys); ranks 0..7 own query head 8 hk + s. Each
# CTA (one warpgroup) derives its 8 query heads (RMSNorm, RoPE), loads head hk's half of its keys' FP8 K / V rows into
# shared memory and runs Q K^T and P V on e4m3 wgmmas (FP32 accumulators; the query and P as one E4M3 term each, as
# FA3); the partials are pushed to the head owners with st.async into distributed shared memory, which fold them in a
# fixed order, normalize and gate. Why fast: one launch, each CTA streams half rows of 1/16 of the window, one warpgroup
# per SM (the post-landing chain is partly issue-bound), and the merge never leaves the cluster (no global round trip,
# no second kernel). Details: the header of the CUDA source.
#
# PDL form (`build(pdl=True)`, for a layer that launches this kernel right after its producer, which writes only qkv):
# everything that reads no qkv runs before griddepcontrol.wait (seq and the page table, mbarrier init, the cluster
# arrive, the RoPE table / cache_loc staging, every K / V history copy); after it, launch_dependents and the qkv reads
# (into registers); no global store precedes the wait. The programmatic stream serialization launch attribute sits next
# to the cluster attribute. The judge file strips the PDL form (its SASS is the plain kernel's).
#
# The state holds no scratch (a launch reads only its arguments and the RoPE table); prepare sets the kernel's
# shared-memory and cluster attributes on the current device and checks that two 16-CTA clusters fit.
#
# Licence: Apache License 2.0. Built on the design of lee101/openkernels attention v45
# (https://github.com/lee101/openkernels, commit b962743, Copyright (c) lee101, Apache License 2.0; the repository's
# LICENSE names no other holder) by the Open Kernel Lab.

b1d_c3_CUDA = (
    r"""// Built on lee101/openkernels attention v45 by the Open Kernel Lab, Apache-2.0; see the file header.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define D 64
"""
    + COMMON_CUH
    + r"""
struct C {
  const uint8_t* kc;
  const uint8_t* vc;
  const int* pt;
  const int* seq;
  int maxp, L, W;
  long long nrows;
  const __nv_bfloat16* qkv;
  const long long* loc;
  const float* invf;
  float theta, qsc, kinv, vinv;
  float qk;
  __nv_bfloat16* ob;
};
__device__ __forceinline__ void dw_vt(uint32_t vrows, uint32_t vt, uint32_t la_off, uint32_t sa_off) {
  const uint32_t la = vrows + la_off;
  uint32_t x[8], y[8];
  ldsm4(la, x);
  ldsm4(la ^ 32u, x + 4);
#pragma unroll
  for (int q = 0; q < 4; q++) {
    y[2 * q] = __byte_perm(x[2 * q], x[2 * q + 1], 0x5140);
    y[2 * q + 1] = __byte_perm(x[2 * q], x[2 * q + 1], 0x7362);
  }
  stsm4t(vt + sa_off, y);
  stsm4t(vt + sa_off + 2048u, y + 4);
}
#define DM_WG128                                                                                                      \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%"  \
  "30,%31,"                                                                                                           \
  "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%" \
  "60,%61,%62,%63}"
#define DM_R16(d, o, m)                                                                                                \
  m(d[o + 0]), m(d[o + 1]), m(d[o + 2]), m(d[o + 3]), m(d[o + 4]), m(d[o + 5]), m(d[o + 6]), m(d[o + 7]), m(d[o + 8]), \
      m(d[o + 9]), m(d[o + 10]), m(d[o + 11]), m(d[o + 12]), m(d[o + 13]), m(d[o + 14]), m(d[o + 15])
#define DM_O(x) "=f"(x)
#define DM_I(x) "+f"(x)
template <int ACC>
__device__ __forceinline__ void dm_ss128(float* d, uint64_t da,
                                         uint64_t db) {
  if constexpr (ACC == 0)
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " DM_WG128 ", %64, %65, 0, 1, 1;\n"
                 : DM_R16(d, 0, DM_O), DM_R16(d, 16, DM_O), DM_R16(d, 32, DM_O), DM_R16(d, 48, DM_O)
                 : "l"(da), "l"(db));
  else
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " DM_WG128 ", %64, %65, 1, 1, 1;\n"
                 : DM_R16(d, 0, DM_I), DM_R16(d, 16, DM_I), DM_R16(d, 32, DM_I), DM_R16(d, 48, DM_I)
                 : "l"(da), "l"(db));
}
__device__ __forceinline__ void st_cp16d(uint32_t d, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(g) : "memory");
}
__device__ __forceinline__ void ro_rs8(float* d, uint32_t a, uint64_t db,
                                       int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a), "r"(a), "r"(a), "r"(a), "l"(db), "r"(sd));
}
__device__ __forceinline__ uint2 ld_g8(const void* g) {
  uint2 r;
  asm volatile("ld.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(g) : "memory");
  return r;
}
__device__ __forceinline__ uint4 ld_g16(const void* g) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(g)
               : "memory");
  return r;
}
__global__ void __launch_bounds__(128, 1) b1d(C p) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int hk = blockIdx.x >> 4;
  const int s = blockIdx.x & 15;
  const int cap = p.maxp;
  const int* ptb = p.pt;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sb =
      ((uint32_t)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  const uint32_t ring = sb + w * 4096;
  const uint32_t bar = sb + 44416;
  int ncta = 0;
  auto part = [&](int lo, int n, int& ws_, int& we_) {
    const int cs = lo + (int)((long long)n * s / 16), ce = lo + (int)((long long)n * (s + 1) / 16);
    ncta = ce - cs;
    ws_ = cs + (ce - cs) * w / 4;
    we_ = cs + (ce - cs) * (w + 1) / 4;
  };
  int seq;
  asm volatile("ld.global.s32 %0, [%1];\n" : "=r"(seq) : "l"(p.seq) : "memory");
  int ws = 0, we = 0, raw = -1;
  bool mk = false;
  {
    const int guess = cap - p.L, g0 = max(0, guess - p.W + 1), ng = max(0, guess - g0);
    part(g0, ng + 1, ws, we);
    const int kp = ws + lane;
    if (kp < we && kp >= 0 && kp < guess && kp < cap) raw = ptb[kp];
    if (kp < we && kp == guess) raw = -2;
    mk = kp < we && kp == guess;
  }
  const bool kspec = __any_sync(0xffffffffu, mk);
  const int cc = 4 * hk + (lane & 3);
  uint32_t dkb = ring + (uint32_t)(lane >> 2) * 128u + (uint32_t)((cc ^ (lane >> 2)) << 4);
  uint32_t dmm = sb + 126976u + (uint32_t)w * 128u + (uint32_t)(lane & 3) * 16u;
  const uint8_t* gk = p.kc + cc * 16;
  const uint8_t* gv = p.vc + cc * 16;
  asm volatile("" : "+r"(dkb), "+r"(dmm), "+l"(gk), "+l"(gv));
  bool kmkf = false;
  uint2 qd = make_uint2(0, 0);
  float2 ivq2 = make_float2(0.f, 0.f);
  uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
  uint4 gpre = make_uint4(0, 0, 0, 0);
  long long lcn = 0;

  if (s < 8 && tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(4224) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  {
    const uint32_t stg = sb + 128000u;
    st_cp8(stg + 2048 + tid * 8, p.invf + (tid & 15) * 2);
    if (kspec && lane == 0) st_cp8(stg + 4864, p.loc);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  int rl = -1;
  {
    const bool guard = cap >= p.L && seq == cap - p.L;
    if (guard)
      rl = raw;
    else {
      const int lo = max(0, seq - p.W + 1), H = max(0, seq - lo);
      part(lo, H + 1, ws, we);
      const int kp = ws + lane;
      rl = kp < we ? (kp == seq ? -2 : ((kp >= 0 && kp < cap) ? ptb[kp] : -1)) : -1;
    }
  }
  if (rl >= 0 && (long long)rl >= p.nrows) rl = -1;
  if (rl < -2) rl = -1;
  {
    int rw[4];
#pragma unroll
    for (int i = 0; i < 4; i++) rw[i] = __shfl_sync(0xffffffffu, rl, i * 8 + (lane >> 2));
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(rw[i] == -2 ? dmm : dkb + 1024u * i),
                   "l"(gk + (size_t)max(rw[i], 0) * 128), "r"(rw[i] >= 0 ? 16 : 0)
                   : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile(
          "cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(rw[i] == -2 ? dmm : dkb + 16384u + 1024u * i),
          "l"(gv + (size_t)max(rw[i], 0) * 128), "r"(rw[i] >= 0 ? 16 : 0)
          : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");  // the producer grid is complete and visible
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  {
    const __nv_bfloat16* row0 = p.qkv;
    qd = ld_g8(row0 + (8 * hk + (tid >> 4)) * D + (tid & 15) * 4);
    if (kspec) {
      kraw = ld_g8(row0 + 16 * D + hk * D + (lane & 15) * 4);
      vraw = ld_g8(row0 + 18 * D + hk * D + (lane & 15) * 4);
    }
    if (s < 8 && tid < 8) gpre = ld_g16(row0 + (20 + 8 * hk + s) * D + 8 * tid);
  }
  {
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    __syncwarp();
    const uint32_t stg = sb + 128000u;
    {
      const uint2 f = st_ld8(stg + 2048 + tid * 8);
      ivq2 = make_float2(__uint_as_float(f.x), __uint_as_float(f.y));
    }
    if (kspec) {
      {
        const uint2 f = st_ld8(stg + 4864);
        lcn = (long long)(((unsigned long long)f.y << 32) | f.x);
      }
    }
  }

  uint32_t kb4 = 0, vb4 = 0;
  const uint32_t qtile = sb + 65536;
  {
    const bool kmk = __any_sync(0xffffffffu, rl == -2);
    kmkf = kmk;
    if (kmk && !kspec) {
      const int h = hk, d0 = (lane & 15) * 4;
      kraw = *(const uint2*)(p.qkv + 16 * D + h * D + d0);
      vraw = *(const uint2*)(p.qkv + 18 * D + h * D + d0);
      lcn = p.loc[0];
    }
    float sn2[2] = {0.f, 0.f}, cs2v[2] = {1.f, 1.f};
    if (p.theta > 0.f) {
      rope_cs2(ivq2.x, seq, sn2[0], cs2v[0]);
      rope_cs2(ivq2.y, seq, sn2[1], cs2v[1]);
    }
    {
      const __nv_bfloat162* qb = (const __nv_bfloat162*)&qd;
      const float2 f0 = __bfloat1622float2(qb[0]), f1 = __bfloat1622float2(qb[1]);
      float x[4] = {f0.x, f0.y, f1.x, f1.y};
      float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss / D + 1e-5f);
#pragma unroll
      for (int i = 0; i < 4; i++) x[i] *= rn;
      if (p.theta > 0.f) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          const float e = x[i], o = x[i + 1];
          x[i] = e * cs2v[i >> 1] - o * sn2[i >> 1];
          x[i + 1] = e * sn2[i >> 1] + o * cs2v[i >> 1];
        }
      }
      {
        const int hq = 8 * hk + (tid >> 4), qi = hq & 7, qc = (hq >> 3) * 4 + ((tid & 15) >> 2);
        const uint32_t q8h = pk8(x[0] * 8.f, x[1] * 8.f, x[2] * 8.f, x[3] * 8.f), q8l = 0u;
#pragma unroll
        for (int rep = 0; rep < 4; rep++) {
          asm volatile(
              "st.shared.u32 [%0], %1;\n" ::"r"(qtile + rep * 2048 + qi * 128 + ((qc ^ qi) << 4) + (tid & 3) * 4),
              "r"(q8h)
              : "memory");
          asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(qtile + rep * 2048 + 1024 + qi * 128 + ((qc ^ qi) << 4) +
                                                         (tid & 3) * 4),
                       "r"(q8l)
                       : "memory");
        }
      }
    }
    if (kmk) {
      const int h = hk, d0 = (lane & 15) * 4;
      float k[4], v[4], ss = 0.f;
      const __nv_bfloat16* kr = (const __nv_bfloat16*)&kraw;
      const __nv_bfloat16* vr = (const __nv_bfloat16*)&vraw;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        k[i] = __bfloat162float(kr[i]);
        v[i] = __bfloat162float(vr[i]);
        ss += k[i] * k[i];
      }
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss / D + 1e-5f);
#pragma unroll
      for (int i = 0; i < 4; i++) k[i] *= rn;
      if (p.theta > 0.f) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          const float e = k[i], o = k[i + 1];
          k[i] = e * cs2v[i >> 1] - o * sn2[i >> 1];
          k[i + 1] = e * sn2[i >> 1] + o * cs2v[i >> 1];
        }
      }
      kb4 = 0;
      vb4 = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        __nv_fp8_e4m3 fk(k[i] * p.kinv), fv(v[i] * p.vinv);
        kb4 |= (uint32_t)fk.__x << (8 * i);
        vb4 |= (uint32_t)fv.__x << (8 * i);
      }
      {
        const int rm = __ffs(__ballot_sync(0xffffffffu, rl == -2)) - 1, c4 = h * 4 + (d0 >> 4);
        const uint32_t da = ring + rm * 128 + ((c4 ^ (rm & 7)) << 4) + (d0 & 15);
        if (lane < 16) {
          asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(da), "r"(kb4) : "memory");
          asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(da + 16384u), "r"(vb4) : "memory");
        }
      }
    }
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::
                   : "memory");                           // entry rendezvous (owners' barriers initialized)
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");  // this thread's K rows (the V rows may still fly)

  {
    asm volatile("fence.proxy.async.shared::cta;\n" ::
                     : "memory");  // cp.async K rows, Q tile, marker K row -> async proxy
    __syncthreads();
    const int h = hk, wq = w;
    const uint32_t vt = sb + 98304u + (uint32_t)h * 8192u, ptl = sb + 114688u + (uint32_t)h * 2048u;
    float sd[64];
    {
      const uint64_t dK = gdesc_sw128(sb) + 4 * h, dQ = gdesc_sw128(qtile) + 4 * h;
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      dm_ss128<0>(sd, dQ, dK);
      dm_ss128<1>(sd, dQ + 2, dK + 2);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      __syncwarp();
      const int ar = lane & 7, am = lane >> 3, dd = 16 * (am >> 1) + 2 * ar - (ar & 1) + 2 * (am & 1), u = dd & 15;
      const int rr = (dd & ~15) | (((u >> 1) & 1) * 8 + (u >> 2) * 2 + (u & 1));
      const uint32_t vrows = sb + 16384u + (uint32_t)(w >> 1) * 8192u, vtb = vt + (uint32_t)(w >> 1) * 4096u;
#pragma unroll
      for (int c = 0; c < 2; c++) {
        const int wqq = 2 * (w & 1) + c, key = 16 * wqq + 8 * (am & 1) + ar;
        dw_vt(vrows, vtb, key * 128 + (((4 * h + (am >> 1)) ^ (key & 7)) << 4),
              rr * 64 + ((wqq ^ ((rr >> 1) & 3)) << 4));
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
      for (int i = 0; i < 64; i++)
        asm volatile("" : "+f"(sd[i])::"memory");  // scheduling pin: S is read after the transpose
    }
    float sv[32];
#pragma unroll
    for (int j = 0; j < 16; j++)
#pragma unroll
      for (int e = 0; e < 2; e++) sv[2 * j + e] = sd[4 * j + e];
    if (ncta < 128) {
#pragma unroll
      for (int j = 0; j < 16; j++) {
        const int x = j >> 2, cnt = (ncta * (x + 1)) / 4 - (ncta * x) / 4;
#pragma unroll
        for (int e = 0; e < 2; e++)
          if (8 * (j & 3) + 2 * t + e >= cnt) sv[2 * j + e] = -INFINITY;
      }
    }
    float m16[16];
#pragma unroll
    for (int i = 0; i < 16; i++) m16[i] = fmaxf(sv[i], sv[i + 16]);
#pragma unroll
    for (int i = 0; i < 8; i++) m16[i] = fmaxf(m16[i], m16[i + 8]);
#pragma unroll
    for (int i = 0; i < 4; i++) m16[i] = fmaxf(m16[i], m16[i + 4]);
    float mx = fmaxf(fmaxf(m16[0], m16[2]), fmaxf(m16[1], m16[3]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float qk2 = p.qk * p.qsc * 0.125f;
    const float mu = mx == -INFINITY ? 0.f : mx * qk2 - 8.f;
    float mup[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const float mo = __shfl_sync(0xffffffffu, mx, 4 * (2 * t + e)),
                  uo = __shfl_sync(0xffffffffu, mu, 4 * (2 * t + e));
      mup[e] = mo == -INFINITY ? -INFINITY : uo;
    }
    {
      const int b = wq >> 1;
      float sq[8];
#pragma unroll
      for (int i = 0; i < 8; i++) sq[i] = wq == 0 ? sv[i] : wq == 1 ? sv[8 + i] : wq == 2 ? sv[16 + i] : sv[24 + i];
#pragma unroll
      for (int c2 = 0; c2 < 2;
           c2++) {
        const int i = 4 * c2;
        float P[4];
#pragma unroll
        for (int k = 0; k < 4; k++) P[k] = ex2(fmaf(sq[i + k], qk2, -mu));
        const uint32_t wp = pk8(P[0], P[2], P[1], P[3]);
        const int q = 2 * (wq & 1) + c2;
        asm volatile(
            "st.shared.u32 [%0], %1;\n" ::"r"(ptl + (uint32_t)b * 1024u + g * 64 + ((q ^ ((g >> 1) & 3)) << 4) + 4 * t),
            "r"(wp)
            : "memory");
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V^T and P^T -> async proxy
    __syncthreads();
    float od[4], lo8[4] = {0.f, 0.f, 0.f, 0.f};
    {
      float od1[4], lo1[4] = {0.f, 0.f, 0.f, 0.f};
      const uint64_t dV = gdesc_sw64(vt), dP = gdesc_sw64(ptl);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      ss8<0>(od, dV, dP);
      ro_rs8(lo8, 0x38383838u, dP, 0);
      ss8<0>(od1, dV + 256, dP + 64);
      ro_rs8(lo1, 0x38383838u, dP + 64, 0);
      ss8<1>(od, dV + 2, dP + 2);
      ro_rs8(lo8, 0x38383838u, dP + 2, 1);
      ss8<1>(od1, dV + 258, dP + 66);
      ro_rs8(lo1, 0x38383838u, dP + 66, 1);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
      for (int i = 0; i < 4; i++) {
        od[i] += od1[i];
        lo8[i] += lo1[i];
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile("" : "+f"(od[i]), "+f"(lo8[i])::"memory");  // scheduling pin before the push
    const float L[2] = {lo8[0], lo8[1]};
    const float M[2] = {mup[0], mup[1]};
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int r = 2 * t + e;
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                   : "=r"(ra)
                   : "r"(sb + 40192u + (uint32_t)(s * 64 + 2 * (8 * wq + g)) * 4u), "r"(r));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(bar), "r"(r));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(ra),
                   "r"(__float_as_uint(od[e])), "r"(__float_as_uint(od[2 + e])), "r"(rb)
                   : "memory");
      {
        uint32_t rm;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                     : "=r"(rm)
                     : "r"(sb + 40192u + 4096u + (uint32_t)s * 8u), "r"(r));
        asm volatile(
            "{\n.reg .pred q_;\nsetp.ne.b32 q_, %4, 0;\n@q_ "
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n}\n" ::"r"(rm),
            "r"(__float_as_uint(M[e])), "r"(__float_as_uint(L[e])), "r"(rb), "r"((int)(wq == 0 && g == 0))
            : "memory");
      }
    }
  }
  float sg8[8];
  if (s < 8) {
    if (tid < 8) {
      const __nv_bfloat16* gq = (const __nv_bfloat16*)&gpre;
#pragma unroll
      for (int i = 0; i < 8; i++) sg8[i] = sig_fast(__bfloat162float(gq[i]));
    }
    {
      uint32_t done = 0;
      while (!done)
        asm volatile(
            "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 "
            "%0, 1, 0, P_;\n}\n"
            : "=r"(done)
            : "r"(bar), "r"(0)
            : "memory");
    }
    if (tid < 32) {
      const int o = tid & 7, qr = tid >> 3;
      const float* ib = (const float*)(smem + (sb - (uint32_t)__cvta_generic_to_shared(smem)) + 40192);
      float4 mq[8], va[4], vb[4];
      float2 mlk[4];
#pragma unroll
      for (int i = 0; i < 8; i++) mq[i] = ((const float4*)(ib + 1024))[i];

#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const int k = 4 * qr + kk;
        va[kk] = ((const float4*)(ib + k * 64))[2 * o];
        vb[kk] = ((const float4*)(ib + k * 64))[2 * o + 1];
        mlk[kk] = *(const float2*)(ib + 1024 + 2 * k);
      }
      float t8[8];
#pragma unroll
      for (int i = 0; i < 8; i++) t8[i] = fmaxf(mq[i].x, mq[i].z);
#pragma unroll
      for (int i = 0; i < 4; i++) t8[i] = fmaxf(t8[i], t8[i + 4]);
      const float Mo = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
      float a[9];
#pragma unroll
      for (int i = 0; i < 9; i++) a[i] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const float wt = mlk[kk].x == -INFINITY ? 0.f : ex2(mlk[kk].x - Mo);
        a[0] += wt * va[kk].x;
        a[1] += wt * va[kk].z;
        a[2] += wt * va[kk].y;
        a[3] += wt * va[kk].w;
        a[4] += wt * vb[kk].x;
        a[5] += wt * vb[kk].z;
        a[6] += wt * vb[kk].y;
        a[7] += wt * vb[kk].w;
        a[8] += wt * mlk[kk].y;
      }
#pragma unroll
      for (int i = 0; i < 9; i++) a[i] += __shfl_xor_sync(0xffffffffu, a[i], 8);
#pragma unroll
      for (int i = 0; i < 9; i++) a[i] += __shfl_xor_sync(0xffffffffu, a[i], 16);
      const float vl = p.vinv * a[8];
      float ss = ((a[0] * a[0] + a[1] * a[1]) + (a[2] * a[2] + a[3] * a[3])) +
                 ((a[4] * a[4] + a[5] * a[5]) + (a[6] * a[6] + a[7] * a[7]));
#pragma unroll
      for (int x = 1; x < 8; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
      float rn;
      asm("rsqrt.approx.ftz.f32 %0, %1;"
          : "=f"(rn)
          : "f"(ss * (1.f / D) + 1e-5f * vl * vl));  // no denormal fix-up (arg >= eps (vinv l)^2)
      if (qr == 0) {
        uint32_t ov[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const __nv_bfloat162 b2 =
              __floats2bfloat162_rn(a[2 * i] * rn * sg8[2 * i], a[2 * i + 1] * rn * sg8[2 * i + 1]);
          ov[i] = *(const uint32_t*)&b2;
        }
        *(uint4*)(p.ob + (8 * hk + s) * 64 + 8 * o) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
      }
    }
  }
  if (kmkf && lane < 16) {
    const int h = hk, d0 = (lane & 15) * 4;
    *(uint32_t*)(p.kc + (size_t)lcn * 128 + h * D + d0) = kb4;
    *(uint32_t*)(p.vc + (size_t)lcn * 128 + h * D + d0) = vb4;
  }
}

#define B1D_NAT 2
static cudaLaunchConfig_t b1d_cfg(cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(32);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = 196608;
  cfg.stream = st;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = B1D_NAT;
  return cfg;
}
int64_t prep_d() {

  if (cudaFuncSetAttribute(b1d, cudaFuncAttributeMaxDynamicSharedMemorySize, 196608) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  if (cudaFuncSetAttribute(b1d, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  cudaLaunchAttribute at[B1D_NAT];
  cudaLaunchConfig_t cfg = b1d_cfg(0, at);
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)b1d, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return n;
}
void run_d(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
           torch::Tensor seq, torch::Tensor invf, torch::Tensor ob,
           double theta, double qsc, double kvs, double qk, int64_t W) {
  C p = {};
  p.kc = (const uint8_t*)kc.data_ptr();
  p.vc = (const uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>();
  p.seq = seq.data_ptr<int>();
  p.maxp = (int)pt.size(1);
  p.L = 1;
  p.W = (int)W;
  p.nrows = kc.numel() / 128;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.loc = (const long long*)loc.data_ptr<int64_t>();
  p.invf = invf.data_ptr<float>();
  p.theta = (float)theta;
  p.qsc = (float)qsc;
  p.kinv = (float)(1.0 / kvs);
  p.vinv = (float)(1.0 / kvs);
  p.qk = (float)qk;
  p.ob = (__nv_bfloat16*)ob.data_ptr();
  cudaLaunchAttribute at[B1D_NAT];
  cudaLaunchConfig_t cfg = b1d_cfg(at::cuda::getCurrentCUDAStream(), at);
  cudaError_t e = cudaLaunchKernelEx(&cfg, b1d, p);
  TORCH_CHECK(e == cudaSuccess, "b1d launch: ", cudaGetErrorString(e));
}
"""
)
b1d_c3_NAME = "attn_decode1_sliding_c3"
b1d_c3_DECL = (
    "int64_t prep_d(); void run_d(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, "
    "torch::Tensor pt, "
    "torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, {}double theta, double qsc, double kvs, double qk, "
    "int64_t W);"
)


def b1d_c3__load(name, defines=(), decl_extra=""):
    return load_inline(
        name,
        cpp_sources=b1d_c3_DECL.format(decl_extra),
        cuda_sources=b1d_c3_CUDA,
        functions=["prep_d", "run_d"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def b1d_c3_build(*, pdl=False):
    """The extension, compiled (no GPU query); pdl: the PDL form."""
    if pdl:
        return b1d_c3__load(b1d_c3_NAME + "_pdlw", ["-DMUSE_PDL"])
    return b1d_c3__load(b1d_c3_NAME)


def b1d_c3_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already), its launch attributes and the 16-CTA cluster
    residency check, the RoPE table."""
    if (limits.batch, limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size) != (
        1,
        1,
        16,
        2,
        64,
        1,
    ) or not 0 < limits.window <= 2048:
        raise ValueError(f"b1d: {limits} is outside decode 1|sliding")
    ext = b1d_c3_build(pdl=pdl) if ext is None else ext
    if ext.prep_d() < 2:
        raise RuntimeError("b1d: two 16-CTA clusters not co-resident")
    return {"ext": ext, "invf": rope_invf(limits.rope_theta, limits.device)}


def b1d_c3_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [1, 1, 1024]."""
    cfg = x["config"]
    args = (x["qkv"], x["cache_loc"], x["k_cache"], x["v_cache"], x["page_table"], x["seq_lens"], state["invf"], out)
    ks = float(cfg["kv_scale"])
    tail = (
        float(cfg["rope_theta"]),
        float(cfg["qk_scale_factor"]),
        ks,
        float(cfg["sm_scale"]) * ks * LOG2E,
        int(cfg["window"]),
    )
    state["ext"].run_d(*args, *tail)
    return out


# ==== b1h: verify 1|sliding ====
# verify 1|sliding: gated GQA attention of one request's 8 new tokens (q_len 8, 16 query / 2 KV heads of 64, page size
# 1, a sliding window of at most 2048 keys) over the FP8 KV cache, the new tokens' K / V written to the cache, RMSNorm
# and the sigmoid gate: bf16 out [1, 8, 1024].
#
# How: four 16-CTA clusters (one graph node), cluster c = KV head c & 1 with its 8 query heads for tokens 4 (c >> 1) ..
# + 3 (the clusters share nothing), one warpgroup per CTA: rank s takes 1/16 of the window (at most 128 keys) for its 4
# tokens x 8 query heads, one useful token per warp in the 64-row wgmma tile (the other 8 rows of each warp's 16 are
# zero padding); rank 15 also builds and attends the block's own 8 keys (the token-0 clusters store them). Q K^T and P V
# run on e4m3 wgmmas (FP32 accumulators, E4M3 P); the partials are pushed with one level of st.async to the row owners
# (every rank owns query head 8 hk + (s & 7) for 2 of its cluster's 4 tokens), which fold the 16 partials in a fixed
# order, normalize and gate. Why fast: one launch over the whole window, one warpgroup per SM with half the scalar
# softmax chain per warp (the post-landing chain is partly issue-bound), the page-table loads first and the KV copies
# right behind them, the merge in distributed shared memory. Details: the header of the CUDA source.
#
# PDL form (`build(pdl=True)`, for a layer whose predecessor writes only qkv): everything that reads no qkv runs before
# griddepcontrol.wait (seq and the page table, mbarrier init, the cluster arrive, the RoPE table, every K / V history
# copy); after it, launch_dependents and the qkv reads (into registers); no global store precedes the wait. The
# programmatic stream serialization attribute sits next to the cluster attribute. The judge file strips the PDL form.
#
# The state holds no scratch (a launch reads only its arguments and the RoPE table); prepare sets the kernel's
# shared-memory and cluster attributes on the current device and checks that four 16-CTA clusters fit.
#
# Licence: Apache License 2.0. Built on the design of lee101/openkernels attention v45
# (https://github.com/lee101/openkernels, commit b962743, Copyright (c) lee101, Apache License 2.0; the repository's
# LICENSE names no other holder) by the Open Kernel Lab.

b1h_CUDA = (
    r"""// Built on lee101/openkernels attention v45 by the Open Kernel Lab, Apache-2.0; see the file header.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define D 64
"""
    + COMMON_CUH
    + r"""
struct CV {
  const uint8_t* kc;
  const uint8_t* vc;
  const int* pt;
  const int* seq;
  const __nv_bfloat16* qkv;
  const long long* loc;
  const float* invf;
  __nv_bfloat16* ob;
  int maxp, W;
  unsigned nrows;
  float theta, kinv, vinv, vscale, qk;
};
#define V1_WG_S(d)                                                                                            \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),  \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define V1_WG_SO(d)                                                                                           \
  "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), \
      "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]),  \
      "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), \
      "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
#define V1_WG_D                                                                                                      \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%" \
  "30,%31}"
template <int ACC>
__device__ __forceinline__ void v1_ss64(float* d, uint64_t da, uint64_t db) {
  if constexpr (ACC == 0)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " V1_WG_D ", %32, %33, 0, 1, 1;\n"
                 : V1_WG_SO(d)
                 : "l"(da), "l"(db));
  else
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " V1_WG_D ", %32, %33, 1, 1, 1;\n"
                 : V1_WG_S(d)
                 : "l"(da), "l"(db));
}
__device__ __forceinline__ void v1_rs64(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " V1_WG_D
               ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
               : V1_WG_S(d)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
__device__ __forceinline__ void v1_rs8(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
__device__ __forceinline__ void v1_vt(uint32_t vrows, uint32_t vt, uint32_t la_off, uint32_t sa_off) {
  const uint32_t la = vrows + la_off;
  uint32_t x[8], y[8];
  ldsm4(la, x);
  ldsm4(la ^ 32u, x + 4);
#pragma unroll
  for (int q = 0; q < 4; q++) {
    y[2 * q] = __byte_perm(x[2 * q], x[2 * q + 1], 0x5140);
    y[2 * q + 1] = __byte_perm(x[2 * q], x[2 * q + 1], 0x7362);
  }
  stsm4t(vt + sa_off, y);
  stsm4t(vt + sa_off + 2048, y + 4);
}
#define H_NTB 32768u
#define H_QS 40960u
#define H_VF 49152u
#define H_VNT 57344u
#define H_ONES 61440u
#define H_TB 62464u
#define H_INB 65536u
#define H_BAR 82944u
#define H_STG 83968u
#define H_SMEM 175104
#define H_TX 4352
__device__ __forceinline__ uint32_t h_ex2h(float a, float b) {
  __half2 x = __hmax2(__floats2half2_rn(a, b), __float2half2_rn(-14.f));
  const __half2 M = __float2half2_rn(1039.f);
  const __half2 r = __hadd2(x, M);
  const __half2 f = __hsub2(x, __hsub2(r, M));
  const __half2 q =
      __hfma2(__hfma2(__float2half2_rn(0.24203533f), f, __float2half2_rn(0.70360118f)), f, __float2half2_rn(1.f));
  const uint32_t sc = (*(const uint32_t*)&r << 10) & 0x7C007C00u;
  const __half2 y = __hmul2(q, *(const __half2*)&sc);
  return *(const uint32_t*)&y;
}
__device__ __forceinline__ uint32_t h_pk8h(uint32_t lo, uint32_t hi) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\ncvt.rn.satfinite.e4m3x2.f16x2 l, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 h, %2;\nmov.b32 %0, {l, "
      "h};\n}\n"
      : "=r"(r)
      : "r"(lo), "r"(hi));
  return r;
}
__device__ __forceinline__ void st_cp16(uint32_t d, const void* g, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void st_cp4(uint32_t d, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(g) : "memory");
}
__device__ __forceinline__ uint4 g_ld16(const void* g) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(g));
  return v;
}
__device__ __forceinline__ uint2 g_ld8(const void* g) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(g));
  return v;
}
__device__ __forceinline__ uint32_t g_ld4(const void* g) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(g));
  return v;
}
__device__ __forceinline__ void h_push(const float (&o)[32], const float (&mq)[2], const float (&lacc)[4], uint32_t ra,
                                       uint32_t rb, int w, int t, int s) {
#pragma unroll
  for (int hh = 0; hh < 1; hh++) {
    const int tok = w & 1;
#pragma unroll
    for (int WG = 0; WG < 2; WG++) {
      uint32_t q[4];
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int jx = 2 * WG + u;
        q[2 * u] = pk(o[8 * jx + 2 * hh], o[8 * jx + 2 * hh + 1]);
        q[2 * u + 1] = pk(o[8 * jx + 4 + 2 * hh], o[8 * jx + 4 + 2 * hh + 1]);
      }
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(
                       ra + (uint32_t)(tok * 16 + s) * 128u + (uint32_t)(32 * WG + 8 * t) * 2u),
                   "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(rb)
                   : "memory");
    }
    asm volatile(
        "{\n.reg .pred q_;\nsetp.eq.b32 q_, %4, 0;\n@q_ st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 "
        "[%0], {%1,%2}, [%3];\n}\n" ::"r"(ra + 4096u + (uint32_t)(tok * 16 + s) * 8u),
        "r"(__float_as_uint(mq[hh])), "r"(__float_as_uint(lacc[2 * hh])), "r"(rb), "r"(t)
        : "memory");
  }
}
__global__ void __launch_bounds__(128, 1) b1h(CV p) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int cluster = blockIdx.x >> 4, hk = cluster & 1, tb = 4 * (cluster >> 1), s = blockIdx.x & 15;
  const bool NT = s == 15;
  const int cap = p.maxp;
  const int* ptb = p.pt;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sb = ((uint32_t)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  uint8_t* sgen = smem + (sb - (uint32_t)__cvta_generic_to_shared(smem));
  auto part = [&](int lo, int n, int& cs_, int& ce_) {
    cs_ = lo + n * s / 16;
    ce_ = lo + n * (s + 1) / 16;
  };
  int seq;
  asm volatile("ld.global.s32 %0, [%1];\n" : "=r"(seq) : "l"(p.seq) : "memory");
  int cs, ce, raw = -1;
  {
    const int guess = cap - 8, g0 = max(0, guess - p.W + 1), ng = max(0, guess - g0);
    part(g0, ng, cs, ce);
    const int kp = cs + 32 * w + lane;
    if (kp < ce && kp >= 0 && kp < cap) raw = ptb[kp];
  }
  const int qr = 16 * w + (lane >> 2), qh = lane & 3, ql = tb + w;
  const int nlt = tid >> 4, nd0 = (tid & 15) * 4;
  const int rq = lane >> 3, c8 = lane & 7, ch = hk * 4 + (c8 & 3);
  const uint8_t* gkv = (c8 < 4 ? p.kc : p.vc) + hk * 64 + (c8 & 3) * 16;
  uint32_t da0, da1;
  {
    const uint32_t dbase =
        sb + (uint32_t)(w >> 1) * 16384u + (c8 < 4 ? 0u : 8192u) + (uint32_t)(32 * (w & 1) + rq) * 128u;
    da0 = dbase + ((uint32_t)(ch ^ rq) << 4);
    da1 = dbase + ((uint32_t)(ch ^ (4 + rq)) << 4);
  }
  asm volatile("" : "+r"(da0), "+r"(da1), "+l"(gkv));
  const uint32_t bar = sb + H_BAR;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(H_TX) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(sb + H_ONES + tid * 4), "r"(0x38383838u) : "memory");  // e4m3 1.0
  if (NT) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(sb + H_VNT + tid * 16), "r"(0u) : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(sb + H_VNT + 2048u + tid * 16), "r"(0u) : "memory");
  }
  __syncthreads();
  st_cp8(sb + H_STG + 8192 + tid * 8, p.invf + (nd0 >> 1));
  if (NT) st_cp8(sb + H_STG + 11264 + tid * 8, p.loc + nlt);
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  const bool guard = cap >= 8 && seq == cap - 8;
  int rl = -1;
  if (guard)
    rl = raw;
  else {
    const int lo = max(0, seq - p.W + 1), H = max(0, seq - lo);
    part(lo, H, cs, ce);
    const int kp = cs + 32 * w + lane;
    rl = (kp < ce && kp >= 0 && kp < cap) ? ptb[kp] : -1;
  }
  const bool ok = (unsigned)rl < p.nrows;
  const uint32_t vm = __ballot_sync(0xffffffffu, ok) >> rq;
  const unsigned ru = ok ? (unsigned)rl : 0u;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const unsigned rw = __shfl_sync(0xffffffffu, ru, 4 * i + rq);
    asm volatile("{\n.reg .pred q_;\nsetp.eq.u32 q_, %2, 0;\ncp.async.cg.shared.global [%0], [%1], 16, q_;\n}\n" ::"r"(
                     ((i & 1) ? da1 : da0) + 512u * i),
                 "l"(gkv + (size_t)rw * 128), "r"(vm & (1u << (4 * i)))
                 : "memory");
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");  // staged inputs
  float2 ivk;
  {
    const uint2 f = st_ld8(sb + H_STG + 8192 + tid * 8);
    ivk = make_float2(__uint_as_float(f.x), __uint_as_float(f.y));
  }
  long long locv = 0;
  if (NT) {
    const uint2 f = st_ld8(sb + H_STG + 11264 + tid * 8);
    locv = (long long)(((unsigned long long)f.y << 32) | f.x);
  }
  float sn2[2] = {0.f, 0.f}, cs2v[2] = {1.f, 1.f};
  if (p.theta > 0.f) {
    rope_cs2(ivk.x, seq + nlt, sn2[0], cs2v[0]);
    rope_cs2(ivk.y, seq + nlt, sn2[1], cs2v[1]);
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"r"(sb + H_TB + tid * 16), "f"(sn2[0]), "f"(cs2v[0]),
                 "f"(sn2[1]), "f"(cs2v[1])
                 : "memory");
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");  // the producer grid is complete and visible
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  uint4 qraw[2];
  uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0), gv = make_uint2(0, 0);
  {
    const __nv_bfloat16* src = p.qkv + (size_t)ql * 2304 + (hk * 8 + (qr & 7)) * D + qh * 16;
#pragma unroll
    for (int i = 0; i < 2; i++) qraw[i] = g_ld16(src + 8 * i);
    if (NT) {
      const __nv_bfloat16* krow = p.qkv + (size_t)nlt * 2304;
      kraw = g_ld8(krow + (16 + hk) * D + nd0);
      vraw = g_ld8(krow + (18 + hk) * D + nd0);
    }
    if (w < 2) {
      const __nv_bfloat16* gsrc = p.qkv + (size_t)(tb + 2 * (s >> 3) + w) * 2304 + 20 * D + (8 * hk + (s & 7)) * D +
                                  16 * (lane >> 3) + 4 * ((lane >> 1) & 3) + 2 * (lane & 1);
      gv.x = g_ld4(gsrc);
    }
  }
  uint32_t kb4 = 0, vb4 = 0;
  {
    float x[16];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const __nv_bfloat162* bb = (const __nv_bfloat162*)&qraw[i];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float2 v = __bfloat1622float2(bb[j]);
        x[8 * i + 2 * j] = v.x;
        x[8 * i + 2 * j + 1] = v.y;
      }
    }
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) sq += x[i] * x[i];
    const float peer = __shfl_xor_sync(0xffffffffu, sq, 1);
    float ss = ((qh & 1) ? peer : sq) + ((qh & 1) ? sq : peer);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] *= rn;
    if (NT) {
      float kk4[4], vv4[4], s2 = 0.f;
      const __nv_bfloat16* kr = (const __nv_bfloat16*)&kraw;
      const __nv_bfloat16* vr = (const __nv_bfloat16*)&vraw;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        kk4[i] = __bfloat162float(kr[i]);
        vv4[i] = __bfloat162float(vr[i]);
        s2 += kk4[i] * kk4[i];
      }
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
      const float kr2 = rsqrtf(s2 / D + 1e-5f);
#pragma unroll
      for (int i = 0; i < 4; i++) kk4[i] *= kr2;
      if (p.theta > 0.f) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          const float e = kk4[i], o = kk4[i + 1];
          kk4[i] = e * cs2v[i >> 1] - o * sn2[i >> 1];
          kk4[i + 1] = e * sn2[i >> 1] + o * cs2v[i >> 1];
        }
      }
      kb4 = pk8(kk4[0] * p.kinv, kk4[1] * p.kinv, kk4[2] * p.kinv, kk4[3] * p.kinv);
      vb4 = pk8(vv4[0] * p.vinv, vv4[1] * p.vinv, vv4[2] * p.vinv, vv4[3] * p.vinv);
      const uint32_t dd = sb + H_NTB + nlt * 128 + ((((hk * 64 + nd0) >> 4) ^ (nlt & 7)) << 4) + (nd0 & 15);
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(dd), "r"(kb4) : "memory");
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int d = nd0 + i, u = d & 15, rr = (d & ~15) | (((u >> 1) & 1) * 8 + (u >> 2) * 2 + (u & 1));
        asm volatile("st.shared.u8 [%0], %1;\n" ::"r"(sb + H_VNT + rr * 64 + (((rr >> 1) & 3) << 4) + 2 * nlt),
                     "r"((vb4 >> (8 * i)) & 0xffu)
                     : "memory");
      }
    }
    if (p.theta > 0.f) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const float4 cv = *(const float4*)(sgen + H_TB + (ql * 32 + 8 * qh + i) * 8);
        float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * cv.y - o * cv.x;
        x[2 * i + 1] = e * cv.x + o * cv.y;
        e = x[2 * i + 2];
        o = x[2 * i + 3];
        x[2 * i + 2] = e * cv.w - o * cv.z;
        x[2 * i + 3] = e * cv.z + o * cv.w;
      }
    }
    uint32_t q4[4];
#pragma unroll
    for (int i = 0; i < 4; i++) q4[i] = pk8(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
    const int cc = 4 * hk + qh;
    const uint32_t qdst = sb + H_QS + qr * 128 + ((cc ^ (qr & 7)) << 4);
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(qdst), "r"(q4[0]), "r"(q4[1]), "r"(q4[2]), "r"(q4[3])
                 : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(qdst + 8u * 128u), "r"(0u) : "memory");
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  const uint32_t kb0 = sb;
  const uint64_t dQ = gdesc_sw128(sb + H_QS + 64 * hk), dK = gdesc_sw128(kb0 + 64 * hk);
  float s0[32], s1[32], sn8[4];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  v1_ss64<0>(s0, dQ, dK);
  v1_ss64<1>(s0, dQ + 2, dK + 2);
  v1_ss64<0>(s1, dQ, dK + 1024);
  v1_ss64<1>(s1, dQ + 2, dK + 1024 + 2);
  if (NT) {
    const uint64_t dN = gdesc_sw128(sb + H_NTB + 64 * hk);
    ss8<0>(sn8, dQ, dN);
    ss8<1>(sn8, dQ + 2, dN + 2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  uint32_t la_off, sa_off;
  {
    const int ar = lane & 7, am = lane >> 3, key = 16 * w + 8 * (am & 1) + ar;
    la_off = 8192 + key * 128 + (((4 * hk + (am >> 1)) ^ (key & 7)) << 4);
    const int sr = lane & 7, sm = lane >> 3, d = 16 * (sm >> 1) + 2 * sr - (sr & 1) + 2 * (sm & 1), u = d & 15;
    const int rr = (d & ~15) | (((u >> 1) & 1) * 8 + (u >> 2) * 2 + (u & 1));
    sa_off = rr * 64 + ((w ^ ((rr >> 1) & 3)) << 4);
  }
  const uint32_t vt0 = sb + H_VF;
  v1_vt(kb0, vt0, la_off, sa_off);
  v1_vt(kb0 + 16384, vt0 + 4096, la_off, sa_off);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V^T -> async proxy
  __syncthreads();
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  const int n = ce - cs, c0 = cs;
  const int lo7 = max(0, seq + 7 - p.W + 1);
  const bool hm = n < 128 || c0 < lo7;
  float mq[2];
  uint32_t h1[16];
  int loj[2];
#pragma unroll
  for (int hh = 0; hh < 1; hh++) loj[hh] = max(0, seq + tb + w - p.W + 1);
  if (hm) {
#pragma unroll
    for (int hh = 0; hh < 1; hh++)  // slots 0..7 (window edge) and 120..127 (n)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int sl = 2 * t + e;
        if (!(c0 + sl >= loj[hh])) s0[2 * hh + e] = -INFINITY;
        if (!(sl + 120 < n)) s1[28 + 2 * hh + e] = -INFINITY;
      }
    if (!(lo7 - c0 <= 8 && n > 120)) {
#pragma unroll
      for (int hh = 0; hh < 1; hh++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int sl = 8 * j + 2 * t + e;
            if (!(sl < n && c0 + sl >= loj[hh])) s0[4 * j + 2 * hh + e] = -INFINITY;
            if (!(sl + 64 < n && c0 + sl + 64 >= loj[hh])) s1[4 * j + 2 * hh + e] = -INFINITY;
          }
    }
  }
  if (NT) {
#pragma unroll
    for (int hh = 0; hh < 1; hh++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int i = 2 * t + e;
        if (!(i <= tb + w && seq + i >= loj[hh])) sn8[2 * hh + e] = -INFINITY;
      }
  }
  float bm[2], nmf[2];
#pragma unroll
  for (int hh = 0; hh < 1; hh++) {
    float t8[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
      t8[j] =
          fmaxf(fmaxf(s0[4 * j + 2 * hh], s0[4 * j + 2 * hh + 1]), fmaxf(s1[4 * j + 2 * hh], s1[4 * j + 2 * hh + 1]));
#pragma unroll
    for (int j = 0; j < 4; j++) t8[j] = fmaxf(t8[j], t8[j + 4]);
    float b = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
    if (NT) b = fmaxf(b, fmaxf(sn8[2 * hh], sn8[2 * hh + 1]));
    bm[hh] = b;
  }
#pragma unroll
  for (int hh = 0; hh < 1; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 1));
#pragma unroll
  for (int hh = 0; hh < 1; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 2));
#pragma unroll
  for (int hh = 0; hh < 1; hh++) {
    mq[hh] = bm[hh] == -INFINITY ? -INFINITY : bm[hh] * p.qk;
    nmf[hh] = bm[hh] == -INFINITY ? 0.f : bm[hh] * p.qk;
  }
  uint32_t h0[4];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int hh = 0; hh < 1; hh++) {
      if (j < 6) {
#pragma unroll
        for (int e = 0; e < 2; e++) s0[4 * j + 2 * hh + e] = ex2(fmaf(s0[4 * j + 2 * hh + e], p.qk, -nmf[hh]));
      } else {
        h0[2 * (j - 6) + hh] =
            h_ex2h(fmaf(s0[4 * j + 2 * hh], p.qk, -nmf[hh]), fmaf(s0[4 * j + 2 * hh + 1], p.qk, -nmf[hh]));
      }
    }
  uint32_t pa0[8] = {}, pa1[8] = {}, pan[4];
#pragma unroll
  for (int r = 0; r < 6; r += 2) {
    const int c = r >> 2, q = (r >> 1) & 1, hh = r & 1, j0 = 4 * c + 2 * q;
    pa0[r] = pk8(s0[4 * j0 + 2 * hh], s0[4 * j0 + 4 + 2 * hh], s0[4 * j0 + 2 * hh + 1], s0[4 * j0 + 4 + 2 * hh + 1]);
  }
#pragma unroll
  for (int hh = 0; hh < 1; hh++) pa0[6 + hh] = __byte_perm(h_pk8h(h0[hh], h0[2 + hh]), 0u, 0x3120);
  float o[32], lacc[4] = {0.f, 0.f, 0.f, 0.f};
  const uint64_t dOnes =
      (uint64_t)(((sb + H_ONES) & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
  const uint64_t dV = gdesc_sw64(vt0);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  v1_rs64(o, pa0, dV, 0);
  v1_rs8(lacc, pa0, dOnes, 0);
  v1_rs64(o, pa0 + 4, dV + 2, 1);
  v1_rs8(lacc, pa0 + 4, dOnes, 1);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int hh = 0; hh < 1; hh++) {
      if (j < 4) {
#pragma unroll
        for (int e = 0; e < 2; e++) s1[4 * j + 2 * hh + e] = ex2(fmaf(s1[4 * j + 2 * hh + e], p.qk, -nmf[hh]));
      } else {
        h1[2 * (j - 4) + hh] =
            h_ex2h(fmaf(s1[4 * j + 2 * hh], p.qk, -nmf[hh]), fmaf(s1[4 * j + 2 * hh + 1], p.qk, -nmf[hh]));
      }
    }
  if (NT) {
#pragma unroll
    for (int hh = 0; hh < 1; hh++) {
      sn8[2 * hh] = ex2(fmaf(sn8[2 * hh], p.qk, -nmf[hh]));
      sn8[2 * hh + 1] = ex2(fmaf(sn8[2 * hh + 1], p.qk, -nmf[hh]));
    }
  }
#pragma unroll
  for (int r = 0; r < 4; r += 2) {
    const int q = (r >> 1) & 1, hh = r & 1, j0 = 2 * q;
    pa1[r] = pk8(s1[4 * j0 + 2 * hh], s1[4 * j0 + 4 + 2 * hh], s1[4 * j0 + 2 * hh + 1], s1[4 * j0 + 4 + 2 * hh + 1]);
  }
#pragma unroll
  for (int q = 0; q < 2; q++)
#pragma unroll
    for (int hh = 0; hh < 1; hh++)
      pa1[4 + 2 * q + hh] = __byte_perm(h_pk8h(h1[2 * (2 * q) + hh], h1[2 * (2 * q + 1) + hh]), 0u, 0x3120);
  pan[0] = pan[1] = pan[2] = pan[3] = 0u;
  if (NT) {
    pan[0] = pk8(sn8[0], 0.f, sn8[1], 0.f);
  }
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  v1_rs64(o, pa1, dV + 256, 1);
  v1_rs8(lacc, pa1, dOnes, 1);
  v1_rs64(o, pa1 + 4, dV + 256 + 2, 1);
  v1_rs8(lacc, pa1 + 4, dOnes, 1);
  if (NT) {
    v1_rs64(o, pan, dV + 512, 1);
    v1_rs8(lacc, pan, dOnes, 1);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  {
    uint32_t ra, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(sb + H_INB), "r"(g + 8 * (w >> 1)));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(bar), "r"(g + 8 * (w >> 1)));
    h_push(o, mq, lacc, ra, rb, w, t, s);
  }
  {
    float sg2[2];
    if (w < 2) {
      const __nv_bfloat16* gq = (const __nv_bfloat16*)&gv;
#pragma unroll
      for (int i = 0; i < 2; i++) sg2[i] = sig_fast(__bfloat162float(gq[i]));
      asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(sb + H_STG + tid * 8), "f"(sg2[0]), "f"(sg2[1])
                   : "memory");
    }
    {
      uint32_t done = 0;
      while (!done)
        asm volatile(
            "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 "
            "%0, 1, 0, P_;\n}\n"
            : "=r"(done)
            : "r"(bar), "r"(0)
            : "memory");
    }
    if (w < 2) {
      const int d4 = lane >> 1, sh = lane & 1;
      const float* ib = (const float*)(sgen + H_INB);
      const float* ml = ib + 1024;
      const uint32_t hx = 32 * ((d4 >> 2) >> 1) + 8 * (d4 & 3) + 4 * ((d4 >> 2) & 1);
      float4 mlv[8];
      uint2 hv[8];
#pragma unroll
      for (int k = 0; k < 8; k++) mlv[k] = *(const float4*)(ml + (w * 16 + 2 * k) * 2);
#pragma unroll
      for (int k = 0; k < 8; k++) hv[k] = *(const uint2*)((const __half*)ib + (w * 16 + 8 * sh + k) * 64 + hx);
      float t8[8];
#pragma unroll
      for (int k = 0; k < 8; k++) t8[k] = fmaxf(mlv[k].x, mlv[k].z);
#pragma unroll
      for (int k = 0; k < 4; k++) t8[k] = fmaxf(t8[k], t8[k + 4]);
      const float Mo = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
      float4 mown[4];
#pragma unroll
      for (int k = 0; k < 4; k++) mown[k] = *(const float4*)(ml + (w * 16 + 8 * sh + 2 * k) * 2);
      float cwv[8], Lc[2] = {0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float4 v = mown[k >> 1];
        const float mkk = (k & 1) ? v.z : v.x, lkk = (k & 1) ? v.w : v.y;
        cwv[k] = ex2(mkk - Mo);
        Lc[k & 1] = fmaf(cwv[k], lkk, Lc[k & 1]);
      }
      float4 a4[2];
#pragma unroll
      for (int c = 0; c < 2; c++) a4[c] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const int c = k & 1;
        const float cw = cwv[k];
        const float2 v01 = __half22float2(*(const __half2*)&hv[k].x), v23 = __half22float2(*(const __half2*)&hv[k].y);
        a4[c].x += cw * v01.x;
        a4[c].y += cw * v01.y;
        a4[c].z += cw * v23.x;
        a4[c].w += cw * v23.y;
      }
      float4 a = make_float4(a4[0].x + a4[1].x, a4[0].y + a4[1].y, a4[0].z + a4[1].z, a4[0].w + a4[1].w);
      a.x += __shfl_xor_sync(0xffffffffu, a.x, 1);
      a.y += __shfl_xor_sync(0xffffffffu, a.y, 1);
      a.z += __shfl_xor_sync(0xffffffffu, a.z, 1);
      a.w += __shfl_xor_sync(0xffffffffu, a.w, 1);
      float Lr = Lc[0] + Lc[1];
      Lr += __shfl_xor_sync(0xffffffffu, Lr, 1);
      const float vl = p.vinv * Lr;
      float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
      for (int x = 2; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
      float rn;
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(ss * (1.f / D) + 1e-5f * vl * vl));
      const __nv_bfloat162 ov = __floats2bfloat162_rn((sh ? a.z : a.x) * rn * sg2[0], (sh ? a.w : a.y) * rn * sg2[1]);
      __nv_bfloat16* od = p.ob + (size_t)(tb + 2 * (s >> 3) + w) * 16 * D + (8 * hk + (s & 7)) * D + 16 * (d4 >> 2) +
                          4 * (d4 & 3) + 2 * sh;
      *(uint32_t*)od = *(const uint32_t*)&ov;
    }
  }
  if (NT && tb == 0) {
    const size_t lc = (size_t)locv * 128 + hk * 64 + nd0;
    *(uint32_t*)((uint8_t*)p.kc + lc) = kb4;
    *(uint32_t*)((uint8_t*)p.vc + lc) = vb4;
  }
}

#define B1H_NAT 2
static cudaLaunchConfig_t b1h_cfg(cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(64);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = H_SMEM;
  cfg.stream = st;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = B1H_NAT;
  return cfg;
}
int64_t prep_h() {
  if (cudaFuncSetAttribute(b1h, cudaFuncAttributeMaxDynamicSharedMemorySize, H_SMEM) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  if (cudaFuncSetAttribute(b1h, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  cudaLaunchAttribute at[B1H_NAT];
  cudaLaunchConfig_t cfg = b1h_cfg(0, at);
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)b1h, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return n;
}
void run_h(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
           torch::Tensor seq, torch::Tensor invf, torch::Tensor ob,
           double theta, double kvs, double qk, int64_t W) {
  CV p = {};
  p.kc = (const uint8_t*)kc.data_ptr();
  p.vc = (const uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>();
  p.seq = seq.data_ptr<int>();
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.loc = (const long long*)loc.data_ptr<int64_t>();
  p.invf = invf.data_ptr<float>();
  p.ob = (__nv_bfloat16*)ob.data_ptr();
  p.maxp = (int)pt.size(1);
  p.W = (int)W;
  p.nrows = (unsigned)std::min<int64_t>(kc.numel() / 128, 2147483647);
  p.theta = (float)theta;
  p.kinv = (float)(1.0 / kvs);
  p.vinv = (float)(1.0 / kvs);
  p.vscale = (float)kvs;
  p.qk = (float)qk;
  cudaLaunchAttribute at[B1H_NAT];
  cudaLaunchConfig_t cfg = b1h_cfg(at::cuda::getCurrentCUDAStream(), at);
  cudaError_t e = cudaLaunchKernelEx(&cfg, b1h, p);
  TORCH_CHECK(e == cudaSuccess, "b1h launch: ", cudaGetErrorString(e));
}
"""
)
b1h_NAME = "attn_verify1_sliding_r16b"
b1h_DECL = (
    "int64_t prep_h(); void run_h(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, "
    "torch::Tensor pt, "
    "torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, {}double theta, double kvs, double qk, int64_t W);"
)


def b1h__load(name, defines=(), decl_extra=""):
    return load_inline(
        name,
        cpp_sources=b1h_DECL.format(decl_extra),
        cuda_sources=b1h_CUDA,
        functions=["prep_h", "run_h"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def b1h_build(*, pdl=False):
    """The extension, compiled (no GPU query); pdl: the PDL form."""
    if pdl:
        return b1h__load(b1h_NAME + "_pdlw", ["-DMUSE_PDL"])
    return b1h__load(b1h_NAME)


def b1h_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already), its launch attributes and the four-cluster
    residency check, the RoPE table."""
    if (limits.batch, limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size) != (
        1,
        8,
        16,
        2,
        64,
        1,
    ) or not 0 < limits.window <= 2048:
        raise ValueError(f"b1h: {limits} is outside verify 1|sliding")
    ext = b1h_build(pdl=pdl) if ext is None else ext
    if ext.prep_h() < 4:
        raise RuntimeError("b1h: four 16-CTA clusters not co-resident")
    return {"ext": ext, "invf": rope_invf(limits.rope_theta, limits.device)}


def b1h_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [1, 8, 1024]."""
    cfg = x["config"]
    args = (x["qkv"], x["cache_loc"], x["k_cache"], x["v_cache"], x["page_table"], x["seq_lens"], state["invf"], out)
    ks = float(cfg["kv_scale"])
    tail = (
        float(cfg["rope_theta"]),
        ks,
        float(cfg["sm_scale"]) * ks * LOG2E * float(cfg["qk_scale_factor"]),
        int(cfg["window"]),
    )
    state["ext"].run_h(*args, *tail)
    return out


# ==== bds: decode 16|sliding, decode 32|sliding ====
# decode 16|sliding and decode 32|sliding: gated GQA attention of B requests (q_len 1, 16 query / 2 KV heads of 64,
# page size 1, a sliding window of at most 2048 keys) over the FP8 KV cache, the new tokens' K / V written to the cache,
# RMSNorm and the sigmoid gate: bf16 out [B, 1, 1024].
#
# How: one CTA per (request, KV head, key split); the C splits of a (request, KV head) form one cluster (C = 3 at B 16,
# 2 at B 32: one wave of 2 B clusters). Q K^T and P V on e4m3 wgmmas (FP32 accumulators) straight on the cache bytes;
# the partials are pushed with st.async to the head owner, which folds them in a fixed order, normalizes and gates (the
# CUDA source's header has the details). Why fast: the key splits fill the GPU in one wave (96 / 128 CTAs) and the merge
# stays in distributed shared memory (one launch). prepare checks that the 2 B clusters are co-resident (a head owner
# must never wait on a later wave).
#
# PDL form (`build(pdl=True)`, stripped from the judge file): everything that reads no qkv runs before
# griddepcontrol.wait (seq / loc / invf, mbarrier init, the entry cluster arrive, the page table, every K / V history
# copy), then the wait, launch_dependents, and the qkv reads; the programmatic stream serialization attribute sits next
# to the cluster attribute. The predecessor writes only qkv; no global store precedes the wait.
#
# Licence: Apache License 2.0. Built on the design of lee101/openkernels attention v45
# (https://github.com/lee101/openkernels, commit b962743, Copyright (c) lee101, Apache License 2.0; the repository's
# LICENSE names no other holder) by the Open Kernel Lab.

bds_CUDA = (
    r"""// Built on lee101/openkernels attention v45 by the Open Kernel Lab, Apache-2.0; see the file header.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define D 64
"""
    + COMMON_CUH
    + r"""
struct BP {
  const __nv_bfloat16* qkv;
  const long long* loc;
  uint8_t* kc;
  uint8_t* vc;
  const int* pt;
  const int* seq;
  const float* invf;
  __nv_bfloat16* out;
  int maxp, W;
  float theta, kinv, vinv, qk, vsc;
};
__device__ __forceinline__ void bds_hilo(const float* p, uint32_t& hi, uint32_t& lo) {
  float h[4], l[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    h[i] = __uint_as_float((__float_as_uint(p[i]) + 0x80000u) & 0xfff00000u);
    l[i] = p[i] - h[i];
  }
  hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(h[0], h[1]), __NV_SATFINITE, __NV_E4M3) |
       ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(h[2], h[3]), __NV_SATFINITE, __NV_E4M3) << 16);
  lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(l[0], l[1]), __NV_SATFINITE, __NV_E4M3) |
       ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(l[2], l[3]), __NV_SATFINITE, __NV_E4M3) << 16);
}
template <int C>
struct BdsL {
  static constexpr int KPW = (2048 / (8 * C) + 31) / 32 * 32;
  static constexpr int NB = KPW / 16, NI = KPW / 8, NPT = KPW / 32, HMX = (8 + C - 1) / C;
  static __device__ __forceinline__ int owner(int h) { return (h * C) >> 3; }
  static __device__ __forceinline__ int first(int o) { return (8 * o + C - 1) / C; }
  static constexpr int KWG = KPW * 256, VW = KPW * 64, PWG = KPW * 64;
  static constexpr int OV = 2 * KWG, OQ = OV + 8 * VW, OP = OQ + 1024;
  static constexpr int OML = OP + 2 * PWG, OIN = OML + 512, OMB = OIN + 2 * C * HMX * 256, OBAR = OMB + 2 * C * HMX * 8;
  static constexpr int OCB = OBAR + 64;
  static constexpr int SMEM = OCB + 64 + 1024;
};

template <int C>
__global__ void __launch_bounds__(256, 1) okl_bds(BP p) {
  using Ly = BdsL<C>;
  constexpr int KPW = Ly::KPW, NB = Ly::NB, NI = Ly::NI, NPT = Ly::NPT, HMX = Ly::HMX;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x % C, hk = (blockIdx.x / C) & 1, b = blockIdx.x / (2 * C);
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sb = ((uint32_t)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  const int wg = w >> 2, wi = w & 3;
  const uint32_t qs = sb + Ly::OQ;
  auto kaddr = [&](int r, int ch) -> uint32_t {
    return sb + wg * Ly::KWG + wi * 1024 + (r >> 4) * 4096 + (r & 15) * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
  };
  auto vaddr = [&](int ww, int r, int ch) -> uint32_t {
    return sb + Ly::OV + ww * Ly::VW + r * 64 + ((ch ^ (((r >> 1) & 1) | (((r >> 3) & 1) << 1))) << 4);
  };
  constexpr int KS = KPW / 32, NKS = 4 * KS;
  const uint32_t mlw = sb + Ly::OML, inb = sb + Ly::OIN, mlb = sb + Ly::OMB, bar = sb + Ly::OBAR;
  const uint32_t vbar = sb + Ly::OCB + 8 * KS * wg;
  const bool own = Ly::owner(w) == s;
  const bool nw = (s == C - 1) && (w == 7);
  const __nv_bfloat16* row = p.qkv + (size_t)b * 2304;
  const float ivq = __ldg(p.invf + 2 * t + (g & 1) + 8 * (g >> 1));
  uint2 qr[4];
  uint32_t gr = 0, kr = 0, vr = 0;
  float ivk = 0.f;
  long long lc = 0;
  if (nw) {
    ivk = __ldg(p.invf + lane);
    lc = p.loc[b];
  }
  const int seq = p.seq[b];
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar),
                 "r"(C * 2 * (Ly::first(s + 1) - Ly::first(s)) * 264)
                 : "memory");
    for (int u = 0; u < 2 * KS; u++)  // chunk u % KS of warpgroup u / KS: 128 arrivals
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;\n" ::"r"(sb + Ly::OCB + 8 * u) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  const int k0 = max(0, seq - p.W + 1), n = seq + 1 - k0;
  const int cs = k0 + n * s / C, ce = k0 + n * (s + 1) / C;
  const int ws = cs + (ce - cs) * w / 8, we = cs + (ce - cs) * (w + 1) / 8, nk = we - ws;
  int pr[NPT];
  {
    const int* ptb = p.pt + (size_t)b * p.maxp;
    const int lim = min(we, seq);
#pragma unroll
    for (int j = 0; j < NPT; j++) {
      const int kp = ws + lane + 32 * j;
      pr[j] = kp < lim ? __ldg(ptb + kp) : -1;
    }
  }
  {
    const int c = lane & 3, rq = lane >> 2;
    {
      const uint8_t* kcb = p.kc + hk * 64 + c * 16;
#pragma unroll
      for (int i = 0; i < NI; i++) {
        const int r = 8 * i + rq, rw = __shfl_sync(0xffffffffu, pr[i >> 2], ((i & 3) << 3) | rq);
        if (!(ws + r == seq && r < nk))
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(kaddr(r, c)),
                       "l"(kcb + (size_t)max(rw, 0) * 128), "r"(rw >= 0 ? 16 : 0)
                       : "memory");
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    asm volatile("bar.sync 4, 256;\n" ::: "memory");  // all K rows issued
    {
      const uint8_t* vcb = p.vc + hk * 64 + c * 16;
#pragma unroll
      for (int i = 0; i < NI; i++) {
        const int r = 8 * i + rq, rw = __shfl_sync(0xffffffffu, pr[i >> 2], ((i & 3) << 3) | rq);
        if (!(ws + r == seq && r < nk))
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(vaddr(w, r, c)),
                       "l"(vcb + (size_t)max(rw, 0) * 128), "r"(rw >= 0 ? 16 : 0)
                       : "memory");
        if ((i & 3) == 3)  // rows 32 (i / 4) .. + 31: arrive when they land
          asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(vbar + 8 * (i >> 2)) : "memory");
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (w == 0) {
    const __nv_bfloat16* qh = row + (8 * hk + g) * D + 4 * t;
#pragma unroll
    for (int i = 0; i < 4; i++) qr[i] = *(const uint2*)(qh + 16 * i);
  }
  if (own) gr = *(const uint32_t*)(row + 1280 + (8 * hk + w) * D + 2 * lane);
  if (nw) {
    kr = *(const uint32_t*)(row + 1024 + hk * D + 2 * lane);
    vr = *(const uint32_t*)(row + 1152 + hk * D + 2 * lane);
  }
  if (w == 0) {
    float x[16], ss = 0.f;
    uint32_t qb[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const __nv_bfloat162* hp = (const __nv_bfloat162*)&qr[i];
      const float2 f0 = __bfloat1622float2(hp[0]), f1 = __bfloat1622float2(hp[1]);
      x[4 * i] = f0.x;
      x[4 * i + 1] = f0.y;
      x[4 * i + 2] = f1.x;
      x[4 * i + 3] = f1.y;
    }
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] *= rn;
    if (p.theta > 0.f) {
      float s1, c1;
      rope_cs2(ivq, seq, s1, c1);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float sn = __shfl_sync(0xffffffffu, s1, j * 4 + t), cn = __shfl_sync(0xffffffffu, c1, j * 4 + t);
        const float e = x[2 * j], o = x[2 * j + 1];
        x[2 * j] = e * cn - o * sn;
        x[2 * j + 1] = e * sn + o * cn;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) qb[i] = f8x4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(qs + g * 64 + ((i ^ ((g >> 1) & 3)) << 4) + 4 * t), "r"(qb[i])
                   : "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (nw) {
    const __nv_bfloat162 kb2 = *(const __nv_bfloat162*)&kr, vb2 = *(const __nv_bfloat162*)&vr;
    float2 kf = __bfloat1622float2(kb2);
    const float2 vf = __bfloat1622float2(vb2);
    float ss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rn = rsqrtf(ss / D + 1e-5f);
    kf.x *= rn;
    kf.y *= rn;
    if (p.theta > 0.f) {
      float sn, cn;
      rope_cs2(ivk, seq, sn, cn);
      const float e = kf.x, o = kf.y;
      kf.x = e * cn - o * sn;
      kf.y = e * sn + o * cn;
    }
    __nv_fp8_e4m3 f0(kf.x * p.kinv), f1(kf.y * p.kinv), g0(vf.x * p.vinv), g1(vf.y * p.vinv);
    const unsigned short k2 = (unsigned short)(f0.__x | (f1.__x << 8)), v2 = (unsigned short)(g0.__x | (g1.__x << 8));
    *(unsigned short*)(p.kc + (size_t)lc * 128 + hk * 64 + 2 * lane) = k2;
    *(unsigned short*)(p.vc + (size_t)lc * 128 + hk * 64 + 2 * lane) = v2;
    const int rN = nk - 1;
    asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(kaddr(rN, (2 * lane) >> 4) + ((2 * lane) & 15)), "h"(k2) : "memory");
    asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(vaddr(7, rN, (2 * lane) >> 4) + ((2 * lane) & 15)), "h"(v2)
                 : "memory");
  }
  asm volatile("bar.sync 4, 256;\n" ::: "memory");
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");  // own K rows (V pending)
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wg) : "memory");
  float sc[NB][4];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int j = 0; j < NB; j++)
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const uint64_t da = gdesc_sw64(sb + wg * Ly::KWG + j * 4096 + ks * 32), db = gdesc_sw64(qs + ks * 32);
      if (ks == 0)
        ss8<0>(sc[j], da, db);
      else
        ss8<1>(sc[j], da, db);
    }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  const uint32_t pw = sb + Ly::OP + wg * Ly::PWG;
  {
    if (nk < KPW) {
#pragma unroll
      for (int j = 0; j < NB; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int kk = 16 * j + g + ((e >> 1) << 3);
          sc[j][e] = kk < nk ? sc[j][e] : -INFINITY;
        }
    }
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < NB; j++) {
      m0 = fmaxf(m0, fmaxf(sc[j][0], sc[j][2]));
      m1 = fmaxf(m1, fmaxf(sc[j][1], sc[j][3]));
    }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    m0 *= p.qk;
    m1 *= p.qk;
    const float r0 = (m0 == -INFINITY ? 0.f : m0) - 8.f, r1 = (m1 == -INFINITY ? 0.f : m1) - 8.f;
    float l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int u = 0; u < NB / 2; u++) {
      float pa[4], pq[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        pa[i] = ex2(fmaf(sc[2 * u + (i >> 1)][2 * (i & 1)], p.qk, -r0));
        pq[i] = ex2(fmaf(sc[2 * u + (i >> 1)][2 * (i & 1) + 1], p.qk, -r1));
      }
      l0 += (pa[0] + pa[1]) + (pa[2] + pa[3]);
      l1 += (pq[0] + pq[1]) + (pq[2] + pq[3]);
      uint32_t hA, lA, hB, lB;
      bds_hilo(pa, hA, lA);
      bds_hilo(pq, hB, lB);
      const int col = KPW * wi + 32 * u + 4 * g;
      const uint32_t pc = pw + (col >> 6) * 1024 + (col & 15);
      const int ch = (col & 63) >> 4;
      const int n0 = 2 * t, n1 = 2 * t + 1, n2 = 8 + 2 * t, n3 = 9 + 2 * t;
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pc + n0 * 64 + ((ch ^ ((n0 >> 1) & 3)) << 4)), "r"(hA) : "memory");
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pc + n1 * 64 + ((ch ^ ((n1 >> 1) & 3)) << 4)), "r"(hB) : "memory");
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pc + n2 * 64 + ((ch ^ ((n2 >> 1) & 3)) << 4)), "r"(lA) : "memory");
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pc + n3 * 64 + ((ch ^ ((n3 >> 1) & 3)) << 4)), "r"(lB) : "memory");
    }
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, x);
      l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (g == 0) {
      asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(mlw + (w * 8 + 2 * t) * 8), "f"(m0), "f"(l0) : "memory");
      asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(mlw + (w * 8 + 2 * t + 1) * 8), "f"(m1), "f"(l1)
                   : "memory");
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wg) : "memory");
  float2 sg = make_float2(0.f, 0.f);
  if (own) {
    const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&gr);
    sg = make_float2(__fdividef(1.f, 1.f + __expf(-gf.x)), __fdividef(1.f, 1.f + __expf(-gf.y)));
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  uint32_t A[NKS][4];
  float acc[4][8];
  {
    const int q = lane >> 3, i = lane & 7;
    const int rho = (i >> 1) + 8 * (i & 1) + 16 * (q & 1) + 4 * (q >> 1);
    const uint32_t vr = sb + Ly::OV + rho * 64 + ((wi ^ (((rho >> 1) & 1) | (((rho >> 3) & 1) << 1))) << 4);
#pragma unroll
    for (int u = 0; u < KS; u++) {
      {
        uint32_t done = 0;
        while (!done)
          asm volatile(
              "{\n .reg .pred P_;\n mbarrier.try_wait.parity.shared::cta.b64 P_, [%1], %2;\n selp.u32 %0, 1, 0, "
              "P_;\n}\n"
              : "=r"(done)
              : "r"(vbar + 8 * u), "r"(0)
              : "memory");
      }
#pragma unroll
      for (int ww = 0; ww < 4; ww++) {
        const int kk = ww * KS + u;
        uint32_t x0, x1, x2, x3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                     : "r"(vr + (4 * wg + ww) * Ly::VW + u * 2048)
                     : "memory");
        A[kk][0] = __byte_perm(x0, x1, 0x6420);
        A[kk][1] = __byte_perm(x0, x1, 0x7531);
        A[kk][2] = __byte_perm(x2, x3, 0x6420);
        A[kk][3] = __byte_perm(x2, x3, 0x7531);
      }
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int ww = 0; ww < 4; ww++) {
        const int kk = ww * KS + u;
        const uint64_t db = gdesc_sw64(pw + (kk >> 1) * 1024 + (kk & 1) * 32);
        float* d = acc[ww];
        if (u == 0)
          asm volatile(
              "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, "
              "0, 1, 1;\n"
              : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
              : "r"(A[kk][0]), "r"(A[kk][1]), "r"(A[kk][2]), "r"(A[kk][3]), "l"(db));
        else
          asm volatile(
              "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, "
              "1, 1, 1;\n"
              : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
              : "r"(A[kk][0]), "r"(A[kk][1]), "r"(A[kk][2]), "r"(A[kk][3]), "l"(db));
      }
    }
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  float fa[4], fb[4], MA = -INFINITY, MB = -INFINITY, LA = 0.f, LB = 0.f;
  {
    float2 ma[4], mb[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                   : "=f"(ma[k].x), "=f"(ma[k].y)
                   : "r"(mlw + ((4 * wg + k) * 8 + 2 * t) * 8)
                   : "memory");
      asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                   : "=f"(mb[k].x), "=f"(mb[k].y)
                   : "r"(mlw + ((4 * wg + k) * 8 + 2 * t + 1) * 8)
                   : "memory");
      MA = fmaxf(MA, ma[k].x);
      MB = fmaxf(MB, mb[k].x);
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
      fa[k] = ma[k].x == -INFINITY ? 0.f : ex2(ma[k].x - MA);
      fb[k] = mb[k].x == -INFINITY ? 0.f : ex2(mb[k].x - MB);
      LA += fa[k] * ma[k].y;
      LB += fb[k] * mb[k].y;
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
  for (int k = 0; k < 4; k++)
#pragma unroll
    for (int e = 0; e < 8; e++) asm volatile("" : "+f"(acc[k][e])::"memory");
#pragma unroll
  for (int kk = 0; kk < NKS; kk++)
#pragma unroll
    for (int e = 0; e < 4; e++) asm volatile("" ::"r"(A[kk][e]) : "memory");
  float oa0 = 0.f, oa1 = 0.f, ob0 = 0.f, ob1 = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    oa0 += fa[k] * (acc[k][0] + acc[k][4]);
    oa1 += fa[k] * (acc[k][2] + acc[k][6]);
    ob0 += fb[k] * (acc[k][1] + acc[k][5]);
    ob1 += fb[k] * (acc[k][3] + acc[k][7]);
  }
  {
    const int pi = 2 * s + wg;
    const bool mlw0 = wi == 0 && g == 0;
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int h = 2 * t + e, ow = Ly::owner(h), hl = h - Ly::first(ow);
      const uint32_t ia = inb + (uint32_t)(((pi * HMX + hl) * 64 + 16 * wi + 2 * g) * 4),
                     ma = mlb + (uint32_t)((pi * HMX + hl) * 8);
      {
        uint32_t ra, rm, rb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(ia), "r"(ow));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(bar), "r"(ow));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(ra),
                     "r"(__float_as_uint(e ? ob0 : oa0)), "r"(__float_as_uint(e ? ob1 : oa1)), "r"(rb)
                     : "memory");
        if (mlw0) {
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rm) : "r"(ma), "r"(ow));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(rm),
                       "r"(__float_as_uint(e ? MB : MA)), "r"(__float_as_uint(e ? LB : LA)), "r"(rb)
                       : "memory");
        }
      }
    }
  }
  const int hh = w;
  if (Ly::owner(hh) != s) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    return;
  }
  const int hl = hh - Ly::first(s);
  {
    uint32_t done = 0;
    while (!done)
      asm volatile(
          "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 %0, "
          "1, 0, P_;\n}\n"
          : "=r"(done)
          : "r"(bar), "r"(0)
          : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  constexpr int NPI = 2 * C;
  float2 pm[NPI], pv[NPI];
  float Mt = -INFINITY;
#pragma unroll
  for (int k = 0; k < NPI; k++) {
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(pm[k].x), "=f"(pm[k].y)
                 : "r"(mlb + (uint32_t)(k * HMX + hl) * 8u)
                 : "memory");
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(pv[k].x), "=f"(pv[k].y)
                 : "r"(inb + (uint32_t)((k * HMX + hl) * 64 + 2 * lane) * 4u)
                 : "memory");
    Mt = fmaxf(Mt, pm[k].x);
  }
  float Lt = 0.f;
  float2 a2 = make_float2(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < NPI; k++) {
    const float wt = pm[k].x == -INFINITY ? 0.f : ex2(pm[k].x - Mt);
    Lt += wt * pm[k].y;
    a2.x += wt * pv[k].x;
    a2.y += wt * pv[k].y;
  }
  float ss = a2.x * a2.x + a2.y * a2.y;
#pragma unroll
  for (int x = 1; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
  const float inv = __fdividef(p.vsc, Lt);
  const float sc2 = inv * rsqrtf(ss * (inv * inv) / D + 1e-5f);
  const __nv_bfloat162 ob = __floats2bfloat162_rn(a2.x * sc2 * sg.x, a2.y * sc2 * sg.y);
  *(__nv_bfloat162*)(p.out + (size_t)b * 1024 + (8 * hk + hh) * D + 2 * lane) = ob;
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

#define BDS_NUM_ATTRS 2
template <int C>
static cudaLaunchConfig_t bds_cfg(int B, cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * 2 * C);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = BdsL<C>::SMEM;
  cfg.stream = st;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = BDS_NUM_ATTRS;
  return cfg;
}
template <int C>
static int64_t bds_prep(int B) {
  TORCH_CHECK(
      cudaFuncSetAttribute(okl_bds<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, BdsL<C>::SMEM) == cudaSuccess,
      "bds: smem attribute");
  cudaLaunchAttribute at[BDS_NUM_ATTRS];
  cudaLaunchConfig_t cfg = bds_cfg<C>(B, 0, at);
  int n = 0;
  TORCH_CHECK(cudaOccupancyMaxActiveClusters(&n, (void*)okl_bds<C>, &cfg) == cudaSuccess,
              "bds: cluster occupancy query");
  return n;
}
int64_t prep_bds(int64_t C, int64_t B) {
  TORCH_CHECK(C == 2 || C == 3, "bds: cluster size ", C);
  return C == 2 ? bds_prep<2>((int)B) : bds_prep<3>((int)B);
}
template <int C>
static cudaError_t bds_launch(const BP& p, int B, cudaStream_t st) {
  cudaLaunchAttribute at[BDS_NUM_ATTRS];
  cudaLaunchConfig_t cfg = bds_cfg<C>(B, st, at);
  return cudaLaunchKernelEx(&cfg, okl_bds<C>, p);
}
void run_bds(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
             torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, double theta, double kvs, double qk, int64_t W,
             int64_t C
) {
  TORCH_CHECK(C == 2 || C == 3, "bds: cluster size ", C);
  BP p = {};
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.loc = (const long long*)loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr();
  p.vc = (uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>();
  p.seq = seq.data_ptr<int>();
  p.invf = invf.data_ptr<float>();
  p.out = (__nv_bfloat16*)ob.data_ptr();
  p.maxp = (int)pt.size(1);
  p.W = (int)W;
  p.theta = (float)theta;
  p.kinv = (float)(1.0 / kvs);
  p.vinv = (float)(1.0 / kvs);
  p.qk = (float)qk;
  p.vsc = (float)kvs;
  TORCH_CHECK(p.qk > 0.f, "bds: the logit scale must be positive");  // maxima are taken on unscaled scores
  const int B = (int)seq.size(0);
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const cudaError_t e = C == 2 ? bds_launch<2>(p, B, st) : bds_launch<3>(p, B, st);
  TORCH_CHECK(e == cudaSuccess, "bds launch: ", cudaGetErrorString(e));
}
"""
)
bds_NAME = "attn_decode_sliding_batched_r4e"
bds_BANDS = (2, 32)


def bds_cluster_size(batch):
    """Key splits per (request, KV head): 3 to batch 16, 2 above (the scored batches' tuning: 3 at 16, 2 at 32)."""
    return 3 if batch <= 16 else 2


bds_DECL = (
    "int64_t prep_bds(int64_t C, int64_t B); void run_bds(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, "
    "torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, double theta, "
    "double kvs, "
    "double qk, int64_t W, int64_t C{});"
)


def bds__load(name, defines=(), decl_extra=""):
    return load_inline(
        name,
        cpp_sources=bds_DECL.format(decl_extra),
        cuda_sources=bds_CUDA,
        functions=["prep_bds", "run_bds"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def bds_build(*, pdl=False):
    """The extension, compiled (no GPU query); pdl: the PDL form."""
    if pdl:
        return bds__load(bds_NAME + "_pdlw", ["-DMUSE_PDL"])
    return bds__load(bds_NAME)


def bds_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already), its launch attributes, the co-residency check
    of the batch's clusters, the RoPE table."""
    if (
        not bds_BANDS[0] <= limits.batch <= bds_BANDS[1]
        or (limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size)
        != (1, 16, 2, 64, 1)
        or not 0 < limits.window <= 2048
    ):
        raise ValueError(f"bds: {limits} is outside decode 2 .. 32 sliding")
    ext = bds_build(pdl=pdl) if ext is None else ext
    B, C = limits.batch, bds_cluster_size(limits.batch)
    occ = ext.prep_bds(C, B)
    if occ < 2 * B:
        raise RuntimeError("bds: %d co-resident clusters < %d" % (occ, 2 * B))
    return {"ext": ext, "C": C, "invf": rope_invf(limits.rope_theta, limits.device)}


def bds_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [B, 1, 1024]."""
    cfg = x["config"]
    ks = float(cfg["kv_scale"])
    state["ext"].run_bds(
        x["qkv"],
        x["cache_loc"],
        x["k_cache"],
        x["v_cache"],
        x["page_table"],
        x["seq_lens"],
        state["invf"],
        out,
        float(cfg["rope_theta"]),
        ks,
        float(cfg["sm_scale"]) * ks * LOG2E * float(cfg["qk_scale_factor"]),
        int(cfg["window"]),
        state["C"],
    )
    return out


# ==== vc: verify 16|sliding, verify 32|sliding ====
# verify 16|sliding and verify 32|sliding, and every batch 2 .. 32 (serving's verify batches): gated GQA attention
# of B requests' 8 new tokens (q_len 8, 16 query / 2 KV heads of 64, page size 1, a sliding window of at most 2048 keys)
# over the FP8 KV cache, the new tokens' K / V written to the cache, RMSNorm and the sigmoid gate: bf16 out [B, 8,
# 1024].
#
# How: the 8 tokens x 8 query heads of a KV head are the 64 rows of every wgmma; Q K^T on m64n128k32 / m64n8k32 e4m3
# wgmmas with FP32 accumulators, P V on m64n64k32 e4m3 (FP32 accumulators) with E4M3 P from registers; partials pushed
# with st.async to the token owners in the cluster and folded in a fixed order, then RMSNorm and the gate. Batch 16:
# okl_vcw, one cluster of 8 CTAs of ONE warpgroup (128 threads) per (request, KV head), each CTA a chunk in two 128-key
# steps, the query work split by token over the ranks (256 small CTAs: every SM busy, each CTA's chain on its own
# scheduler share); each step's K rows are requested before its V rows (step 0 starts on the first wave's K half and
# transposes V after its softmax). Batch 32: okl_vc (2 CTAs of 512 threads per (request, KV head), warpgroup pairs
# taking turns on the softmax): okl_vcw's 64 clusters at 4 CTAs / SM are not all co-resident (63; one second wave). The
# CUDA source's header has the details. Other batches: okl_vcw to batch 16, okl_vc above (a sweep at every serving batch
# beat SGLang 2.2-2.9x).
#
# Licence: Apache License 2.0. Built on the design of lee101/openkernels attention v45
# (https://github.com/lee101/openkernels, commit b962743, Copyright (c) lee101, Apache License 2.0; the repository's
# LICENSE names no other holder) by the Open Kernel Lab.

vc_CUDA = (
    r"""// Built on lee101/openkernels attention v45 by the Open Kernel Lab, Apache-2.0; see the file header.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
"""
    + COMMON_CUH
    + r"""
#define VC_WG_S(d)                                                                                            \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),  \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define VC_WG_D                                                                                                      \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%" \
  "30,%31}"
template <int ACC>
__device__ __forceinline__ void vc_ss128(float* d, uint64_t da, uint64_t db) {
  if constexpr (ACC == 0)
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
        "29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%"
        "56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1;\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]),
          "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]),
          "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]),
          "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]),
          "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]),
          "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]),
          "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]),
          "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
        : "l"(da), "l"(db));
  else
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
        "29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%"
        "56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
          "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
          "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
          "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
          "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
          "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
          "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db));
}
__device__ __forceinline__ void vc_rs64(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " VC_WG_D
               ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
               : VC_WG_S(d)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
__device__ __forceinline__ void vc_packP8(const float* s, uint32_t* pa) {
#pragma unroll
  for (int c = 0; c < 2; c++) {
    pa[4 * c + 0] = pk8(s[16 * c + 0], s[16 * c + 1], s[16 * c + 4], s[16 * c + 5]);
    pa[4 * c + 1] = pk8(s[16 * c + 2], s[16 * c + 3], s[16 * c + 6], s[16 * c + 7]);
    pa[4 * c + 2] = pk8(s[16 * c + 8], s[16 * c + 9], s[16 * c + 12], s[16 * c + 13]);
    pa[4 * c + 3] = pk8(s[16 * c + 10], s[16 * c + 11], s[16 * c + 14], s[16 * c + 15]);
  }
}
__device__ __forceinline__ uint32_t vc_sw64(int r, int c) { return (uint32_t)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); }
__device__ __forceinline__ uint32_t vc_vrow(int r, int c) { return vc_sw64(r ^ ((r >> 3) & 1), c); }
__device__ __forceinline__ uint32_t vc_la(int w, int lane) {
  const int ar = lane & 7, am = lane >> 3;
  return vc_vrow(16 * w + 8 * (ar & 1) + 2 * (ar >> 1) + (am & 1), am >> 1);
}
__device__ __forceinline__ uint32_t vc_sa(int w, int lane) {
  const int sr = lane & 7, sm = lane >> 3, d = 16 * (sm >> 1) + 4 * (sr >> 1) + (sr & 1) + 2 * ((sm & 1) ^ (sr >> 2));
  return (uint32_t)(d * 64 + ((w ^ ((d >> 1) & 3)) << 4));
}
__device__ __forceinline__ void vc_vt(uint32_t vrows, uint32_t vt, uint32_t la_off, uint32_t sa_off) {
  const uint32_t la = vrows + la_off, s0 = (threadIdx.x & 2) ? 0x7362u : 0x5140u, s1 = s0 ^ 0x2222u;
  uint32_t x[8], y[8];
  ldsm4(la, x);
  ldsm4(la ^ 32u, x + 4);
#pragma unroll
  for (int q = 0; q < 4; q++) {
    y[2 * q] = __byte_perm(x[2 * q], x[2 * q + 1], s0);
    y[2 * q + 1] = __byte_perm(x[2 * q], x[2 * q + 1], s1);
  }
  stsm4t(vt + sa_off, y);
  stsm4t(vt + sa_off + 2048, y + 4);
}
struct VCP {
  const uint8_t* kc;
  const uint8_t* vc;
  const int* pt;
  const int* seq;
  const __nv_bfloat16* qkv;
  const long long* loc;
  const float* invf;
  __nv_bfloat16* ob;
  uint8_t* kcw;
  uint8_t* vcw;
  int maxp, W;
  long long nrows;
  float theta, kinv, vinv, vscale, qk;
};
struct VCL {
  static constexpr int NSP = 2, N1 = 128, KPW = 128 + N1, NQ = 4 * NSP, TOKMAX = (8 + NSP - 1) / NSP;
  static constexpr uint32_t K = 0;
  static constexpr uint32_t V = 4u * KPW * 64;
  static constexpr uint32_t VT = 2 * V;
  static constexpr uint32_t QS = VT + 32768u;
  static constexpr uint32_t NTK = QS + 4096u;
  static constexpr uint32_t NTV = NTK + 512u;
  static constexpr uint32_t NTVT = NTV + 2048u;
  static constexpr uint32_t ROPE = NTVT + 4096u;
  static constexpr uint32_t INB = ROPE + 2048u;
  static constexpr uint32_t ML = INB + TOKMAX * 8 * NQ * 128;
  static constexpr uint32_t GATE = ML + TOKMAX * 8 * NQ * 8;
  static constexpr uint32_t BAR = GATE + TOKMAX * 1024;
  static constexpr int SMEM = (int)BAR + 128 + 1024;
};
__device__ __forceinline__ void vc_mbw(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok)
                 : "r"(bar), "r"(ph)
                 : "memory");
  } while (!ok);
}
__device__ __forceinline__ float vc_lo(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float vc_hi(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }
template <bool FIRST, bool LST, class F, class G>
__device__ __forceinline__ void vc_step(F&& mid, G&& post, float* o, float* mrow, float* lrow, uint32_t kb, uint32_t vb,
                                        uint32_t vt, uint64_t dQ, uint32_t sb_ntk, uint32_t sb_ntvt, uint32_t la_off,
                                        uint32_t sa_off, int s0k, int n, int cs, int seq, int W, int lo7, bool NTW,
                                        float qk, int w, int t, int wq) {
  constexpr int NK = 128;
  float sv[NK / 2], sn8[4];
  const uint64_t dK = gdesc_sw64(kb);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  vc_ss128<0>(sv, dQ, dK);
  vc_ss128<1>(sv, dQ + 2, dK + 2);
  if constexpr (LST) {
    const uint64_t dN = gdesc_sw64(sb_ntk);
    ss8<0>(sn8, dQ, dN);
    ss8<1>(sn8, dQ + 2, dN + 2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  vc_vt(vb, vt, la_off, sa_off);
  vc_vt(vb + 4096u, vt + 4096u, la_off, sa_off);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V^T (generic stmatrix) -> wgmma
  mid();
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wq) : "memory");  // this warpgroup's V^T tile complete
  asm volatile("bar.sync %0, 512;\n" ::"r"(8 + (wq >> 1)) : "memory");
  const bool hm = n < s0k + NK || (cs + s0k) < lo7;
  const int hrel = n - s0k;
  const bool edge = lo7 - (cs + s0k) <= 8 && hrel >= NK - 8;
  float sc[2], rsum[2], bm[2], nmf[2];
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int jt = 2 * w + hh, loj = max(0, seq + jt - W + 1);
    if (hm) {
      if (edge) {
        const int lrel = loj - (cs + s0k);
#pragma unroll
        for (int e = 0; e < 2; e++) {
          if (2 * t + e < lrel) sv[2 * hh + e] = -INFINITY;
          if (NK - 8 + 2 * t + e >= hrel) sv[4 * (NK / 8 - 1) + 2 * hh + e] = -INFINITY;
        }
      } else {
#pragma unroll
        for (int j = 0; j < NK / 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int sl = s0k + 8 * j + 2 * t + e;
            if (!(sl < n && cs + sl >= loj)) sv[4 * j + 2 * hh + e] = -INFINITY;
          }
      }
    }
    if constexpr (LST) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int i = 2 * t + e;
        if (!(NTW && i <= jt && seq + i >= loj)) sn8[2 * hh + e] = -INFINITY;
      }
    }
    float a[NK / 8];
#pragma unroll
    for (int j = 0; j < NK / 8; j++) a[j] = fmaxf(sv[4 * j + 2 * hh], sv[4 * j + 2 * hh + 1]);
#pragma unroll
    for (int j = 0; j < NK / 16; j++) a[j] = fmaxf(a[j], a[j + NK / 16]);
#pragma unroll
    for (int j = 0; j < NK / 32; j++) a[j] = fmaxf(a[j], a[j + NK / 32]);
#pragma unroll
    for (int j = 0; j < NK / 64; j++) a[j] = fmaxf(a[j], a[j + NK / 64]);
    a[0] = fmaxf(a[0], a[1]);
    if constexpr (LST) a[0] = fmaxf(a[0], fmaxf(sn8[2 * hh], sn8[2 * hh + 1]));
    bm[hh] = a[0];
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 1));
#pragma unroll
  for (int hh = 0; hh < 2; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 2));
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const float mn = fmaxf(mrow[hh], bm[hh] == -INFINITY ? -INFINITY : bm[hh] * qk);
    nmf[hh] = mn == -INFINITY ? 0.f : mn;
    sc[hh] = ex2(mrow[hh] - nmf[hh]);
    mrow[hh] = mn;
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
#pragma unroll
    for (int j = 0; j < NK / 8; j++)
#pragma unroll
      for (int e = 0; e < 2; e++) sv[4 * j + 2 * hh + e] = ex2(fmaf(sv[4 * j + 2 * hh + e], qk, -nmf[hh]));
    if constexpr (LST) {
      sn8[2 * hh] = ex2(fmaf(sn8[2 * hh], qk, -nmf[hh]));
      sn8[2 * hh + 1] = ex2(fmaf(sn8[2 * hh + 1], qk, -nmf[hh]));
    }
  }
  if (!LST || (wq >> 1) == 0) asm volatile("bar.arrive %0, 512;\n" ::"r"(8 + ((wq >> 1) ^ 1)) : "memory");
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    float a[NK / 8];
#pragma unroll
    for (int j = 0; j < NK / 8; j++) a[j] = sv[4 * j + 2 * hh] + sv[4 * j + 2 * hh + 1];
    if constexpr (LST) a[0] += sn8[2 * hh] + sn8[2 * hh + 1];
#pragma unroll
    for (int j = 0; j < NK / 16; j++) a[j] += a[j + NK / 16];
#pragma unroll
    for (int j = 0; j < NK / 32; j++) a[j] += a[j + NK / 32];
#pragma unroll
    for (int j = 0; j < NK / 64; j++) a[j] += a[j + NK / 64];
    a[0] += a[1];
    rsum[hh] = a[0];
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) rsum[hh] += __shfl_xor_sync(0xffffffffu, rsum[hh], 1);
#pragma unroll
  for (int hh = 0; hh < 2; hh++) rsum[hh] += __shfl_xor_sync(0xffffffffu, rsum[hh], 2);
  uint32_t pa[NK / 8], pan[4];
  vc_packP8(sv, pa);
  vc_packP8(sv + 32, pa + 8);
  if constexpr (!FIRST) asm volatile("fence.acq_rel.cta;" ::: "memory");
  post();
  if constexpr (!FIRST) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      o[4 * j] *= sc[0];
      o[4 * j + 1] *= sc[0];
      o[4 * j + 2] *= sc[1];
      o[4 * j + 3] *= sc[1];
    }
    lrow[0] *= sc[0];
    lrow[1] *= sc[1];
  }
  lrow[0] += rsum[0];
  lrow[1] += rsum[1];
  const uint64_t dV = gdesc_sw64(vt);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  vc_rs64(o, pa, dV, FIRST ? 0 : 1);
  vc_rs64(o, pa + 4, dV + 2, 1);
  vc_rs64(o, pa + 8, dV + 256, 1);
  vc_rs64(o, pa + 12, dV + 256 + 2, 1);
  if constexpr (LST) {
    pan[0] = pk8(sn8[0], sn8[1], 0.f, 0.f);
    pan[1] = pk8(sn8[2], sn8[3], 0.f, 0.f);
    pan[2] = 0u;
    pan[3] = 0u;
    vc_rs64(o, pan, gdesc_sw64(sb_ntvt), 1);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}
__global__ void __launch_bounds__(512, 1) okl_vc(VCP p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");  // the producer grid is complete and visible
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  using Ly = VCL;
  constexpr int NSP = Ly::NSP, N1 = Ly::N1, KPW = Ly::KPW, NQ = Ly::NQ;
  static_assert(NQ * (128 + N1) >= 2047, "chunks must cover a 2047-key history");
  const int tid = threadIdx.x, lane = tid & 31, wq = tid >> 7, wt = tid & 127, w = wt >> 5, g = lane >> 2, t = lane & 3;
  const int c = (int)blockIdx.x % NSP, bh = (int)blockIdx.x / NSP, b = bh >> 1, h = bh & 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0a = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sb = (s0a + 1023u) & ~1023u;
  const bool LAST = c == NSP - 1;
  const int tok0 = (8 * c + NSP - 1) / NSP, ntok = (8 * (c + 1) + NSP - 1) / NSP - tok0;
  const int seq = p.seq[b];
  const uint32_t bfull = sb + Ly::BAR, binb = sb + Ly::BAR + 64;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 8; s++)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 512;\n" ::"r"(bfull + 8 * s) : "memory");
    const uint32_t tx = (uint32_t)(ntok * 8 * (NQ - 4) / 2 * 136);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(binb + 8 * i) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(binb + 8 * i), "r"(tx) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const int qrow = tid >> 3, d8 = tid & 7, qtok = qrow >> 3;
  const uint4 qa = *(const uint4*)(p.qkv + ((size_t)b * 8 + qtok) * 2304 + (8 * h + (qrow & 7)) * 64 + 8 * d8);
  const bool NTP = LAST && tid < 64;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  long long locv = 0;
  if (NTP) {
    const __nv_bfloat16* krow = p.qkv + ((size_t)b * 8 + qrow) * 2304;
    kraw = *(const uint4*)(krow + (16 + h) * 64 + 8 * d8);
    vraw = *(const uint4*)(krow + (18 + h) * 64 + 8 * d8);
    locv = p.loc[b * 8 + qrow];
  }
  const bool fin = tid < ntok * 64;
  const int fr = tid >> 3, fu = tid & 7, ftok = tok0 + (fr >> 3), fqh = fr & 7;
  if (tid < ntok * 64) {
    const __nv_bfloat16* gs =
        p.qkv + ((size_t)b * 8 + tok0 + (tid >> 6)) * 2304 + 20 * 64 + 8 * h * 64 + 8 * (tid & 63);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sb + Ly::GATE + tid * 16), "l"(gs) : "memory");
  }
  const float ivt = tid < 256 ? __ldg(p.invf + (tid & 31)) : 0.f;
  const int W = p.W, lo0 = max(0, seq - W + 1), H = seq - lo0;
  const int* ptb = p.pt + (size_t)b * p.maxp;
  int rl[2][4];
#pragma unroll
  for (int s = 0; s < 2; s++)
#pragma unroll
    for (int q4 = 0; q4 < 4; q4++) {
      const int q2 = 4 * c + q4, cs2 = lo0 + H * q2 / NQ, n2 = lo0 + H * (q2 + 1) / NQ - cs2;
      const int kk = 128 * s + (tid >> 2);
      rl[s][q4] = kk < n2 ? __ldg(ptb + cs2 + kk) : -1;
    }
  if (tid < 256) {
    float sn = 0.f, cs2 = 1.f;
    if (p.theta > 0.f) rope_cs2(ivt, seq + (tid >> 5), sn, cs2);
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(sb + Ly::ROPE + tid * 8), "f"(cs2), "f"(sn) : "memory");
  }
  if (tid < 416)
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(sb + Ly::NTK + tid * 16), "r"(0u) : "memory");
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  auto issue = [&](const int s, const int q_begin, const int q_end) {
#pragma unroll
    for (int q4 = 0; q4 < 4; q4++) {
      if (q4 < q_begin || q4 >= q_end) continue;
      const int rv = rl[s][q4], rw = (rv >= 0 && (long long)rv < p.nrows) ? rv : -1;
      const uint32_t kt = sb + Ly::K + (uint32_t)(q4 * KPW + 128 * s) * 64u;
      const int kr = tid >> 2, ch = tid & 3;
      const uint32_t dd = kt + vc_sw64(kr, ch);
      const size_t off = (size_t)max(rw, 0) * 128 + h * 64 + ch * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dd), "l"(p.kc + off), "r"(rw >= 0 ? 16 : 0)
                   : "memory");
      asm volatile(
          "cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((dd + Ly::V) ^ (uint32_t)((tid >> 5 & 1) << 6)),
          "l"(p.vc + off), "r"(rw >= 0 ? 16 : 0)
          : "memory");
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bfull + 8 * (4 * s + q4)) : "memory");
    }
  };
  {
    float x[8], ss = 0.f;
    const uint32_t qw[4] = {qa.x, qa.y, qa.z, qa.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      x[2 * j] = vc_lo(qw[j]);
      x[2 * j + 1] = vc_hi(qw[j]);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss / 64 + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; i++) x[i] *= rn;
    if (p.theta > 0.f) {
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        float4 r4;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(r4.x), "=f"(r4.y), "=f"(r4.z), "=f"(r4.w)
                     : "r"(sb + Ly::ROPE + (qtok * 32 + 4 * d8 + i) * 8));
        float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * r4.x - o * r4.y;
        x[2 * i + 1] = e * r4.y + o * r4.x;
        e = x[2 * i + 2];
        o = x[2 * i + 3];
        x[2 * i + 2] = e * r4.z - o * r4.w;
        x[2 * i + 3] = e * r4.w + o * r4.z;
      }
    }
    const uint32_t q0 = f8x4(x[0], x[1], x[2], x[3]), q1 = f8x4(x[4], x[5], x[6], x[7]);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(sb + Ly::QS + vc_sw64(qrow, d8 >> 1) + (d8 & 1) * 8),
                 "r"(q0), "r"(q1)
                 : "memory");
  }
  issue(0, 0, 4);
  if (NTP) {
    float k[8], v[8], s2 = 0.f;
    const uint32_t kw[4] = {kraw.x, kraw.y, kraw.z, kraw.w}, vw[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      k[2 * j] = vc_lo(kw[j]);
      k[2 * j + 1] = vc_hi(kw[j]);
      v[2 * j] = vc_lo(vw[j]);
      v[2 * j + 1] = vc_hi(vw[j]);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) s2 += k[i] * k[i];
    s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
    const float kr = rsqrtf(s2 / 64 + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; i++) k[i] *= kr;
    if (p.theta > 0.f) {
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        float4 r4;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(r4.x), "=f"(r4.y), "=f"(r4.z), "=f"(r4.w)
                     : "r"(sb + Ly::ROPE + (qrow * 32 + 4 * d8 + i) * 8));
        float e = k[2 * i], o = k[2 * i + 1];
        k[2 * i] = e * r4.x - o * r4.y;
        k[2 * i + 1] = e * r4.y + o * r4.x;
        e = k[2 * i + 2];
        o = k[2 * i + 3];
        k[2 * i + 2] = e * r4.z - o * r4.w;
        k[2 * i + 3] = e * r4.w + o * r4.z;
      }
    }
    const uint32_t k0 = f8x4(k[0] * p.kinv, k[1] * p.kinv, k[2] * p.kinv, k[3] * p.kinv),
                   k1 = f8x4(k[4] * p.kinv, k[5] * p.kinv, k[6] * p.kinv, k[7] * p.kinv);
    const uint32_t v0 = f8x4(v[0] * p.vinv, v[1] * p.vinv, v[2] * p.vinv, v[3] * p.vinv),
                   v1 = f8x4(v[4] * p.vinv, v[5] * p.vinv, v[6] * p.vinv, v[7] * p.vinv);
    const size_t lc = (size_t)locv * 128 + h * 64 + 8 * d8;
    *(uint2*)(p.kcw + lc) = make_uint2(k0, k1);
    *(uint2*)(p.vcw + lc) = make_uint2(v0, v1);
    const uint32_t so = vc_sw64(qrow, d8 >> 1) + (d8 & 1) * 8;
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(sb + Ly::NTK + so), "r"(k0), "r"(k1) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(sb + Ly::NTV + so), "r"(v0), "r"(v1) : "memory");
    asm volatile("bar.sync 7, 64;\n" ::: "memory");  // the 8 new rows are in the NTV tile
    vc_vt(sb + Ly::NTV, sb + Ly::NTVT, vc_la(tid >> 5, lane), vc_sa(tid >> 5, lane));
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // Q, new-key tiles (generic stores) -> wgmma
  __syncthreads();
  const int q = 4 * c + wq, cs = lo0 + H * q / NQ, n = lo0 + H * (q + 1) / NQ - cs;
  uint32_t la_off, sa_off;
  la_off = vc_la(w, lane);
  sa_off = vc_sa(w, lane);
  const uint64_t dQ = gdesc_sw64(sb + Ly::QS);
  const int lo7 = max(0, seq + 7 - W + 1);
  const bool NTW = LAST && wq == 3;
  float o[32], lrow[2] = {0.f, 0.f}, mrow[2] = {-INFINITY, -INFINITY};
  const uint32_t kb0 = sb + Ly::K + (uint32_t)(wq * KPW) * 64u, vt = sb + Ly::VT + wq * 8192u;
  if (wq >= 2) asm volatile("bar.arrive 8, 512;\n" ::: "memory");  // pair {0, 1} takes the first softmax turn
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  vc_mbw(bfull + 8 * wq, 0u);
  if (tid >= 256) issue(1, 0, 2);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  vc_step<true, false>(
      [&]() {
        if (tid < 256) issue(1, 0, 2);
      },
      [&]() { issue(1, 2, 4); }, o, mrow, lrow, kb0, kb0 + Ly::V, vt, dQ, sb + Ly::NTK, sb + Ly::NTVT, la_off, sa_off,
      0, n, cs, seq, W, lo7, NTW, p.qk, w, t, wq);
  vc_mbw(bfull + 8 * (4 + wq), 0u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  vc_step<false, true>([]() {}, []() {}, o, mrow, lrow, kb0 + 8192u, kb0 + 8192u + Ly::V, vt, dQ, sb + Ly::NTK,
                       sb + Ly::NTVT, la_off, sa_off, 128, n, cs, seq, W, lo7, NTW, p.qk, w, t, wq);
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int tk = 2 * w + hh, own = (tk * NSP) / 8, lt = tk - (8 * own + NSP - 1) / NSP;
    const float l = lrow[hh], il = l > 0.f ? __fdividef(1.f, l) : 0.f;
    uint32_t hv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const __half2 h2 = __floats2half2_rn(o[4 * j + 2 * hh] * il, o[4 * j + 2 * hh + 1] * il);
      hv[j] = *(const uint32_t*)&h2;
    }
    const uint32_t slot = (uint32_t)((lt * 8 + g) * NQ + q);
    const uint32_t ra = sb + Ly::INB + slot * 128u + t * 32u, rm = sb + Ly::ML + slot * 8u;
    if (own == c) {
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(ra), "r"(hv[0]), "r"(hv[1]), "r"(hv[2]), "r"(hv[3])
                   : "memory");
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(ra + 16u), "r"(hv[4]), "r"(hv[5]), "r"(hv[6]),
                   "r"(hv[7])
                   : "memory");
      if (t == 0) asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(rm), "f"(mrow[hh]), "f"(l) : "memory");
    } else {
      uint32_t xa, xm, xb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xa) : "r"(ra), "r"(own));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xb) : "r"(binb + 8u * (wq >> 1)), "r"(own));
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(xa),
          "r"(hv[0]), "r"(hv[1]), "r"(hv[2]), "r"(hv[3]), "r"(xb)
          : "memory");
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(xa + 16u),
          "r"(hv[4]), "r"(hv[5]), "r"(hv[6]), "r"(hv[7]), "r"(xb)
          : "memory");
      if (t == 0) {
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xm) : "r"(rm), "r"(own));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(xm),
                     "r"(__float_as_uint(mrow[hh])), "r"(__float_as_uint(l)), "r"(xb)
                     : "memory");
      }
    }
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  const uint32_t fs = (uint32_t)fr * NQ;
  float Mf = -INFINITY, Lf = 0.f, af[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  auto fold = [&](const int pb) {
    float m2[NQ / 2], l2[NQ / 2], Mp = -INFINITY;
#pragma unroll
    for (int i = 0; i < NQ / 2; i++) {
      const int k = 4 * (i >> 1) + 2 * pb + (i & 1);
      asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                   : "=f"(m2[i]), "=f"(l2[i])
                   : "r"(sb + Ly::ML + (fs + k) * 8u)
                   : "memory");
      Mp = fmaxf(Mp, m2[i]);
    }
    const float Mn = fmaxf(Mf, Mp), so = Mf == -INFINITY ? 0.f : ex2(Mf - Mn);
    Lf *= so;
#pragma unroll
    for (int i = 0; i < 8; i++) af[i] *= so;
#pragma unroll
    for (int i = 0; i < NQ / 2; i++) {
      const int k = 4 * (i >> 1) + 2 * pb + (i & 1);
      uint4 u;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
                   : "r"(sb + Ly::INB + (fs + k) * 128u + fu * 16u)
                   : "memory");
      const float wk = m2[i] == -INFINITY ? 0.f : ex2(m2[i] - Mn) * l2[i];
      Lf += wk;
      const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        const float2 x = __half22float2(*(const __half2*)&uw[jj]);
        af[2 * jj] = fmaf(wk, x.x, af[2 * jj]);
        af[2 * jj + 1] = fmaf(wk, x.y, af[2 * jj + 1]);
      }
    }
    Mf = Mn;
  };
  auto inbox_wait = [&](const uint32_t bar) {
    uint32_t done = 0;
    while (!done)
      asm volatile(
          "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 %0, "
          "1, 0, P_;\n}\n"
          : "=r"(done)
          : "r"(bar), "r"(0)
          : "memory");
  };
  const int d0 = 32 * (fu & 1) + 2 * (fu >> 1);
  float sg[8];
  if (wq < 2) {
    asm volatile("bar.sync 10, 256;\n" ::: "memory");  // pair {0, 1}'s local partials, gate rows
    if (fin) {
      const uint32_t ga = sb + Ly::GATE + (uint32_t)(fr >> 3) * 1024u + (uint32_t)(fqh * 64 + d0) * 2u;
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        uint32_t gv;
        asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(gv) : "r"(ga + 16u * jj) : "memory");
        sg[2 * jj] = __fdividef(1.f, 1.f + __expf(-vc_lo(gv)));
        sg[2 * jj + 1] = __fdividef(1.f, 1.f + __expf(-vc_hi(gv)));
      }
    }
    inbox_wait(binb);
    if (fin) fold(0);
  }
  __syncthreads();
  inbox_wait(binb + 8);
  if (fin) {
    fold(1);
    const float inv = __fdividef(p.vscale, Lf);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      af[i] *= inv;
      ss += af[i] * af[i];
    }
#pragma unroll
    for (int x = 1; x < 8; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
    const float rn = rsqrtf(ss / 64 + 1e-5f);
    __nv_bfloat16* dst = p.ob + ((size_t)b * 8 + ftok) * 1024 + (8 * h + fqh) * 64 + d0;
#pragma unroll
    for (int jj = 0; jj < 4; jj++)
      *(__nv_bfloat162*)(dst + 8 * jj) =
          __floats2bfloat162_rn(af[2 * jj] * rn * sg[2 * jj], af[2 * jj + 1] * rn * sg[2 * jj + 1]);
  }
}
struct VWL {
  static constexpr int NR = 8;
  static constexpr uint32_t K = 0;
  static constexpr uint32_t V = 16384;
  static constexpr uint32_t VT = 32768;
  static constexpr uint32_t QS = 40960;
  static constexpr uint32_t NTK = 45056;
  static constexpr uint32_t NTV = 45568;
  static constexpr uint32_t NTVT = 47616;
  static constexpr uint32_t BAR = 51712;
  static constexpr uint32_t INB = K;
  static constexpr uint32_t ML = V;
  static constexpr int SMEM = (int)BAR + 64 + 1024;
};
template <bool FIRST, class F>
__device__ __forceinline__ void vw_step(F&& mid, float* o, float* mrow, float* lrow, uint32_t kb, uint32_t vb,
                                        uint32_t bv, uint32_t vt, uint64_t dQ, uint32_t sb_ntk, uint32_t sb_ntvt,
                                        uint32_t la_off, uint32_t sa_off, int s0k, int cs, int seq, int W, int lo7,
                                        bool NTW, float qk, int w, int t) {
  constexpr int NK = 128;
  float sv[NK / 2], sn8[4];
  const uint64_t dK = gdesc_sw64(kb);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  vc_ss128<0>(sv, dQ, dK);
  vc_ss128<1>(sv, dQ + 2, dK + 2);
  if (!FIRST && NTW) {
    const uint64_t dN = gdesc_sw64(sb_ntk);
    ss8<0>(sn8, dQ, dN);
    ss8<1>(sn8, dQ + 2, dN + 2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  if constexpr (!FIRST) {
    vc_mbw(bv, 0u);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");  // step 0's PV (reads the V^T tile) done
    vc_vt(vb, vt, la_off, sa_off);
    vc_vt(vb + 4096u, vt + 4096u, la_off, sa_off);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V^T (generic stmatrix) -> wgmma
  }
  mid();
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  if constexpr (!FIRST)
    asm volatile("bar.sync 1, 128;\n" ::
                     : "memory");        // the V^T tile complete
  const bool hm = (cs + s0k) < lo7, lj8 = lo7 - (cs + s0k) <= 8;
  float sc[2], rsum[2], bm[2], nmf[2];
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int jt = 2 * w + hh, loj = max(0, seq + jt - W + 1);
    if (hm) {
      if (lj8) {
#pragma unroll
        for (int e = 0; e < 2; e++)
          if (cs + s0k + 2 * t + e < loj) sv[2 * hh + e] = -INFINITY;
      } else {
#pragma unroll
        for (int j = 0; j < NK / 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++)
            if (cs + s0k + 8 * j + 2 * t + e < loj) sv[4 * j + 2 * hh + e] = -INFINITY;
      }
    }
    float a[NK / 8];
#pragma unroll
    for (int j = 0; j < NK / 8; j++) a[j] = fmaxf(sv[4 * j + 2 * hh], sv[4 * j + 2 * hh + 1]);
#pragma unroll
    for (int j = 0; j < NK / 16; j++) a[j] = fmaxf(a[j], a[j + NK / 16]);
#pragma unroll
    for (int j = 0; j < NK / 32; j++) a[j] = fmaxf(a[j], a[j + NK / 32]);
#pragma unroll
    for (int j = 0; j < NK / 64; j++) a[j] = fmaxf(a[j], a[j + NK / 64]);
    a[0] = fmaxf(a[0], a[1]);
    if (!FIRST && NTW) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int i = 2 * t + e;
        if (!(i <= jt && seq + i >= loj)) sn8[2 * hh + e] = -INFINITY;
      }
      a[0] = fmaxf(a[0], fmaxf(sn8[2 * hh], sn8[2 * hh + 1]));
    }
    bm[hh] = a[0];
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 1));
#pragma unroll
  for (int hh = 0; hh < 2; hh++) bm[hh] = fmaxf(bm[hh], __shfl_xor_sync(0xffffffffu, bm[hh], 2));
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const float mn = fmaxf(mrow[hh], bm[hh] == -INFINITY ? -INFINITY : bm[hh] * qk);
    nmf[hh] = mn == -INFINITY ? 0.f : mn;
    sc[hh] = ex2(mrow[hh] - nmf[hh]);
    mrow[hh] = mn;
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
#pragma unroll
    for (int j = 0; j < NK / 8; j++)
#pragma unroll
      for (int e = 0; e < 2; e++) sv[4 * j + 2 * hh + e] = ex2(fmaf(sv[4 * j + 2 * hh + e], qk, -nmf[hh]));
    if (!FIRST && NTW) {
      sn8[2 * hh] = ex2(fmaf(sn8[2 * hh], qk, -nmf[hh]));
      sn8[2 * hh + 1] = ex2(fmaf(sn8[2 * hh + 1], qk, -nmf[hh]));
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    float a[NK / 8];
#pragma unroll
    for (int j = 0; j < NK / 8; j++) a[j] = sv[4 * j + 2 * hh] + sv[4 * j + 2 * hh + 1];
#pragma unroll
    for (int j = 0; j < NK / 16; j++) a[j] += a[j + NK / 16];
#pragma unroll
    for (int j = 0; j < NK / 32; j++) a[j] += a[j + NK / 32];
#pragma unroll
    for (int j = 0; j < NK / 64; j++) a[j] += a[j + NK / 64];
    a[0] += a[1];
    if (!FIRST && NTW) a[0] += sn8[2 * hh] + sn8[2 * hh + 1];
    rsum[hh] = a[0];
  }
#pragma unroll
  for (int hh = 0; hh < 2; hh++) rsum[hh] += __shfl_xor_sync(0xffffffffu, rsum[hh], 1);
#pragma unroll
  for (int hh = 0; hh < 2; hh++) rsum[hh] += __shfl_xor_sync(0xffffffffu, rsum[hh], 2);
  uint32_t pa[NK / 8];
  vc_packP8(sv, pa);
  vc_packP8(sv + 32, pa + 8);
  if constexpr (FIRST) {
    vc_mbw(bv, 0u);
    vc_vt(vb, vt, la_off, sa_off);
    vc_vt(vb + 4096u, vt + 4096u, la_off, sa_off);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // V^T (generic stmatrix) -> wgmma
    asm volatile("bar.sync 1, 128;\n" ::: "memory");                // the V^T tile complete; step 0's K / V rows read
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  }
  if constexpr (!FIRST) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      o[4 * j] *= sc[0];
      o[4 * j + 1] *= sc[0];
      o[4 * j + 2] *= sc[1];
      o[4 * j + 3] *= sc[1];
    }
    lrow[0] *= sc[0];
    lrow[1] *= sc[1];
  }
  lrow[0] += rsum[0];
  lrow[1] += rsum[1];
  const uint64_t dV = gdesc_sw64(vt);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  vc_rs64(o, pa, dV, FIRST ? 0 : 1);
  vc_rs64(o, pa + 4, dV + 2, 1);
  vc_rs64(o, pa + 8, dV + 256, 1);
  vc_rs64(o, pa + 12, dV + 256 + 2, 1);
  if (!FIRST && NTW) {
    const uint32_t pan[4] = {pk8(sn8[0], sn8[1], 0.f, 0.f), pk8(sn8[2], sn8[3], 0.f, 0.f), 0u, 0u};
    vc_rs64(o, pan, gdesc_sw64(sb_ntvt), 1);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  if constexpr (!FIRST) asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}
__global__ void __launch_bounds__(128, 3) okl_vcw(VCP p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");  // the producer grid is complete and visible
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  using Ly = VWL;
  constexpr int NR = Ly::NR;
  static_assert(NR * 256 >= 2047, "chunks must cover a 2047-key history");
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int r = (int)blockIdx.x % NR, bh = (int)blockIdx.x / NR, b = bh >> 1, h = bh & 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0a = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sb = (s0a + 1023u) & ~1023u;
  const bool NTW = r == NR - 1;
  const int seq = p.seq[b];
  const uint32_t bfull = sb + Ly::BAR, binb = sb + Ly::BAR + 16, bvf = sb + Ly::BAR + 32;
  const uint32_t kdst = sb + Ly::K + (uint32_t)(tid >> 2) * 64u + ((uint32_t)((tid & 3) ^ ((tid >> 3) & 3)) << 4);
  const uint32_t vdst = (kdst + Ly::V) ^ (uint32_t)((tid >> 5 & 1) << 6);
  const int W = p.W, lo0 = max(0, seq - W + 1), cs = seq - 256 * (NR - r);
  const int* ptb = p.pt + (size_t)b * p.maxp;
  int rl[2][4];
#pragma unroll
  for (int s = 0; s < 2; s++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int ps = cs + 128 * s + 32 * j + (tid >> 2);
      rl[s][j] = ps >= lo0 ? __ldg(ptb + ps) : -1;
    }
  const uint32_t bq = sb + Ly::BAR + 24;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;\n" ::"r"(bfull) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;\n" ::"r"(bfull + 8) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;\n" ::"r"(bvf) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;\n" ::"r"(bvf + 8) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(binb) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bq) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(binb),
                 "r"((uint32_t)((NR - 1) * 8 * 136))
                 : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bq), "r"(NTW ? 4096u + 1024u : 4096u)
                 : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const int qh = tid >> 4, f4 = tid & 15;
  const __nv_bfloat16* tokrow = p.qkv + ((size_t)b * 8 + r) * 2304;
  const uint2 qa = *(const uint2*)(tokrow + (8 * h + qh) * 64 + 4 * f4);
  uint2 nraw = make_uint2(0u, 0u);
  long long locv = 0;
  if (w == 0) {
    nraw = *(const uint2*)(tokrow + ((lane < 16 ? 16 : 18) + h) * 64 + 4 * f4);
    locv = p.loc[b * 8 + r];
  }
  const int fqh = qh, fu = f4, d0 = 16 * (fu & 3) + 2 * (fu >> 2);
  const uint32_t* gsrc = (const uint32_t*)(tokrow + 20 * 64 + (8 * h + fqh) * 64 + d0);
  const uint32_t gv0 = __ldg(gsrc), gv1 = __ldg(gsrc + 4);
  const float2 ivf = __ldg((const float2*)p.invf + f4);
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  auto copy = [&](const int s, const int kv) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int rv = rl[s][j], rw = (rv >= 0 && (long long)rv < p.nrows) ? rv : -1;
      const size_t off = (size_t)max(rw, 0) * 128 + h * 64 + (tid & 3) * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((kv ? vdst : kdst) + 8192u * s + 2048u * j),
                   "l"((kv ? p.vc : p.kc) + off), "r"(rw >= 0 ? 16u : 0u)
                   : "memory");
    }
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"((kv ? bvf : bfull) + 8 * s) : "memory");
  };
  copy(0, 0);
  float rc[2] = {1.f, 1.f}, rs[2] = {0.f, 0.f};
  if (p.theta > 0.f) {
    rope_cs2(ivf.x, seq + r, rs[0], rc[0]);
    rope_cs2(ivf.y, seq + r, rs[1], rc[1]);
  }
  uint32_t qv, nv = 0u;
  {
    float x[4] = {vc_lo(qa.x), vc_hi(qa.x), vc_lo(qa.y), vc_hi(qa.y)};
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    const float rn = rsqrtf(ss / 64 + 1e-5f);
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const float e = x[2 * j] * rn, o = x[2 * j + 1] * rn;
      x[2 * j] = e * rc[j] - o * rs[j];
      x[2 * j + 1] = e * rs[j] + o * rc[j];
    }
    qv = f8x4(x[0], x[1], x[2], x[3]);
  }
  if (w == 0) {
    const bool isk = lane < 16;
    float x[4] = {vc_lo(nraw.x), vc_hi(nraw.x), vc_lo(nraw.y), vc_hi(nraw.y)};
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if (isk) {
      const float rn = rsqrtf(ss / 64 + 1e-5f);
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const float e = x[2 * j] * rn, o = x[2 * j + 1] * rn;
        x[2 * j] = e * rc[j] - o * rs[j];
        x[2 * j + 1] = e * rs[j] + o * rc[j];
      }
    }
    const float sc = isk ? p.kinv : p.vinv;
    nv = f8x4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
    *(uint32_t*)((isk ? p.kcw : p.vcw) + (size_t)locv * 128 + h * 64 + 4 * f4) = nv;
  }
  if (NTW && tid < 96)  // new-value rows 8..31: zero (the transpose reads 32 rows)
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(sb + Ly::NTV + 512u + tid * 16), "r"(0u) : "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // every rank's query barrier initialized
  {
    const uint32_t qo = sb + Ly::QS + vc_sw64(8 * r + qh, f4 >> 2) + (f4 & 3) * 4u;
#pragma unroll
    for (int k = 0; k < NR; k++) {
      uint32_t xa, xb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xa) : "r"(qo), "r"(k));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xb) : "r"(bq), "r"(k));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(xa), "r"(qv),
                   "r"(xb)
                   : "memory");
    }
    if (w == 0) {
      const uint32_t no = sb + (lane < 16 ? Ly::NTK : Ly::NTV) + vc_sw64(r, f4 >> 2) + (f4 & 3) * 4u;
      uint32_t xa, xb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xa) : "r"(no), "r"(NR - 1));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xb) : "r"(bq), "r"(NR - 1));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(xa), "r"(nv),
                   "r"(xb)
                   : "memory");
    }
  }
  copy(0, 1);
  {
    uint32_t done = 0;
    while (!done)
      asm volatile(
          "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 %0, "
          "1, 0, P_;\n}\n"
          : "=r"(done)
          : "r"(bq), "r"(0)
          : "memory");
  }
  if (NTW) {
    asm volatile("bar.sync 2, 128;\n" ::: "memory");                                // the zero rows 8..31
    if (w < 2) vc_vt(sb + Ly::NTV, sb + Ly::NTVT, vc_la(w, lane), vc_sa(w, lane));
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");                  // V^T (generic stmatrix) -> wgmma
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
  }
  uint32_t la_off, sa_off;
  la_off = vc_la(w, lane);
  sa_off = vc_sa(w, lane);
  const uint64_t dQ = gdesc_sw64(sb + Ly::QS);
  const int lo7 = max(0, seq + 7 - W + 1);
  float o[32], lrow[2] = {0.f, 0.f}, mrow[2] = {-INFINITY, -INFINITY};
  const uint32_t vt = sb + Ly::VT;
  vc_mbw(bfull, 0u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  vw_step<true>(
      [&]() {
        copy(1, 0);
        copy(1, 1);
      },
      o, mrow, lrow, sb + Ly::K, sb + Ly::V, bvf, vt, dQ, sb + Ly::NTK, sb + Ly::NTVT, la_off, sa_off, 0, cs, seq, W,
      lo7, NTW, p.qk, w, t);
  vc_mbw(bfull + 8, 0u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  vw_step<false>([]() {}, o, mrow, lrow, sb + Ly::K + 8192u, sb + Ly::V + 8192u, bvf + 8, vt, dQ, sb + Ly::NTK,
                 sb + Ly::NTVT, la_off, sa_off, 128, cs, seq, W, lo7, NTW, p.qk, w, t);
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::
                   : "memory");  // every rank's step-0 rows free (the inbox)
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    const int own = 2 * w + hh;
    const float l = lrow[hh], il = l > 0.f ? __fdividef(1.f, l) : 0.f;
    uint32_t hv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const __half2 h2 = __floats2half2_rn(o[4 * j + 2 * hh] * il, o[4 * j + 2 * hh + 1] * il);
      hv[j] = *(const uint32_t*)&h2;
    }
    const uint32_t slot = (uint32_t)(g * NR + r);
    const uint32_t ra = sb + Ly::INB + slot * 128u + t * 32u, rm = sb + Ly::ML + slot * 8u;
    if (own == r) {
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(ra), "r"(hv[0]), "r"(hv[1]), "r"(hv[2]), "r"(hv[3])
                   : "memory");
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(ra + 16u), "r"(hv[4]), "r"(hv[5]), "r"(hv[6]),
                   "r"(hv[7])
                   : "memory");
      if (t == 0) asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(rm), "f"(mrow[hh]), "f"(l) : "memory");
    } else {
      uint32_t xa, xm, xb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xa) : "r"(ra), "r"(own));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xb) : "r"(binb), "r"(own));
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(xa),
          "r"(hv[0]), "r"(hv[1]), "r"(hv[2]), "r"(hv[3]), "r"(xb)
          : "memory");
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(xa + 16u),
          "r"(hv[4]), "r"(hv[5]), "r"(hv[6]), "r"(hv[7]), "r"(xb)
          : "memory");
      if (t == 0) {
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(xm) : "r"(rm), "r"(own));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(xm),
                     "r"(__float_as_uint(mrow[hh])), "r"(__float_as_uint(l)), "r"(xb)
                     : "memory");
      }
    }
  }
  float sg[4];
  sg[0] = __fdividef(1.f, 1.f + __expf(-vc_lo(gv0)));
  sg[1] = __fdividef(1.f, 1.f + __expf(-vc_hi(gv0)));
  sg[2] = __fdividef(1.f, 1.f + __expf(-vc_lo(gv1)));
  sg[3] = __fdividef(1.f, 1.f + __expf(-vc_hi(gv1)));
  __syncthreads();
  {
    uint32_t done = 0;
    while (!done)
      asm volatile(
          "{\n .reg .pred P_;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P_, [%1], %2;\n selp.u32 %0, "
          "1, 0, P_;\n}\n"
          : "=r"(done)
          : "r"(binb), "r"(0)
          : "memory");
  }
  const uint32_t fs = (uint32_t)fqh * NR;
  float m2[NR], l2[NR], M = -INFINITY;
#pragma unroll
  for (int k = 0; k < NR; k++) {
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(m2[k]), "=f"(l2[k])
                 : "r"(sb + Ly::ML + (fs + k) * 8u)
                 : "memory");
    M = fmaxf(M, m2[k]);
  }
  float Lf = 0.f, af[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < NR; k++) {
    uint2 u;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(u.x), "=r"(u.y)
                 : "r"(sb + Ly::INB + (fs + k) * 128u + fu * 8u)
                 : "memory");
    const float wk = m2[k] == -INFINITY ? 0.f : ex2(m2[k] - M) * l2[k];
    Lf += wk;
    const float2 x0 = __half22float2(*(const __half2*)&u.x), x1 = __half22float2(*(const __half2*)&u.y);
    af[0] = fmaf(wk, x0.x, af[0]);
    af[1] = fmaf(wk, x0.y, af[1]);
    af[2] = fmaf(wk, x1.x, af[2]);
    af[3] = fmaf(wk, x1.y, af[3]);
  }
  const float inv = __fdividef(p.vscale, Lf);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    af[i] *= inv;
    ss += af[i] * af[i];
  }
#pragma unroll
  for (int x = 1; x < 16; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
  const float rn = rsqrtf(ss / 64 + 1e-5f);
  __nv_bfloat16* dst = p.ob + ((size_t)b * 8 + r) * 1024 + (8 * h + fqh) * 64 + d0;
  *(__nv_bfloat162*)(dst) = __floats2bfloat162_rn(af[0] * rn * sg[0], af[1] * rn * sg[1]);
  *(__nv_bfloat162*)(dst + 8) = __floats2bfloat162_rn(af[2] * rn * sg[2], af[3] * rn * sg[3]);
}

int64_t prep_vc(int64_t nsp) {
  TORCH_CHECK(nsp == 8 || nsp == 2, "vc: split count ", nsp);
  if (nsp == 8) {
    TORCH_CHECK(cudaFuncSetAttribute(okl_vcw, cudaFuncAttributeMaxDynamicSharedMemorySize, VWL::SMEM) == cudaSuccess,
                "vc: smem attribute");
    TORCH_CHECK(cudaFuncSetAttribute(okl_vcw, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess,
                "vc: carveout attribute");
  } else {
    TORCH_CHECK(cudaFuncSetAttribute(okl_vc, cudaFuncAttributeMaxDynamicSharedMemorySize, VCL::SMEM) == cudaSuccess,
                "vc: smem attribute");
  }
  return 1;
}
template <class KF>
void vc_launch(KF kern, const VCP& p, int ctas, int threads, int smem, int cluster, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ctas);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cluster;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.numAttrs = 2;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
  TORCH_CHECK(e == cudaSuccess, "vc launch: ", cudaGetErrorString(e));
}
void run_vc(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
            torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, double theta, double kvs, double qk, int64_t W
) {
  const int B = (int)seq.size(0);
  TORCH_CHECK(qkv.numel() == (int64_t)B * 8 * 2304 && loc.numel() == (int64_t)B * 8,
              "vc: q_len 8 (L == 8), 16/2 heads, head dim 64 only");
  TORCH_CHECK(W > 0 && W <= 2048, "vc: window <= 2048 only");
  TORCH_CHECK(B >= 2 && B <= 32, "vc: batch 2 to 32 only");
  VCP p = {};
  p.kc = (const uint8_t*)kc.data_ptr();
  p.vc = (const uint8_t*)vc.data_ptr();
  p.kcw = (uint8_t*)kc.data_ptr();
  p.vcw = (uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>();
  p.seq = seq.data_ptr<int>();
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.loc = (const long long*)loc.data_ptr<int64_t>();
  p.invf = invf.data_ptr<float>();
  p.ob = (__nv_bfloat16*)ob.data_ptr();
  p.maxp = (int)pt.size(1);
  p.W = (int)W;
  p.nrows = kc.numel() / 128;
  p.theta = (float)theta;
  p.kinv = (float)(1.0 / kvs);
  p.vinv = (float)(1.0 / kvs);
  p.vscale = (float)kvs;
  p.qk = (float)qk;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (B <= 16)  // okl_vcw (8-CTA clusters) to batch 16, okl_vc (2 x 512 threads) above
    vc_launch(okl_vcw, p, B * 2 * VWL::NR, 128, VWL::SMEM, VWL::NR, st);
  else
    vc_launch(okl_vc, p, B * 2 * VCL::NSP, 512, VCL::SMEM, VCL::NSP, st);
}
"""
)
vc_NAME = "attn_verify_sliding_batched_w12b"
vc_BANDS = (2, 32)
vc_DECL = (
    "int64_t prep_vc(int64_t nsp); void run_vc(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, "
    "torch::Tensor vc, "
    "torch::Tensor pt, torch::Tensor seq, torch::Tensor invf, torch::Tensor ob, double theta, double kvs, double qk, "
    "int64_t W"
)


def vc__load(name, defines=(), decl_extra=""):
    return load_inline(
        name,
        cpp_sources=vc_DECL + decl_extra + ");",
        cuda_sources=vc_CUDA,
        functions=["prep_vc", "run_vc"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def vc_build(*, pdl=False):
    """The extension, compiled (no GPU query); pdl: the PDL form."""
    if pdl:
        return vc__load(vc_NAME + "_pdl", ("-DMUSE_PDL",))
    return vc__load(vc_NAME)


def vc_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already), the launch attribute of the batch's instance,
    the RoPE table."""
    if (
        not vc_BANDS[0] <= limits.batch <= vc_BANDS[1]
        or (limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size)
        != (8, 16, 2, 64, 1)
        or not 0 < limits.window <= 2048
    ):
        raise ValueError(f"vc: {limits} is outside verify 2 .. 32 sliding")
    ext = vc_build(pdl=pdl) if ext is None else ext
    nsp = 8 if limits.batch <= 16 else 2
    ext.prep_vc(nsp)
    return {"ext": ext, "nsp": nsp, "invf": rope_invf(limits.rope_theta, limits.device)}


def vc_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [B, 8, 1024]."""
    cfg = x["config"]
    ks = float(cfg["kv_scale"])
    args = (
        x["qkv"],
        x["cache_loc"],
        x["k_cache"],
        x["v_cache"],
        x["page_table"],
        x["seq_lens"],
        state["invf"],
        out,
        float(cfg["rope_theta"]),
        ks,
        float(cfg["sm_scale"]) * ks * LOG2E * float(cfg["qk_scale_factor"]),
        int(cfg["window"]),
    )
    state["ext"].run_vc(*args)
    return out


# ==== d1f: decode 1|full ====
# decode 1|full: gated GQA attention of one request (q_len 1, 16 query / 2 KV heads of 64, page size 1, full layer: no
# RoPE) over the FP8 KV cache, the new token's K / V written to the cache, RMSNorm and the sigmoid gate: bf16 out
# [1, 1, 1024]. For page tables of more than 17 x 128 slots (shorter ones: the stock path).
#
# How: one CTA per split of the page table's capacity (NS = ceil(slots / 128) splits, at most 128). Each warp issues the
# K rows of its blocks first, then their V rows; scores, the lazy softmax maximum (it moves only when a score exceeds it
# by more than 8, log2 units) and P on transposed m16n8k16 f16 tiles (FP32 accumulate) as K arrives, O^T += V^T P^T (and
# l on a ones tile) as V arrives; f16 O / l partials in a state buffer, each 8 B word tagged with the launch's parity (a
# word every CTA reads at its start, flipped by CTA 0 at its end), merged by CTAs 0 .. 15 (one output row each, in a
# fixed order) as soon as their polls see every word tagged; one extra warm-up CTA runs the tail's code early. Why fast:
# one launch over all SMs, only one block's PV left after the last arrival, no rescale on most blocks, no second merge
# kernel, no fence or atomic between a split's stores and the merge. Details: the header of the CUDA source.
#
# The state's parity word and partials are persistent scratch: a state is not reentrant across concurrent streams.
#
# Licence: Apache License 2.0. Built on the design of lee101/openkernels attention v45
# (https://github.com/lee101/openkernels, commit b962743, Copyright (c) lee101, Apache License 2.0; the repository's
# LICENSE names no other holder) by the Open Kernel Lab.

d1f_CUDA = (
    r"""// Built on lee101/openkernels attention v45 by the Open Kernel Lab, Apache-2.0; see the file header.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#define D 64
"""
    + COMMON_CUH
    + r"""
#define NRB 5

__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                      uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movt(uint32_t a) {
  uint32_t d;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
  return d;
}
__device__ __forceinline__ int d1f_fk(int r) { return ((r & 1) << 2) | ((r >> 1) & 3); }
__device__ __forceinline__ int d1f_fv(int r) { return r & 6; }
__device__ __forceinline__ uint32_t d1f_cvl(uint32_t w) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.rn.f16x2.e4m3x2 %0, l;\n}\n" : "=r"(r) : "r"(w));
  return r;
}
__device__ __forceinline__ uint32_t d1f_cvh(uint32_t w) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(w));
  return r;
}

struct P1 {
  const __nv_bfloat16* qkv;
  const int64_t* loc;
  uint8_t* kc;
  uint8_t* vc;
  const int* pt;
  const int* seq;
  float* wo;
  float* wml;
  unsigned long long* cnt;
  __nv_bfloat16* out;
  int maxp, NS, chunk, wch;
  float qsc, qk, kinv, vinv, vscale;
};

__global__ void __launch_bounds__(256, 1) d1f(P1 p) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x;
  const int maxk = p.maxp;
  const int cs = min(s * p.chunk, maxk), ce = min(cs + p.chunk, maxk);
  const int ws = min(cs + w * p.wch, ce), we0 = min(ws + p.wch, ce);
  const int* ptb = p.pt;
  int pe[NRB][4];
#pragma unroll
  for (int i = 0; i < NRB; i++)
#pragma unroll
    for (int q = 0; q < 4; q++) pe[i][q] = ptb[min(ws + i * 16 + q * 4 + (lane >> 3), maxk - 1)];
  asm volatile("griddepcontrol.wait;" ::: "memory");  // the producer grid is complete and visible
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const __nv_bfloat16* row0 = p.qkv;
  const bool qprod = (w == 1 || w == 2);
  const int qph = w - 1;
  uint4 qraw[2];
  if (qprod) {
    const uint4* qp = (const uint4*)(row0 + (qph * 8 + g) * D + t * 16);
    qraw[0] = qp[0];
    qraw[1] = qp[1];
  }
  uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
  if (w == 0) {
    const int h = lane >> 4, d0 = (lane & 15) * 4;
    kraw = *(const uint2*)(row0 + 16 * D + h * D + d0);
    vraw = *(const uint2*)(row0 + 18 * D + h * D + d0);
  }
  const uint2 gpre = *(const uint2*)(row0 + 20 * D + tid * 4);
  const long long lcn = (w == 0 && s == 0) ? (long long)p.loc[0] : 0;
  const int seq = p.seq[0];
  uint32_t par0 = 0;
  if (tid == 0) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(par0) : "l"(p.cnt) : "memory");
  const int we = min(we0, seq + 1);
  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = ((uint32_t)__cvta_generic_to_shared(smem) + 127u) & ~127u;
  const uint32_t tab = sb + 8 * NRB * 4096;
  const uint32_t ring = sb + w * NRB * 4096;
  const int c = lane & 7;
  const int nb = max(0, (we - ws + 15) >> 4);
  const int lim = min(we, seq);
  uint32_t dq[2][4];
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const int r = q * 4 + (lane >> 3);
    dq[0][q] = r * 128 + ((c ^ d1f_fk(r)) << 4);
    dq[1][q] = 2048 + r * 128 + ((c ^ d1f_fv(r)) << 4);
    asm volatile("mov.b32 %0, %0;" : "+r"(dq[0][q]));
    asm volatile("mov.b32 %0, %0;" : "+r"(dq[1][q]));
  }
  const uint8_t* const sbase[2] = {p.kc + c * 16, p.vc + c * 16};
  int pw[NRB][4];
#pragma unroll
  for (int i = 0; i < NRB; i++)
#pragma unroll
    for (int q = 0; q < 4; q++) pw[i][q] = pe[i][q];
  uint32_t qb[2][4][2];
  const uint32_t qsm = tab + 256 + 2048;
  const uint32_t gsm = tab + 256;
  float o[2][4][4], mx[2][2], ls[2][4];
  const float qk = p.qk;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    mx[h][0] = mx[h][1] = -INFINITY;
    ls[h][0] = ls[h][1] = ls[h][2] = ls[h][3] = 0.f;
#pragma unroll
    for (int n = 0; n < 4; n++) o[h][n][0] = o[h][n][1] = o[h][n][2] = o[h][n][3] = 0.f;
  }
  const uint32_t kof = g * 128 + ((t ^ d1f_fk(g)) << 4),
                 vof = 2048 + t * 256 + (((g >> 1) ^ (2 * t)) << 4) + (g & 1) * 8;
  const float iqk = __fdividef(1.f, qk);
  float th[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}},
        cr[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}};
  int kb0 = ws;
  do {
#pragma unroll
    for (int kv = 0; kv < 2; kv++)
#pragma unroll
      for (int i = 0; i < NRB; i++) {
        const int kb = kb0 + 16 * i;
        const uint32_t d0 = ring + i * 4096;
        if (kb + 16 <= lim) {
#pragma unroll
          for (int q = 0; q < 4; q++) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d0 + dq[kv][q]),
                         "l"(sbase[kv] + (size_t)pw[i][q] * 128));
          }
        } else if (kb < we) {
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const int r = q * 4 + (lane >> 3), kp = kb + r;
            if (kp != seq || kp >= we) {
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d0 + dq[kv][q]),
                           "l"(sbase[kv] + (size_t)(kp < we ? pw[i][q] : r) * 128), "r"(kp < we ? 16 : 0));
            }
          }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
      }
    if (kb0 == ws) {
      asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(gsm + tid * 8), "r"(gpre.x), "r"(gpre.y));
      if (w == 0) {
        const int h = lane >> 4, d0 = (lane & 15) * 4;
        float k[4], v[4], ss = 0.f;
        const __nv_bfloat16* kr = (const __nv_bfloat16*)&kraw;
        const __nv_bfloat16* vr = (const __nv_bfloat16*)&vraw;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          k[i] = __bfloat162float(kr[i]);
          v[i] = __bfloat162float(vr[i]);
          ss += k[i] * k[i];
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rn = rsqrtf(ss / D + 1e-5f);
#pragma unroll
        for (int i = 0; i < 4; i++) k[i] *= rn;
        uint32_t kb4 = 0, vb4 = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __nv_fp8_e4m3 fk(k[i] * p.kinv), fv(v[i] * p.vinv);
          kb4 |= (uint32_t)fk.__x << (8 * i);
          vb4 |= (uint32_t)fv.__x << (8 * i);
        }
        asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(tab + h * D + d0), "r"(kb4));
        asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(tab + 128 + h * D + d0), "r"(vb4));
        if (s == 0) {
          *(uint32_t*)(p.kc + (size_t)lcn * 128 + h * D + d0) = kb4;
          *(uint32_t*)(p.vc + (size_t)lcn * 128 + h * D + d0) = vb4;
        }
      }
      if (qprod) {
        const int h = qph;
        const __nv_bfloat162* bb = (const __nv_bfloat162*)&qraw[0];
        const __nv_bfloat162* bc = (const __nv_bfloat162*)&qraw[1];
        float x[16], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float2 f = __bfloat1622float2(bb[i]);
          x[2 * i] = f.x;
          x[2 * i + 1] = f.y;
          f = __bfloat1622float2(bc[i]);
          x[8 + 2 * i] = f.x;
          x[9 + 2 * i] = f.y;
        }
#pragma unroll
        for (int i = 0; i < 16; i++) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rn = rsqrtf(ss / D + 1e-5f) * p.qsc;
#pragma unroll
        for (int i = 0; i < 16; i++) x[i] *= rn;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t b0 = pk(x[4 * j], x[4 * j + 1]), b1 = pk(x[4 * j + 2], x[4 * j + 3]);
          asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(qsm + h * 1024 + j * 256 + lane * 8), "r"(b0), "r"(b1)
                       : "memory");
        }
      }
      __syncthreads();
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int j = 0; j < 4; j++)
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                       : "=r"(qb[h][j][0]), "=r"(qb[h][j][1])
                       : "r"(qsm + h * 1024 + j * 256 + lane * 8)
                       : "memory");
      if (s < 16) {
        const int k = tid & 127;
        if (k < p.NS) {
          const void* a = tid < 128 ? (const void*)((const __half*)p.wo + ((size_t)k * 16 + s) * D)
                                    : (const void*)(p.wml + (size_t)k * 32);
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(a));
        }
      }
    }
    if (kb0 <= seq && seq < we && seq < kb0 + 16 * NRB) {
      const int i = (seq - kb0) >> 4, r = (seq - kb0) & 15;
      if ((lane >> 3) == (r >> 2)) {
        const uint32_t d0 = ring + i * 4096 + r * 128;
        uint4 kv, vv;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(kv.x), "=r"(kv.y), "=r"(kv.z), "=r"(kv.w)
                     : "r"(tab + c * 16));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(vv.x), "=r"(vv.y), "=r"(vv.z), "=r"(vv.w)
                     : "r"(tab + 128 + c * 16));
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(d0 + ((c ^ d1f_fk(r)) << 4)), "r"(kv.x), "r"(kv.y),
                     "r"(kv.z), "r"(kv.w));
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(d0 + 2048 + ((c ^ d1f_fv(r)) << 4)), "r"(vv.x),
                     "r"(vv.y), "r"(vv.z), "r"(vv.w));
      }
    }
    if (kb0 < we) {
      const int nr = min(NRB, (we - kb0 + 15) >> 4);
      uint32_t mvm = 0;
#pragma unroll 1
      for (int i = 0; i < nr; i++) {
        asm volatile("cp.async.commit_group;\ncp.async.wait_group %0;\n" ::"n"(2 * NRB) : "memory");
        __syncwarp();
        const uint32_t sk = ring + i * 4096;
        const int kb = kb0 + 16 * i;
        uint4 kw[2][2];
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int n = 0; n < 2; n++)
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(kw[h][n].x), "=r"(kw[h][n].y), "=r"(kw[h][n].z), "=r"(kw[h][n].w)
                         : "r"(sk + (kof ^ (h * 64)) + 1024 * n));
        float v[2][4];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          float sa[4] = {0.f, 0.f, 0.f, 0.f}, sz[4] = {0.f, 0.f, 0.f, 0.f};
          const uint32_t k0[4] = {kw[h][0].x, kw[h][0].y, kw[h][0].z, kw[h][0].w},
                         k1[4] = {kw[h][1].x, kw[h][1].y, kw[h][1].z, kw[h][1].w};
#pragma unroll
          for (int kk = 0; kk < 4; kk++)
            mma16(kk & 1 ? sz : sa, d1f_cvl(k0[kk]), d1f_cvl(k1[kk]), d1f_cvh(k0[kk]), d1f_cvh(k1[kk]), qb[h][kk][0],
                  qb[h][kk][1]);
#pragma unroll
          for (int j = 0; j < 4; j++) v[h][j] = sa[j] + sz[j];
        }
        if (kb + 16 > we) {
#pragma unroll
          for (int h = 0; h < 2; h++)
#pragma unroll
            for (int j = 0; j < 4; j++)
              if (kb + g + 8 * (j >> 1) >= we) v[h][j] = -INFINITY;
        }
        float bq[2][2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          bq[h][0] = fmaxf(v[h][0], v[h][2]);
          bq[h][1] = fmaxf(v[h][1], v[h][3]);
        }
        float pr[2][4];
        uint32_t pb[2][2];
        auto probs = [&](int h) {
          pr[h][0] = ex2(fmaf(v[h][0], qk, -mx[h][0]));
          pr[h][1] = ex2(fmaf(v[h][1], qk, -mx[h][1]));
          pr[h][2] = ex2(fmaf(v[h][2], qk, -mx[h][0]));
          pr[h][3] = ex2(fmaf(v[h][3], qk, -mx[h][1]));
          pb[h][0] = movt(pk(pr[h][0], pr[h][1]));
          pb[h][1] = movt(pk(pr[h][2], pr[h][3]));
        };
        probs(0);
        probs(1);
        const bool moved = __any_sync(
            0xffffffffu, (bq[0][0] > th[0][0] || bq[0][1] > th[0][1]) || (bq[1][0] > th[1][0] || bq[1][1] > th[1][1]));
        if (moved) {
#pragma unroll
          for (int h = 0; h < 2; h++) {
            float b0 = bq[h][0], b1 = bq[h][1];
#pragma unroll
            for (int x = 4; x < 32; x <<= 1) {
              b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, x));
              b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, x));
            }
            const float n0 = fmaxf(mx[h][0], b0 * qk), n1 = fmaxf(mx[h][1], b1 * qk);
            const float s0 = ex2(mx[h][0] - n0), s1 = ex2(mx[h][1] - n1);
            ls[h][0] *= s0;
            ls[h][1] *= s1;
            ls[h][2] *= s0;
            ls[h][3] *= s1;
            mx[h][0] = n0;
            mx[h][1] = n1;
            th[h][0] = (n0 + 8.f) * iqk;
            th[h][1] = (n1 + 8.f) * iqk;
            probs(h);
          }
        }
#pragma unroll
        for (int h = 0; h < 2; h++)
          mma16(ls[h], 0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u, pb[h][0], pb[h][1]);
        mvm |= (uint32_t)moved << i;
        __syncwarp();
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(sk + lane * 16), "r"(pb[0][0]), "r"(pb[0][1]),
                     "r"(pb[1][0]), "r"(pb[1][1]));
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"r"(sk + 512 + lane * 16), "f"(mx[0][0]),
                     "f"(mx[0][1]), "f"(mx[1][0]), "f"(mx[1][1]));
      }
#pragma unroll 1
      for (int i = nr; i < NRB; i++)
        asm volatile("cp.async.commit_group;\n" ::
                         : "memory");  // pad (1) to NRB steps
#pragma unroll 1
      for (int i = 0; i < nr; i++) {
        const uint32_t sk = ring + i * 4096;
        uint32_t pb[2][2];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(pb[0][0]), "=r"(pb[0][1]), "=r"(pb[1][0]), "=r"(pb[1][1])
                     : "r"(sk + lane * 16));
        if ((mvm >> i) & 1u) {
          float rf[2][2];
          asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                       : "=f"(rf[0][0]), "=f"(rf[0][1]), "=f"(rf[1][0]), "=f"(rf[1][1])
                       : "r"(sk + 512 + lane * 16));
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const float s0 = ex2(cr[h][0] - rf[h][0]), s1 = ex2(cr[h][1] - rf[h][1]);
            cr[h][0] = rf[h][0];
            cr[h][1] = rf[h][1];
#pragma unroll
            for (int mt = 0; mt < 4; mt++) {
              o[h][mt][0] *= s0;
              o[h][mt][1] *= s1;
              o[h][mt][2] *= s0;
              o[h][mt][3] *= s1;
            }
          }
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group %0;\n" ::"n"(2 * NRB) : "memory");
        __syncwarp();
        uint2 vw[2][4];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int ro[4] = {0, 128, 1024, 1152};
#pragma unroll
          for (int q = 0; q < 4; q++)
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                         : "=r"(vw[h][q].x), "=r"(vw[h][q].y)
                         : "r"(sk + (vof ^ (h * 64)) + ro[q]));
        }
        uint32_t va[2][4][4];
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int mt = 0; mt < 4; mt++) {
            const int wi = mt >> 1;
            const uint32_t sel = (mt & 1) ? 0x7362u : 0x5140u;
            const uint32_t x0 = wi ? vw[h][0].y : vw[h][0].x, x1 = wi ? vw[h][1].y : vw[h][1].x,
                           x2 = wi ? vw[h][2].y : vw[h][2].x, x3 = wi ? vw[h][3].y : vw[h][3].x;
            const uint32_t u01 = __byte_perm(x0, x1, sel), u23 = __byte_perm(x2, x3, sel);
            va[h][mt][0] = d1f_cvl(u01);
            va[h][mt][1] = d1f_cvh(u01);
            va[h][mt][2] = d1f_cvl(u23);
            va[h][mt][3] = d1f_cvh(u23);
          }
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int mt = 0; mt < 4; mt++) {
            float cc[4] = {o[h][mt][0], o[h][mt][1], o[h][mt][2], o[h][mt][3]};
            mma16(cc, va[h][mt][0], va[h][mt][1], va[h][mt][2], va[h][mt][3], pb[h][0], pb[h][1]);
            o[h][mt][0] = cc[0];
            o[h][mt][1] = cc[1];
            o[h][mt][2] = cc[2];
            o[h][mt][3] = cc[3];
          }
      }
    }
    kb0 += 16 * NRB;
    if (kb0 < we) {
#pragma unroll
      for (int i = 0; i < NRB; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) pw[i][q] = ptb[min(kb0 + i * 16 + q * 4 + (lane >> 3), maxk - 1)];
      __syncwarp();
    }
  } while (kb0 < we);
  asm volatile("cp.async.wait_group 0;\n");
  __syncwarp();
  constexpr int RB = 144;
  const uint32_t wp0 = sb;
  auto wpart = [&](int k) -> uint32_t { return wp0 + k * NRB * 4096; };
  const uint32_t mo = wpart(w);
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const float l = ls[h][e];
      const float inv = l > 0.f ? __fdividef(1.f, l) : 0.f;
      const int r = h * 8 + 2 * t + e;
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(mo + r * RB + 16 * g),
                   "r"(pk(o[h][0][e] * inv, o[h][0][e + 2] * inv)), "r"(pk(o[h][1][e] * inv, o[h][1][e + 2] * inv)),
                   "r"(pk(o[h][2][e] * inv, o[h][2][e + 2] * inv)), "r"(pk(o[h][3][e] * inv, o[h][3][e + 2] * inv)));
      if (g == 0)
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(mo + 16 * RB + r * 8), "f"(nb ? mx[h][e] : -INFINITY),
                     "f"(l));
    }
  __shared__ uint32_t par_s;
  if (tid == 0) par_s = par0 & 1u;
  __syncthreads();
  const int r = tid >> 4, dv = tid & 15;
  float2 mlk[8];
  uint2 vk[8];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(mlk[k].x), "=f"(mlk[k].y)
                 : "r"(wpart(k) + 16 * RB + r * 8));
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(vk[k].x), "=r"(vk[k].y) : "r"(wpart(k) + r * RB + dv * 8));
  }
  const float M = fmaxf(fmaxf(fmaxf(mlk[0].x, mlk[1].x), fmaxf(mlk[2].x, mlk[3].x)),
                        fmaxf(fmaxf(mlk[4].x, mlk[5].x), fmaxf(mlk[6].x, mlk[7].x)));
  float wk[8];
#pragma unroll
  for (int k = 0; k < 8; k++) wk[k] = mlk[k].x == -INFINITY ? 0.f : ex2(mlk[k].x - M) * mlk[k].y;
  float L;
  float4 acc;
  {
    float l2[4];
    float4 a2[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 x0 = __half22float2(*(const __half2*)&vk[2 * k].x),
                   y0 = __half22float2(*(const __half2*)&vk[2 * k].y);
      const float2 x1 = __half22float2(*(const __half2*)&vk[2 * k + 1].x),
                   y1 = __half22float2(*(const __half2*)&vk[2 * k + 1].y);
      l2[k] = wk[2 * k] + wk[2 * k + 1];
      a2[k] = make_float4(fmaf(wk[2 * k + 1], x1.x, wk[2 * k] * x0.x), fmaf(wk[2 * k + 1], x1.y, wk[2 * k] * x0.y),
                          fmaf(wk[2 * k + 1], y1.x, wk[2 * k] * y0.x), fmaf(wk[2 * k + 1], y1.y, wk[2 * k] * y0.y));
    }
    L = (l2[0] + l2[1]) + (l2[2] + l2[3]);
    acc = make_float4((a2[0].x + a2[1].x) + (a2[2].x + a2[3].x), (a2[0].y + a2[1].y) + (a2[2].y + a2[3].y),
                      (a2[0].z + a2[1].z) + (a2[2].z + a2[3].z), (a2[0].w + a2[1].w) + (a2[2].w + a2[3].w));
  }
  const uint32_t par = par_s;
  const bool dry = s == p.NS;
  if (!dry) {
    const float inv = L > 0.f ? __fdividef(1.f, L) : 0.f;
    const unsigned long long ow64 =
        ((unsigned long long)pk(acc.z * inv, acc.w * inv) << 32) | ((pk(acc.x * inv, acc.y * inv) & ~1u) | par);
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" ::"l"((__half*)p.wo + ((size_t)s * 16 + r) * D + dv * 4),
                 "l"(ow64)
                 : "memory");
  }
  if (dv == 0 && !dry) {
    const unsigned long long ml64 = ((unsigned long long)((__float_as_uint(L) & ~1u) | par) << 32) | __float_as_uint(M);
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" ::"l"(p.wml + ((size_t)s * 16 + r) * 2), "l"(ml64) : "memory");
  }
  if (s >= 16 && !dry) return;
  __syncthreads();
  const int d4 = lane & 15, kh = lane >> 4, hr = s & 15;
  const char* obase = (const char*)p.wo + (size_t)((w + 8 * kh) * 16 + hr) * 128 + d4 * 8;
  const char* mbase = (const char*)p.wml + (size_t)((w + 8 * kh) * 16 + hr) * 8;
  float Mw, lw;
  float4 ow;
  {
    unsigned long long om[8], mw[8];
    uint32_t need = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) need |= (w + 8 * kh + 16 * j < p.NS && !dry ? 1u : 0u) << j;
    const uint32_t pb = par;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      om[j] = pb ^ 1u;
      mw[j] = (unsigned long long)(pb ^ 1u) << 32;
    }
    while (true) {
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (need & (1u << j)) {
          asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];\n" : "=l"(om[j]) : "l"(obase + j * 32768) : "memory");
          asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];\n" : "=l"(mw[j]) : "l"(mbase + j * 2048) : "memory");
        }
      uint32_t stale = 0;
#pragma unroll
      for (int j = 0; j < 8; j++) stale |= (((((uint32_t)om[j]) ^ pb) | (((uint32_t)(mw[j] >> 32)) ^ pb)) & 1u) << j;
      need &= stale;
      float2 mlv[8];
      uint2 vv[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const unsigned long long o = om[j] & ~1ull, m = mw[j] & ~(1ull << 32);
        vv[j] = make_uint2((uint32_t)o, (uint32_t)(o >> 32));
        mlv[j] = make_float2(w + 8 * kh + 16 * j < p.NS ? __uint_as_float((uint32_t)m) : -INFINITY,
                             __uint_as_float((uint32_t)(m >> 32)));
      }
      float mm = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; j++) mm = fmaxf(mm, mlv[j].x);
      Mw = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, 16));
      float l2[2] = {0.f, 0.f};
      float4 a2[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int q = j & 1;
        const float wj = mlv[j].x == -INFINITY ? 0.f : ex2(mlv[j].x - Mw) * mlv[j].y;
        const float2 xa = __half22float2(*(const __half2*)&vv[j].x), xb = __half22float2(*(const __half2*)&vv[j].y);
        l2[q] += wj;
        a2[q].x = fmaf(wj, xa.x, a2[q].x);
        a2[q].y = fmaf(wj, xa.y, a2[q].y);
        a2[q].z = fmaf(wj, xb.x, a2[q].z);
        a2[q].w = fmaf(wj, xb.y, a2[q].w);
      }
      lw = l2[0] + l2[1];
      ow = make_float4(a2[0].x + a2[1].x, a2[0].y + a2[1].y, a2[0].z + a2[1].z, a2[0].w + a2[1].w);
      lw += __shfl_xor_sync(0xffffffffu, lw, 16);
      ow = make_float4(ow.x + __shfl_xor_sync(0xffffffffu, ow.x, 16), ow.y + __shfl_xor_sync(0xffffffffu, ow.y, 16),
                       ow.z + __shfl_xor_sync(0xffffffffu, ow.z, 16), ow.w + __shfl_xor_sync(0xffffffffu, ow.w, 16));
      if (!__any_sync(0xffffffffu, need != 0)) break;
    }
  }
  float* xs = (float*)smem;
  if (kh == 0) {
    ((float4*)xs)[w * 16 + d4] = ow;
    if (d4 == 0) ((float2*)(xs + 512))[w] = make_float2(Mw, lw);
  }
  __syncthreads();
  if (s == 0 && tid == 0)
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" ::"l"(p.cnt), "r"(par_s ^ 1u) : "memory");
  if (w == 0) {
    float2 gm[4];
    float4 go[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      gm[k] = ((const float2*)(xs + 512))[kh * 4 + k];
      go[k] = ((const float4*)xs)[(kh * 4 + k) * 16 + d4];
    }
    float mr = fmaxf(fmaxf(gm[0].x, gm[1].x), fmaxf(gm[2].x, gm[3].x));
    const float Mr = fmaxf(mr, __shfl_xor_sync(0xffffffffu, mr, 16));
    float wg[4];
#pragma unroll
    for (int k = 0; k < 4; k++) wg[k] = gm[k].x == -INFINITY ? 0.f : ex2(gm[k].x - Mr);
    float l = fmaf(wg[1], gm[1].y, wg[0] * gm[0].y) + fmaf(wg[3], gm[3].y, wg[2] * gm[2].y);
    float4 o4 = make_float4(fmaf(wg[1], go[1].x, wg[0] * go[0].x) + fmaf(wg[3], go[3].x, wg[2] * go[2].x),
                            fmaf(wg[1], go[1].y, wg[0] * go[0].y) + fmaf(wg[3], go[3].y, wg[2] * go[2].y),
                            fmaf(wg[1], go[1].z, wg[0] * go[0].z) + fmaf(wg[3], go[3].z, wg[2] * go[2].z),
                            fmaf(wg[1], go[1].w, wg[0] * go[0].w) + fmaf(wg[3], go[3].w, wg[2] * go[2].w));
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    o4 = make_float4(o4.x + __shfl_xor_sync(0xffffffffu, o4.x, 16), o4.y + __shfl_xor_sync(0xffffffffu, o4.y, 16),
                     o4.z + __shfl_xor_sync(0xffffffffu, o4.z, 16), o4.w + __shfl_xor_sync(0xffffffffu, o4.w, 16));
    const float inv = __fdividef(p.vscale, l);
    const float4 a4 = make_float4(o4.x * inv, o4.y * inv, o4.z * inv, o4.w * inv);
    float ss = a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
#pragma unroll
    for (int x = 1; x < 16; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
    const float rn = rsqrtf(ss / D + 1e-5f);
    if (kh == 0) {
      uint2 u;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(u.x), "=r"(u.y) : "r"(gsm + (hr * 64 + d4 * 4) * 2));
      const __nv_bfloat16* gb = (const __nv_bfloat16*)&u;
      const float vals[4] = {a4.x, a4.y, a4.z, a4.w};
      __nv_bfloat16 ob[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        ob[i] = __float2bfloat16(__fdividef(vals[i] * rn, 1.f + __expf(-__bfloat162float(gb[i]))));
      if (!dry) *(uint2*)(p.out + (size_t)hr * D + d4 * 4) = *(uint2*)ob;
    }
  }
}

static constexpr int D1F_SMEM = 8 * NRB * 4096 + 256 + 2048 + 2048 + 128;
static void d1f_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    cudaGetLastError();
    TORCH_CHECK(false, "d1f: ", what, ": ", cudaGetErrorString(e));
  }
}
int64_t prep_d1f() {
  d1f_check(cudaFuncSetAttribute(d1f, cudaFuncAttributeMaxDynamicSharedMemorySize, D1F_SMEM),
            "the shared-memory attribute");
  int dev = 0, sms = 0, per_sm = 0;
  d1f_check(cudaGetDevice(&dev), "the current device");
  d1f_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "the SM count");
  d1f_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, d1f, 256, D1F_SMEM), "the occupancy query");
  return (int64_t)per_sm * sms;
}
void run_d1f(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
             torch::Tensor seq, torch::Tensor wo, torch::Tensor wml, torch::Tensor cnt, torch::Tensor out, double qsc,
             double sm_scale, double kv_scale, int64_t NS
) {
  TORCH_CHECK(NS >= 16 && NS <= 128 && pt.size(0) == 1 && seq.size(0) == 1, "d1f: B = 1 and NS >= 16");
  P1 p;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.loc = loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr();
  p.vc = (uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>();
  p.seq = seq.data_ptr<int>();
  p.wo = wo.data_ptr<float>();
  p.wml = wml.data_ptr<float>();
  p.cnt = (unsigned long long*)cnt.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.maxp = pt.size(1);
  p.NS = (int)NS;
  p.chunk = (p.maxp + p.NS - 1) / p.NS;
  p.wch = (p.chunk + 7) / 8;
  TORCH_CHECK((long long)p.chunk * p.NS >= p.maxp && 8 * p.wch >= p.chunk, "d1f: split cover");
  p.qsc = qsc;
  p.qk = (float)(sm_scale * 1.4426950408889634);
  p.kinv = 1.f / kv_scale;
  p.vinv = 1.f / kv_scale;
  p.vscale = kv_scale;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)NS + 1);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = D1F_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  d1f_check(cudaLaunchKernelEx(&cfg, d1f, p), "the PDL launch");
}
"""
)
d1f_NAME = "attn_decode1_full_r11vl"
d1f_MERGERS = 16
d1f_DECL = (
    "int64_t prep_d1f(); void run_d1f(torch::Tensor qkv, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, "
    "torch::Tensor pt, "
    "torch::Tensor seq, torch::Tensor wo, torch::Tensor wml, torch::Tensor cnt, torch::Tensor out, double qsc, "
    "double sm_scale, "
    "double kv_scale, int64_t NS);"
)


def d1f__load(name, defines=(), decl=d1f_DECL):
    return load_inline(
        name,
        cpp_sources=decl,
        cuda_sources=d1f_CUDA,
        functions=["prep_d1f", "run_d1f"],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def d1f_build(*, pdl=False):
    """The extension, compiled (no GPU query); pdl: the PDL form."""
    if pdl:
        return d1f__load(d1f_NAME + "_pdlp", ("-DMUSE_PDL",))
    return d1f__load(d1f_NAME)


def d1f_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already) with its launch attribute, the split count and
    the merge scratch (partials tagged 1, the parity word 0). Raises if the attribute cannot be set or the GPU cannot
    hold more than the merge's MERGERS CTAs at once."""
    NS = min(128, (limits.max_pages + NSDIV - 1) // NSDIV)
    if (
        (limits.batch, limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size)
        != (1, 1, 16, 2, 64, 1)
        or limits.window
        or not 16 <= NS <= 128
    ):
        raise ValueError(f"d1f: {limits} is outside decode 1|full")
    ext = d1f_build(pdl=pdl) if ext is None else ext
    resident = ext.prep_d1f()
    if resident <= d1f_MERGERS:
        raise RuntimeError(
            f"d1f: {resident} CTAs fit on the GPU at once <= {d1f_MERGERS}: the merge's waiting CTAs would "
            "leave no room for a split still to arrive"
        )
    dev = limits.device
    tag1 = lambda n: torch.ones((n,), dtype=torch.int32, device=dev).view(torch.float32)
    return {
        "ext": ext,
        "NS": NS,
        "wo": tag1(NS * 16 * 64),
        "wml": tag1(NS * 16 * 2),
        "cnt": torch.zeros((2,), dtype=torch.int32, device=dev),
    }


def d1f_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [1, 1, 1024]."""
    cfg = x["config"]
    ks = float(cfg["kv_scale"])
    state["ext"].run_d1f(
        x["qkv"],
        x["cache_loc"],
        x["k_cache"],
        x["v_cache"],
        x["page_table"],
        x["seq_lens"],
        state["wo"],
        state["wml"],
        state["cnt"],
        out,
        float(cfg["qk_scale_factor"]),
        float(cfg["sm_scale"]) * ks,
        ks,
        state["NS"],
    )
    return out


# ==== zhw: verify 16|full ====
# verify 16|full: gated GQA attention of a verify batch (q_len 8, 16 query / 2 KV heads of 64, page size 1, full
# layer: no RoPE) over the FP8 KV cache, the block's new K / V written to the cache, RMSNorm and the sigmoid gate:
# bf16 out [B, 8, 1024], for batches 9 to 31.
#
# How: ZhimaoL's wst_ct14b, one cooperative launch of one CTA per SM. The batch's 128-key tiles form one line (each
# request's start weighted 3 tiles of setup); each CTA takes an equal range of it, across request boundaries (stream-K
# over requests). In a CTA, 4 producer warps copy K / V with cp.async onto mbarriers; two consumer warpgroups, one per
# KV head, run QK on FP8 wgmma (f16 accumulate), P as E4M3, and PV plus the row sum in one m64n72k32 over a ones row
# of V^T. Pieces store FP32 partials; the last CTA to arrive on a request's ticket folds them in a fixed order and
# writes the output. Why fast: equal work per SM whatever the request lengths, and P from Schraudolph's exp2: the E4M3
# code byte comes out of one f16 FMA (round(8 y) + bias), no MUFU and no conversion. That P is RN_e4m3 of the
# octave-linear 2^y, 0 to +6.15% above exact: +-3.0% around a constant factor, which cancels because P.V and the row
# sum take the same P (the rules let P's exp2 be approximated). Every other exp is exact. Details: the header of the
# CUDA source.
#
# PDL forms (`build(pdl=True, form=...)`, for a layer whose predecessor writes only qkv; the judge file strips them):
# the programmatic stream serialization attribute next to the cooperative one, griddepcontrol.wait in each thread before
# its first qkv read, launch_dependents after the main loop. Form "w": setup, lens prefix and the first page-table reads
# before the wait; "h": also the K / V history copies (producers wait at the new rows' build); "wn": "w" without the
# cooperative attribute (one CTA per SM, co-resident by occupancy).
#
# The tickets and partials are persistent scratch: a state is not reentrant across concurrent streams.
#
# Licence: ZhimaoL/sglang okc_patch/_cuda_src_wst.py (https://github.com/ZhimaoL/sglang, branch x-vfgpdl of its okc
# series), Apache License 2.0, as trimmed in keell0renz/muse-open-kernel-challenge (commit 890809c,
# muse_attention_decode.py,
# Apache License 2.0): the kernel wst_ct14b, its launcher and its host scratch (zhw.cu, this file). What this code
# changes relative to that file:
# - the build switches resolved to the form that file builds (ZH_SCH=1: Schraudolph P; OKC_WST_ACC32=1: FP32
#   partials), the other branches and the exact-exp helpers removed; source lines rewrapped to 120 columns;
# - the scratch (partials, tickets) sized per state for the config's batch instead of a module-level cache; the route
#   (batch 9 to 31, q_len 8, full layer) is the dispatch's row.

zhw_CUDA = r"""// Built on ZhimaoL/sglang wst_ct14b (https://github.com/ZhimaoL/sglang,
//   branch x-vfgpdl, okc_patch/_cuda_src_wst.py) as trimmed in keell0renz/muse-open-kernel-challenge (commit
//   890809c), Apache-2.0; see the file header. Changes here: the build switches resolved to the form that file
//   builds (ZH_SCH=1: Schraudolph P; OKC_WST_ACC32=1: FP32 partials), the other branches and the exact-exp helpers
//   removed, the lines rewrapped to 120 columns.
// zhw: gated GQA attention verify (q_len 8) over every key, batch 9 .. 31, 16 / 2 heads, no RoPE, FP8 KV cache.
// What: out bf16 [B, 8, 1024] = sigmoid(gate) * RMSNorm(attention); the new K / V rows go E4M3 to the cache.
// Band: verify full, batch 9 .. 31.
// Grid: one CTA of 768 threads per SM (cooperative), equal ranges of the batch's 128-key tiles across requests; 4
//   producer warpgroups (cp.async, full / empty mbarriers) feed two consumer warpgroups, one per KV head.
// Sync: pieces store FP32 partials, then fence.acq_rel and a relaxed red on each request's ticket; its folding CTAs
//   spin (ld.acquire) until the count is a multiple of 256. Tickets and partials are persistent. PDL: setup, lens
//   prefix and first page-table reads precede the wait; launch_dependents after the main loop.
// Precision: FP8 QK wgmma with f16 accumulation; P E4M3 by Schraudolph's exp2 (0 to +6.15% above exact; P.V and the
//   row sum share it); FP32 partials; fixed-order fold: deterministic.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define DINL __device__ __forceinline__

DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }

DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DINL void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DINL void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DINL void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DINL void cpa_mbar_arrive_noinc(unsigned bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar) : "memory");
}
DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_f(float& x)    { asm volatile("" : "+f"(x)); }
template <int N> DINL void fence_ubank(unsigned (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_u(b[i]);
}
template <int N> DINL void fence_fbank(float (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_f(b[i]);
}

DINL unsigned long long make_desc_sw128(unsigned saddr) {
    return (unsigned long long)((saddr >> 4) & 0x3FFF)
         | (1ull << 16)
         | ((unsigned long long)(1024 >> 4) << 32)
         | (1ull << 62);
}

template <int ACC>
DINL void wgmma_qk(unsigned* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(ACC));
}

DINL __half2 u32h2(unsigned v) { return *reinterpret_cast<__half2*>(&v); }
DINL unsigned h2u32(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }
DINL unsigned prmt(unsigned a, unsigned b, unsigned sel) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}
DINL int pi_lane(int lam) {
    return (lam & 1) | (((lam >> 2) & 3) << 1) | (((lam >> 1) & 1) << 3) | (lam & 16);
}

constexpr int KIMG = 16384;
constexpr int VIMGH = 8192;
constexpr int STG = KIMG + 2 * VIMGH;
constexpr int RAWB = 16384;
constexpr unsigned NEG = 0xFC00;
#define M_INIT (-30000.0f)
DINL float4 ld_part4(const float* __restrict__ ws_acc, long row, int dq) {
    return __ldcg(reinterpret_cast<const float4*>(ws_acc + row * 64 + dq));
}

DINL void mask_lohi(unsigned (&s)[32], int limA, int limB, int lowA, int lowB, int t) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
        int k0 = 2 * t + 8 * j;
        if (k0 > limA || k0 < lowA)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
        if (k0 + 1 > limA || k0 + 1 < lowA) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
        if (k0 > limB || k0 < lowB)         s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
        if (k0 + 1 > limB || k0 + 1 < lowB) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
    }
}

DINL void wgmma_pv72(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
        "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(1));
}

constexpr int VIMG9 = 9216;

constexpr int STG2 = KIMG + RAWB;
DINL void cpa16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
DINL void wgmma_qkw(unsigned* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
          "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
          "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
          "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DINL bool softmax_sch_a(unsigned (&s)[32], float (&m)[2], float (&al)[2], __half2 (&kc)[2], float qk2f,
                        __half2 qk8h2, int diag, int limA, int limB, int t) {
    if (diag) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = 2 * t + 8 * j;
            if (k0 > limA)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 > limA) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 > limB)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 > limB) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    __half2 t0v[8], t1v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
        t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
    }
#pragma unroll
    for (int st = 4; st > 0; st >>= 1)
#pragma unroll
        for (int j = 0; j < 8; j++) if (j < st) {
            t0v[j] = __hmax2(t0v[j], t0v[j + st]);
            t1v[j] = __hmax2(t1v[j], t1v[j + st]);
        }
    const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
    const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
    al[0] = 1.0f; al[1] = 1.0f;
    const bool ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
    const bool moved = !__all_sync(0xFFFFFFFFu, ok);
    if (moved) {
        float r0 = f0, r1 = f1;
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
        const float mn0 = ceilf(fmaxf(m[0], r0 * qk2f) * 8.0f) * 0.125f;
        const float mn1 = ceilf(fmaxf(m[1], r1 * qk2f) * 8.0f) * 0.125f;
        al[0] = exp2f(m[0] - mn0);
        al[1] = exp2f(m[1] - mn1);
        m[0] = mn0; m[1] = mn1;
        kc[0] = __float2half2_rn(1144.0f - 8.0f * mn0);
        kc[1] = __float2half2_rn(1144.0f - 8.0f * mn1);
    }
    const __half2 h1024 = __float2half2_rn(1024.0f);
#pragma unroll
    for (int j = 0; j < 32; j++)
        s[j] = h2u32(__hmax2(__hfma2(u32h2(s[j]), qk8h2, kc[j & 1]), h1024));
    return moved;
}


template <int CORE = 0>
__device__ __forceinline__ void eng_bal_row(const float* __restrict__ ws_acc, const float* __restrict__ ws_m,
        const float* __restrict__ ws_l,
                                            long recb, int pst, int r, int dq, int np, float vsc, uint4 graw, float eps,
                                            __nv_bfloat16* __restrict__ op, unsigned gmask) {
    float M = -1e30f, Ls = 0.f, a[8];
#pragma unroll
    for (int i = 0; i < 8; i++) a[i] = 0.f;
#pragma unroll 1
    for (int p0 = 0; p0 < np; p0 += 6) {
        float mv[6], lv[6];
        float4 xv[6][2];
#pragma unroll
        for (int p = 0; p < 6; p++) {
            if (p0 + p < np) {
                const long row = recb + (long)(p0 + p) * pst + r;
                mv[p] = __ldcg(ws_m + row);
                lv[p] = __ldcg(ws_l + row);
                xv[p][0] = ld_part4(ws_acc, row, dq);
                xv[p][1] = ld_part4(ws_acc, row, dq + 4);
            } else {
                mv[p] = -1e30f; lv[p] = 0.f; xv[p][0] = xv[p][1] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        float Mc = M;
#pragma unroll
        for (int p = 0; p < 6; p++) Mc = fmaxf(Mc, mv[p]);
        const float sc = exp2f(M - Mc);
        Ls *= sc;
#pragma unroll
        for (int i = 0; i < 8; i++) a[i] *= sc;
        M = Mc;
#pragma unroll
        for (int p = 0; p < 6; p++) {
            const float w = exp2f(mv[p] - M);
            Ls += lv[p] * w;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                a[4 * i] += w * xv[p][i].x; a[4 * i + 1] += w * xv[p][i].y;
                a[4 * i + 2] += w * xv[p][i].z; a[4 * i + 3] += w * xv[p][i].w;
            }
        }
    }
    const float inv = vsc / Ls;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { a[i] *= inv; ss += a[i] * a[i]; }
    if constexpr (CORE) {
        uint4 c;
        unsigned* cu = reinterpret_cast<unsigned*>(&c);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const __nv_bfloat162 rr = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
            cu[i] = *reinterpret_cast<const unsigned*>(&rr);
        }
        *reinterpret_cast<uint4*>(op) = c;
        return;
    }
#pragma unroll
    for (int o2 = 1; o2 < 8; o2 <<= 1) ss += __shfl_xor_sync(gmask, ss, o2);
    const float rn = rsqrtf(ss * (1.0f / 64.f) + eps);
    const __nv_bfloat162* g = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 o;
    unsigned* ou = reinterpret_cast<unsigned*>(&o);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float s0 = 1.f / (1.f + __expf(-__bfloat162float(g[i].x))), s1 = 1.f / (1.f
                + __expf(-__bfloat162float(g[i].y)));
        const __nv_bfloat162 rr = __floats2bfloat162_rn(a[2 * i] * rn * s0, a[2 * i + 1] * rn * s1);
        ou[i] = *reinterpret_cast<const unsigned*>(&rr);
    }
    *reinterpret_cast<uint4*>(op) = o;
}
template <int CORE = 0>
__device__ __forceinline__ void eng_bal_fold(const int* __restrict__ ctr, const float* __restrict__ ws_acc,
        const float* __restrict__ ws_m,
                                             const float* __restrict__ ws_l, const __nv_bfloat16* __restrict__ qkv,
                                                     int qkv_stride,
                                             int gate_col0, __nv_bfloat16* __restrict__ out, float vsc, float eps,
                                             int fb, int wg, int j, int nb, int np, long recb, int L, int t128) {
    const int LG = L * 8;
    const int nk = j < LG ? (LG - j + nb - 1) / nb : 0;
    if (nk <= 0) return;
    const int kk = t128 >> 3, dq = (t128 & 7) * 8;
    if (t128 == 0) {
        unsigned v;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory"); } while (v & 255u);
    }
    asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");
    const unsigned gm = 0xffu << (t128 & 24);
    for (int k = kk; k < nk; k += 16) {
        const int r = j + k * nb;
        const long tok_r = (long)fb * L + (r >> 3);
        const int qcol = (wg * 8 + (r & 7)) * 64 + dq;
        uint4 graw = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (!CORE) graw = *reinterpret_cast<const uint4*>(qkv + tok_r * qkv_stride + gate_col0 + qcol);
        __nv_bfloat16* op = out + tok_r * (16 * 64) + qcol;
        eng_bal_row<CORE>(ws_acc, ws_m, ws_l, recb, 2 * LG, r, dq, np, vsc, graw, eps, op, gm);
    }
}
template <int NST, int PF, int NPW, int RR, int DEC, int CORE = 0>
__global__ void __launch_bounds__(256 + 128 * NPW, 1) wst_ct14b(
    const unsigned char* __restrict__ q8,
    const unsigned char* __restrict__ vc_,
    const int* __restrict__ pt,
    const int* __restrict__ lens,
    float* __restrict__ ws_acc, float* __restrict__ ws_m, float* __restrict__ ws_l,
    const float* __restrict__ k_scale,
    float smqk_log2e, int B, int L, int maxP, int spl, int S, int window,
    const __nv_bfloat16* __restrict__ qkv = nullptr, int qkv_stride = 0, int gate_col0 = 0,
    __nv_bfloat16* __restrict__ out = nullptr, int* __restrict__ tickets = nullptr,
    const float* __restrict__ v_scale = nullptr, const unsigned char* __restrict__ kc_ = nullptr,
    const long long* __restrict__ cache_loc = nullptr, float rcp_k = 1.f, float rcp_v = 1.f, float eps = 1e-5f)
{
    constexpr int PDL = 0, FUSE = 0, EX = 0, MODE = 0, PFL2 = 0, ABL = 0, FQ = CORE ? 0 : 1, PBF = 1;
    constexpr int NPT = 128 * NPW;
    constexpr int NWP = 4 * NPW;
    constexpr int VP = (128 + 4 * NWP - 1) / (4 * NWP);
    const int tid = threadIdx.x;
    const int c = blockIdx.x, G = gridDim.x;
    const int LG = L * 8;

    extern __shared__ __align__(1024) char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned vimg_base = sbase + NST * STG2;
    const unsigned mb = vimg_base + 2 * 2 * VIMG9;
    const unsigned mfull = mb, mempty = mb + NST * 8;
    int* sP = reinterpret_cast<int*>(smem + NST * STG2 + 4 * VIMG9 + 2 * NST * 8 + 64);
    if (tid < NST) {
        mbar_init(mfull + tid * 8, NPT);
        mbar_init(mempty + tid * 8, 256);
    }
    if (tid < 256) {
        const int img = tid >> 6, o = (tid & 63) * 16;
        const unsigned v = o < 128 ? 0x38383838u : 0u;
        *reinterpret_cast<uint4*>(smem + NST * STG2 + img * VIMG9 + 8192 + o) = make_uint4(v, v, v, v);
        fence_proxy_async();
    }
    if (tid >= 256 && tid < 288) {
        const int ln = tid & 31;
        int run = 0;
#pragma unroll 1
        for (int cb = 0; cb < B; cb += 32) {
            const int bb = cb + ln;
            int tl = 0;
            if (bb < B) { const int sb = lens[bb]; tl = (sb + L - (window ? max(0, sb - window + 1) : 0) + 127) >> 7; }
            int x = tl;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (ln >= o) x += y; }
            if (bb < B) sP[bb + 1] = run + x;
            run += __shfl_sync(0xffffffffu, x, 31);
        }
        if (ln == 0) sP[0] = 0;
    }
    fence_barrier_init();
    __syncthreads();
    const int T = sP[B];
    const int Ge = min(G, T);
    if (c >= Ge) return;
    const int bw = spl;
    const int W = T + bw * B;
    auto VV = [&](int bb) { return sP[bb] + bw * bb; };
    auto cof = [&](int v) { return (int)(((long long)(v + 1) * Ge - 1) / W); };
    const int v0 = (int)(((long long)c * W) / Ge), v1 = (int)(((long long)(c + 1) * W) / Ge);
    int b0, tbs = 0, ntl = 0;
    {
        int lo_ = 0, hi_ = B - 1;
        while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (VV(mid) <= v0) lo_ = mid; else hi_ = mid - 1; }
        int bf = -1;
        for (int bb = lo_; bb < B && VV(bb) + bw < v1; bb++) {
            const int r0 = VV(bb) + bw, x0 = max(v0, r0), x1 = min(v1, VV(bb + 1));
            if (x1 > x0) { if (bf < 0) { bf = bb; tbs = x0 - r0; } ntl += x1 - x0; }
        }
        b0 = bf;
    }
    if (ntl == 0) return;

    if (tid >= 256) {
        if (NPW == 1) asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");
        if (NPW >= 2 && NPW <= 4) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (NPW >= 5) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        const int ptid = tid - 256;
        const int pw = ptid >> 5, pl = ptid & 31;
        const int vsub = pl >> 3, vch = pl & 7;
        if (!CORE && ptid < 32 * L) {
            const int isg = ptid >= 16 * L, tq = (isg ? ptid - 16 * L : ptid) >> 4, ln_ = ptid & 15;
#pragma unroll 1
            for (int pb = isg ? b0 : b0 + 1; pb < B && VV(pb) + bw < v1; pb++)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + ((long)pb * L + tq) * qkv_stride + (isg
                        ? gate_col0 : 0) + ln_ * 64));
        }
        int pvs[PF][VP];
        int sb = b0, st_ = tbs, snt = sP[b0 + 1] - sP[b0];
        int sseq = lens[b0], sbs = window ? max(0, sseq - window + 1) : 0;
        int fb = sb, ft = st_, fnt = snt, fseq = sseq, fbase = sbs;
        const int* fprow = pt + (long)fb * maxP;
        auto fetch = [&](int (&pv)[VP]) {
            const int p0 = fbase + ft * 128;
            const int last = fseq + L - 1 - p0;
#pragma unroll
            for (int i = 0; i < VP; i++) {
                const int r = i * 4 * NWP + pw * 4 + vsub;
                if (r < 128) pv[i] = fprow[p0 + min(r, last)];
            }
            if (++ft == fnt) {
                ++fb; ft = 0;
                if (fb < B) { fnt = sP[fb + 1] - sP[fb]; fseq = lens[fb]; fbase = window ? max(0, fseq - window + 1)
                        : 0; fprow = pt + (long)fb * maxP; }
            }
        };
        auto stage = [&](int kt, const int (&pv)[VP]) {
            const int sl = kt % NST;
            const int round = kt / NST;
            if (round > 0) mbar_wait(mempty + sl * 8, (round - 1) & 1);
            if (MODE == 2) {
                mbar_arrive(mfull + sl * 8);
            } else {
                const unsigned st = sbase + sl * STG2;
#pragma unroll
                for (int i = 0; i < VP; i++) {
                    const int r = i * 4 * NWP + pw * 4 + vsub;
                    if (r < 128) {
                        const long src = (long)pv[i] * 128 + vch * 16;
                        cpa16(st + r * 128 + ((vch ^ (r & 7)) << 4), kc_ + src);
                        cpa16(st + KIMG + r * 128 + ((vch ^ ((r >> 4) & 7)) << 4), vc_ + src);
                    }
                }
                cpa_mbar_arrive_noinc(mfull + sl * 8);
            }
        };
#pragma unroll
        for (int u = 0; u < PF; u++) {
#pragma unroll
            for (int i = 0; i < VP; i++) pvs[u][i] = 0;
            if (u < ntl) fetch(pvs[u]);
        }
        bool nrdone = false;
        pdl_wait();
        auto newrows = [&](int nrb) {
            const int nu = ptid >> 3, nd0 = (ptid & 7) * 8;
            const int ntok = nu >> 2, nisv = (nu >> 1) & 1, nkh = nu & 1;
            const bool act = nu < 4 * L;
            float x[8];
            if (act) {
                const uint4 raw = *reinterpret_cast<const uint4*>(qkv + ((long)nrb * L + ntok) * qkv_stride
                                                                  + (16 + 2 * nisv + nkh) * 64 + nd0);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                for (int i = 0; i < 4; i++) { x[2 * i] = __bfloat162float(p2[i].x); x[2 * i
                        + 1] = __bfloat162float(p2[i].y); }
            } else {
#pragma unroll
                for (int i = 0; i < 8; i++) x[i] = 0.f;
            }
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) ss += x[i] * x[i];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            const float sc = nisv ? rcp_v : rsqrtf(ss * (1.0f / 64) + eps) * rcp_k;
            if (act) {
                uint2 q8v;
                q8v.x = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[0] * sc, x[1] * sc), __NV_SATFINITE, __NV_E4M3)
                      | ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[2] * sc, x[3] * sc), __NV_SATFINITE,
                              __NV_E4M3) << 16);
                q8v.y = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[4] * sc, x[5] * sc), __NV_SATFINITE, __NV_E4M3)
                      | ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[6] * sc, x[7] * sc), __NV_SATFINITE,
                              __NV_E4M3) << 16);
                unsigned char* dst = const_cast<unsigned char*>(nisv ? vc_ : kc_) + cache_loc[(long)nrb * L
                        + ntok] * 128 + nkh * 64 + nd0;
                *reinterpret_cast<uint2*>(dst) = q8v;
            }
            __threadfence();
            asm volatile("bar.sync 8, %0;" :: "r"(NPT) : "memory");
        };
        for (int kt0 = 0; kt0 < ntl; kt0 += PF) {
#pragma unroll
            for (int u = 0; u < PF; u++) {
                const int kt = kt0 + u;
                if (kt < ntl) {
                    if (!CORE && !nrdone && sbs + st_ * 128 + 127 >= sseq) { newrows(sb); nrdone = true; }
                    stage(kt, pvs[u]);
                    if (kt + PF < ntl) fetch(pvs[u]);
                    if (++st_ == snt) {
                        ++sb; st_ = 0; nrdone = false;
                        if (sb < B) { snt = sP[sb + 1] - sP[sb]; sseq = lens[sb]; sbs = window ? max(0, sseq - window
                                + 1) : 0; }
                    }
                }
            }
        }
        pdl_trigger();
        return;
    }

    if (NPW == 1) asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
    if (NPW == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 200;" ::: "memory");
    if (NPW == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 176;" ::: "memory");
    if (NPW == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
    if (NPW == 5) asm volatile("setmaxnreg.inc.sync.aligned.u32 168;" ::: "memory");
    if (NPW == 6) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
    const int wg = tid >> 7;
    const int wiw = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int t = lane & 3;
    const int h = lane >> 2;
    const int t128 = tid & 127;
    const int kcv = t128 & 7;
    const int d0 = 16 * (t128 >> 5) + 4 * ((t128 >> 3) & 3);
    const int cbyte = 64 * wg + d0;

    const float qk2f = k_scale[0] * smqk_log2e;
    const int tok0 = 2 * wiw;
    pdl_wait();
    int gb = 0;
#pragma unroll 1
    for (int b = b0, tb0 = tbs; b < B && VV(b) + bw < v1; b++, tb0 = 0) {
    const int tb1 = min(v1, VV(b + 1)) - (VV(b) + bw);
    if (tb1 <= tb0) continue;
    const int nst_total = tb1 - tb0;
    const int seqb = lens[b];
    const int tot = seqb + L;
    const int base = window ? max(0, seqb - window + 1) : 0;
    const int lo = base + tb0 * 128;
    const int hi = min(tot, base + tb1 * 128);
    unsigned qf[8];
    if constexpr (FQ) {
        float x[2][16];
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            const __nv_bfloat16* qp = qkv + ((long)b * L + tok) * qkv_stride + (wg * 8 + h) * 64 + 4 * t;
#pragma unroll
            for (int c4 = 0; c4 < 4; c4++) {
                uint2 raw = make_uint2(0u, 0u);
                if (tok < L) raw = *reinterpret_cast<const uint2*>(qp + 16 * c4);
                const __nv_bfloat162 u0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
                const __nv_bfloat162 u1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
                x[rr][4 * c4 + 0] = __bfloat162float(u0.x); x[rr][4 * c4 + 1] = __bfloat162float(u0.y);
                x[rr][4 * c4 + 2] = __bfloat162float(u1.x); x[rr][4 * c4 + 3] = __bfloat162float(u1.y);
            }
        }
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) ss += x[rr][i] * x[rr][i];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            const float rn = rsqrtf(ss * (1.0f / 64) + eps);
#pragma unroll
            for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
                for (int hi2 = 0; hi2 < 2; hi2++) {
                    const int c4 = 2 * sl2 + hi2;
                    qf[4 * sl2 + rr + 2 * hi2] =
                        (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[rr][4 * c4] * rn, x[rr][4 * c4 + 1] * rn),
                                __NV_SATFINITE, __NV_E4M3)
                        | ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[rr][4 * c4 + 2] * rn, x[rr][4 * c4
                                + 3] * rn), __NV_SATFINITE, __NV_E4M3) << 16);
                }
        }
    } else {
#pragma unroll
    for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            const unsigned char* qp = q8 + (((long)b * L + tok) * 16 + wg * 8 + h) * 64
                                    + sl2 * 32 + 4 * t;
            qf[4 * sl2 + rr]     = (tok < L) ? *reinterpret_cast<const unsigned*>(qp) : 0u;
            qf[4 * sl2 + rr + 2] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp + 16) : 0u;
        }
    }

    float m[2] = {M_INIT, M_INIT}, al[2];
    __half2 kc[2] = {__float2half2_rn(-60000.0f), __float2half2_rn(-60000.0f)};
    const __half2 qk8h2 = __float2half2_rn(8.0f * qk2f);
    float acc[36];
#pragma unroll
    for (int i = 0; i < 36; i++) acc[i] = 0.f;
    float alc[2] = {1.f, 1.f};
    bool fl = false;
    float* const fsm = reinterpret_cast<float*>(smem + (NST * STG2 + 4 * VIMG9 + 2 * NST * 8 + 64 + ((4 * (B + 1)
            + 15) & ~15))) + wg * 128 + t128;
    unsigned sv[32] = {}, pk[16] = {};

    const int vA = min(hi - 1, seqb + tok0);
    const int vB = min(hi - 1, seqb + tok0 + 1);
    const int wA = window ? (seqb + tok0 - window + 1) : -0x40000000;
    const int wB = window ? (seqb + tok0 + 2 - window) : -0x40000000;
    if (nst_total > 0) {
        unsigned voff[16], vsto[4];
#pragma unroll
        for (int ww = 0; ww < 4; ww++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int lamb = kcv * 16 + ww * 4;
                const int kk = ((lamb + q) & ~31) | pi_lane((lamb + q) & 31);
                voff[4 * ww + q] = KIMG + kk * 128 + ((((cbyte >> 4) ^ ((kk >> 4) & 7)) << 4) | (cbyte & 15));
            }
#pragma unroll
        for (int rr = 0; rr < 4; rr++) vsto[rr] = (d0 + rr) * 128 + ((kcv ^ ((d0 + rr) & 7)) << 4);
        fence_ubank(voff);
        fence_ubank(vsto);
        const unsigned long long dq0 = make_desc_sw128(sbase + 64 * wg);
        const unsigned long long dv0 = make_desc_sw128(vimg_base + wg * VIMG9);
        auto qk_issue = [&](unsigned (&s_)[32], int kt) {
            if (ABL & 64) return;
            const unsigned long long dq = dq0 + (unsigned long long)(((gb + kt) % NST) * (STG2 >> 4));
            wgmma_fence();
            wgmma_qkw(s_, qf, dq);
            wgmma_qk<1>(s_, qf + 4, dq + 2);
            wgmma_commit();
        };
        auto pv_issue = [&](int kt) {
            if (ABL & 4) return;
            const unsigned long long dv = dv0 + (unsigned long long)(((gb + kt) & 1) * (2 * VIMG9 >> 4));
            fence_fbank(acc);
            fence_ubank(pk);
            wgmma_fence();
#pragma unroll
            for (int js = 0; js < 4; js++) wgmma_pv72(acc, pk + 4 * js, dv + 2 * js);
            wgmma_commit();
        };
        auto vtrans = [&](int kt) {
            if (ABL & 1) {
                if (!(ABL & 4096)) fence_proxy_async();
                if (!(ABL & 8192)) asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");
                return;
            }
            const char* rb = smem + ((gb + kt) % NST) * STG2;
            unsigned w[4][4];
#pragma unroll
            for (int ww = 0; ww < 4; ww++) {
                unsigned lv[4];
#pragma unroll
                for (int q = 0; q < 4; q++) lv[q] = *reinterpret_cast<const unsigned*>(rb + voff[4 * ww + q]);
                const unsigned t0 = prmt(lv[0], lv[1], 0x5140);
                const unsigned t1 = prmt(lv[0], lv[1], 0x7362);
                const unsigned t2 = prmt(lv[2], lv[3], 0x5140);
                const unsigned t3 = prmt(lv[2], lv[3], 0x7362);
                w[ww][0] = prmt(t0, t2, 0x5410);
                w[ww][1] = prmt(t0, t2, 0x7632);
                w[ww][2] = prmt(t1, t3, 0x5410);
                w[ww][3] = prmt(t1, t3, 0x7632);
            }
            char* vimg = smem + NST * STG2 + (((gb + kt) & 1) * 2 + wg) * VIMG9;
#pragma unroll
            for (int rr = 0; rr < 4; rr++)
                *reinterpret_cast<uint4*>(vimg + vsto[rr]) = make_uint4(w[0][rr], w[1][rr], w[2][rr], w[3][rr]);
            fence_proxy_async();
            asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");
        };
        bool resc = false;
        auto sm_a = [&](unsigned (&s_)[32], int kt) {
            const int p0 = lo + kt * 128;
            const int limA = vA - p0, limB = vB - p0;
            const int lowA = wA - p0, lowB = wB - p0;
            const int diag = (limA < 127) | (limB < 127);
            const int wdiag = (lowA > 0) | (lowB > 0);
            if (wdiag) mask_lohi(s_, limA, limB, lowA, lowB, t);
            resc = softmax_sch_a(s_, m, al, kc, qk2f, qk8h2, diag & !wdiag, limA, limB, t);
        };
        auto sm_b = [&](unsigned (&s_)[32]) {
            if (resc) {
#pragma unroll
                for (int j = 0; j < 9; j++) {
                    acc[4 * j]     *= al[0]; acc[4 * j + 1] *= al[0];
                    acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
                    if (j < 1) { alc[0] *= al[0]; alc[1] *= al[1]; }
                }
            }
#pragma unroll
            for (int js = 0; js < 4; js++) {
                pk[4 * js]     = prmt(s_[8 * js],     s_[8 * js + 2], 0x6420);
                pk[4 * js + 1] = prmt(s_[8 * js + 1], s_[8 * js + 3], 0x6420);
                pk[4 * js + 2] = prmt(s_[8 * js + 4], s_[8 * js + 6], 0x6420);
                pk[4 * js + 3] = prmt(s_[8 * js + 5], s_[8 * js + 7], 0x6420);
            }
        };
        const bool live = !DEC || tok0 < L;
        {
            unsigned s0[32];
            mbar_wait(mfull + (gb % NST) * 8, (gb / NST) & 1);
            fence_proxy_async();
            qk_issue(s0, 0);
            vtrans(0);
            wgmma_wait<0>();
            fence_ubank(s0);
            mbar_arrive(mempty + (gb % NST) * 8);
            if (live) {
                sm_a(s0, 0);
                sm_b(s0);
            }
        }
        if (RR && nst_total > 1 && wg == 1) asm volatile("bar.arrive 6, 256;" ::: "memory");   // WG0 issues first
        for (int kt = 1; kt < nst_total; kt++) {
            const int sl_ = (gb + kt) % NST;
            unsigned s1[32];
            mbar_wait(mfull + sl_ * 8, ((gb + kt) / NST) & 1);
            if (!(ABL & 8)) fence_proxy_async();
            if (RR) asm volatile("bar.sync %0, 256;" :: "r"(6 + wg) : "memory");
            qk_issue(s1, kt);
            if ((kt & 15) == 0) {
#pragma unroll
                for (int i = 0; i < 36; i++) {
                    float* const p_ = fsm + i * 256;
                    *p_ = fl ? fmaf(*p_, alc[(i >> 1) & 1], acc[i]) : acc[i];
                    acc[i] = 0.f;
                }
                alc[0] = 1.f; alc[1] = 1.f; fl = true;
            }
            pv_issue(kt - 1);
            if (RR) asm volatile("bar.arrive %0, 256;" :: "r"(6 + (wg ^ 1)) : "memory");
            vtrans(kt);
            wgmma_wait<1>();
            fence_ubank(s1);
            mbar_arrive(mempty + sl_ * 8);
            if (live && !(ABL & 2)) sm_a(s1, kt);
            fence_ubank(s1);
            wgmma_wait<0>();
            fence_fbank(acc);
            fence_ubank(pk);
            if (live && !(ABL & 2)) sm_b(s1);
        }
        if (RR && nst_total > 1 && wg == 0) asm volatile("bar.sync 6, 256;" ::: "memory");   // WG1's last arrive
        pv_issue(nst_total - 1);
        wgmma_wait<0>();
        if (fl) {
#pragma unroll
            for (int i = 0; i < 36; i++) acc[i] = fmaf(fsm[i * 256], alc[(i >> 1) & 1], acc[i]);
        }
    }
    fence_ubank(pk);
    fence_fbank(acc);
    {
        const long pbase = ((long)(c + b) * 2 + wg) * LG;
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            if (tok >= L) continue;
            const long row = pbase + tok * 8 + h;
            if (t == 0) {
                ws_m[row] = m[rr];
                ws_l[row] = acc[32 + 2 * rr];
            }
            float* op = ws_acc + row * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++)
                *reinterpret_cast<float2*>(op + 8 * j) = make_float2(acc[4 * j + 2 * rr], acc[4 * j + 2 * rr + 1]);
        }
    }
    gb += nst_total;
    }
    asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");   // every partial + m / l store of this WG issued
    pdl_trigger();
    if (t128 == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll 1
        for (int ab = b0; ab < B && VV(ab) + bw < v1; ab++) {
            if (min(v1, VV(ab + 1)) <= max(v0, VV(ab) + bw)) continue;
            const int cf = cof(VV(ab) + bw), cl = cof(VV(ab + 1) - 1);
            const unsigned inc = c == cl ? (unsigned)(256 - (cl - cf + 1) + 1) : 1u;
            asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(tickets + ab * 2 + wg), "r"(inc) : "memory");
        }
    }
    const float vsc = v_scale[0];
#pragma unroll 1
    for (int fb = b0; fb < B && VV(fb) + bw < v1; fb++) {
        if (min(v1, VV(fb + 1)) <= max(v0, VV(fb) + bw)) continue;
        const int cf = cof(VV(fb) + bw), cl = cof(VV(fb + 1) - 1);
        const int nb = cl - cf + 1, j = c - cf;
        const int jlo = nb >= 3 ? 1 : 0, jhi = nb >= 3 ? nb - 2 : nb - 1;
        if (j < jlo || j > jhi) continue;
        eng_bal_fold<CORE>(tickets + fb * 2 + wg, ws_acc, ws_m, ws_l, qkv, qkv_stride, gate_col0, out, vsc, eps, fb,
                wg, j - jlo, jhi - jlo + 1, nb,
                     ((long)(cf + fb) * 2 + wg) * LG, L, t128);
    }
}

template <int NST, int PF = 2, int NPW = 4, int RR = 1, int CORE = 0>
static void launch_ct14b(int G, cudaStream_t stream,
                         const unsigned char* vcp, const unsigned char* kcp, const int* pt, const int* lens,
                         float* wa, float* wm, float* wl, const float* ks, float smqk, int B, int L, int maxP,
                                 int window, int bw,
                         const __nv_bfloat16* qkv, int qkv_stride, const long long* cache_loc, float rcp_k,
                                 float rcp_v, float eps,
                         __nv_bfloat16* out, int* tick, const float* vs, const unsigned char* q8 = nullptr) {
    auto f0 = wst_ct14b<NST, PF, NPW, RR, 0, CORE>;
    TORCH_CHECK(L > 1, "wst_attn_bal: q_len 1 is not built");
    const int smem = NST * STG2 + 4 * VIMG9 + 2 * NST * 8 + 64 + ((4 * (B + 1) + 15) & ~15) + 36864;
    static int set = 0;
    if (smem > set) {
        cudaFuncSetAttribute(f0, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = smem;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)G, 1, 1);
    cfg.blockDim = dim3(256 + 128 * NPW, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int na = 0;
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na++].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = na;
    cudaError_t e = cudaLaunchKernelEx(&cfg, f0, q8, vcp, pt, lens, wa, wm, wl, ks, smqk,
                                       B, L, maxP, bw, G, window, qkv, qkv_stride, (16 + 2 * 2) * 64, out, tick, vs,
                                               kcp, cache_loc,
                                       rcp_k, rcp_v, eps);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void wst_attn_bal(torch::Tensor qkv, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                  torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor ws_acc, torch::Tensor ws_m,
                  torch::Tensor ws_l, torch::Tensor k_scale, double smqk_log2e, int64_t B, int64_t L, int64_t maxP,
                  int64_t G, int64_t window, int64_t bw, double rcp_k, double rcp_v, double eps,
                  torch::Tensor out, torch::Tensor tickets, torch::Tensor v_scale) {
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_ct14b<4, 2, 4, 1>((int)G, stream, reinterpret_cast<const unsigned char*>(v_cache.data_ptr()),
                             reinterpret_cast<const unsigned char*>(k_cache.data_ptr()), page_table.data_ptr<int>(),
                             seq_lens.data_ptr<int>(), reinterpret_cast<float*>(ws_acc.data_ptr()),
                                     ws_m.data_ptr<float>(),
                             ws_l.data_ptr<float>(), k_scale.data_ptr<float>(), (float)smqk_log2e, (int)B, (int)L,
                                     (int)maxP,
                             (int)window, (int)bw, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                                     (int)qkv.stride(0),
                             reinterpret_cast<const long long*>(cache_loc.data_ptr()), (float)rcp_k, (float)rcp_v,
                                     (float)eps,
                             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), tickets.data_ptr<int>(),
                                     v_scale.data_ptr<float>());
}
"""
zhw_NAME = "attn_verify_full_wst_ct14b"
zhw_BATCHES = (9, 31)
zhw_BW = 3
zhw_DECL = (
    "void wst_attn_bal(torch::Tensor qkv, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, "
    "torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor ws_acc, torch::Tensor ws_m, torch::Tensor ws_l, "
    "torch::Tensor k_scale, double smqk_log2e, int64_t B, int64_t L, int64_t maxP, int64_t G, int64_t window, "
    "int64_t bw, double rcp_k, double rcp_v, double eps, torch::Tensor out, torch::Tensor tickets, "
    "torch::Tensor v_scale);"
)


def zhw__load(name, defines=()):
    return load_inline(
        name,
        cpp_sources=zhw_DECL,
        cuda_sources=zhw_CUDA,
        functions=["wst_attn_bal"],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-Xcompiler=-fno-gnu-unique",
            *defines,
            "-gencode=arch=compute_90a,code=sm_90a",
        ],
        verbose=False,
    )


def zhw_build(*, pdl=False, form="w"):
    """The extension, compiled (no GPU query); pdl: the PDL form `form` (module docstring)."""
    if pdl:
        flags = {
            "w": ("-DMUSE_PDL",),
            "h": ("-DMUSE_PDL", "-DMUSE_PDL_HIST"),
            "wn": ("-DMUSE_PDL", "-DMUSE_PDL_NOCOOP"),
        }
        return zhw__load(f"{zhw_NAME}_pdl{form}", flags[form])
    return zhw__load(zhw_NAME)


def zhw_prepare(limits, *, pdl=False, ext=None):
    """State for a config's limits: the extension (ext: built already), the grid (one CTA per SM) and the scratch:
    FP32 partial rows (G + B) x 2 KV heads x 64 (token, head) rows and the per-(request, KV head) tickets (+256 per
    launch: never reset). Raises outside verify 9 .. 31 full."""
    if (
        not zhw_BATCHES[0] <= limits.batch <= zhw_BATCHES[1]
        or (limits.q_len, limits.num_q_heads, limits.num_kv_heads, limits.head_dim, limits.page_size)
        != (8, 16, 2, 64, 1)
        or limits.window
    ):
        raise ValueError(f"zhw: {limits} is outside verify 9 .. 31 full")
    dev = limits.device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    n = (G + limits.batch) * 2 * 64
    return {
        "ext": zhw_build(pdl=pdl) if ext is None else ext,
        "G": G,
        "acc": torch.empty((n, 64), dtype=torch.float32, device=dev),
        "m": torch.empty((n,), dtype=torch.float32, device=dev),
        "l": torch.empty((n,), dtype=torch.float32, device=dev),
        "tickets": torch.zeros((2 * limits.batch,), dtype=torch.int32, device=dev),
    }


def zhw_run(state, x, out):
    """Launch on the current stream: x the judge's inputs (tensors and config), out bf16 [B, 8, 1024]."""
    cfg = x["config"]
    B, L = cfg["batch"], 8
    pt = x["page_table"]
    rk = 1.0 / float(cfg["kv_scale"])
    state["ext"].wst_attn_bal(
        x["qkv"].view(B * L, -1),
        x["k_cache"].view(torch.uint8),
        x["v_cache"].view(torch.uint8),
        pt,
        x["seq_lens"],
        x["cache_loc"],
        state["acc"],
        state["m"],
        state["l"],
        x["k_scale"],
        float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E,
        B,
        L,
        pt.stride(0),
        state["G"],
        0,
        zhw_BW,
        rk,
        rk,
        1e-5,
        out.view(B * L, -1),
        state["tickets"],
        x["v_scale"],
    )
    return out


BF16_BANDS = {
    'qkv_gate': (
        (1, 1, 'qkv_c11_gemv'),
        (2, 8, 'qkv_c12_gemv'),
        (17, 32, 'qkv_c12_gemm'),
        (33, 128, 'qkv_bf16_gemm'),
        (256, 256, 'bf16_cublaslt_gemm'),
    ),
    'o': ((33, 128, 'o_bf16_gemm_halfstage'), (256, 256, 'o_bf16_gemm')),
    'pooler': ((33, 224, 'pooler_c12_gemm_tile'), (225, 256, 'bf16_cublaslt_gemm')),
    'unpooler': (
        (33, 96, 'unpooler_c12_gemm_tile'),
        (97, 128, 'unpooler_c12_gemm_splitk'),
        (129, 160, 'unpooler_c12_gemm_tile'),
        (256, 256, 'bf16_cublaslt_gemm'),
    ),
    'router': ((33, 128, 'router_hilo_gemm_cluster_tokentile'),),
}


# ====================================================================================================================
# layer: The layer: prepare() and kernel_fn(): qkv -> attention -> o -> boundary 1 -> pooler + router -> routing ->
# experts -> unpooler -> boundary 2.
# ====================================================================================================================


def prepare(weights):
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    st = {}
    st["qkv"] = weights["qkv_gate"].contiguous()
    st["o"] = weights["o"].contiguous()
    st["pr"] = torch.cat([weights["pooler"], hi, lo], 0).contiguous()  # T > 32: ltf at 256, else cuBLAS (FP32 out)
    st["unpool"] = weights["unpooler"].contiguous()
    # Every BF16 checkpoint weight stays BF16. Norms apply (1 + w), formed in FP32 at use.
    st["gate1"] = weights["attn_residual_gate"].contiguous()
    st["gate2"] = weights["ffn_residual_gate"].contiguous()
    st["g_preffn"] = weights["pre_ffn_norm"].contiguous()
    st["g_preexp"] = weights["pre_expert_norm"].contiguous()
    st["g_postffn"] = weights["post_ffn_norm"].contiguous()
    st["g_next"] = weights["next_pre_attn_norm"].contiguous()
    st["bias"] = weights["router_bias"].float().contiguous()
    st["moe_prmt"] = MOE_PRMT and moe_scales_prmt_exact(weights, 0, LOCAL_EXPERTS)
    _build_all(moe_prmt=st["moe_prmt"])
    boundary2c_selftest()
    st["moe"] = moe_prepare(
        {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
        | {"post_norm_w": weights["post_expert_norm"]},
        0,
        LOCAL_EXPERTS,
        pdl=True,
    )
    _bfp_prepare(weights, st)
    c11p_prepare(weights, st)
    c11v_prepare(weights, st)
    st["attn"] = _attn_prepare(st["qkv"].device)
    st["pr_part"] = _guarded(torch.zeros(ROUTER_PART_NUMEL, dtype=torch.float32, device=st["qkv"].device))
    pr32_selftest(weights, st)
    pr16_selftest(weights, st)
    poolr32_prepare(weights, st)
    ltf_prepare(st)
    st["bf"] = {name: prep(weights) for name, (prep, _) in BF_MODULES.items()}
    torch.cuda.synchronize()
    _attn_selftest(st)
    _warmup(st)
    _check_guards()
    return st


def kernel_fn(data, state):
    return _layer(data, state)


def _layer(data, state, rec=None):
    """kernel_fn's body; rec, if given, receives the intermediate tensors (for stage-by-stage checks)."""
    cfg = data["config"]
    T = cfg["tokens"]
    if not (_supported7(cfg) and _att_fits7(data, cfg)):
        raise RuntimeError(f"decode layer: shape outside the attention kernel's coverage: {cfg}")
    x = data["attn_input"]
    qkv = _proj(state, "qkv_gate", x, T, QKV_ROWS, HIDDEN)
    o_in = _decode_attention7(data, state, qkv)
    if rec is not None:
        rec.update(qkv=qkv, o_in=o_in)
    return _after_attention(data, state, o_in, T, rec)


# Size bands by token count T = batch * q_len: rows (lo, hi, kernel), inclusive and sorted; a T no row covers runs the
# stage's stock path (cuBLAS as SGLang; one FP32-out GEMM for the pooler + router; the bulk boundaries). BANDS: these
# rows over the muse_bf16_proj table at its pin (BF16_BANDS), these winning; the pooler + router takes a BF16 pair only
# where that table has both rows. Chosen on H200 in this layer against SGLang, every call checked.
DECODE_BANDS = {
    "qkv_gate": ((2, 7, "proj_c12_gemv"), (9, 15, "proj_c12_gemv"), (16, 16, "qkv_c12_gemv_or_ahead")),
    "o": ((1, 1, "proj_c12_gemv_early"), (2, 8, "proj_c12_gemv"), (9, 32, "proj_c12_gemv_early")),
    "boundaries": ((1, 1, "sliced_pdl"), (2, 8, "sliced"), (9, 32, "cluster")),
    "pooler_router": (
        (1, 1, "pooler_c11_gemv_routerfp32_splitk"),
        (2, 7, "pooler_c12_gemv_routerfp32"),
        (8, 8, "pooler_c11_gemv_routerfp32"),
        (9, 16, "pooler_c12_gemv_routerhilo"),
        (17, 32, "pooler_c12_gemv_routerhilo_2tile"),
        (256, 256, "pooler_bf16_gemm_routerhilo"),
    ),
    "unpooler": ((1, 1, "proj_c12_gemv_early"), (2, 8, "proj_c12_gemv"), (9, 32, "proj_c12_gemv_early")),
}
# Attention by (layer type, q_len): batch rows of the muse_attention_decode board's modules; any other batch runs
# attn_fp8_splitkv (zhw ties it at batch 16). The full-layer modules need FULL_MIN_SLOTS page-table slots or more.
ATTENTION_BANDS = {
    ("sliding", 1): ((1, 1, "b1d_c3"), (2, 32, "bds")),
    ("sliding", 8): ((1, 1, "b1h"), (2, 32, "vc")),
    ("full", 1): ((1, 1, "d1f"),),
    ("full", 8): ((9, 15, "zhw"), (17, 31, "zhw")),
}


def _compose(bf16, own):
    """own's rows over bf16's, per stage of own (own wins where both cover a T), as sorted maximal rows."""
    bf = {s: {t: k for lo, hi, k in rows for t in range(lo, hi + 1)} for s, rows in bf16.items()}
    pool, router = bf.get("pooler", {}), bf.get("router", {})
    bf["pooler_router"] = {t: f"{k}+{router[t]}" for t, k in pool.items() if t in router}
    out = {}
    for stage, rows in own.items():
        pick = {**bf.get(stage, {}), **{t: k for lo, hi, k in rows for t in range(lo, hi + 1)}}
        runs = []
        for t in sorted(pick):
            if runs and runs[-1][1] == t - 1 and runs[-1][2] == pick[t]:
                runs[-1][1] = t
            else:
                runs.append([t, t, pick[t]])
        out[stage] = tuple(map(tuple, runs))
    return out


BANDS = _compose(BF16_BANDS, DECODE_BANDS)


def _band(rows, x):
    """The kernel of the row covering x, else None (the stock path)."""
    return next((k for lo, hi, k in rows if lo <= x <= hi), None)


_PROJ_W = {"qkv_gate": "qkv", "o": "o", "unpooler": "unpool"}  # cuBLAS weights


def _proj(state, layer, x, T, n, k):
    """One BF16 projection, BF16 out, by BANDS: sk2 (_early: the next kernel launches at its entry), a muse_bf16_proj
    module, else cuBLAS (as SGLang)."""
    kern = _band(BANDS[layer], T)
    if kern in ("proj_c12_gemv", "proj_c12_gemv_early"):
        return _bfp_gemm(state, layer, x, T, n, k, kern == "proj_c12_gemv_early")
    if kern:
        return BF_MODULES[kern][1]({"x": x, "config": {"layer": layer}}, state["bf"][kern])
    return torch.mm(x, state[_PROJ_W[layer]][:n].t())


def _after_attention(data, state, o_in, T, rec=None):
    """o projection onwards: residual boundary, router, experts, unpooler, final boundary, each by BANDS. o_in already
    carries rmsnorm(o) * sigmoid(gate). The fused pooler + router kernels run the router in FP32 on boundary 1's FP32
    row up to 8 tokens (as SGLang), as BF16 hi + lo above. The sliced boundaries (sliced, sliced_pdl) make the unpooler
    write only this GPU's slice."""
    dev = o_in.device
    pdl = _pdl(T)
    glue = _glue()
    a = _proj(state, "o", o_in, T, HIDDEN, Q_DIM)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    form = _band(BANDS["boundaries"], T)
    sliced = form in ("sliced", "sliced_pdl")
    if sliced:
        # c (s1 on the unpooler's slice, alpha2 * s1 past it), the tail's sum of squares, and the FP32 router row
        s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
        tail = torch.empty((T,), device=dev, dtype=torch.float32)
        hr = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
        glue.o_bf16_addnorm_sliced_launch(
            a, data["stream"], state["gate1"], state["g_preffn"], state["gate2"], s1, tail, h, hr, pdl
        )
    else:  # s1 held in FP16 until boundary 2
        s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float16)
        glue.o_bf16_addnorm_cluster_bulk_launch(a, data["stream"], state["gate1"], state["g_preffn"], s1, h, pdl)
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    wts = torch.empty((T, 8), device=dev, dtype=torch.float32)
    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    route = (state["bias"], state["g_preexp"], data["local_start"], ids, wts, lids, xm, pdl)
    pr = _band(BANDS["pooler_router"], T)
    if pr == "pooler_c11_gemv_routerfp32_splitk":  # router logits; it launches at o_bf16_addnorm_sliced_kernel's entry
        sliding = data["config"]["window"] > 0
        pooled, logits = c11p_run(state["c11p"], h, hr, POOL_PDL_N if pdl else 0, sliding)  # bf16 [T, 4096], [T, 256]
        glue.router_fp32_topk_logits_launch(pooled, logits, *route)
    elif pr in (
        "pooler_c12_gemv_routerfp32",
        "pooler_c11_gemv_routerfp32",
        "pooler_c12_gemv_routerhilo",
        "pooler_c12_gemv_routerhilo_2tile",
    ):  # the router's partials (st["pr_part"]) -> route_q
        if pr == "pooler_c11_gemv_routerfp32":
            pooled = c11v_run(state["c11p"], h, hr, state["pr_part"], C11V_PDL_N if pdl else 0)
        elif pr == "pooler_c12_gemv_routerfp32":
            pooled = pr32_run(h, hr, state, pdl)
        elif pr == "pooler_c12_gemv_routerhilo":
            pooled = pr16_run(h, state, pdl)
        else:
            pooled = poolr32_run(h, state, pdl)
        glue.router_fp32_topk_partials_launch(pooled, state["pr_part"], *route)
    elif pr == "pooler_bf16_gemm_routerhilo":
        glue.router_fp32_topk_cat_launch(ltf_run(h, state["ltf"]), *route)
    elif pr:  # a muse_bf16_proj pooler + router pair
        pm, rm = pr.split("+")
        glue.router_fp32_topk_logits_launch(
            BF_MODULES[pm][1]({"x": h, "config": {"layer": "pooler"}}, state["bf"][pm]),
            BF_MODULES[rm][1]({"x": h, "config": {"layer": "router"}}, state["bf"][rm]),
            *route,
        )
    else:
        glue.router_fp32_topk_cat_launch(torch.mm(h, state["pr"].t(), out_dtype=torch.float32), *route)
    # experts: the muse_moe_w4a16 board's kernel (its builds by token count, PDL on); lids: local expert ids,
    # -1 = another GPU's
    m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    moe_run(state["moe"], xm, lids, wts, m)
    f = _proj(state, "unpooler", m, T, UNPOOL_SLICE if sliced else HIDDEN, D_EXPERT)
    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if form == "sliced_pdl" and pdl:  # its c / tail loads precede the wait: the pooler's launch_dependents precede it
        glue.unpooler_bf16_addnorm_sliced_pdl_launch(
            f, s1, tail, state["gate2"], state["g_postffn"], state["g_next"], s2, out
        )
    elif sliced:
        glue.unpooler_bf16_addnorm_sliced_launch(
            f, s1, tail, state["gate2"], state["g_postffn"], state["g_next"], s2, out, pdl
        )
    else:
        glue.unpooler_bf16_addnorm_cluster_bulk_launch(
            f, s1, state["gate2"], state["g_postffn"], state["g_next"], s2, out, pdl
        )
    if rec is not None:  # sliced: s1 holds c (alpha2 * s1 past the slice)
        rec.update(a=a, s1=s1.float(), h=h, lids=lids, wts=wts, xm=xm, m=m, f=f)
    return out, s2, ids


# BANDS' muse_bf16_proj modules: module -> (prepare, kernel_fn); the 1-32-token ones in PDL form (launch_dependents
# right after their own wait: QKV_EARLY).
BF_MODULES = {
    "qkv_c11_gemv": (lambda w: qkv_c11_gemv_prepare_pdl(w, early=QKV_EARLY), qkv_c11_gemv_kernel_fn),
    "qkv_c12_gemv": (lambda w: qkv_c12_gemv_prepare_pdl(w, early=QKV_EARLY), qkv_c12_gemv_kernel_fn),
    "qkv_c12_gemv_or_ahead": (
        lambda w: qkv_c12_gemv_or_ahead_prepare_pdl(w, early=QKV_EARLY),
        qkv_c12_gemv_or_ahead_kernel_fn,
    ),
    "qkv_c12_gemm": (lambda w: qkv_c12_gemm_prepare_pdl(w, early=QKV_EARLY), qkv_c12_gemm_kernel_fn),
    "qkv_bf16_gemm": (qkv_bf16_gemm_prepare_pdl, qkv_bf16_gemm_kernel_fn),
    "bf16_cublaslt_gemm": (bf16_cublaslt_gemm_prepare, bf16_cublaslt_gemm_kernel_fn),
    "o_bf16_gemm_halfstage": (o_bf16_gemm_halfstage_prepare_pdl, o_bf16_gemm_halfstage_kernel_fn),
    "o_bf16_gemm": (o_bf16_gemm_prepare, o_bf16_gemm_kernel_fn),
    "pooler_c12_gemm_tile": (pooler_c12_gemm_tile_prepare_pdl, pooler_c12_gemm_tile_kernel_fn),
    "unpooler_c12_gemm_splitk": (unpooler_c12_gemm_splitk_prepare_pdl, unpooler_c12_gemm_splitk_kernel_fn),
    "unpooler_c12_gemm_tile": (unpooler_c12_gemm_tile_prepare, unpooler_c12_gemm_tile_kernel_fn),
    # no attribute: its trigger launches routing
    "router_hilo_gemm_cluster_tokentile": (
        router_hilo_gemm_cluster_tokentile_prepare_pdl_trigger,
        router_hilo_gemm_cluster_tokentile_kernel_fn,
    ),
}
QKV_EARLY = 2  # BF16 PDL forms trigger right after their own wait: later pre-wait reads stay ordered
ZHW_FORM = "wn"  # zhw's PDL form: non-cooperative, so it launches under PDL like attn_fp8_splitkv.cu's kernel
# ATTENTION_BANDS' modules (muse_attention_decode, PDL form): module -> (build, prepare(limits), run)
ATTENTION_MODULES = {
    "b1d_c3": (lambda: b1d_c3_build(pdl=True), lambda lim: b1d_c3_prepare(lim, pdl=True), b1d_c3_run),
    "bds": (lambda: bds_build(pdl=True), lambda lim: bds_prepare(lim, pdl=True), bds_run),
    "b1h": (lambda: b1h_build(pdl=True), lambda lim: b1h_prepare(lim, pdl=True), b1h_run),
    "vc": (lambda: vc_build(pdl=True), lambda lim: vc_prepare(lim, pdl=True), vc_run),
    "d1f": (lambda: d1f_build(pdl=True), lambda lim: d1f_prepare(lim, pdl=True), d1f_run),
    "zhw": (
        lambda: zhw_build(pdl=True, form=ZHW_FORM),
        lambda lim: zhw_prepare(lim, pdl=True, ext=zhw_build(pdl=True, form=ZHW_FORM)),
        zhw_run,
    ),
}


MOE_PRMT = True  # moe's PRMT scale decode (VARIANTS) where exact (all scale bytes normal E4M3), else its LUT decode
UNPOOL_SLICE = 1024  # the unpooler's columns at the sliced boundaries
# c11p's weight stages before its wait at one token, where o_bf16_addnorm_sliced_kernel releases it at its entry
POOL_PDL_N = 4
WARMUP_T = (1, 2, 4, 8, 9, 16, 17, 32, 33, 128, 256)  # a T in every token range of the kernel choice, mostly its edges


def _warmup(st):
    """The post-attention path once per token bucket on synthetic activations: every lazily made buffer (router
    partials, cuBLAS workspaces, the moe builds' state) exists before any capture."""
    dev = st["qkv"].device
    g = torch.Generator(device=dev).manual_seed(12345)
    for T in WARMUP_T:
        data = {
            "stream": torch.randn(T, HIDDEN, generator=g, device=dev),
            "local_start": torch.zeros(1, dtype=torch.int32, device=dev),
        }
        o_in = (torch.randn(T, Q_DIM, generator=g, device=dev) * 0.1).to(torch.bfloat16)
        for window in (1, 0) if T == 1 else (1,):  # one token: c11p's ring depth depends on the layer type
            data["config"] = {"window": window}
            _after_attention(data, st, o_in, T)
    torch.cuda.synchronize()


def _build_all(moe_prmt):
    """Every CUDA extension, compiled in parallel (nvcc subprocesses); nothing is built lazily inside a timed call.
    moe_prmt: the experts' PRMT scale-decode builds, else the LUT ones."""
    early = (qkv_c11_gemv_build_pdl, qkv_c12_gemv_build_pdl, qkv_c12_gemv_or_ahead_build_pdl, qkv_c12_gemm_build_pdl)
    qkv = [lambda b=b: b(early=QKV_EARLY) for b in early]
    qkv += [
        qkv_bf16_gemm_build_pdl,
        o_bf16_gemm_halfstage_build_pdl,
        pooler_c12_gemm_tile_build_pdl,
        unpooler_c12_gemm_splitk_build_pdl,
        router_hilo_gemm_cluster_tokentile_build_pdl_trigger,
    ]
    with concurrent.futures.ThreadPoolExecutor(14) as ex:  # result() re-raises a build's error
        moe = [lambda v=r[2]: moe_build(variant=v, pdl=True) for r in (moe_VARIANTS if moe_prmt else moe_VARIANTS_LUT)]
        c11p = [lambda s=s: _c11p_ext(s) for s in C11P_STAGES]
        for fut in [
            ex.submit(f)
            for f in (
                *(_att7, bfp__get_ext, _ltf_ext, _c11v_ext, _pr32, _pr16, _poolr32, _glue),
                *c11p,
                *qkv,
                *moe,
                *(build for build, _, _ in ATTENTION_MODULES.values()),
            )
        ]:
            fut.result()
