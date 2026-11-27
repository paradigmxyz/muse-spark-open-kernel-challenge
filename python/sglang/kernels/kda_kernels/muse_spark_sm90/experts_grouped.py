import ctypes
import hashlib
import re
import struct
from subprocess import SubprocessError

import torch

from sglang.kernels.kda_kernels.muse_spark_sm90 import cu_runtime as rt_cu
from sglang.kernels.kda_kernels.muse_spark_sm90 import ptx_runtime as rt

LOCAL = 32
WIDTH = 4096
TOPK = 8
POST_NORM_EPS = 1e-8
PRE_NORM_EPS = 1e-5
# 240 inherits the H200 mid/sliced sweep at 208/224/240 rows.
MIN_TOKENS, MAX_TOKENS = 240, 8192  # Wrapper bound before scratch.
BF16_SCRATCH_BYTES = 432 * 1024**2
# Input, intermediate and output BF16 matrices for each routed token.
ROWS_TOKENS = BF16_SCRATCH_BYTES // (3 * TOPK * WIDTH * 2)
WORDS = "dec4"
TAG = "moe_grouped"
TOKMAX, STAGES = 128, 4
THREADS = 384
SOURCE = r"""// The grouped NVFP4 x BF16 experts kernel of SGLang pull requests 50799 to 50801 (2026-11-16) as ONE self-contained text
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;
typedef decltype(sizeof(0)) size_t;

struct CUtensorMap {
  alignas(64) unsigned long long opaque[16];
};

namespace std {
template <class T, T v>
struct integral_constant {
  static constexpr T value = v;
  typedef T value_type;
};
}

struct __nv_bfloat16 {
  unsigned short __x;
};
struct alignas(4) __nv_bfloat162 {
  __nv_bfloat16 x, y;
};
__device__ __forceinline__ __nv_bfloat16 __float2bfloat16(const float a) {
  __nv_bfloat16 v;
  asm("{  cvt.rn.bf16.f32 %0, %1;}\n" : "=h"(v.__x) : "f"(a));
  return v;
}
__device__ __forceinline__ float __moe_up_bf16_bits2float(const unsigned short h) {
  float f;
  asm("{ cvt.f32.bf16 %0, %1;}\n" : "=f"(f) : "h"(h));
  return f;
}
__device__ __forceinline__ float __bfloat162float(const __nv_bfloat16 a) {
  return __moe_up_bf16_bits2float(a.__x);
}
__device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(const float a, const float b) {
  __nv_bfloat162 v;
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1;}\n" : "=r"(*reinterpret_cast<unsigned int*>(&v)) : "f"(a), "f"(b));
  return v;
}
__device__ __forceinline__ float2 __bfloat1622float2(const __nv_bfloat162 a) {
  float hi_float;
  float lo_float;
  lo_float = __moe_up_bf16_bits2float(a.x.__x);
  hi_float = __moe_up_bf16_bits2float(a.y.__x);
  return make_float2(lo_float, hi_float);
}
__device__ __forceinline__ __nv_bfloat162 __low2bfloat162(const __nv_bfloat162 a) {
  __nv_bfloat162 v;
  asm("{.reg .b16 low,high;\n"
      "  mov.b32 {low,high}, %1;\n"
      "  mov.b32 %0, {low,low};}\n"
      : "=r"(*reinterpret_cast<unsigned int*>(&v))
      : "r"(*reinterpret_cast<const unsigned int*>(&a)));
  return v;
}
__device__ __forceinline__ __nv_bfloat162 __high2bfloat162(const __nv_bfloat162 a) {
  __nv_bfloat162 v;
  asm("{.reg .b16 low,high;\n"
      "  mov.b32 {low,high}, %1;\n"
      "  mov.b32 %0, {high,high};}\n"
      : "=r"(*reinterpret_cast<unsigned int*>(&v))
      : "r"(*reinterpret_cast<const unsigned int*>(&a)));
  return v;
}
__device__ __forceinline__ __nv_bfloat162 __hmul2(const __nv_bfloat162 a, const __nv_bfloat162 b) {
  __nv_bfloat162 v;
  asm("{ mul.bf16x2 %0,%1,%2; }\n"
      : "=r"(*reinterpret_cast<unsigned int*>(&v))
      : "r"(*reinterpret_cast<const unsigned int*>(&a)), "r"(*reinterpret_cast<const unsigned int*>(&b)));
  return v;
}

__device__ __forceinline__ float2 moe_up_f2(uint32_t bits) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
}
__device__ __forceinline__ float moe_up_norm_partial(uint4 q, float4 na, float4 nb) {
  const float2 f0 = moe_up_f2(q.x), f1 = moe_up_f2(q.y), f2 = moe_up_f2(q.z), f3 = moe_up_f2(q.w);
  const float v0 = f0.x * na.x, v1 = f0.y * na.y, v2 = f1.x * na.z, v3 = f1.y * na.w;
  const float v4 = f2.x * nb.x, v5 = f2.y * nb.y, v6 = f3.x * nb.z, v7 = f3.y * nb.w;
  float a = fmaf(v7, v7, fmaf(v6, v6, fmaf(v5, v5, fmaf(v4, v4, fmaf(v3, v3, fmaf(v2, v2, fmaf(v1, v1, v0 * v0)))))));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    a += __shfl_xor_sync(0xffffffffu, a, o);
  return a;
}

// SPDX-SnippetBegin
// SPDX-SnippetName: grouped NVFP4 x BF16 routed-expert GEMMs for Hopper (SGLang nvfp4_w4a16_sm90), the device code
// SPDX-SnippetCopyrightText: Copyright 2026 SGLang Team. decode4's pair-3 multiply: Copyright (c) Microsoft Corporation
// SPDX-License-Identifier: Apache-2.0 AND MIT
// Source: https://github.com/sgl-project/sglang pull request 50800 (head 81502f72823876ef01c1f273d7061e1705361735),
//         python/sglang/kernels/jit/csrc/moe/nvfp4_w4a16_sm90.cuh.
// Modified: includes and host code removed, unused kernels emptied, local fixes, comments shortened.
/* Copyright 2026 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

/* decode4's pair-3 multiply (below) uses the one-IMAD decode of onnxruntime's moe_gemv_fp4.cu, which carries this
license:

MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

namespace sglang::nvfp4_w4a16_sm90 {

#define GDC_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")

constexpr int NW = 8, UNIT2 = 576;
constexpr int WB2 = NW * 2 * UNIT2;
constexpr int WROWS = WB2 / 512;
constexpr int MX_SB = 37888, MX_NS = 4;
constexpr int MX_PAIR = 18432;
constexpr int XOFF = 16384;
constexpr int ST = 264;
constexpr int EBYTES = 128 * ST * 2;
constexpr int SMEM = 1024 + MX_NS * MX_SB + EBYTES;
constexpr int TOKMAX = 128;
constexpr int MX_MS = 16;
constexpr int INFO_NTT_BITS = 24;

__host__ __device__ __forceinline__ int m_start(int E) {
  return E;
}
__host__ __device__ __forceinline__ int m_toff1(int E) {
  return 2 * E;
}
__host__ __device__ __forceinline__ int m_toff2(int E) {
  return 3 * E + 1;
}
__host__ __device__ __forceinline__ int m_ctr(int E) {
  return 4 * E + 2;
}
__host__ __device__ __forceinline__ int m_nlcur(int E) {
  return 4 * E + 3;
}
__host__ __device__ __forceinline__ int m_cur(int E) {
  return 4 * E + 4;
}
__host__ __device__ __forceinline__ int m_perm(int E) {
  return 5 * E + 4;
}
__host__ __device__ __forceinline__ int m_info(int E) {
  return 6 * E + 4;
}
__host__ __device__ __forceinline__ int m_jt0(int E) {
  return 7 * E + 4;
}
__host__ __device__ __forceinline__ int m_cnt1(int E) {
  return 8 * E + 4;
}

struct Shape {
  int E;
  int RB1, RB2;
  int C1, C2;
  int I, H;
};

struct Maps {
  CUtensorMap x64[2], x128[2], xn[2][3], w[2], w2c[2];
};

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ bool elect_one() {
  uint32_t p;
  asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n selp.u32 %0, 1, 0, P;\n}" : "=r"(p));
  return p != 0;
}
__device__ __forceinline__ void stsm4t(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
               "r"(a),
               "r"(b),
               "r"(c),
               "r"(d)
               : "memory");
}
__device__ __forceinline__ uint32_t pkbf(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          dst),
      "l"(map),
      "r"(c0),
      "r"(c1),
      "r"(bar)
      : "memory");
}
__device__ __forceinline__ void
tma_2d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
      "%3}], [%4], %5;" ::"r"(dst),
      "l"(map),
      "r"(c0),
      "r"(c1),
      "r"(bar),
      "l"(pol)
      : "memory");
}
#define MOE_UP_G(c) (c)
#define MOE_UP_T(e, rb, c, C, RBm) ((((e) * (RBm)) + (rb)) * 16)
__device__ __forceinline__ void tma_3d_h(uint32_t dst, const CUtensorMap* map, int c1, int c2, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, "
      "%4}], [%5], %6;" ::"r"(dst),
      "l"(map),
      "r"(0),
      "r"(c1),
      "r"(c2),
      "r"(bar),
      "l"(pol)
      : "memory");
}
__device__ __forceinline__ uint32_t moe_up2_gmul(uint32_t a, uint32_t g) {
  uint32_t r;
  asm("mul.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(g));
  return r;
}
__device__ __forceinline__ float moe_up2_silu_mul(float g, float u) {
  float r;
  asm("{\n .reg .f32 t;\n mul.ftz.f32 t, %1, 0fBFB8AA3B;\n ex2.approx.ftz.f32 t, t;\n add.ftz.f32 t, t, 0f3F800000;\n"
      " div.approx.ftz.f32 t, %1, t;\n mul.ftz.f32 %0, %2, t;\n}"
      : "=f"(r)
      : "f"(g), "f"(u));
  return r;
}
#define MOE_UP3_WAIT_NS 50000000ULL
#define MOE_UP3_STEP_NS 100000ULL
__device__ __forceinline__ uint64_t moe_up3_now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint64_t pol_evict_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int K_>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K_) : "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_n(float (&d)[N / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
template <int N, int FULL>
__device__ __forceinline__ void wgmma_part(float (&d)[FULL / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint64_t desc);
#define WG_C12(X) X(4, 5, 6, 7) X(8, 9, 10, 11)
#define WG_C16(X) WG_C12(X) X(12, 13, 14, 15)
#define WG_C20(X) WG_C16(X) X(16, 17, 18, 19)
#define WG_C24(X) WG_C20(X) X(20, 21, 22, 23)
#define WG_C28(X) WG_C24(X) X(24, 25, 26, 27)
#define WG_C32(X) WG_C28(X) X(28, 29, 30, 31)
#define WG_C36(X) WG_C32(X) X(32, 33, 34, 35)
#define WG_C40(X) WG_C36(X) X(36, 37, 38, 39)
#define WG_C44(X) WG_C40(X) X(40, 41, 42, 43)
#define WG_C48(X) WG_C44(X) X(44, 45, 46, 47)
#define WG_C52(X) WG_C48(X) X(48, 49, 50, 51)
#define WG_C56(X) WG_C52(X) X(52, 53, 54, 55)
#define WG_C60(X) WG_C56(X) X(56, 57, 58, 59)
#define WG_C64(X) WG_C60(X) X(60, 61, 62, 63)
#define WG_S(a, b, c, e) ",%" #a ",%" #b ",%" #c ",%" #e
#define WG_D(a, b, c, e) , "+f"(d[a]), "+f"(d[b]), "+f"(d[c]), "+f"(d[e])
#define WGMMA(L, N, FULL, r0, r1, r2, r3, rd, rp, ...) \
  template <> \
  __device__ __forceinline__ void __VA_ARGS__(float (&d)[FULL / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #rp ", 0;\nwgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {%0,%1,%2,%3" \
                 L(WG_S) "}, {%" #r0 ",%" #r1 ",%" #r2 ",%" #r3 "}, %" #rd ", p, 1, 1, 0;\n}\n" \
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) L(WG_D) \
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1)); \
  }
WGMMA(WG_C16, 32, 32, 16, 17, 18, 19, 20, 21, wgmma_n<32>)
WGMMA(WG_C32, 64, 64, 32, 33, 34, 35, 36, 37, wgmma_n<64>)
WGMMA(WG_C64, 128, 128, 64, 65, 66, 67, 68, 69, wgmma_n<128>)
WGMMA(WG_C36, 72, 128, 36, 37, 38, 39, 40, 41, wgmma_part<72, 128>)
WGMMA(WG_C40, 80, 128, 40, 41, 42, 43, 44, 45, wgmma_part<80, 128>)
WGMMA(WG_C44, 88, 128, 44, 45, 46, 47, 48, 49, wgmma_part<88, 128>)
WGMMA(WG_C48, 96, 128, 48, 49, 50, 51, 52, 53, wgmma_part<96, 128>)
WGMMA(WG_C52, 104, 128, 52, 53, 54, 55, 56, 57, wgmma_part<104, 128>)
WGMMA(WG_C56, 112, 128, 56, 57, 58, 59, 60, 61, wgmma_part<112, 128>)
WGMMA(WG_C60, 120, 128, 60, 61, 62, 63, 64, 65, wgmma_part<120, 128>)
WGMMA(WG_C12, 24, 32, 12, 13, 14, 15, 16, 17, wgmma_part<24, 32>)
WGMMA(WG_C20, 40, 64, 20, 21, 22, 23, 24, 25, wgmma_part<40, 64>)
WGMMA(WG_C24, 48, 64, 24, 25, 26, 27, 28, 29, wgmma_part<48, 64>)
WGMMA(WG_C28, 56, 64, 28, 29, 30, 31, 32, 33, wgmma_part<56, 64>)


__device__ __forceinline__ void
mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

// the one-IMAD trick of onnxruntime's FP4 MoE GEMV decode (moe_gemv_fp4.cu; its MIT notice is at the top).
__device__ __forceinline__ void decode4(uint32_t q, uint32_t* o) {
  const uint32_t M = 0x81C081C0u;
  o[0] = q & M;
  o[1] = (q << 3) & M;
  o[2] = (q << 6) & M;
  o[3] = ((__funnelshift_l(q, q, 6) & 0x001B001Bu) * 0x1084u) & M;
}
__device__ __forceinline__ uint32_t sc_bf16(uint32_t v, uint32_t sel) {
  return prmt(v, 0, sel) * 16u + 0x75007500u;
}
__device__ __forceinline__ uint32_t bmulh(uint32_t a, uint32_t s, int h) {
  const __nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), h ? __high2bfloat162(sv) : __low2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}

template <int W, int TN>
__device__ __forceinline__ void
chunk_mma(float (&acc)[2][TN / 2], uint32_t (&r)[2][16], const uint8_t* wb, int ubase, int lane, uint32_t xa) {
  constexpr int MB = 2;
  const uint64_t d0 = wg_desc(xa);
  auto mma = [&](int b, int kk) {
    if constexpr (W == TN)
      wgmma_n<TN>(acc[b], r[b][4 * kk], r[b][4 * kk + 1], r[b][4 * kk + 2], r[b][4 * kk + 3], d0 + 2 * kk);
    else
      wgmma_part<W, TN>(acc[b], r[b][4 * kk], r[b][4 * kk + 1], r[b][4 * kk + 2], r[b][4 * kk + 3], d0 + 2 * kk);
  };
  uint4 nb[MB];
  uint32_t S[MB];
#pragma unroll
  for (int b = 0; b < MB; b++) {
    const uint8_t* up = wb + (ubase + 4 * b) * 512; const uint8_t* us = wb + 8192 + (ubase + 4 * b) * 64;
    nb[b] = *reinterpret_cast<const uint4*>(up + lane * 16);
    S[b] = sc_bf16(*reinterpret_cast<const uint16_t*>(us + lane * 2), 0x4140);
  }
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
#pragma unroll
    for (int b = 0; b < MB; b++) {
      const uint32_t w = kk == 0 ? nb[b].x : kk == 1 ? nb[b].y : kk == 2 ? nb[b].z : nb[b].w;
      uint32_t o[4];
      decode4(w, o);
      r[b][4 * kk + 0] = bmulh(o[0], S[b], 0);
      r[b][4 * kk + 1] = bmulh(o[1], S[b], 1);
      r[b][4 * kk + 2] = bmulh(o[2], S[b], 0);
      r[b][4 * kk + 3] = bmulh(o[3], S[b], 1);
    }
  }
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 4; kk++)
#pragma unroll
    for (int b = 0; b < MB; b++)
      mma(b, kk);
}
template <int V>
using IC = std::integral_constant<int, V>;

__host__ __device__ __forceinline__ int mx_w(int nv) {
  return nv <= MX_MS ? (nv + 7) / 8 * 8 : nv <= 32 ? 32 : nv <= 64 ? 64 : 128;
}

struct TileInfo {
  int t, mode, e, rb, row0, nv, jt;
};

__device__ __forceinline__ TileInfo locate_warp(const int* __restrict__ meta, const Shape& S, int t, int crank) {
  const int E = S.E, lane = threadIdx.x & 31;
  const int total1 = __ldg(meta + m_toff1(E) + E);
  TileInfo o;
  o.t = t;
  o.mode = t < total1 ? 1 : 2;
  const int tq = o.mode == 1 ? t : t - total1;
  const int* to = meta + (o.mode == 1 ? m_toff1(E) : m_toff2(E));
  int cnt = 0;
  for (int b = 0; b < E; b += 32) {
    const int i = b + lane;
    cnt += __popc(__ballot_sync(0xffffffffu, i < E && __ldg(to + i) <= tq));
  }
  const int pos = cnt - 1, lt = tq - __ldg(to + pos);
  o.e = __ldg(meta + m_perm(E) + pos);
  const int inf = __ldg(meta + m_info(E) + pos), ntt = inf & ((1 << INFO_NTT_BITS) - 1);
  const int tsz = (inf >> INFO_NTT_BITS) * 32;
  int tt;
  if (crank < 0) {
    o.rb = lt / ntt;
    tt = lt - o.rb * ntt;
  } else {
    const int qr = (lt >> 1) / ntt;
    o.rb = 2 * qr + crank;
    tt = (lt >> 1) - qr * ntt;
  }
  o.row0 = __ldg(meta + m_start(E) + o.e) + tt * tsz;
  o.nv = min(tsz, __ldg(meta + o.e) - tt * tsz);
  o.jt = __ldg(meta + m_jt0(E) + pos) + tt;
  return o;
}
__device__ __forceinline__ int4 tl_pack(const TileInfo& o, int W) {
  return make_int4(o.e, o.rb | o.mode << 16 | W << 20, o.row0, o.nv);
}

__device__ __forceinline__ void copy_out(
    const int4 tl,
    int jt,
    int ct,
    int* zs,
    const __nv_bfloat16* obuf,
    __nv_bfloat16* out1,
    __nv_bfloat16* out2,
    const int64_t* slot_of,
    int* cnt1,
    const int* late,
    const Shape& S,
    const float* norm16,
    float* norm_partials) {
  constexpr int NC = NW * 32;
  const int rb = tl.y & 0xFFFF, mode = (tl.y >> 16) & 15, row0 = tl.z, nv = tl.w;
  if (mode == 2) {
    for (int i = ct; i < nv; i += 96)
      zs[i] = (int)slot_of[row0 + i];
    asm volatile("bar.sync 4, 96;" ::: "memory");
  }
  asm volatile("bar.sync 2, %0;" ::"n"(NC + 96) : "memory");
  if (mode == 1) {
    for (int i = ct; i < nv * 16; i += 96) {
      const int tok = i >> 4, c8 = (i & 15) * 8;
      const uint32_t* sg = reinterpret_cast<const uint32_t*>(obuf + tok * ST) + (c8 & 64) / 2 + ((c8 >> 3) & 7);
      const uint4 gq = make_uint4(sg[0], sg[8], sg[16], sg[24]);
      const uint4 uq = make_uint4(sg[64], sg[72], sg[80], sg[88]);
      const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gq);
      const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uq);
      __align__(16) __nv_bfloat16 o[8];
#pragma unroll
      for (int x = 0; x < 8; x++) {
        const float gv = __bfloat162float(gp[x]);
        o[x] = __float2bfloat16(moe_up2_silu_mul(gv, __bfloat162float(up[x])));
      }
      *reinterpret_cast<uint4*>(out1 + (size_t)(row0 + tok) * S.I + rb * 128 + c8) = *reinterpret_cast<const uint4*>(o);
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __threadfence();
    asm volatile("bar.sync 4, 96;" ::: "memory");
    if (ct == 0) atomicAdd(&cnt1[jt], 1);
  } else {
    const bool is_late = *late != 0;
    if (ct < nv * 32) {
      const int c8 = (ct & 31) * 8, col = rb * 256 + c8;
      const float4* n1p = reinterpret_cast<const float4*>(norm16 + col);
      const float4 na = n1p[0], nb = n1p[1];
      for (int i = ct; i < nv * 32; i += 96) {
        const int tok = i >> 5, route = zs[tok];
        const uint4 q =
            is_late ? make_uint4(0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u, 0x7FC07FC0u)
                    : *reinterpret_cast<const uint4*>(obuf + tok * ST + c8);
        *reinterpret_cast<uint4*>(out2 + (size_t)route * S.H + col) = q;
        const float partial = moe_up_norm_partial(q, na, nb);
        if (c8 == 0) norm_partials[(size_t)route * S.RB2 + rb] = partial;
      }
    }
  }
  asm volatile("bar.arrive 3, %0;" ::"n"(NC + 96) : "memory");
}

template <int AW>
__device__ __forceinline__ void
stage_tile(const float (&acc)[2][AW / 2], float gscale, int k, int mode, int warp, int lane, __nv_bfloat16* obuf) {
  constexpr int NC = NW * 32;
  const uint32_t gb = pkbf(gscale, gscale);
  if (k > 0) asm volatile("bar.sync 3, %0;" ::"n"(NC + 96) : "memory");
  const int i4 = lane >> 3, t8 = lane & 7;
  const uint32_t ob = (uint32_t)__cvta_generic_to_shared(obuf);
#pragma unroll
  for (int b = 0; b < 2; b++) {
    const int un = (warp < 4 ? 0 : 8) + (warp % 4) + 4 * b;
    const int cb = mode == 1 ? 8 * un + 128 * (i4 & 1) : 16 * un + 8 * (i4 & 1);
    const uint32_t base = ob + ((8 * (i4 >> 1) + t8) * ST + cb) * 2;
#pragma unroll
    for (int j = 0; j < AW / 8; j += 2)
      stsm4t(
          base + j * 8 * ST * 2,
          moe_up2_gmul(pkbf(acc[b][4 * j], acc[b][4 * j + 1]), gb),
          moe_up2_gmul(pkbf(acc[b][4 * j + 2], acc[b][4 * j + 3]), gb),
          moe_up2_gmul(pkbf(acc[b][4 * j + 4], acc[b][4 * j + 5]), gb),
          moe_up2_gmul(pkbf(acc[b][4 * j + 6], acc[b][4 * j + 7]), gb));
  }
  asm volatile("bar.arrive 2, %0;" ::"n"(NC + 96) : "memory");
}

__global__ void __launch_bounds__((NW + 4) * 32, 1) grouped_k(
    const __grid_constant__ Maps mp,
    int* __restrict__ meta,
    const float* __restrict__ gs1,
    const float* __restrict__ gs2,
    __nv_bfloat16* __restrict__ out1,
    __nv_bfloat16* __restrict__ out2,
    const int64_t* __restrict__ slot_of,
    const Shape S,
    const float* __restrict__ norm16,
    float* __restrict__ norm_partials) {
  constexpr int NC = NW * 32, SB = MX_SB, NS = MX_NS;
  const int E = S.E;
  int* const counter = meta + m_ctr(E);
  int* const cnt1 = meta + m_cnt1(E);
  extern __shared__ uint8_t mraw[];
  __shared__ __align__(8) uint64_t bars[2 * NS];
  __shared__ int s_tq[8];
  __shared__ int4 s_tl[8];
  __shared__ int s_tj[8];
  __shared__ int s_late[8];
  __shared__ __align__(8) uint64_t tbars[8];
  __shared__ __align__(8) uint64_t sbars[8];
  __shared__ __align__(8) uint64_t gbars[8];
  __shared__ int z0_slot[2][TOKMAX];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const uint32_t raw = (uint32_t)__cvta_generic_to_shared(mraw);
  const uint32_t sb = (raw + 1023) & ~1023u;
  uint8_t* const sp0 = mraw + (sb - raw);
  __nv_bfloat16* const obuf = reinterpret_cast<__nv_bfloat16*>(sp0 + NS * SB);
  const uint32_t bfull = (uint32_t)__cvta_generic_to_shared(bars), bempty = bfull + 8 * NS;
  if (tid == 0) {
    for (int s = 0; s < NS; s++) {
      mbar_init(bfull + 8 * s, 1);
      mbar_init(bempty + 8 * s, NW);
    }
    for (int s = 0; s < 8; s++)
      mbar_init((uint32_t)__cvta_generic_to_shared(&tbars[s]), 1);
    for (int s = 0; s < 8; s++)
      mbar_init((uint32_t)__cvta_generic_to_shared(&sbars[s]), 1);
    for (int s = 0; s < 8; s++)
      mbar_init((uint32_t)__cvta_generic_to_shared(&gbars[s]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= NC && tid < NC + 14) {
    const CUtensorMap* pm = reinterpret_cast<const CUtensorMap*>(&mp) + (tid - NC);
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(pm)) : "memory");
  }
  __syncthreads();
  const uint32_t btq = (uint32_t)__cvta_generic_to_shared(tbars);
  const uint32_t bsl = (uint32_t)__cvta_generic_to_shared(sbars);
  const uint32_t bgo = (uint32_t)__cvta_generic_to_shared(gbars);
  if (warp >= NW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    GDC_WAIT();
    const int total = __ldg(meta + m_toff1(E) + E) + __ldg(meta + m_toff2(E) + E);
    if (warp == NW) {
      uint32_t gch = 0;
      uint64_t wspent = 0;
      const uint64_t pol = pol_evict_first();
      for (int k = 0;; k++) {
        int t, mode, e, rb, row0, nv, jt, W;
        if (k == 0) {
          TileInfo o{-1, 0, 0, 0, 0, 0, 0};
          int t0 = 0;
          if (lane == 0) t0 = atomicAdd(counter, 1);
          t0 = __shfl_sync(0xffffffffu, t0, 0);
          if (t0 < total) o = locate_warp(meta, S, t0, -1);
          t = o.t;
          mode = o.mode;
          e = o.e;
          rb = o.rb;
          row0 = o.row0;
          nv = o.nv;
          jt = o.jt;
          W = t >= 0 ? mx_w(nv) : 0;
          if (lane == 0) {
            s_tq[0] = t;
            s_tl[0] = tl_pack(o, W);
            s_tj[0] = jt;
          }
        } else {
          mbar_wait(bsl + 8 * (k & 7), ((k >> 3) - ((k & 7) == 0 ? 1 : 0)) & 1);
          t = s_tq[k & 7];
          const int4 tl0 = s_tl[k & 7];
          e = tl0.x;
          rb = tl0.y & 0xFFFF;
          mode = (tl0.y >> 16) & 15;
          W = tl0.y >> 20;
          row0 = tl0.z;
          nv = tl0.w;
          jt = s_tj[k & 7];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(btq + 8 * (k & 7));
        if (t < 0) break;
        const int C = mode == 1 ? S.C1 : S.C2, RBm = mode == 1 ? S.RB1 : S.RB2;
        const CUtensorMap* wm = &mp.w[mode - 1];
        const int wr0 = ((e * RBm + rb) * C) * WROWS;
        if (mode == 2) {
          int late = 0;
          uint64_t wprev = 0;
          while (ld_acquire(&cnt1[jt]) < S.RB1) {
            const uint64_t now = moe_up3_now(), step = now - wprev;
            if (wprev != 0) wspent += step < MOE_UP3_STEP_NS ? step : MOE_UP3_STEP_NS;
            wprev = now;
            if (wspent > MOE_UP3_WAIT_NS) {
              late = 1;
              break;
            }
            __nanosleep(128);
          }
          if (lane == 0) s_late[k & 7] = late;
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        if (W <= 64) {
          const CUtensorMap* bm = W <= 32 ? &mp.xn[mode - 1][W == 8 ? 0 : W == 16 ? 1 : 2] : &mp.x64[mode - 1];
          const int ex = 2 * (W * 128 + WB2);
          const int cgo =
              C >= 8 ? C - 8 : 0;
          for (int c = 0; c < C; c += 2, gch++) {
            const int s = gch % NS;
            if (gch >= NS) mbar_wait(bempty + 8 * s, ((gch / NS) - 1) & 1);
            if (elect_one()) {
              mbar_expect(bfull + 8 * s, ex);
#pragma unroll
              for (int j = 0; j < 2; j++) {
                tma_3d_h(sb + s * SB + j * MX_PAIR + 8192, wm, MOE_UP_G(c + j), MOE_UP_T(e, rb, c + j, C, RBm), bfull + 8 * s, pol); tma_3d_h(sb + s * SB + j * MX_PAIR + 8192 + 8192, &mp.w2c[mode - 1], MOE_UP_G(c + j), MOE_UP_T(e, rb, c + j, C, RBm), bfull + 8 * s, pol);
                tma_2d(sb + s * SB + j * MX_PAIR, bm, (c + j) * 64, row0, bfull + 8 * s);
              }
              if (c == cgo) mbar_arrive(bgo + 8 * (k & 7));
            }
          }
        } else {
          const CUtensorMap* bmw = &mp.x128[mode - 1];
          const int ex = 128 * 128 + WB2;
          if ((gch % NS) == 0 && (C % NS) == 0) {
            for (int c = 0; c < C; c += NS, gch += NS) {
              const uint32_t par = ((gch / NS) - 1) & 1;
#pragma unroll
              for (int s = 0; s < NS; s++) {
                if (gch >= NS) mbar_wait(bempty + 8 * s, par);
                if (elect_one()) {
                  mbar_expect(bfull + 8 * s, ex);
                  tma_3d_h(sb + s * SB + XOFF, wm, MOE_UP_G(c + s), MOE_UP_T(e, rb, c + s, C, RBm), bfull + 8 * s, pol); tma_3d_h(sb + s * SB + XOFF + 8192, &mp.w2c[mode - 1], MOE_UP_G(c + s), MOE_UP_T(e, rb, c + s, C, RBm), bfull + 8 * s, pol);
                  tma_2d(sb + s * SB, bmw, (c + s) * 64, row0, bfull + 8 * s);
                  if (s == 0 && c == C - NS) mbar_arrive(bgo + 8 * (k & 7));
                }
              }
            }
          } else {
            const int cgo = C >= 4 ? C - 4 : 0;
            for (int c = 0; c < C; c++, gch++) {
              const int s = gch % NS;
              if (gch >= NS) mbar_wait(bempty + 8 * s, ((gch / NS) - 1) & 1);
              if (elect_one()) {
                mbar_expect(bfull + 8 * s, ex);
                tma_3d_h(sb + s * SB + XOFF, wm, MOE_UP_G(c), MOE_UP_T(e, rb, c, C, RBm), bfull + 8 * s, pol); tma_3d_h(sb + s * SB + XOFF + 8192, &mp.w2c[mode - 1], MOE_UP_G(c), MOE_UP_T(e, rb, c, C, RBm), bfull + 8 * s, pol);
                tma_2d(sb + s * SB, bmw, c * 64, row0, bfull + 8 * s);
                if (c == cgo) mbar_arrive(bgo + 8 * (k & 7));
              }
            }
          }
        }
      }
    } else {
      const int ct = tid - (NC + 32);
      for (int k = 0;; k++) {
        mbar_wait(btq + 8 * (k & 7), (k >> 3) & 1);
        const int t = s_tq[k & 7];
        if (t < 0) break;
        if (warp == NW + 1) {
          const int kk = k + 1;
          mbar_wait(bgo + 8 * (k & 7), (k >> 3) & 1);
          int t_ = 0;
          if (lane == 0) t_ = atomicAdd(counter, 1);
          t_ = __shfl_sync(0xffffffffu, t_, 0);
          TileInfo o{-1, 0, 0, 0, 0, 0, 0};
          if (t_ < total) o = locate_warp(meta, S, t_, -1);
          if (lane == 0) {
            s_tq[kk & 7] = o.t;
            s_tl[kk & 7] = tl_pack(o, o.t >= 0 ? mx_w(o.nv) : 0);
            s_tj[kk & 7] = o.jt;
            mbar_arrive(bsl + 8 * (kk & 7));
          }
          __syncwarp();
        }
        copy_out(s_tl[k & 7], s_tj[k & 7], ct, z0_slot[k & 1], obuf, out1, out2, slot_of, cnt1, &s_late[k & 7],
                 S, norm16, norm_partials);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  GDC_WAIT();
  uint32_t gch = 0;
  for (int k = 0;; k++) {
    mbar_wait(btq + 8 * (k & 7), (k >> 3) & 1);
    const int t = s_tq[k & 7];
    if (t < 0) break;
    const int4 tl = s_tl[k & 7];
    const int e = tl.x, mode = (tl.y >> 16) & 15, wv = tl.y >> 20, ntok = tl.w;
    const int C = mode == 1 ? S.C1 : S.C2;
    auto tile = [&](auto Wc) {
      constexpr int W = decltype(Wc)::value, MB = 2;
      const int ubase = (warp < 4 ? 0 : 8) + (warp % 4);
      constexpr int AW = (W + 15) / 16 * 16;
      float acc[MB][AW / 2];
      uint32_t ra[MB][16], rb_[MB][16];
#pragma unroll
      for (int b = 0; b < MB; b++)
#pragma unroll
        for (int i = 0; i < AW / 2; i++)
          acc[b][i] = 0.f;
      auto step = [&](auto NWc, int c, uint32_t (&r)[MB][16]) {
        constexpr int NWv = decltype(NWc)::value;
        const int s = gch % NS;
        mbar_wait(bfull + 8 * s, (gch / NS) & 1);
        if constexpr (W == 128) chunk_mma<NWv, 128>(acc, r, sp0 + s * SB + XOFF, ubase, lane, sb + s * SB);
        wg_commit();
        if constexpr (NWv == W) {
          wg_wait<1>();
          if (c > 0) {
            __syncwarp();
            if (lane == 0) mbar_arrive(bempty + 8 * ((gch - 1) % NS));
          }
        } else {
          wg_wait<0>();
          __syncwarp();
          if (lane == 0) mbar_arrive(bempty + 8 * s);
        }
        gch++;
      };
      auto pairs = [&](auto NWc) {
        constexpr int NWv = decltype(NWc)::value;
        for (int c = 0; c < C; c += 2, gch++) {
          const int s = gch % NS;
          mbar_wait(bfull + 8 * s, (gch / NS) & 1);
          chunk_mma<NWv, W>(acc, ra, sp0 + s * SB + 8192, ubase, lane, sb + s * SB);
          wg_commit();
          chunk_mma<NWv, W>(acc, rb_, sp0 + s * SB + MX_PAIR + 8192, ubase, lane, sb + s * SB + MX_PAIR);
          wg_commit();
          wg_wait<0>();
          __syncwarp();
          if (lane == 0) mbar_arrive(bempty + 8 * s);
        }
      };
      if constexpr (W < 32) {
        constexpr int NT = W / 8;
        const int lrow = lane & 7, lblk = lane >> 3;
        for (int c = 0; c < C; c += 2, gch++) {
          const int s = gch % NS;
          mbar_wait(bfull + 8 * s, (gch / NS) & 1);
#pragma unroll
          for (int j = 0; j < 2; j++) {
            const uint32_t xr = sb + s * SB + j * MX_PAIR + lrow * 128;
            uint32_t bf[NT][8];
#pragma unroll
            for (int n = 0; n < NT; n++) {
              const uint32_t xn = xr + n * 1024;
              ldsm4(xn + ((lblk ^ lrow) << 4), bf[n][0], bf[n][1], bf[n][2], bf[n][3]);
              ldsm4(xn + (((lblk + 4) ^ lrow) << 4), bf[n][4], bf[n][5], bf[n][6], bf[n][7]);
            }
            const uint8_t* wb = sp0 + s * SB + j * MX_PAIR + 8192;
#pragma unroll
            for (int b = 0; b < 2; b++) {
              const uint8_t* up = wb + (ubase + 4 * b) * 512; const uint8_t* us = wb + 8192 + (ubase + 4 * b) * 64;
              const uint4 nb = *reinterpret_cast<const uint4*>(up + lane * 16);
              const uint32_t Sc = sc_bf16(*reinterpret_cast<const uint16_t*>(us + lane * 2), 0x4140);
#pragma unroll
              for (int kk = 0; kk < 4; kk++) {
                const uint32_t w = kk == 0 ? nb.x : kk == 1 ? nb.y : kk == 2 ? nb.z : nb.w;
                uint32_t o[4];
                decode4(w, o);
                const uint32_t a0 = bmulh(o[0], Sc, 0), a1 = bmulh(o[1], Sc, 1), a2 = bmulh(o[2], Sc, 0),
                               a3 = bmulh(o[3], Sc, 1);
#pragma unroll
                for (int n = 0; n < NT; n++)
                  mma16816(&acc[b][4 * n], a0, a1, a2, a3, bf[n][2 * kk], bf[n][2 * kk + 1]);
              }
            }
          }
          __syncwarp();
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          if (lane == 0) mbar_arrive(bempty + 8 * s);
        }
      } else if constexpr (W == 64) {
        if (ntok <= 40)
          pairs(IC<40>{});
        else if (ntok <= 48)
          pairs(IC<48>{});
        else if (ntok <= 56)
          pairs(IC<56>{});
        else
          pairs(IC<64>{});
      } else if constexpr (W == 32) {
        if (ntok <= 24)
          pairs(IC<24>{});
        else
          pairs(IC<32>{});
      } else {
        const int nw = ntok <= 72    ? 72
                       : ntok <= 80  ? 80
                       : ntok <= 88  ? 88
                       : ntok <= 96  ? 96
                       : ntok <= 104 ? 104
                       : ntok <= 112 ? 112
                       : ntok <= 120 ? 120
                                     : 128;
        if (nw == 80) {
          for (int c = 0; c < C; c += 2) {
            step(IC<80>{}, c, ra);
            step(IC<80>{}, c + 1, rb_);
          }
        } else if (nw == 96) {
          for (int c = 0; c < C; c += 2) {
            step(IC<96>{}, c, ra);
            step(IC<96>{}, c + 1, rb_);
          }
        } else if (nw == 112) {
          for (int c = 0; c < C; c += 2) {
            step(IC<112>{}, c, ra);
            step(IC<112>{}, c + 1, rb_);
          }
        } else if (nw == 72) {
          for (int c = 0; c < C; c += 2) {
            step(IC<72>{}, c, ra);
            step(IC<72>{}, c + 1, rb_);
          }
        } else if (nw == 88) {
          for (int c = 0; c < C; c += 2) {
            step(IC<88>{}, c, ra);
            step(IC<88>{}, c + 1, rb_);
          }
        } else if (nw == 104) {
          for (int c = 0; c < C; c += 2) {
            step(IC<104>{}, c, ra);
            step(IC<104>{}, c + 1, rb_);
          }
        } else if (nw == 120) {
          for (int c = 0; c < C; c += 2) {
            step(IC<120>{}, c, ra);
            step(IC<120>{}, c + 1, rb_);
          }
        } else {
          for (int c = 0; c < C; c += 2) {
            step(IC<128>{}, c, ra);
            step(IC<128>{}, c + 1, rb_);
          }
          wg_wait<0>();
          __syncwarp();
          if (lane == 0) mbar_arrive(bempty + 8 * ((gch - 1) % NS));
        }
      }
      wg_wait<0>();
      __syncwarp();
      stage_tile<AW>(acc, __ldg((mode == 1 ? gs1 : gs2) + e), k, mode, warp, lane, obuf);
    };
    if (wv == 8)
      tile(IC<8>{});
    else if (wv == 16)
      tile(IC<16>{});
    else if (wv == 32)
      tile(IC<32>{});
    else if (wv == 64)
      tile(IC<64>{});
    else
      tile(IC<128>{});
  }
}

__global__ void pair_k_gone(int) {}

__global__ void __launch_bounds__(1024) count_k(const int* __restrict__ ids, int R, int E, int* __restrict__ meta, const int* __restrict__ lstart) {
  extern __shared__ int c[];
  const int ls = __ldg(lstart);
  const int tid = threadIdx.x, lane = tid % 32;
  for (int i = tid; i < E; i += blockDim.x)
    c[i] = 0;
  __syncthreads();
  for (int base = blockIdx.x * blockDim.x; base < R; base += gridDim.x * blockDim.x) {
    const int i = base + tid;
    const int e = i < R ? ids[i] - ls : -1;
    const bool loc = e >= 0 && e < E;
    const unsigned m = __match_any_sync(0xffffffffu, loc ? e : -1);
    if (loc && lane == __ffs(m) - 1) atomicAdd(&c[e], __popc(m));
  }
  __syncthreads();
  for (int i = tid; i < E; i += blockDim.x)
    if (c[i]) atomicAdd(&meta[i], c[i]);
}
__device__ __forceinline__ int block_excl_scan(int v, int* sw, int& total) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) sw[wid] = x;
  __syncthreads();
  if (wid == 0) {
    int w = lane < nw ? sw[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w += y;
    }
    if (lane < nw) sw[lane] = w;
  }
  __syncthreads();
  const int pre = wid ? sw[wid - 1] : 0;
  total = sw[nw - 1];
  __syncthreads();
  return pre + x - v;
}
__device__ __forceinline__ void plan_block(int* __restrict__ meta, int* sh, int E, int rb1, int rb2) {
  int* const scnt = sh;
  int* const sperm = sh + E;
  int* const sw = sh + 2 * E;
  const int e = threadIdx.x;
  const bool act = e < E;
  const int n = act ? scnt[e] : 0;
  if (act) {
    int pos = 0;
    for (int j = 0; j < E; j++) {
      const int cj = scnt[j];
      pos += cj > n || (cj == n && j < e);
    }
    sperm[pos] = e;
    meta[m_perm(E) + pos] = e;
  }
  int tot;
  const int st = block_excl_scan(n, sw, tot);
  if (act) {
    meta[m_start(E) + e] = st;
    meta[m_cur(E) + e] = st;
  }
  int pn = 0, info = 0;
  if (act) {
    const int pc = scnt[sperm[e]];
    if (pc > 0) {
      pn = (pc + TOKMAX - 1) / TOKMAX;
      const int tsz = ((pc + pn - 1) / pn + 31) / 32 * 32;
      info = pn | tsz / 32 << INFO_NTT_BITS;
    }
  }
  int tot1, tot2, totj;
  const int t1 = block_excl_scan(pn * rb1, sw, tot1);
  const int t2 = block_excl_scan(pn * rb2, sw, tot2);
  const int j0 = block_excl_scan(pn, sw, totj);
  if (act) {
    meta[m_toff1(E) + e] = t1;
    meta[m_toff2(E) + e] = t2;
    meta[m_info(E) + e] = info;
    meta[m_jt0(E) + e] = j0;
  }
  if (e == 0) {
    meta[m_toff1(E) + E] = tot1;
    meta[m_toff2(E) + E] = tot2;
    meta[m_ctr(E)] = 0;
    meta[m_nlcur(E)] = tot;
  }
}
__global__ void plan_k(int* __restrict__ meta, int E, int rb1, int rb2) {
  extern __shared__ int sh[];
  if (threadIdx.x < E) sh[threadIdx.x] = meta[threadIdx.x];
  __syncthreads();
  plan_block(meta, sh, E, rb1, rb2);
}
__device__ __forceinline__ void
scatter_routes(const int* __restrict__ ids, int R, int E, int64_t* __restrict__ order, int* __restrict__ meta, int ls) {
  const int lane = threadIdx.x % 32;
  for (int base = blockIdx.x * blockDim.x; base < R; base += gridDim.x * blockDim.x) {
    const int i = base + threadIdx.x;
    const int e = i < R ? ids[i] - ls : -1;
    const bool loc = e >= 0 && e < E;
    const int key = loc ? e : i < R ? -1 : -2;
    const unsigned m = __match_any_sync(0xffffffffu, key);
    const int leader = __ffs(m) - 1;
    int p = 0;
    if (key != -2 && lane == leader) p = atomicAdd(&meta[loc ? m_cur(E) + e : m_nlcur(E)], __popc(m));
    p = __shfl_sync(0xffffffffu, p, leader);
    if (key != -2) order[p + __popc(m & ((1u << lane) - 1))] = i;
  }
}
__global__ void __launch_bounds__(1024)
    scatter_k(const int* __restrict__ ids, int R, int E, int64_t* __restrict__ order, int* __restrict__ meta,
              const int* __restrict__ lstart) {
  scatter_routes(ids, R, E, order, meta, __ldg(lstart));
}
__global__ void front_small_k_gone(int) {}
__global__ void __launch_bounds__(256) gather_k(
    const uint32_t* __restrict__ x,
    const int64_t* __restrict__ order,
    const int* __restrict__ meta,
    int E,
    int R,
    uint4* __restrict__ a,
    uint4* __restrict__ y,
    int H,
    int topk) {
  GDC_WAIT();
  const int n = meta[m_start(E) + E - 1] + meta[E - 1];
  const int H8 = H / 8, H2 = H / 2;
  const int rows = y != nullptr ? R : n;
  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    if (r < n) {
      const uint32_t* in = x + order[r] / topk * H2;
      for (int c = threadIdx.x; c < H8; c += blockDim.x) {
        const uint32_t* p = in + (c >> 3) * 32 + (c & 7);
        a[(int64_t)r * H8 + c] = make_uint4(__ldg(p), __ldg(p + 8), __ldg(p + 16), __ldg(p + 24));
      }
    } else {
      uint4* const yr = y + order[r] * H8;
      for (int c = threadIdx.x; c < H8; c += blockDim.x)
        yr[c] = make_uint4(0, 0, 0, 0);
    }
  }
}

}
// SPDX-SnippetEnd

__device__ __forceinline__ uint32_t moe_up_pk(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
extern "C" __global__ void moe_up_fin_gone(int) {}

__device__ __forceinline__ float moe_up2_rsqrt(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
extern "C" __global__ void __launch_bounds__(512) moe_up2_fin_stock(
    const uint4* __restrict__ y,
    const int* __restrict__ ids,
    const float* __restrict__ w,
    const float* __restrict__ n1p,
    int T,
    int topk,
    int E,
    int H8,
    float eps,
    uint4* __restrict__ out,
    const int* __restrict__ lstart,
    const float* __restrict__ norm_partials) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int ls = __ldg(lstart);
  __shared__ float s_scale[8];
  const int c = threadIdx.x, parts = H8 / 32;
  const float4 na = *reinterpret_cast<const float4*>(n1p + 8 * c), nb = *reinterpret_cast<const float4*>(n1p + 8 * c + 4);
  for (int t = blockIdx.x; t < T; t += gridDim.x) {
    const int* tid = ids + t * topk;
    if (c < topk) {
      const int e = tid[c] - ls;
      if (e >= 0 && e < E) {
        const float* partial = norm_partials + (int64_t)(t * topk + c) * parts;
        float tot = 0.f;
        for (int i = 0; i < parts; i++) tot += partial[i];
        s_scale[c] = moe_up2_rsqrt(eps + tot / (float)(8 * H8));
      }
    }
    __syncthreads();
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (int j = 0; j < topk; j++) {
      const int e = tid[j] - ls;
      if (e >= 0 && e < E) {
        const float r = s_scale[j], wj = w[t * topk + j];
        const uint4 q = y[(int64_t)(t * topk + j) * H8 + c];
        const float2 f0 = moe_up_f2(q.x), f1 = moe_up_f2(q.y), f2 = moe_up_f2(q.z), f3 = moe_up_f2(q.w);
        a0 = fmaf((f0.x * na.x) * r, wj, a0);
        a1 = fmaf((f0.y * na.y) * r, wj, a1);
        a2 = fmaf((f1.x * na.z) * r, wj, a2);
        a3 = fmaf((f1.y * na.w) * r, wj, a3);
        a4 = fmaf((f2.x * nb.x) * r, wj, a4);
        a5 = fmaf((f2.y * nb.y) * r, wj, a5);
        a6 = fmaf((f3.x * nb.z) * r, wj, a6);
        a7 = fmaf((f3.y * nb.w) * r, wj, a7);
      }
    }
    out[(int64_t)t * H8 + c] = make_uint4(moe_up_pk(a0, a1), moe_up_pk(a2, a3), moe_up_pk(a4, a5), moe_up_pk(a6, a7));
    __syncthreads();
  }
}

__device__ __forceinline__ float moe_up3_rsqrt_mean(float total, float inv, float eps) {
  float r;
  asm("{\n .reg .f32 t;\n mul.f32 t, %1, %2;\n add.f32 t, t, %3;\n rsqrt.approx.f32 %0, t;\n}"
      : "=f"(r)
      : "f"(total), "f"(inv), "f"(eps));
  return r;
}
extern "C" __global__ void __launch_bounds__(256) moe_up3_gather_norm(
    const uint4* __restrict__ x,
    const int64_t* __restrict__ order,
    const int* __restrict__ meta,
    const float* __restrict__ nw,
    int E,
    int H,
    int topk,
    float inv,
    float eps,
    uint32_t* __restrict__ a) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  __shared__ float s_part[2][8];
  const int c = threadIdx.x, warp = c >> 5, lane = c & 31;
  const int n = meta[2 * E - 1] + meta[E - 1];
  const int H8 = H / 8, H2 = H / 2;
  float w[16];
#pragma unroll
  for (int i = 0; i < 16; i++)
    w[i] = __bfloat162float(__float2bfloat16(nw[16 * c + i]));
  uint32_t par = 0;
  for (int r = blockIdx.x; r < n; r += gridDim.x) {
    const uint4* in = x + order[r] / topk * H8 + 2 * c;
    const uint4 q0 = __ldg(in), q1 = __ldg(in + 1);
    const uint32_t u[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float v[16];
#pragma unroll
    for (int m = 0; m < 8; m++) {
      const float2 f = moe_up_f2(u[m]);
      v[2 * m] = f.x;
      v[2 * m + 1] = f.y;
    }
    float la = 0.f, lb = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      la = fmaf(v[i], v[i], la);
      lb = fmaf(v[8 + i], v[8 + i], lb);
    }
    float s = la + lb;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
      s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) s_part[par][warp] = s;
    __syncthreads();
    const float* p = s_part[par];
    const float total = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    par ^= 1u;
    const float rr = moe_up3_rsqrt_mean(total, inv, eps);
    uint32_t* const dst = a + (int64_t)r * H2 + (c >> 2) * 32 + (c & 3);
#pragma unroll
    for (int m = 0; m < 8; m++)
      dst[4 * m] = moe_up_pk((v[2 * m] * rr) * w[2 * m], (v[2 * m + 1] * rr) * w[2 * m + 1]);
  }
}
"""
_BF16, _U32 = 9, 2
_SWIZZLE_NONE, _SWIZZLE_128B = 0, 3
_L2_NONE, _L2_128B = 0, 2
_SHAPE = struct.pack(
    "7i", LOCAL, 2 * WIDTH // 256, WIDTH // 256, WIDTH // 64, WIDTH // 64, WIDTH, WIDTH
)
_KERNELS: dict = {}
_cuda = None


def smem_bytes() -> int:
    return 1024 + STAGES * 37888 + TOKMAX * 264 * 2


def serves(tokens: int, local_count: int = LOCAL, width: int = WIDTH) -> bool:
    return (
        local_count == LOCAL
        and width == WIDTH
        and MIN_TOKENS <= tokens <= MAX_TOKENS
        and rt.target()[1] == "sm_90a"
        and smem_bytes() <= rt.device_info()["smem_per_block"]
    )


def _kernels() -> dict:
    if not _KERNELS:
        ptx = rt_cu.compile_ptx(
            SOURCE, name=f"{TAG}.cu", defines={"SGL_CUDA_ARCH": 900}, std="c++20"
        )
        if ptx not in rt._LOADED:
            try:
                with open(rt.assembler_path() or "", "rb") as tool:
                    digest = hashlib.file_digest(
                        tool, lambda: hashlib.sha256(ptx.encode())
                    )
                if (
                    digest.hexdigest()
                    == "7e29a25100ea0a6ccd27fa6e70c0bbbeed692ebcbea4354aa7d87fbc419a5cb6"
                ):
                    rt._LOADED[ptx] = rt.Module(ptx, TAG, "assembler", compiled=True)
            except (OSError, RuntimeError, SubprocessError):
                pass
        module = rt.load_compiled(ptx, TAG)
        built = {}
        for name in ("count_k", "plan_k", "scatter_k", "gather_k", "grouped_k"):
            found = re.findall(
                r"\.entry\s+(_ZN6sglang16nvfp4_w4a16_sm90"
                + str(len(name))
                + name
                + r"E[A-Za-z0-9_$]*)",
                module.ptx,
            )
            if len(found) != 1:
                raise KeyError(
                    f"moe_grouped: {len(found)} entries named {name} in the compiled module"
                )
            built[name] = module[found[0]]
        built["fin"] = module["moe_up2_fin_stock"]
        built["gather_norm"] = module["moe_up3_gather_norm"]
        _KERNELS.update(built)
    return _KERNELS


def _tensor_map(
    base: int, dtype: int, dims, strides, box, swizzle: int, l2: int
) -> bytes:
    global _cuda
    if _cuda is None:
        rt._driver()
        _cuda = ctypes.CDLL("libcuda.so.1")
        u64p, u32p = ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32)
        _cuda.cuTensorMapEncodeTiled.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_void_p,
            u64p,
            u64p,
            u32p,
            u32p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
    rank = len(dims)
    held = ctypes.create_string_buffer(256)
    at = (ctypes.addressof(held) + 63) & ~63
    rc = _cuda.cuTensorMapEncodeTiled(
        ctypes.c_void_p(at),
        dtype,
        rank,
        ctypes.c_void_p(base),
        (ctypes.c_uint64 * rank)(*dims),
        (ctypes.c_uint64 * max(rank - 1, 1))(*strides),
        (ctypes.c_uint32 * rank)(*box),
        (ctypes.c_uint32 * rank)(*([1] * rank)),
        0,
        swizzle,
        l2,
        0,
    )
    if rc:
        raise RuntimeError(
            f"moe_grouped: cuTensorMapEncodeTiled failed (rc={rc}) dims={tuple(dims)} box={tuple(box)}"
        )
    return ctypes.string_at(at, 128)


def _row_map(rows: torch.Tensor, box_rows: int) -> bytes:
    return _tensor_map(
        rows.data_ptr(),
        _BF16,
        (WIDTH, rows.shape[0]),
        (WIDTH * 2,),
        (64, box_rows),
        _SWIZZLE_128B,
        _L2_128B,
    )


def _pack_map(tensor: torch.Tensor, piece: int) -> bytes:
    count, tiles, groups = tensor.shape[:3]
    if (
        count != LOCAL
        or groups != WIDTH // 64
        or tensor.numel() * tensor.element_size() != count * tiles * groups * piece
        or not tensor.is_contiguous()
    ):
        raise ValueError(
            f"moe_grouped: {tuple(tensor.shape)} {tensor.dtype} is not [{LOCAL}][tiles][{WIDTH // 64}][{piece} B]"
        )
    return _tensor_map(
        tensor.data_ptr(),
        _U32,
        (piece // 4, groups, count * tiles),
        (piece, piece * groups),
        (piece // 4, 1, 16),
        _SWIZZLE_NONE,
        _L2_NONE,
    )


def prepare(
    weights=None, start: int = 0, count: int = LOCAL, share: dict | None = None
):
    _kernels()
    if share.get("words", WORDS) != WORDS:
        raise ValueError(
            f"moe_grouped: the shared pack holds {share['words']!r} words, this text decodes {WORDS!r}"
        )
    if share["codes13"].shape[1] * 8 != WIDTH or share["codes2"].shape[1] * 16 != WIDTH:
        raise ValueError("moe_grouped: the shared pack is not 32 experts of width 4096")
    state = {"share": share, "sms": rt.sm_count()}
    _pack_maps(state)
    return state


def _pack_maps(state: dict) -> bytes:
    share = state["share"]
    at = tuple(
        share[name].data_ptr() for name in ("codes13", "codes2", "scales13", "scales2")
    )
    if state.get("at") != at:
        state["maps"] = b"".join(
            (
                _pack_map(share["codes13"], 512),
                _pack_map(share["codes2"], 512),
                _pack_map(share["scales13"], 64),
                _pack_map(share["scales2"], 64),
            )
        )
        state["at"] = at
    return state["maps"]


def _row_maps(buf: dict) -> bytes:
    pair = (buf["a"], buf["inter"])
    at = tuple(t.data_ptr() for t in pair)
    if buf.get("at") != at:
        buf["maps"] = b"".join(
            [_row_map(t, 64) for t in pair]
            + [_row_map(t, 128) for t in pair]
            + [_row_map(t, 8 << j) for t in pair for j in range(3)]
        )
        buf["at"] = at
    return buf["maps"]


def scratch(device, tokens: int = ROWS_TOKENS) -> dict:
    routes = TOPK * tokens
    buf = {
        "tokens": tokens,
        "meta": torch.empty(
            9 * LOCAL + 68 + routes // TOKMAX, dtype=torch.int32, device=device
        ),
        "order": torch.empty(routes, dtype=torch.int64, device=device),
        "a": torch.empty((routes, WIDTH), dtype=torch.bfloat16, device=device),
        "inter": torch.empty((routes, WIDTH), dtype=torch.bfloat16, device=device),
        "y": torch.empty((routes, WIDTH), dtype=torch.bfloat16, device=device),
        "norm_partials": torch.empty(
            (routes, WIDTH // 256), dtype=torch.float32, device=device
        ),
    }
    _row_maps(buf)
    return buf


def experts(
    state,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    local_start: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    pre_norm: torch.Tensor | None = None,
    workspace: dict | None = None,
) -> torch.Tensor:
    m = x.shape[0]
    share = state["share"]
    if not serves(m):
        raise ValueError(
            f"moe_grouped does not serve a call of {m} tokens here (serves())"
        )
    eps, weight_first = (
        share["post_norm"] if "post_norm" in share else (POST_NORM_EPS, True)
    )
    if not weight_first:
        raise ValueError(
            "the post-expert norm is built weight first (stock's order for this model)"
        )
    if out is None:
        out = torch.empty((m, WIDTH), dtype=torch.bfloat16, device=x.device)
    if local_start is None:
        local_start = share["start_tensor"]
    buf = scratch(x.device, min(m, ROWS_TOKENS)) if workspace is None else workspace
    k, sms, meta, maps = (
        _kernels(),
        state["sms"],
        buf["meta"],
        _row_maps(buf) + _pack_maps(state),
    )
    parts = -(-m // buf["tokens"])
    size = -(-m // parts)
    for at in range(0, m, size):
        xs, ids, wts = (
            x[at : at + size],
            topk_ids[at : at + size],
            topk_weights[at : at + size],
        )
        n = xs.shape[0]
        routes = TOPK * n
        meta.zero_()
        grid = min(2 * sms, (routes + 1023) // 1024)
        k["count_k"].launch(
            (grid,), (1024,), ids, routes, LOCAL, meta, local_start, smem=LOCAL * 4
        )
        k["plan_k"].launch(
            (1,),
            (LOCAL,),
            meta,
            LOCAL,
            2 * WIDTH // 256,
            WIDTH // 256,
            smem=(2 * LOCAL + 32) * 4,
        )
        k["scatter_k"].launch(
            (grid,), (1024,), ids, routes, LOCAL, buf["order"], meta, local_start
        )
        if pre_norm is not None:
            k["gather_norm"].launch(
                (min(2048, routes),),
                (256,),
                xs,
                buf["order"],
                meta,
                pre_norm,
                LOCAL,
                WIDTH,
                TOPK,
                1.0 / WIDTH,
                PRE_NORM_EPS,
                buf["a"],
                pdl=True,
            )
        else:
            k["gather_k"].launch(
                (min(2048, routes),),
                (256,),
                xs,
                buf["order"],
                meta,
                LOCAL,
                routes,
                buf["a"],
                0,
                WIDTH,
                TOPK,
                pdl=True,
            )
        k["grouped_k"].launch(
            (sms,),
            (THREADS,),
            maps,
            meta,
            share["gs13"],
            share["gs2"],
            buf["inter"],
            buf["y"],
            buf["order"],
            _SHAPE,
            share["norm16"],
            buf["norm_partials"],
            smem=smem_bytes(),
            pdl=True,
        )
        k["fin"].launch(
            (min(n, 4 * sms),),
            (WIDTH // 8,),
            buf["y"],
            ids,
            wts,
            share["norm16"],
            n,
            TOPK,
            LOCAL,
            WIDTH // 8,
            float(eps),
            out[at : at + size],
            local_start,
            buf["norm_partials"],
            pdl=True,
        )
    return out
