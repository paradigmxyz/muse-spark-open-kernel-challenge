# okc: problem=muse_attention_decode
# labelled re-roll rr1101a of attn/sub_boba11.py (comment only, identical machine code), 2026-10-31
# ----------------------------------------------------------------------------------------------------------------------------------
# One portion of this file, between the "from vjeux/okc-2026 f35a41ee, Apache-2.0" markers near the end, is taken from
# github.com/vjeux/okc-2026 at commit f35a41ee (muse_attention_decode.py), licensed under the Apache License, Version 2.0 (the "License");
# you may not use that portion except in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS"
# BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing
# permissions and limitations under the License. Changes to that portion: def kernel_fn renamed _vj_kernel_fn; the softmax P code of the q_len 8 sliding instances (Schraudolph, no MUFU) and the
# launch-time choice of those instances, each spot marked 'modified from vjeux/okc-2026 f35a41ee (SCH, ours)'; the weighted split-KV ranges of the batch-1 full q_len 8 plan (SKEW) and the f16x2 score path of the SCH
# instances (SCH2: f16x2 row max and P code; F16S: f16 wgmma accumulators for QK^T), marked '(SKEW, ours' / '(F16S, ours)'; the use of those instances by the batch-1 full q_len 8 plan, marked '(SCHF, ours)'.
# The flat (producer / consumer) q_len 8 instance runs the same SCH stack at the full verify cases of batch 16 / 32 (SCH_SBFL; its packed-P offset test is off under SCH; 3 ring stages), marked '(SCH, ours)'.
# The q_len 8 merge workspace rows are bf16 in lane order (OKC_BFM8: two 16-byte bf16x2 reds a row half; the row sums stay FP32), marked '(BFM, ours)'.
# Everything else (the av10 attention kernels and the per-case dispatch at the end) is our own code.
# ----------------------------------------------------------------------------------------------------------------------------------
"""Muse Spark Open's gated GQA attention over the paged FP8 cache, our own CUDA kernels (flash-decoding).

attn_part: one CTA per (request, chunk of keys). The chunk ending a request first writes the step's new keys and values (QK-norm,
RoPE on sliding layers, FP8) to the cache; every chunk then gathers its keys through the page table into a cp.async ring and keeps an
online softmax per query row. QK runs on FP8 tensor cores (queries rounded to E4M3, as FA3 does); PV in FP16 with V converted in
shared memory; FP32 accumulation. attn_comb merges the chunks, then RMS-norm and the sigmoid gate.
"""

import math
import os

os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"  # wgmma needs the sm_90a target

import torch
from torch.utils.cpp_extension import load_inline

_CUDA = r"""
// muse_attention_decode: one decode step (L = 1) or 8-token verify block (L = 8) of Muse Spark Open's gated GQA attention over a
// paged FP8 E4M3 cache (16 query heads, 2 KV heads, head dim 64), flash-decoding style:
//   attn_part: one CTA per (request, chunk of keys). It writes this step's new keys and values (QK-norm, RoPE on sliding layers,
//              FP8) into the cache first if its chunk ends the request, then streams its chunk's keys through a 4-stage cp.async ring
//              (gathered through the page table) and keeps an online softmax per query row. QK runs on FP8 tensor cores straight from
//              the cache bytes (queries rounded to E4M3 as the rules allow); PV runs in FP16 with V converted in shared memory.
//              Output: each query row's running max, sum and unnormalized output for the chunk.
//   attn_comb: merges a request's chunks per query row, then RMS-norm and the sigmoid gate, BF16 out.
#define HEXF
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace okca {

constexpr int D = 64;      // head dim
constexpr int HQ = 16;     // query heads a CTA handles (two KV heads' groups)
constexpr int HKV = 2;     // key/value heads a CTA handles
constexpr int G = HQ / HKV;  // 8 query heads a KV head, for tp8 (16/2) and dp (128/16)
constexpr int TK = 64;     // keys a stage
constexpr int S = 4;       // stages
constexpr int ROWB = HKV * D;  // bytes of a key in a stage (the CTA's two heads), FP8
constexpr int STAGE = 2 * TK * ROWB;  // K then V
constexpr int MAXCH = 2048;          // keys a chunk, at most: their cache rows are preloaded into shared memory
constexpr float EPS = 1e-5f;

__device__ __forceinline__ void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(g)); }
// the single-head verify kernel asks for 64-byte halves of a 128-byte row: the L2::128B hint fetches the whole line (the other head's CTA then hits in L2)
__device__ __forceinline__ void cp16h(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(s), "l"(g)); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t r;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
    return r;
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
    return r;
}
__device__ __forceinline__ void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v)); }
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
// FP8 E4M3 x2 (low 16 bits) to FP16 x2
__device__ __forceinline__ uint32_t e4m3x2_f16x2(uint32_t v) {
    uint32_t r;
    asm volatile("{ .reg .b16 h; mov.b32 {h, _}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(r) : "r"(v));
    return r;
}
// two FP8 E4M3 bytes (low 16 bits of v) to FP16 x2 holding value / 256, by integer ops: f16 bits = sign << 15 | (exp, mant) << 7; the
// exponent bias differs by 8, so the result is exact (subnormals included) and 256 times too small
__device__ __forceinline__ uint32_t e4m3x2_f16x2_s(uint32_t v) {
    uint32_t x = __byte_perm(v, 0, 0x1404), y = (x >> 1) & 0x3F803F80u;
    return y | (x & 0x80008000u);
}
template <bool VA>
__device__ __forceinline__ uint32_t cvt2(uint32_t v) { return VA ? e4m3x2_f16x2_s(v) : e4m3x2_f16x2(v); }
__device__ __forceinline__ uint8_t f32_e4m3(float x) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(x));
    return (uint8_t)(r & 0xff);
}
// D(16x8, f32) += A(16x32, e4m3) B(32x8, e4m3)
__device__ __forceinline__ void mma_fp8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// D(16x8, f32) += A(16x16, f16) B(16x8, f16)
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ float ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
// 2^x on two FP16 (packed), approximate (the probabilities are rounded to FP16 for the PV product anyway)
__device__ __forceinline__ uint32_t ex2_f16x2(uint32_t x) {
    uint32_t r;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
__device__ __forceinline__ uint32_t add_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}


// ---- wgmma (sm_90a): D[64 x 64] (+)= A[64 x K] (registers, warp w rows 16 w..) x B (shared memory descriptor) ----
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
// pins registers a wgmma writes or reads: the compiler must not move their other uses across the fence / wait asm
template <int N>
__device__ __forceinline__ void pin(float (&d)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i])::"memory");
}
// 128-byte-swizzle descriptor: 8-row x 128-byte atoms at 1024-byte strides (SBO), 16-byte chunk c of row r stored at c ^ (r & 7)
__device__ __forceinline__ uint64_t sw128_desc(uint32_t addr) {
    return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// S(64 x 64 keys) = Q(64 x 32 dims, e4m3) K^T, both from shared memory by descriptor; scale_d 0 starts a fresh accumulator
__device__ __forceinline__ void wg_qk(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "l"(da), "l"(db), "r"(scale_d));
}
// the same for 32 keys
__device__ __forceinline__ void wg_qk(float (&d)[16], uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "l"(da), "l"(db), "r"(scale_d));
}
// O(64 x 64 dims) += P(64 x 16 keys, f16) V; B = V rows [key][dim] f16 (dims contiguous: MN-major, transposed load)
__device__ __forceinline__ void wg_pv(float (&d)[32], uint32_t (&a)[4], uint64_t db) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                   "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
                 : "l"(db));
}

__device__ __forceinline__ uint32_t max_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t fma_f16x2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ float2 unpack_f16(uint32_t v) { return __half22float2(*reinterpret_cast<const __half2*>(&v)); }
template <int N>
__device__ __forceinline__ void pin32(uint32_t (&d)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) asm volatile("" : "+r"(d[i])::"memory");
}
// S(64 x 64 keys) as f16x2 accumulators: register 2 n + hh = (row g + 8 hh, keys 8 n + 2 t, + 1)
__device__ __forceinline__ void wg_qk16(uint32_t (&d)[16], uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
                 : "l"(da), "l"(db), "r"(scale_d));
}
// O(64 x 64 dims) as f16x2 accumulators += P(64 x 16 keys, f16 A fragments) V (f16 tile, MN-major)
__device__ __forceinline__ void wg_pv16(uint32_t (&d)[16], uint32_t* a, uint64_t db) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
                   "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
                 : "l"(db));
}

// interleaved RoPE on one pair (2i, 2i+1) at position p: angle = p * theta^(-2i/64) in FP32 as the reference forms it, reduced mod
// 2 pi with a two-part constant so sincosf stays on its fast path (positions reach ~1M; the slow path costs microseconds a CTA)
__device__ __forceinline__ void rope2(float& x0, float& x1, int i, int p, float theta) {
    const float inv = exp2f(-(float)(2 * i) / D * __log2f(theta));
    const float ang = (float)p * inv;
    const float k = rintf(ang * 0.159154943091895336f);
    float r = fmaf(-k, 6.28318548202514648f, ang);
    r = fmaf(-k, -1.74845553e-07f, r);
    float s, c;
    s = __sinf(r), c = __cosf(r);  // r is within [-pi, pi]: the fast MUFU forms (abs error 2^-21)
    const float a = x0 * c - x1 * s, b = x0 * s + x1 * c;
    x0 = a, x1 = b;
}

// the same with the frequency theta^(-2i/64) given
__device__ __forceinline__ void rope2f(float& x0, float& x1, float inv, int p) {
    const float ang = (float)p * inv;
    const float k = rintf(ang * 0.159154943091895336f);
    float r = fmaf(-k, 6.28318548202514648f, ang);
    r = fmaf(-k, -1.74845553e-07f, r);
    float sn, cs;
    sn = __sinf(r), cs = __cosf(r);  // r is within [-pi, pi]: the fast MUFU forms (abs error 2^-21)
    const float a = x0 * cs - x1 * sn, b = x0 * sn + x1 * cs;
    x0 = a, x1 = b;
}

struct Args {
    const __nv_bfloat16* qkv;  // [B, L, (HQ + 2 HKV + HQ) D]
    uint8_t* kc;               // FP8 [rows, HKV, D]
    uint8_t* vc;
    const int* page_table;     // [B, max_pages]
    const int* seq_lens;       // [B]: cached tokens before this step
    const int64_t* cache_loc;  // [B L]: the new tokens' rows
    const float* k_scale;
    const float* v_scale;
    float* pml;                // [B, L*HQ, nchunk, 2]: max, sum
    float* po;                 // [B, L*HQ, nchunk, D]: unnormalized output
    int max_pages, page, nchunk, chunk;
    int window;                // 0: full
    float theta, qk_scale, sm_scale;
    int hq, hkv;               // the layer's query and KV heads on this GPU
    int pshift;                // log2 of the page size
    int ph;                    // 1: attn_part8 stores f16 partials (D halves a row), the L = 8 merges read halves
};

// ---- verify kernel (L = 8): one CTA = one warpgroup = one KV head of one chunk of one request, a private ring (no barrier is
// shared with another head, so the SM's CTAs overlap each other's softmax, conversion and tensor phases) ----
// The warpgroup's wgmma tile has 64 query rows: row 8 j + g (token j of the block, query head g of the KV head). Warp wsub holds rows
// 16 wsub.. (tokens 2 wsub, 2 wsub + 1). Each stage of 64 keys: S = Q K^T on FP8 wgmma straight from the stage's K rows (two k-steps
// of 32 dims), online softmax in registers, O += P V on FP16 wgmma with V converted into an FP16 tile.
// Stage layout (this head's 64 bytes of each key): K tile 64 rows x 64 B then V tile, 16-byte chunk c of row r stored at chunk
// c ^ ((r >> 1) & 3): the wgmma 64-byte swizzle, K-major descriptor for k-step ks at the tile + 32 ks (stage bases 512-byte aligned).
constexpr int WARPS = 4;
#ifndef TK8
#define TK8 64
#endif
constexpr int TKV = TK8;  // keys a stage of the verify kernel (32 or 64)
constexpr int STG8 = 2 * TKV * D;  // K tile + V tile of one head
constexpr int VT64 = TKV * D * 2;  // FP16 V tile of one 64-key sub-block: TKV keys x 128 bytes, 128-byte swizzle
constexpr int QT = 64 * D;  // FP8 Q tile: 64 rows x 64 bytes, 64-byte swizzle
constexpr int MAXCH8 = 2048;
constexpr int part8_smem(int sv, int kg = 1) { return sv * STG8 + kg * VT64 + QT; }  // kg: 64-key sub-blocks of the V tile (2: K128)  // the dynamic base is 1024-aligned (no static smem in attn_part8)

// 64-byte-swizzle descriptor: 8-row x 64-byte atoms at 512-byte strides (SBO)
__device__ __forceinline__ uint64_t sw64_desc(uint32_t addr) {
    return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}

template <bool VA, int SV, int MB, bool KG = false>  // VA: V converted by integer ops (FP16 value / 256; the merge multiplies the 256 back)
// KG: 128-key steady iterations (K128; branch big-attn w2h K3: verify-16 full -5.0% pod, verify-32 full 0)
__global__ void __launch_bounds__(WARPS * 32, MB) attn_part8(Args a) {
    constexpr int L = 8;
    constexpr int VT = (KG ? 2 : 1) * VT64;  // FP16 V tile: one or two 64-key sub-blocks
    extern __shared__ __align__(16) uint8_t smem_raw[];
    const int b = blockIdx.y, c = blockIdx.x / a.hkv, z = blockIdx.x % a.hkv;  // z: this CTA's KV head; a chunk's heads are adjacent CTAs (both halves of a 128-byte row
    // are read at about the same time: the L2 fetches whole lines)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int nq = a.hq, rowg = a.hkv * D;  // query heads; bytes of one token's cache row
    // the chunk holding the new tokens (chunk 0) loads their key/value inputs first: they do not depend on seq_lens
    constexpr int NI = (L + WARPS - 1) / WARPS;
    float2 pk[NI], pvv[NI];
    int64_t ploc[NI];
    if (c == 0) {
        const __nv_bfloat16* qb = a.qkv + (size_t)b * L * ((2 * a.hq + 2 * a.hkv) * D);
#pragma unroll
        for (int q = 0; q < NI; q++) {
            const int j = warp + q * WARPS;
            if (j < L) {
                const __nv_bfloat16* kin = qb + (size_t)j * ((2 * a.hq + 2 * a.hkv) * D) + (a.hq + z) * D;
                const __nv_bfloat16* vin = kin + a.hkv * D;
                pk[q] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kin + 2 * lane));
                pvv[q] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vin + 2 * lane));
                ploc[q] = a.cache_loc[b * L + j];
            }
        }
    }
    // the query rows (inputs) are loaded before the seq_lens wait too
    uint2 qraw[2][4];
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const __nv_bfloat16* qin = a.qkv + ((size_t)b * L + 2 * warp + hh) * ((2 * a.hq + 2 * a.hkv) * D) + (G * z + g) * D;
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) qraw[hh][s4] = *reinterpret_cast<const uint2*>(qin + s4 * 16 + 4 * t);
    }
    const int seq = a.seq_lens[b];
    const int hi = seq + L;
    const int lo = a.window ? max(0, seq - a.window + 1) : 0;
    // chunks counted back from the request's end: chunk 0 holds every new token (chunk >= L), so the CTA that writes them to the
    // cache is the only one that reads them
    const int k1 = hi - c * a.chunk, k0 = max(lo, k1 - a.chunk);
    const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t sbase = sraw;
    if (sraw & 1023u) __trap();
    const uint32_t vt = sbase + SV * STG8;
    const uint32_t qt = vt + VT;
    const float ksc = *a.k_scale, vsc = *a.v_scale;
    const int qw = (2 * a.hq + 2 * a.hkv) * D;
    const __nv_bfloat16* qkv_b = a.qkv + (size_t)b * L * qw;
    // local query row q = 8 j + g is global row j nq + 8 z + g; its max and sum at pml[(b L nq + row) nchunk + c], its output at po[...] * D
    auto gq = [&](int q) { return (q >> 3) * nq + G * z + (q & 7); };
    auto mlp = [&](int q) { return a.pml + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * 2; };
    auto op = [&](int q) { return a.po + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * D; };

    asm volatile("griddepcontrol.launch_dependents;");  // attn_comb may launch now; it waits for this grid to finish
    if (k1 <= lo) {
        for (int i = tid; i < L * G; i += blockDim.x) mlp(i)[0] = -INFINITY, mlp(i)[1] = 0.f;
        return;
    }
#ifdef NONEW
    if (false) {
#else
    const float rks = 1.f / ksc, rvs = 1.f / vsc;
    if (k1 == hi) {  // the chunk ending the request writes the step's new keys and values first
#endif
#pragma unroll
        for (int q = 0; q < NI; q++) {
            const int j = warp + q * WARPS;
            if (j >= L) continue;
            float x0 = pk[q].x, x1 = pk[q].y;
            float ss = x0 * x0 + x1 * x1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float r = rsqrtf(ss / D + EPS);
            x0 *= r, x1 *= r;
            if (a.window) rope2(x0, x1, lane, seq + j, a.theta);
            const int64_t row = ploc[q];
            uint8_t* kd = a.kc + (size_t)row * rowg + z * D;
            uint8_t* vd = a.vc + (size_t)row * rowg + z * D;
            kd[2 * lane] = f32_e4m3(x0 * rks), kd[2 * lane + 1] = f32_e4m3(x1 * rks);
            vd[2 * lane] = f32_e4m3(pvv[q].x * rvs);
            vd[2 * lane + 1] = f32_e4m3(pvv[q].y * rvs);
        }
        // no fence: __syncthreads orders this CTA's global writes for its own cp.async reads
    }
    __syncthreads();  // the new keys are in global memory before any warp gathers them
    // gather: 4 consecutive threads copy one key's 64 bytes (a 64-byte request), thread i keys i / 4 and i / 4 + 32, K and V
    const int gc = tid & 3, gks = tid >> 2;
    const int nst = (k1 - k0 + TKV - 1) / TKV;
    // this thread's cache row for stage st, read from the page table a stage ahead (registers, no preload into shared memory)
    const uint8_t* kcp = a.kc + (size_t)z * D + gc * 16;  // + row * rowg
    const uint8_t* vcp = a.vc + (size_t)z * D + gc * 16;
    const int* ptb = a.page_table + (size_t)b * a.max_pages;
    const bool pg1 = a.pshift == 0;
    const int nrel = k1 - k0;
    const uint32_t dsto = sbase + gks * D + ((gc ^ ((gks >> 1) & 3)) * 16);  // + the stage's ring offset + 32 D h (key + 32 does not change the swizzle)
    auto row_of = [&](int st, int h) {
        const int p = k0 + st * TKV + gks + 32 * h;
        int r = 0;
        if (st < nst && p < k1) r = pg1 ? ptb[p] : (ptb[p >> a.pshift] << a.pshift) + (p & ((1 << a.pshift) - 1));
#ifdef RESIDENT
        r &= 0x1FFFF;
#endif
        return r;
    };
    auto issue = [&](int st, uint32_t so, int2 row) {
        if (st < nst) {
#pragma unroll
            for (int h = 0; h < TKV / 32; h++) {
                if (st * TKV + gks + 32 * h < nrel) {
                    const size_t off = (size_t)(uint32_t)(h ? row.y : row.x) * (uint32_t)rowg;
                    const uint32_t dst = dsto + so + h * 32 * D;
                    cp16h(dst, kcp + off);
                    cp16h(dst + TKV * D, vcp + off);
                }
            }
        }
        cp_commit();
    };

    {
        int2 pre[SV - 1];  // (a stage's second row is unused when TKV = 32)
#pragma unroll
        for (int st = 0; st < SV - 1; st++) pre[st] = make_int2(row_of(st, 0), row_of(st, 1));
#pragma unroll
        for (int st = 0; st < SV - 1; st++) issue(st, st * STG8, pre[st]);  // in flight while the queries are prepared
    }
    int2 nxt = make_int2(row_of(SV - 1, 0), row_of(SV - 1, 1));
    uint32_t rc = 0, ri = (SV - 1) * STG8;  // ring offsets of the stage consumed and of the stage being filled

    // queries as FP8 A fragments: this warp's rows g and g + 8 of the tile = (token 2 warp + hh, head g); dims 4t.. and 16 + 4t.. of
    // each 32-dim k-step
    uint32_t qa[2][4];
    float inv8[8];  // RoPE frequencies of this thread's dim pairs: pair s4 * 8 + 2 t + e / 2
    if (a.window) {
        const float l2t = __log2f(a.theta);
#pragma unroll
        for (int i = 0; i < 8; i++) inv8[i] = exp2f(-(float)(2 * ((i >> 1) * 8 + 2 * t + (i & 1))) / D * l2t);
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int j = 2 * warp + hh, head = G * z + g;
        const __nv_bfloat16* qin = qkv_b + (size_t)j * qw + head * D;
        float v[16];
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) {
            const uint2 w = qraw[hh][s4];
            v[s4 * 4 + 0] = __uint_as_float(w.x << 16), v[s4 * 4 + 1] = __uint_as_float(w.x & 0xffff0000u);
            v[s4 * 4 + 2] = __uint_as_float(w.y << 16), v[s4 * 4 + 3] = __uint_as_float(w.y & 0xffff0000u);
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) ss += v[e] * v[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rr = rsqrtf(ss / D + EPS);
#pragma unroll
        for (int e = 0; e < 16; e++) v[e] *= rr;
        if (a.window)
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++)
#pragma unroll
                for (int e = 0; e < 4; e += 2) rope2f(v[s4 * 4 + e], v[s4 * 4 + e + 1], inv8[s4 * 2 + e / 2], seq + j);
#pragma unroll
        for (int st = 0; st < 2; st++) {
            uint32_t l4 = 0, h4 = 0;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                l4 |= (uint32_t)f32_e4m3(v[st * 8 + e]) << (8 * e);
                h4 |= (uint32_t)f32_e4m3(v[st * 8 + 4 + e]) << (8 * e);
            }
            qa[st][hh] = l4, qa[st][2 + hh] = h4;
        }
    }
    // Q tile to shared memory: row r = 16 warp + g (+ 8), 16-byte chunk cc holds dims 16 cc.. (this thread's 4 at + 4 t), swizzled
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int r = 16 * warp + g + 8 * hh;
#pragma unroll
        for (int cc = 0; cc < 4; cc++) sts32(qt + r * D + ((cc ^ ((r >> 1) & 3)) * 16) + 4 * t, (cc & 1) ? qa[cc >> 1][2 + hh] : qa[cc >> 1][hh]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // visible to wgmma after the loop's first barrier
    const float lscale = ksc * a.qk_scale * a.sm_scale * 1.44269504f;

    // accumulators in the wgmma layout: element 4 n + 2 hh + e is row g + 8 hh, column 8 n + 2 t + e
    float mx[2] = {-INFINITY, -INFINITY}, sm[2] = {0.f, 0.f};
    uint32_t o16[16];  // O as f16x2: register 2 n + hh = (row g + 8 hh, dims 8 n + 2 t, + 1); P is pre-scaled by 2^-6 (the row sum too: the merge is unchanged)
#pragma unroll
    for (int i = 0; i < 16; i++) o16[i] = 0u;

    constexpr int VKPW = TKV / 4, VLPK = 32 / VKPW, VCPL = 4 / VLPK;  // V conversion: keys a warp, lanes a key, 16-dim chunks a lane
    const int vkey = VKPW * warp + lane / VLPK, vpart = lane % VLPK;
    uint32_t vrd[VCPL], vwr0[VCPL], vwr1[VCPL];  // this thread's shared-memory offsets for the conversion (the same in every stage)
#pragma unroll
    for (int q = 0; q < VCPL; q++) {
        const int cc = VCPL * vpart + q;
        vrd[q] = vkey * D + ((cc ^ ((vkey >> 1) & 3)) * 16);
        vwr0[q] = vt + vkey * 128 + (((2 * cc) ^ (vkey & 7)) * 16);
        vwr1[q] = vt + vkey * 128 + (((2 * cc + 1) ^ (vkey & 7)) * 16);
    }
    int st0 = 0;
    if constexpr (KG) {  // steady state, 128-key iterations: group k = stages 2k, 2k+1 (slots (2k)%3, (2k+1)%3); one cp.async wait + one barrier pair,
       // one page-table batch and one issue batch (stages 2k+3, 2k+4 into the slots just consumed) per 128 keys; S0/S1 both live for a
       // joint row max, one alpha rescale of O per 128 keys. Unrolled by 3 groups (6 stages = 2 ring cycles) so ring offsets are immediates.
        int ngrp2 = 0;
        if constexpr (TKV == 64 && SV == 3)
        if (!a.window && a.pshift == 0) {
            const int kmax = min(k1, seq + 1);
            const int nfull = max(0, (kmax - k0) / TKV);
            ngrp2 = max(0, (nfull - 6) / 2);  // stages 2k+6 stay inside the full run (page rows for 2k+5, 2k+6 are read a group ahead)
        }
        int2 nxtB = make_int2(0, 0);
        if (ngrp2 > 0) {  // prologue: stage 2 (rows in nxt) into slot 2, then rows of stages 3 and 4
            issue(2, 2 * STG8, nxt);
            nxt = make_int2(row_of(3, 0), row_of(3, 1));
            nxtB = make_int2(row_of(4, 0), row_of(4, 1));
        }
        for (int gi = 0; gi < ngrp2; gi += 3) {
#pragma unroll
            for (int phs = 0; phs < 3; phs++) {
                if (gi + phs >= ngrp2) break;
                const int st = 2 * (gi + phs);
                cp_wait<1>();  // stages st, st + 1 landed (st + 2 may be pending)
                __syncthreads();
                const uint32_t kb0 = sbase + ((2 * phs) % 3) * STG8, kb1 = sbase + ((2 * phs + 1) % 3) * STG8;
                {  // V of both sub-blocks to FP16
#pragma unroll
                    for (int sb = 0; sb < 2; sb++) {
                        const uint32_t vb = (sb ? kb1 : kb0) + TKV * D;
#pragma unroll
                        for (int q = 0; q < VCPL; q++) {
                            const uint4 w = lds128(vb + vrd[q]);
                            uint4 h0, h1;
                            h0.x = cvt2<VA>(w.x), h0.y = cvt2<VA>(w.x >> 16), h0.z = cvt2<VA>(w.y), h0.w = cvt2<VA>(w.y >> 16);
                            h1.x = cvt2<VA>(w.z), h1.y = cvt2<VA>(w.z >> 16), h1.z = cvt2<VA>(w.w), h1.w = cvt2<VA>(w.w >> 16);
                            sts128(vwr0[q] + sb * VT64, h0);
                            sts128(vwr1[q] + sb * VT64, h1);
                        }
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
                uint32_t s0[16], s1[16];
                pin32(o16);
                wg_fence();
                wg_qk16(s0, sw64_desc(qt), sw64_desc(kb0), 0);
                wg_qk16(s0, sw64_desc(qt + 32), sw64_desc(kb0 + 32), 1);
                wg_qk16(s1, sw64_desc(qt), sw64_desc(kb1), 0);
                wg_qk16(s1, sw64_desc(qt + 32), sw64_desc(kb1 + 32), 1);
                wg_commit();
                wg_wait<0>();
                pin32(s0);
                pin32(s1);
                {  // both slots are read: gather stages st + 3, st + 4 into them (rows nxt, nxtB), then the rows of st + 5, st + 6
#pragma unroll
                    for (int sb = 0; sb < 2; sb++) {
                        const int2 rw = sb ? nxtB : nxt;
                        const uint32_t so = (sb ? kb1 : kb0) - sbase;
#pragma unroll
                        for (int h = 0; h < TKV / 32; h++) {
                            const size_t off = (size_t)(uint32_t)(h ? rw.y : rw.x) * (uint32_t)rowg;
                            const uint32_t dst = dsto + so + h * 32 * D;
                            cp16h(dst, kcp + off);
                            cp16h(dst + TKV * D, vcp + off);
                        }
                        cp_commit();
                    }
                    const int* pp = ptb + k0 + (st + 5) * TKV + gks;
#ifdef RESIDENT
                    nxt = make_int2(pp[0] & 0x1FFFF, pp[32] & 0x1FFFF);
                    nxtB = make_int2(pp[TKV] & 0x1FFFF, pp[TKV + 32] & 0x1FFFF);
#else
                    nxt = make_int2(pp[0], pp[32]);
                    nxtB = make_int2(pp[TKV], pp[TKV + 32]);
#endif
                }
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    uint32_t m2 = max_f16x2(s0[hh], s1[hh]);
#pragma unroll
                    for (int n = 1; n < TKV / 8; n++) m2 = max_f16x2(m2, max_f16x2(s0[2 * n + hh], s1[2 * n + hh]));
                    const float2 mf = unpack_f16(m2);
                    float rowmax = fmaxf(mf.x, mf.y);
                    rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 1));
                    rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 2));
                    const float mnew = fmaxf(mx[hh], rowmax * lscale);
                    const float alpha = mnew == -INFINITY ? 1.f : ex2(mx[hh] - mnew);
                    const float nm = mnew == -INFINITY ? 0.f : -mnew - 6.f;
                    const uint32_t ls2 = pack_f16(lscale, lscale), nm2 = pack_f16(nm, nm);
                    uint32_t acc2 = 0u;
#pragma unroll
                    for (int n = 0; n < TKV / 8; n++) {
                        const uint32_t h0 = ex2_f16x2(fma_f16x2(s0[2 * n + hh], ls2, nm2));
                        const uint32_t h1 = ex2_f16x2(fma_f16x2(s1[2 * n + hh], ls2, nm2));
                        s0[2 * n + hh] = h0, s1[2 * n + hh] = h1;
                        acc2 = add_f16x2(acc2, add_f16x2(h0, h1));
                    }
                    const float2 f = unpack_f16(acc2);
                    sm[hh] = sm[hh] * alpha + (f.x + f.y);
                    mx[hh] = mnew;
                    if (alpha != 1.f) {
                        const uint32_t a2 = pack_f16(alpha, alpha);
#pragma unroll
                        for (int n = 0; n < 8; n++) o16[2 * n + hh] = mul_f16x2(o16[2 * n + hh], a2);
                    }
                }
                pin32(o16);
                wg_fence();
#pragma unroll
                for (int ks = 0; ks < TKV / 16; ks++) wg_pv16(o16, &s0[4 * ks], sw128_desc(vt + ks * 2048));
#pragma unroll
                for (int ks = 0; ks < TKV / 16; ks++) wg_pv16(o16, &s1[4 * ks], sw128_desc(vt + VT64 + ks * 2048));
                wg_commit();
                wg_wait<0>();
                pin32(o16);
                pin32(s0);
                pin32(s1);
            }
        }
        st0 = 2 * ngrp2;
        if (ngrp2 > 0) {  // hand-off to the generic loop: stage st0 in slot st0 % 3; it re-issues stage st0 + 2 (same bytes, same slot)
            rc = (st0 % 3) * STG8;
            ri = ((st0 + 2) % 3) * STG8;
            nxt = make_int2(row_of(st0 + 2, 0), row_of(st0 + 2, 1));
        }
    }
    else {  // steady state: the leading run of full, interior stages (full layers, page size 1), unrolled by the ring depth so every ring offset is an immediate
        int ngrp = 0;
        if constexpr (TKV == 64 && SV == 3)  // written for 3 stages of 64 keys
        if (!a.window && a.pshift == 0) {
            const int kmax = min(k1, seq + 1);  // stages before the request's last tokens (the causal mask) and inside the chunk
            const int nfull = max(0, (kmax - k0) / TKV);
            ngrp = max(0, (nfull - SV) / SV);  // stage st + SV is still full and interior for every stage run here
        }
        for (int grp = 0; grp < ngrp; grp++) {
#pragma unroll
            for (int phs = 0; phs < SV; phs++) {
        const int st = SV * grp + phs;
        cp_wait<SV - 2>();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the K tile (cp.async) for wgmma
        __syncthreads();
        {  // gather stage st + SV - 1 (full, valid: no predicates), ring offsets are compile-time after the unroll
            const uint32_t so = ((phs + SV - 1) % SV) * STG8;
#pragma unroll
            for (int h = 0; h < TKV / 32; h++) {
                const size_t off = (size_t)(uint32_t)(h ? nxt.y : nxt.x) * (uint32_t)rowg;
                const uint32_t dst = dsto + so + h * 32 * D;
                cp16h(dst, kcp + off);
                cp16h(dst + TKV * D, vcp + off);
            }
            cp_commit();
        }
        {
            const int* pp = ptb + k0 + (st + SV) * TKV + gks;
#ifdef RESIDENT
            nxt = make_int2(pp[0] & 0x1FFFF, pp[32] & 0x1FFFF);
#else
            nxt = make_int2(pp[0], pp[32]);
#endif
        }
        const uint32_t kb = sbase + phs * STG8, vb = kb + TKV * D;
        const int pbase = k0 + st * TKV;
            uint32_t s16[TKV / 4];
            pin32(o16);
            wg_fence();
            wg_qk16(s16, sw64_desc(qt), sw64_desc(kb), 0);
            wg_qk16(s16, sw64_desc(qt + 32), sw64_desc(kb + 32), 1);
            wg_commit();
        {
#pragma unroll
            for (int q = 0; q < VCPL; q++) {
                const uint4 w = lds128(vb + vrd[q]);
                uint4 h0, h1;
                h0.x = cvt2<VA>(w.x), h0.y = cvt2<VA>(w.x >> 16), h0.z = cvt2<VA>(w.y), h0.w = cvt2<VA>(w.y >> 16);
                h1.x = cvt2<VA>(w.z), h1.y = cvt2<VA>(w.z >> 16), h1.z = cvt2<VA>(w.w), h1.w = cvt2<VA>(w.w >> 16);
                sts128(vwr0[q], h0);
                sts128(vwr1[q], h1);
            }
        }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the stage's K (cp.async) and V (st.shared) for wgmma
            __syncthreads();
            wg_wait<0>();
            pin32(s16);
            const int jlo = 2 * warp, jhi = 2 * warp + 1;
            const int lo_max = a.window ? max(0, seq + jhi - a.window + 1) : 0;
            const bool interior = true;  // steady stages: full, before the request's last tokens, no window
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                if (!interior) {
                    const int j = 2 * warp + hh;
                    const int p = seq + j;
                    const int lo_j = a.window ? max(0, p - a.window + 1) : 0;
#pragma unroll
                    for (int n = 0; n < TKV / 8; n++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int kp = pbase + 8 * n + 2 * t + e;
                            if (kp < lo_j || kp > p || kp >= k1)
                                s16[2 * n + hh] = e ? (s16[2 * n + hh] & 0x0000FFFFu) | 0xFC000000u : (s16[2 * n + hh] & 0xFFFF0000u) | 0x0000FC00u;
                        }
                }
                uint32_t m2 = s16[hh];
#pragma unroll
                for (int n = 1; n < TKV / 8; n++) m2 = max_f16x2(m2, s16[2 * n + hh]);
                const float2 mf = unpack_f16(m2);
                float rowmax = fmaxf(mf.x, mf.y);
                rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 1));
                rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 2));
                const float mnew = fmaxf(mx[hh], rowmax * lscale);  // lscale > 0
                const float alpha = mnew == -INFINITY ? 1.f : ex2(mx[hh] - mnew);
                const float nm = mnew == -INFINITY ? 0.f : -mnew - 6.f;  // P = 2^(s lscale - m - 6) <= 1/64: f16 O stays far from overflow
                float rs = 0.f;
#ifdef HEXF
                const uint32_t ls2 = pack_f16(lscale, lscale), nm2 = pack_f16(nm, nm);
                uint32_t acc2 = 0u;
#pragma unroll
                for (int n = 0; n < TKV / 8; n++) {
                    const uint32_t h = ex2_f16x2(fma_f16x2(s16[2 * n + hh], ls2, nm2));  // -inf -> 0
                    s16[2 * n + hh] = h;
                    acc2 = add_f16x2(acc2, h);
                }
                {
                    const float2 f = unpack_f16(acc2);
                    rs = f.x + f.y;
                }
#else
#pragma unroll
                for (int n = 0; n < TKV / 8; n++) {
                    const float2 v = unpack_f16(s16[2 * n + hh]);
                    const float p0 = ex2(fmaf(v.x, lscale, nm)), p1 = ex2(fmaf(v.y, lscale, nm));  // -inf -> 0
                    rs += p0 + p1;
                    s16[2 * n + hh] = pack_f16(p0, p1);
                }
#endif
                sm[hh] = sm[hh] * alpha + rs;
                mx[hh] = mnew;
                if (alpha != 1.f) {
                    const uint32_t a2 = pack_f16(alpha, alpha);
#pragma unroll
                    for (int n = 0; n < 8; n++) o16[2 * n + hh] = mul_f16x2(o16[2 * n + hh], a2);
                }
            }
            // O += P V: P = the f16 S registers in place (k-step ks: keys 16 ks.. = registers 4 ks .. 4 ks + 3), V from the FP16 tile
            pin32(o16);
            wg_fence();
#pragma unroll
            for (int ks = 0; ks < TKV / 16; ks++) wg_pv16(o16, &s16[4 * ks], sw128_desc(vt + ks * 2048));
            wg_commit();
            wg_wait<0>();
            pin32(o16);
            pin32(s16);
            }
        }
        st0 = SV * ngrp;
    }
    for (int st = st0; st < nst; st++) {
        cp_wait<SV - 2>();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the K tile (cp.async) for wgmma
        __syncthreads();
        issue(st + SV - 1, ri, nxt);
        ri = (ri + STG8 == SV * STG8) ? 0 : ri + STG8;
        nxt = make_int2(row_of(st + SV, 0), row_of(st + SV, 1));
#ifdef GONLY
        continue;  // diagnostic: the gather alone (wrong output)
#endif
        const uint32_t kb = sbase + rc, vb = kb + TKV * D;
        rc = (rc + STG8 == SV * STG8) ? 0 : rc + STG8;
        const int pbase = k0 + st * TKV;
            uint32_t s16[TKV / 4];
            pin32(o16);
            wg_fence();
            wg_qk16(s16, sw64_desc(qt), sw64_desc(kb), 0);
            wg_qk16(s16, sw64_desc(qt + 32), sw64_desc(kb + 32), 1);
            wg_commit();
        // V to FP16: warp w converts keys (TKV / 4) w.. of the stage (TKV 64: lane: key lane / 2, dims 32 (lane & 1)..; TKV 32: key lane / 4, dims 16 (lane & 3)..)
        {
            const bool kin = st * TKV + vkey < nrel;  // stale bytes past the chunk end may be FP8 NaN; their P is 0, V must be 0 too
#pragma unroll
            for (int q = 0; q < VCPL; q++) {
                const uint4 w = kin ? lds128(vb + vrd[q]) : make_uint4(0, 0, 0, 0);
                uint4 h0, h1;
                h0.x = cvt2<VA>(w.x), h0.y = cvt2<VA>(w.x >> 16), h0.z = cvt2<VA>(w.y), h0.w = cvt2<VA>(w.y >> 16);
                h1.x = cvt2<VA>(w.z), h1.y = cvt2<VA>(w.z >> 16), h1.z = cvt2<VA>(w.w), h1.w = cvt2<VA>(w.w >> 16);
                sts128(vwr0[q], h0);
                sts128(vwr1[q], h1);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the stage's K (cp.async) and V (st.shared) for wgmma
        __syncthreads();
            wg_wait<0>();
            pin32(s16);
            const int jlo = 2 * warp, jhi = 2 * warp + 1;
            const int lo_max = a.window ? max(0, seq + jhi - a.window + 1) : 0;
            const bool interior = pbase >= lo_max && pbase + TKV - 1 <= seq + jlo && pbase + TKV <= k1;
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                if (!interior) {
                    const int j = 2 * warp + hh;
                    const int p = seq + j;
                    const int lo_j = a.window ? max(0, p - a.window + 1) : 0;
#pragma unroll
                    for (int n = 0; n < TKV / 8; n++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int kp = pbase + 8 * n + 2 * t + e;
                            if (kp < lo_j || kp > p || kp >= k1)
                                s16[2 * n + hh] = e ? (s16[2 * n + hh] & 0x0000FFFFu) | 0xFC000000u : (s16[2 * n + hh] & 0xFFFF0000u) | 0x0000FC00u;
                        }
                }
                uint32_t m2 = s16[hh];
#pragma unroll
                for (int n = 1; n < TKV / 8; n++) m2 = max_f16x2(m2, s16[2 * n + hh]);
                const float2 mf = unpack_f16(m2);
                float rowmax = fmaxf(mf.x, mf.y);
                rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 1));
                rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 2));
                const float mnew = fmaxf(mx[hh], rowmax * lscale);  // lscale > 0
                const float alpha = mnew == -INFINITY ? 1.f : ex2(mx[hh] - mnew);
                const float nm = mnew == -INFINITY ? 0.f : -mnew - 6.f;  // P = 2^(s lscale - m - 6) <= 1/64: f16 O stays far from overflow
                float rs = 0.f;
#ifdef HEXF
                const uint32_t ls2 = pack_f16(lscale, lscale), nm2 = pack_f16(nm, nm);
                uint32_t acc2 = 0u;
#pragma unroll
                for (int n = 0; n < TKV / 8; n++) {
                    const uint32_t h = ex2_f16x2(fma_f16x2(s16[2 * n + hh], ls2, nm2));  // -inf -> 0
                    s16[2 * n + hh] = h;
                    acc2 = add_f16x2(acc2, h);
                }
                {
                    const float2 f = unpack_f16(acc2);
                    rs = f.x + f.y;
                }
#else
#pragma unroll
                for (int n = 0; n < TKV / 8; n++) {
                    const float2 v = unpack_f16(s16[2 * n + hh]);
                    const float p0 = ex2(fmaf(v.x, lscale, nm)), p1 = ex2(fmaf(v.y, lscale, nm));  // -inf -> 0
                    rs += p0 + p1;
                    s16[2 * n + hh] = pack_f16(p0, p1);
                }
#endif
                sm[hh] = sm[hh] * alpha + rs;
                mx[hh] = mnew;
                if (alpha != 1.f) {
                    const uint32_t a2 = pack_f16(alpha, alpha);
#pragma unroll
                    for (int n = 0; n < 8; n++) o16[2 * n + hh] = mul_f16x2(o16[2 * n + hh], a2);
                }
            }
            // O += P V: P = the f16 S registers in place (k-step ks: keys 16 ks.. = registers 4 ks .. 4 ks + 3), V from the FP16 tile
            pin32(o16);
            wg_fence();
#pragma unroll
            for (int ks = 0; ks < TKV / 16; ks++) wg_pv16(o16, &s16[4 * ks], sw128_desc(vt + ks * 2048));
            wg_commit();
            wg_wait<0>();
            pin32(o16);
            pin32(s16);
    }
    cp_wait<0>();
    // results straight from the registers: this warp's row g + 8 hh is token 2 warp + hh, head g; thread t holds columns 8 n + 2 t, + 1
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int q = (2 * warp + hh) * G + g;
        float ss = sm[hh];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (t == 0) {
            float* m = mlp(q);
            m[0] = mx[hh], m[1] = ss;
        }
        if (a.ph) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(a.po) + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * (D / 2);  // f16 partials: D halves a row
#pragma unroll
            for (int n = 0; n < 8; n++) dst[4 * n + t] = o16[2 * n + hh];
        } else {
        float* dst = op(q);
#pragma unroll
        for (int n = 0; n < 8; n++) *reinterpret_cast<float2*>(dst + 8 * n + 2 * t) = unpack_f16(o16[2 * n + hh]);
        }
    }
}

// ---- the first verify kernel (2 warpgroups a CTA, one per KV head, shared ring of 128-byte rows), kept for the loads it wins ----
// ---- partial attention over one chunk of one request: 2 warpgroups, warpgroup hk = KV head 2z + hk ----
// A warpgroup's wgmma tile has 64 query rows: row 8 j + head (token j of the block, the head's 8 query heads). L = 8 fills it;
// L = 1 uses rows 0-7 (warp 0), the other warps' rows are zero and discarded. Warp wsub of the warpgroup holds rows 16 wsub..
// (tokens 2 wsub, 2 wsub + 1). Each stage: S = Q K^T on FP8 wgmma straight from the stage's K rows (two k-steps of 32 dims), online
// softmax in registers, O += P V on FP16 wgmma with V converted into a per-head FP16 tile.
// Stage layout: key r's 128 bytes (head 0 then 1), 16-byte chunk c stored at chunk c ^ (r & 7): the wgmma 128-byte swizzle, so the
// K-major descriptor for head hk, k-step ks starts at the stage + 64 hk + 32 ks (stage bases are 1024-byte aligned).
constexpr int WARPS_W = 8;
constexpr int VT_W = TK * D * 2;  // FP16 V tile of one KV head: 64 keys x 128 bytes, same swizzle
constexpr int QT_W = 64 * 128;  // FP8 Q tile of one KV head: 64 rows x 128 bytes (dims in the first 64), same swizzle
#ifndef TKW
#define TKW 64
#endif
#ifndef SW8
#define SW8 4
#endif
#ifndef MINBW
#define MINBW 2
#endif
#ifdef WVALU
constexpr bool WVA = true;
#else
constexpr bool WVA = false;
#endif
constexpr int TKWV = TKW;  // keys a stage of the two-warpgroup verify kernel (32 or 64)
constexpr int SWV = SW8;   // its ring stages
constexpr int STAGEW = 2 * TKWV * ROWB;
constexpr int VTW = TKWV * D * 2;  // FP16 V tile of one KV head
constexpr int PART8W_SMEM = SWV * STAGEW + HKV * (VTW + QT_W) + 1024;  // + 1024 to align the ring

__global__ void __launch_bounds__(WARPS_W * 32, MINBW) attn_part8w(Args a) {
    constexpr int L = 8;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    __shared__ int rows[MAXCH];
    const int b = blockIdx.y, c = blockIdx.x, z = blockIdx.z;  // z: this CTA's KV heads 2z, 2z + 1
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int hk = warp >> 2, wsub = warp & 3;
    const int nq = a.hq, rowg = a.hkv * D;  // query heads; bytes of one token's cache row
    const int seq = a.seq_lens[b];
    const int hi = seq + L;
    const int lo = a.window ? max(0, seq - a.window + 1) : 0;
    // chunks counted back from the request's end: chunk 0 holds every new token (chunk >= L), so the CTA that writes them to the
    // cache is the only one that reads them
    const int k1 = hi - c * a.chunk, k0 = max(lo, k1 - a.chunk);
    const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t sbase = (sraw + 1023u) & ~1023u;
    uint8_t* smem = smem_raw + (sbase - sraw);
    const uint32_t vt = sbase + SWV * STAGEW + hk * VTW;
    const uint32_t qt = sbase + SWV * STAGEW + HKV * VTW + hk * QT_W;
    const float ksc = *a.k_scale, vsc = *a.v_scale;
    const int qw = (2 * a.hq + 2 * a.hkv) * D;
    const __nv_bfloat16* qkv_b = a.qkv + (size_t)b * L * qw;
    // local query row q = j * HQ + head (head < 16 in this CTA) is global row j * nq + 16 z + head; its max and sum at
    // pml[(b L nq + row) nchunk + c], its output at po[...] * D
    auto gq = [&](int q) { return (q / HQ) * nq + HQ * z + q % HQ; };
    auto mlp = [&](int q) { return a.pml + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * 2; };
    auto op = [&](int q) { return a.po + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * D; };

    asm volatile("griddepcontrol.launch_dependents;");  // attn_comb may launch now; it waits for this grid to finish
    if (k1 <= lo) {
        for (int i = tid; i < L * HQ; i += blockDim.x) mlp(i)[0] = -INFINITY, mlp(i)[1] = 0.f;
        return;
    }
#ifdef NONEW
    if (false) {
#else
    const float rks = 1.f / ksc, rvs = 1.f / vsc;
    if (k1 == hi) {  // the chunk ending the request writes the step's new keys and values first
#endif
        for (int i = warp; i < L * HKV; i += WARPS_W) {
            const int j = i / HKV, h = 2 * z + i % HKV;  // global KV head
            const __nv_bfloat16* kin = qkv_b + (size_t)j * qw + (a.hq + h) * D;
            const __nv_bfloat16* vin = qkv_b + (size_t)j * qw + (a.hq + a.hkv + h) * D;
            float x0 = __bfloat162float(kin[2 * lane]), x1 = __bfloat162float(kin[2 * lane + 1]);
            float ss = x0 * x0 + x1 * x1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float r = rsqrtf(ss / D + EPS);
            x0 *= r, x1 *= r;
            if (a.window) rope2(x0, x1, lane, seq + j, a.theta);
            const int64_t row = a.cache_loc[b * L + j];
            uint8_t* kd = a.kc + (size_t)row * rowg + h * D;
            uint8_t* vd = a.vc + (size_t)row * rowg + h * D;
            kd[2 * lane] = f32_e4m3(x0 * rks), kd[2 * lane + 1] = f32_e4m3(x1 * rks);
            vd[2 * lane] = f32_e4m3(__bfloat162float(vin[2 * lane]) * rvs);
            vd[2 * lane + 1] = f32_e4m3(__bfloat162float(vin[2 * lane + 1]) * rvs);
        }
        // no fence: __syncthreads orders this CTA's global writes for its own cp.async reads
    }
    for (int i = tid; i < k1 - k0; i += blockDim.x) {
        const int p = k0 + i;
        rows[i] = (a.page_table[(size_t)b * a.max_pages + (p >> a.pshift)] << a.pshift) + (p & ((1 << a.pshift) - 1));
    }
    __syncthreads();
    // gather: 8 consecutive threads copy one key's 128 bytes (one request per row), thread i keys i / 8 and i / 8 + 32, K and V
    const int gc = tid & 7, gks = tid >> 3;
    const int nst = (k1 - k0 + TKWV - 1) / TKWV;
    auto issue = [&](int st) {
        if (st < nst) {
#pragma unroll
            for (int h = 0; h < TKWV / 32; h++) {
                const int key = gks + 32 * h, i = st * TKWV + key;
                if (k0 + i < k1) {
                    const size_t r = (size_t)rows[i] * rowg + 2 * z * D + gc * 16;
                    const uint32_t dst = sbase + (st % SWV) * STAGEW + key * ROWB + ((gc ^ (key & 7)) * 16);
                    cp16(dst, a.kc + r);
                    cp16(dst + TKWV * ROWB, a.vc + r);
                }
            }
        }
        cp_commit();
    };

#pragma unroll
    for (int st = 0; st < SWV - 1; st++) issue(st);  // in flight while the queries are prepared

    // queries as FP8 A fragments: this warp's rows g and g + 8 of the tile = (token 2 wsub + hh, head g); dims 4t.. and 16 + 4t.. of
    // each 32-dim k-step
    uint32_t qa[2][4];
    float inv8[8];  // RoPE frequencies of this thread's dim pairs: pair s4 * 8 + 2 t + e / 2
    if (a.window) {
        const float l2t = __log2f(a.theta);
#pragma unroll
        for (int i = 0; i < 8; i++) inv8[i] = exp2f(-(float)(2 * ((i >> 1) * 8 + 2 * t + (i & 1))) / D * l2t);
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int j = L == 1 ? 0 : 2 * wsub + hh, head = G * (2 * z + hk) + g;
        const bool live = L == 8 || (wsub == 0 && hh == 0);
        const __nv_bfloat16* qin = qkv_b + (size_t)j * qw + head * D;
        float v[16];
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) {
            uint2 w = make_uint2(0, 0);
            if (live) w = *reinterpret_cast<const uint2*>(qin + s4 * 16 + 4 * t);
            v[s4 * 4 + 0] = __uint_as_float(w.x << 16), v[s4 * 4 + 1] = __uint_as_float(w.x & 0xffff0000u);
            v[s4 * 4 + 2] = __uint_as_float(w.y << 16), v[s4 * 4 + 3] = __uint_as_float(w.y & 0xffff0000u);
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) ss += v[e] * v[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rr = rsqrtf(ss / D + EPS);
#pragma unroll
        for (int e = 0; e < 16; e++) v[e] *= rr;
        if (a.window)
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++)
#pragma unroll
                for (int e = 0; e < 4; e += 2) rope2f(v[s4 * 4 + e], v[s4 * 4 + e + 1], inv8[s4 * 2 + e / 2], seq + j);
#pragma unroll
        for (int st = 0; st < 2; st++) {
            uint32_t l4 = 0, h4 = 0;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                l4 |= (uint32_t)f32_e4m3(v[st * 8 + e]) << (8 * e);
                h4 |= (uint32_t)f32_e4m3(v[st * 8 + 4 + e]) << (8 * e);
            }
            qa[st][hh] = l4, qa[st][2 + hh] = h4;
        }
    }
    // Q tile to shared memory: row r = 16 wsub + g (+ 8), 16-byte chunk c holds dims 16 c.. (this thread's 4 at + 4 t), swizzled
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int r = 16 * wsub + g + 8 * hh;
#pragma unroll
        for (int cc = 0; cc < 4; cc++) sts32(qt + r * 128 + ((cc ^ (r & 7)) * 16) + 4 * t, (cc & 1) ? qa[cc >> 1][2 + hh] : qa[cc >> 1][hh]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // visible to wgmma after the loop's first barrier
    const float lscale = ksc * a.qk_scale * a.sm_scale * 1.44269504f;

    // accumulators in the wgmma layout: element 4 n + 2 hh + e is row g + 8 hh, column 8 n + 2 t + e
    float mx[2] = {-INFINITY, -INFINITY}, sm[2] = {0.f, 0.f}, o[32];
#pragma unroll
    for (int i = 0; i < 32; i++) o[i] = 0.f;

    for (int st = 0; st < nst; st++) {
        cp_wait<SWV - 2>();
        __syncthreads();
        issue(st + SWV - 1);
#ifdef GONLY
        continue;  // diagnostic: the gather alone (wrong output)
#endif
        const uint32_t kb = sbase + (st % SWV) * STAGEW, vb = kb + TKWV * ROWB;
        const int pbase = k0 + st * TKWV;
        // V to FP16: the warpgroup converts its head's TKWV keys (warp wsub: TKWV / 4 keys; 64: lane: key lane / 2, dims 32 (lane & 1)..; 32: key lane / 4, dims 16 (lane & 3)..)
        {
            constexpr int KPW = TKWV / 4, LPK = 32 / KPW, CPL = 4 / LPK;
            const int key = KPW * wsub + lane / LPK, part = lane % LPK;
            const bool kin = pbase + key < k1;  // stale bytes past the chunk end may be FP8 NaN; their P is 0, V must be 0 too
#pragma unroll
            for (int q = 0; q < CPL; q++) {
                const int cc = CPL * part + q;  // 16-dim chunk of the head
                const uint4 w = kin ? lds128(vb + key * ROWB + (((hk * 4 + cc) ^ (key & 7)) * 16)) : make_uint4(0, 0, 0, 0);
                uint4 h0, h1;
                h0.x = cvt2<WVA>(w.x), h0.y = cvt2<WVA>(w.x >> 16), h0.z = cvt2<WVA>(w.y), h0.w = cvt2<WVA>(w.y >> 16);
                h1.x = cvt2<WVA>(w.z), h1.y = cvt2<WVA>(w.z >> 16), h1.z = cvt2<WVA>(w.w), h1.w = cvt2<WVA>(w.w >> 16);
                sts128(vt + key * 128 + (((2 * cc) ^ (key & 7)) * 16), h0);
                sts128(vt + key * 128 + (((2 * cc + 1) ^ (key & 7)) * 16), h1);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the stage's K (cp.async) and V (st.shared) for wgmma
        __syncthreads();
        // S = Q K^T over the stage's 64 keys
        float s[TKWV / 2];
        pin(o);
        wg_fence();
        wg_qk(s, sw128_desc(qt), sw128_desc(kb + hk * 64), 0);
        wg_qk(s, sw128_desc(qt + 32), sw128_desc(kb + hk * 64 + 32), 1);
        wg_commit();
        wg_wait<0>();
        pin(s);
        // keys pbase .. pbase + 63 against rows: token j sees [lo_j, seq + j]; a stage inside every row's range needs no mask
        const int jlo = L == 1 ? 0 : 2 * wsub, jhi = L == 1 ? 0 : 2 * wsub + 1;
        const int lo_max = a.window ? max(0, seq + jhi - a.window + 1) : 0;
        const bool interior = pbase >= lo_max && pbase + TKWV - 1 <= seq + jlo && pbase + TKWV <= k1;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            float rowmax = -INFINITY;
            if (interior) {
#pragma unroll
                for (int n = 0; n < TKWV / 8; n++) rowmax = fmaxf(rowmax, fmaxf(s[4 * n + 2 * hh], s[4 * n + 2 * hh + 1]));
            } else {
                const int j = L == 1 ? 0 : 2 * wsub + hh;
                const int p = seq + j;
                const int lo_j = a.window ? max(0, p - a.window + 1) : 0;
#pragma unroll
                for (int n = 0; n < TKWV / 8; n++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int kp = pbase + 8 * n + 2 * t + e;
                        if (kp < lo_j || kp > p || kp >= k1) s[4 * n + 2 * hh + e] = -INFINITY;
                        rowmax = fmaxf(rowmax, s[4 * n + 2 * hh + e]);
                    }
            }
            rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 1));
            rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 2));
            const float mnew = fmaxf(mx[hh], rowmax * lscale);  // lscale > 0
            const float alpha = mnew == -INFINITY ? 1.f : ex2(mx[hh] - mnew);
            const float nm = mnew == -INFINITY ? 0.f : -mnew;
            float rs = 0.f;
#pragma unroll
            for (int n = 0; n < TKWV / 8; n++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float pv = ex2(fmaf(s[4 * n + 2 * hh + e], lscale, nm));  // -inf -> 0
                    s[4 * n + 2 * hh + e] = pv;
                    rs += pv;
                }
            sm[hh] = sm[hh] * alpha + rs;
            mx[hh] = mnew;
            if (alpha != 1.f)
#pragma unroll
                for (int n = 0; n < 8; n++) o[4 * n + 2 * hh] *= alpha, o[4 * n + 2 * hh + 1] *= alpha;
        }
        // O += P V: P as FP16 A fragments (k-step ks: keys 16 ks..), V from the FP16 tile (k-step ks at + 2048 bytes)
        uint32_t pa[TKWV / 16][4];
#pragma unroll
        for (int ks = 0; ks < TKWV / 16; ks++) {
            pa[ks][0] = pack_f16(s[8 * ks + 0], s[8 * ks + 1]);
            pa[ks][1] = pack_f16(s[8 * ks + 2], s[8 * ks + 3]);
            pa[ks][2] = pack_f16(s[8 * ks + 4], s[8 * ks + 5]);
            pa[ks][3] = pack_f16(s[8 * ks + 6], s[8 * ks + 7]);
        }
        pin(o);
        wg_fence();
#pragma unroll
        for (int ks = 0; ks < TKWV / 16; ks++) wg_pv(o, pa[ks], sw128_desc(vt + ks * 2048));
        wg_commit();
        wg_wait<0>();
        pin(o);
#pragma unroll
        for (int ks = 0; ks < TKWV / 16; ks++) asm volatile("" ::"r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]));
    }
    cp_wait<0>();
    // results straight from the registers: this warp's row g + 8 hh is token 2 wsub + hh (L = 8; token 0 of warp 0 for L = 1),
    // head g of KV head hk; thread t holds columns 8 n + 2 t, + 1
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        if (L == 1 && (wsub != 0 || hh != 0)) continue;
        const int j = L == 1 ? 0 : 2 * wsub + hh;
        const int q = j * HQ + G * hk + g;
        float ss = sm[hh];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (t == 0) {
            float* m = mlp(q);
            m[0] = mx[hh], m[1] = ss;
        }
        float* dst = op(q);
#pragma unroll
        for (int n = 0; n < 8; n++) *reinterpret_cast<float2*>(dst + 8 * n + 2 * t) = make_float2(o[4 * n + 2 * hh], o[4 * n + 2 * hh + 1]);
    }
}

// ---- the mma.sync kernel, used for L = 1: 8 warps, w & 1 the KV head, each warp 16 keys of every stage; a 3-stage ring so three
// CTAs fit an SM (measured 2026-10-23: 3 x 3 stages beats 2 x 4 on every decode shape) ----
constexpr int WARPS_D = 8;  // warps of the decode kernel
// SD: stages of the decode kernel's ring, MB: CTAs an SM
// L = 1: query rows are the head's 8 query heads (one 16-row tile, rows 8-15 unused); warp w >> 1 takes keys 16 (w >> 1).. of every
// stage. L = 8: rows are (token, head); warp w >> 1 = m takes the 16-row tile of tokens 2m, 2m + 1, all 64 keys of every stage.
// Stage layout: key r's 128 bytes (head 0 then 1), 16-byte chunk c stored at chunk c ^ (r & 7), so fragment loads are conflict-free.
template <int L, int SD>
constexpr int part_smem_mma() { return SD * STAGE + (L == 1 ? WARPS_D * 16 * D * 2 : HKV * TK * D * 2); }

template <int L, int SD, int MB>
__global__ void __launch_bounds__(WARPS_D * 32, MB) attn_part_mma(Args a) {
    constexpr int KW = L == 1 ? 16 : TK;  // keys a warp takes per stage
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int rows[MAXCH];
    const int b = blockIdx.y, c = blockIdx.x, z = blockIdx.z;  // z: this CTA's KV heads 2z, 2z + 1
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int hk = warp & 1, wsub = warp >> 1;
    const int nq = a.hq, rowg = a.hkv * D;  // query heads; bytes of one token's cache row
    // the chunk holding the new tokens (chunk 0) loads their key/value inputs first: they do not depend on seq_lens
    constexpr int NI = (L * HKV + WARPS_D - 1) / WARPS_D;
    float2 pk[NI], pvv[NI];
    int64_t ploc[NI];
    if (c == 0) {
        const __nv_bfloat16* qb = a.qkv + (size_t)b * L * ((2 * a.hq + 2 * a.hkv) * D);
#pragma unroll
        for (int q = 0; q < NI; q++) {
            const int i = warp + q * WARPS_D;
            if (i < L * HKV) {
                const int j = i / HKV, h = 2 * z + i % HKV;
                const __nv_bfloat16* kin = qb + (size_t)j * ((2 * a.hq + 2 * a.hkv) * D) + (a.hq + h) * D;
                const __nv_bfloat16* vin = kin + a.hkv * D;
                pk[q] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kin + 2 * lane));
                pvv[q] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vin + 2 * lane));
                ploc[q] = a.cache_loc[b * L + j];
            }
        }
    }
    // the query rows (inputs) are loaded before the seq_lens wait too
    uint2 qraw[2][4];
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int r = g + 8 * hh;
        const int j = L == 1 ? 0 : 2 * wsub + (r >> 3), head = G * (2 * z + hk) + (r & 7);
        const bool live = L == 1 ? r < 8 : true;
        const __nv_bfloat16* qin = a.qkv + ((size_t)b * L + j) * ((2 * a.hq + 2 * a.hkv) * D) + head * D;
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) {
            qraw[hh][s4] = make_uint2(0, 0);
            if (live) qraw[hh][s4] = *reinterpret_cast<const uint2*>(qin + s4 * 16 + 4 * t);
        }
    }
    const int seq = a.seq_lens[b];
    const int hi = seq + L;
    const int lo = a.window ? max(0, seq - a.window + 1) : 0;
    // chunks counted back from the request's end: chunk 0 holds every new token (chunk >= L), so the CTA that writes them to the
    // cache is the only one that reads them
    const int k1 = hi - c * a.chunk, k0 = max(lo, k1 - a.chunk);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    // FP16 V: L = 1, this warp's 16 keys [16][64]; L = 8, this head's 64 keys [64][64]; 128-byte rows, chunks swizzled by row & 7
    const uint32_t vt = sbase + SD * STAGE + (L == 1 ? warp * 16 * D * 2 : hk * TK * D * 2);
    const float ksc = *a.k_scale, vsc = *a.v_scale;
    const int qw = (2 * a.hq + 2 * a.hkv) * D;
    const __nv_bfloat16* qkv_b = a.qkv + (size_t)b * L * qw;
    // local query row q = j * HQ + head (head < 16 in this CTA) is global row j * nq + 16 z + head; its max and sum at
    // pml[(b L nq + row) nchunk + c], its output at po[...] * D
    auto gq = [&](int q) { return (q / HQ) * nq + HQ * z + q % HQ; };
    auto mlp = [&](int q) { return a.pml + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * 2; };
    auto op = [&](int q) { return a.po + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * D; };

    asm volatile("griddepcontrol.launch_dependents;");  // attn_comb may launch now; it waits for this grid to finish
    if (k1 <= lo) {
        for (int i = tid; i < L * HQ; i += blockDim.x) mlp(i)[0] = -INFINITY, mlp(i)[1] = 0.f;
        return;
    }
#ifdef NONEW
    if (false) {
#else
    const float rks = 1.f / ksc, rvs = 1.f / vsc;
    if (k1 == hi) {  // the chunk ending the request writes the step's new keys and values first
#endif
#pragma unroll
        for (int q = 0; q < NI; q++) {
            const int i = warp + q * WARPS_D;
            if (i >= L * HKV) continue;
            const int j = i / HKV, h = 2 * z + i % HKV;  // global KV head
            float x0 = pk[q].x, x1 = pk[q].y;
            float ss = x0 * x0 + x1 * x1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float r = rsqrtf(ss / D + EPS);
            x0 *= r, x1 *= r;
            if (a.window) rope2(x0, x1, lane, seq + j, a.theta);
            const int64_t row = ploc[q];
            uint8_t* kd = a.kc + (size_t)row * rowg + h * D;
            uint8_t* vd = a.vc + (size_t)row * rowg + h * D;
            kd[2 * lane] = f32_e4m3(x0 * rks), kd[2 * lane + 1] = f32_e4m3(x1 * rks);
            vd[2 * lane] = f32_e4m3(pvv[q].x * rvs);
            vd[2 * lane + 1] = f32_e4m3(pvv[q].y * rvs);
        }
        // no fence: __syncthreads orders this CTA's global writes for its own cp.async reads
    }
    for (int i = tid; i < k1 - k0; i += blockDim.x) {
        const int p = k0 + i;
        rows[i] = (a.page_table[(size_t)b * a.max_pages + (p >> a.pshift)] << a.pshift) + (p & ((1 << a.pshift) - 1));
    }
    __syncthreads();
    // gather: 8 consecutive threads copy one key's 128 bytes (one request per row), thread i keys i / 8 and i / 8 + 32, K and V
    const int gc = tid & 7, gks = tid >> 3;
    const int nst = (k1 - k0 + TK - 1) / TK;
    auto issue = [&](int st) {
        if (st < nst) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                // L = 1: warp (hk, wsub) copies keys 16 wsub + 8 hk + 4 h + lane / 8 = half of the 16 keys its pair consumes (pair rings)
                const int key = L == 1 ? 16 * wsub + 8 * hk + 4 * h + (lane >> 3) : gks + 32 * h, i = st * TK + key;
                if (k0 + i < k1) {
                    const size_t r = (size_t)rows[i] * rowg + 2 * z * D + gc * 16;
                    const uint32_t dst = sbase + (st % SD) * STAGE + key * ROWB + ((gc ^ (key & 7)) * 16);
                    cp16(dst, a.kc + r);
                    cp16(dst + TK * ROWB, a.vc + r);
                }
            }
        }
        cp_commit();
    };

#pragma unroll
    for (int st = 0; st < SD - 1; st++) issue(st);  // in flight while the queries are prepared

    // queries as FP8 A fragments (rows g, g + 8; dims 4t.. and 16 + 4t.. of each 32-dim step)
    uint32_t qa[2][4];
    uint32_t qa16[4][2];  // L = 1: Q as f16 pairs, chunk c dims 4 t, 4 t + 1 | 4 t + 2, 4 t + 3 (rows 8-15 are zero)
    float inv8[8];  // RoPE frequencies of this thread's dim pairs: pair s4 * 8 + 2 t + e / 2
    if (a.window) {
        const float l2t = __log2f(a.theta);
#pragma unroll
        for (int i = 0; i < 8; i++) inv8[i] = exp2f(-(float)(2 * ((i >> 1) * 8 + 2 * t + (i & 1))) / D * l2t);
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int r = g + 8 * hh;
        const int j = L == 1 ? 0 : 2 * wsub + (r >> 3), head = G * (2 * z + hk) + (r & 7);
        const bool live = L == 1 ? r < 8 : true;
        const __nv_bfloat16* qin = qkv_b + (size_t)j * qw + head * D;
        float v[16];
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) {
            const uint2 w = qraw[hh][s4];
            v[s4 * 4 + 0] = __uint_as_float(w.x << 16), v[s4 * 4 + 1] = __uint_as_float(w.x & 0xffff0000u);
            v[s4 * 4 + 2] = __uint_as_float(w.y << 16), v[s4 * 4 + 3] = __uint_as_float(w.y & 0xffff0000u);
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) ss += v[e] * v[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rr = rsqrtf(ss / D + EPS);
#pragma unroll
        for (int e = 0; e < 16; e++) v[e] *= rr;
        if (a.window)
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++)
#pragma unroll
                for (int e = 0; e < 4; e += 2) rope2f(v[s4 * 4 + e], v[s4 * 4 + e + 1], inv8[s4 * 2 + e / 2], seq + j);
        if (hh == 0)
#pragma unroll
            for (int c = 0; c < 4; c++) qa16[c][0] = pack_f16(v[4 * c], v[4 * c + 1]), qa16[c][1] = pack_f16(v[4 * c + 2], v[4 * c + 3]);
#pragma unroll
        for (int st = 0; st < 2; st++) {
            uint32_t l4 = 0, h4 = 0;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                l4 |= (uint32_t)f32_e4m3(v[st * 8 + e]) << (8 * e);
                h4 |= (uint32_t)f32_e4m3(v[st * 8 + 4 + e]) << (8 * e);
            }
            qa[st][hh] = l4, qa[st][2 + hh] = h4;
        }
    }
    const float lscale = ksc * a.qk_scale * a.sm_scale * 1.44269504f;

    float mx[2] = {-INFINITY, -INFINITY}, sm[2] = {0.f, 0.f}, o[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    const int kofs = L == 1 ? 16 * wsub : 0;  // first key of the stage this warp takes

    for (int st = 0; st < nst; st++) {
        cp_wait<SD - 2>();
        if (L == 1) asm volatile("bar.sync %0, 64;" ::"r"(1 + wsub) : "memory");  // the pair's two warps: their keys landed, last stage consumed
        else __syncthreads();
        issue(st + SD - 1);
        const uint32_t kb = sbase + (st % SD) * STAGE, vb = kb + TK * ROWB;
        const int pbase = k0 + st * TK + kofs;
        // V to FP16: L = 1, this warp's 16 keys (lane: key lane / 2, dims 32 (lane & 1)..); L = 8, the head's 64 keys shared by its
        // four warps (warp m: keys 16 m.., same split), then a barrier
        {
            const int key = (L == 1 ? kofs : 16 * wsub) + (lane >> 1), half = lane & 1;
            const bool kin = k0 + st * TK + key < k1;  // stale bytes past the chunk end may be FP8 NaN; their P is 0, V must be 0 too
            const int vr = L == 1 ? (lane >> 1) : key;  // row in the FP16 tile
#pragma unroll
            for (int q = 0; q < 2; q++) {
                const int cc = 2 * half + q;  // 16-dim chunk of the head
                const uint4 w = kin ? lds128(vb + key * ROWB + (((hk * 4 + cc) ^ (key & 7)) * 16)) : make_uint4(0, 0, 0, 0);
                uint4 h0, h1;
                h0.x = e4m3x2_f16x2(w.x), h0.y = e4m3x2_f16x2(w.x >> 16), h0.z = e4m3x2_f16x2(w.y), h0.w = e4m3x2_f16x2(w.y >> 16);
                h1.x = e4m3x2_f16x2(w.z), h1.y = e4m3x2_f16x2(w.z >> 16), h1.z = e4m3x2_f16x2(w.w), h1.w = e4m3x2_f16x2(w.w >> 16);
                sts128(vt + vr * 128 + (((2 * cc) ^ (vr & 7)) * 16), h0);
                sts128(vt + vr * 128 + (((2 * cc + 1) ^ (vr & 7)) * 16), h1);
            }
        }
        if (L == 1) __syncwarp();
        else __syncthreads();
        // S = Q K^T over this warp's keys: n-tile n covers keys kofs + 8n ..
        constexpr int NN = KW / 8;
        float s[NN][4];
#pragma unroll
        for (int n = 0; n < NN; n++) {
            uint32_t bk[4];
            if (L == 1) {  // one ldmatrix.x4: matrix j = chunk hk * 4 + j of keys kofs + 8 n .. (lane 8 j + r addresses key r's chunk)
                const int lrow = kofs + 8 * n + (lane & 7);
                ldsm_x4(bk, kb + lrow * ROWB + (((hk * 4 + (lane >> 3)) ^ (lrow & 7)) * 16));
            } else {
                const int row = kofs + 8 * n + g;
                const uint32_t kr = kb + row * ROWB + 4 * t;
                const int sw = row & 7;
                bk[0] = lds32(kr + (((hk * 4 + 0) ^ sw) * 16)), bk[1] = lds32(kr + (((hk * 4 + 1) ^ sw) * 16));
                bk[2] = lds32(kr + (((hk * 4 + 2) ^ sw) * 16)), bk[3] = lds32(kr + (((hk * 4 + 3) ^ sw) * 16));
            }
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
            if (L == 1) {  // f16 mma per 16-dim chunk: B = this key's e4m3 dims 4 t.. unpacked to f16 (what the e4m3 mma.sync emulation did)
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const uint32_t af[4] = {qa16[c][0], 0u, qa16[c][1], 0u};
                    mma_f16(s[n], af, e4m3x2_f16x2(bk[c]), e4m3x2_f16x2(bk[c] >> 16));
                }
            } else {
                mma_fp8(s[n], qa[0], bk[0], bk[1]);
                mma_fp8(s[n], qa[1], bk[2], bk[3]);
            }
        }
        // keys pbase .. pbase + KW - 1 against rows: token j sees [lo_j, seq + j]; a stage inside every row's range needs no mask
        const int jlo = L == 1 ? 0 : 2 * wsub, jhi = L == 1 ? 0 : 2 * wsub + 1;
        const int lo_max = a.window ? max(0, seq + jhi - a.window + 1) : 0;
        const bool interior = pbase >= lo_max && pbase + KW - 1 <= seq + jlo && pbase + KW <= k1;
        constexpr int HH = L == 1 ? 1 : 2;  // decode: rows 8-15 are padding
#pragma unroll
        for (int hh = 0; hh < HH; hh++) {
            float rowmax = -INFINITY;
            if (interior) {
#pragma unroll
                for (int n = 0; n < NN; n++) rowmax = fmaxf(rowmax, fmaxf(s[n][2 * hh], s[n][2 * hh + 1]));
            } else {
                const int r = g + 8 * hh;
                const int j = L == 1 ? 0 : 2 * wsub + (r >> 3);
                const int p = seq + j;
                const int lo_j = a.window ? max(0, p - a.window + 1) : 0;
#pragma unroll
                for (int n = 0; n < NN; n++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int kp = pbase + 8 * n + 2 * t + e;
                        if (kp < lo_j || kp > p || kp >= k1) s[n][2 * hh + e] = -INFINITY;
                        rowmax = fmaxf(rowmax, s[n][2 * hh + e]);
                    }
            }
            rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 1));
            rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 2));
            const float mnew = fmaxf(mx[hh], rowmax * lscale);  // lscale > 0
            const float alpha = mnew == -INFINITY ? 1.f : ex2(mx[hh] - mnew);
            const float nm = mnew == -INFINITY ? 0.f : -mnew;
            float rs = 0.f;
#pragma unroll
            for (int n = 0; n < NN; n++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float pv = ex2(fmaf(s[n][2 * hh + e], lscale, nm));  // -inf -> 0
                    s[n][2 * hh + e] = pv;
                    rs += pv;
                }
            sm[hh] = sm[hh] * alpha + rs;
            mx[hh] = mnew;
            if (alpha != 1.f)
#pragma unroll
                for (int n = 0; n < 8; n++) o[n][2 * hh] *= alpha, o[n][2 * hh + 1] *= alpha;
        }
        if (L == 1)
#pragma unroll
            for (int n = 0; n < NN; n++) s[n][2] = s[n][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < KW / 16; ks++) {
            uint32_t pa[4];
            pa[0] = pack_f16(s[2 * ks][0], s[2 * ks][1]);
            pa[1] = pack_f16(s[2 * ks][2], s[2 * ks][3]);
            pa[2] = pack_f16(s[2 * ks + 1][0], s[2 * ks + 1][1]);
            pa[3] = pack_f16(s[2 * ks + 1][2], s[2 * ks + 1][3]);
#pragma unroll
            for (int n2 = 0; n2 < 4; n2++) {
                const int mi = lane >> 3, rr = lane & 7;
                const int vr = (L == 1 ? 0 : kofs) + 16 * ks + (mi & 1) * 8 + rr;
                const int ch = 2 * n2 + (mi >> 1);
                uint32_t bv[4];
                ldsm_x4_t(bv, vt + vr * 128 + ((ch ^ (vr & 7)) * 16));
                mma_f16(o[2 * n2], pa, bv[0], bv[1]);
                mma_f16(o[2 * n2 + 1], pa, bv[2], bv[3]);
            }
        }
        if (L == 1) __syncwarp();
    }
    cp_wait<0>();
    __syncthreads();  // the ring is free: reuse it for the per-warp results
    if (L == 1) {  // decode: only the 8 live rows a warp; red[row = 8 hk + g][wsub][68] = max, sum, pad, pad, 64 dims (16-byte aligned data,
                   // float2 stores, float4 loads: the scalar 66-float layout cost 0.6-1.0 us a CTA, measured by ablation 2026-10-23 23:03)
        float* red = reinterpret_cast<float*>(smem);
        float ss = sm[0];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        float* rw = red + ((hk * 8 + g) * 4 + wsub) * 68;
        if (t == 0) rw[0] = mx[0], rw[1] = ss;
#pragma unroll
        for (int n = 0; n < 8; n++) *reinterpret_cast<float2*>(rw + 4 + 8 * n + 2 * t) = make_float2(o[n][0], o[n][1]);
        __syncthreads();
        // merge the row's four warps: half-warp hw of warp w takes local row 2 w + hw (= 8 h + hr), lane l of the half dims 4 l..
        const int row = 2 * warp + (lane >> 4), hl = lane & 15;
        const float* r0 = red + row * 4 * 68;
        const float* r1 = r0 + 68;
        const float* r2 = r0 + 136;
        const float* r3 = r0 + 204;
        const float m0 = r0[0], m1 = r1[0], m2 = r2[0], m3 = r3[0];
        const float mm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        const float w0 = m0 == -INFINITY ? 0.f : exp2f(m0 - mm), w1 = m1 == -INFINITY ? 0.f : exp2f(m1 - mm);
        const float w2 = m2 == -INFINITY ? 0.f : exp2f(m2 - mm), w3 = m3 == -INFINITY ? 0.f : exp2f(m3 - mm);
        if (hl == 0) {
            float* m = mlp(row);
            m[0] = mm, m[1] = w0 * r0[1] + w1 * r1[1] + w2 * r2[1] + w3 * r3[1];
        }
        const float4 v0 = *reinterpret_cast<const float4*>(r0 + 4 + 4 * hl), v1 = *reinterpret_cast<const float4*>(r1 + 4 + 4 * hl);
        const float4 v2 = *reinterpret_cast<const float4*>(r2 + 4 + 4 * hl), v3 = *reinterpret_cast<const float4*>(r3 + 4 + 4 * hl);
        float4 acc;
        acc.x = w0 * v0.x + w1 * v1.x + w2 * v2.x + w3 * v3.x;
        acc.y = w0 * v0.y + w1 * v1.y + w2 * v2.y + w3 * v3.y;
        acc.z = w0 * v0.z + w1 * v1.z + w2 * v2.z + w3 * v3.z;
        acc.w = w0 * v0.w + w1 * v1.w + w2 * v2.w + w3 * v3.w;
        *reinterpret_cast<float4*>(op(row) + 4 * hl) = acc;
        return;
    }
    float* red = reinterpret_cast<float*>(smem);  // [WARPS_D][16][2 + D]
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        float ss = sm[hh];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        float* rw = red + (warp * 16 + g + 8 * hh) * (2 + D);
        if (t == 0) rw[0] = mx[hh], rw[1] = ss;
#pragma unroll
        for (int n = 0; n < 8; n++) rw[2 + 8 * n + 2 * t] = o[n][2 * hh], rw[2 + 8 * n + 2 * t + 1] = o[n][2 * hh + 1];
    }
    __syncthreads();
    // merge the head's four warps (h, h + 2, h + 4, h + 6) per row: half-warp hw of warp w takes row (2 w + hw) of the 16 (head
    // hr = row & 7 of KV head h = row >> 3), lane l of the half writes dims 4 l.. as one 16-byte store
    {
        const int row = 2 * warp + (lane >> 4), hl = lane & 15;
        const int h = row >> 3, hr = row & 7;
        const float* rw0 = red + ((h + 0) * 16 + hr) * (2 + D);
        const float* rw1 = red + ((h + 2) * 16 + hr) * (2 + D);
        const float* rw2 = red + ((h + 4) * 16 + hr) * (2 + D);
        const float* rw3 = red + ((h + 6) * 16 + hr) * (2 + D);
        const float m0 = rw0[0], m1 = rw1[0], m2 = rw2[0], m3 = rw3[0];
        const float mm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        const float w0 = m0 == -INFINITY ? 0.f : exp2f(m0 - mm), w1 = m1 == -INFINITY ? 0.f : exp2f(m1 - mm);
        const float w2 = m2 == -INFINITY ? 0.f : exp2f(m2 - mm), w3 = m3 == -INFINITY ? 0.f : exp2f(m3 - mm);
        const int q = G * h + hr;  // L = 1: local row = head
        if (hl == 0) {
            float* m = mlp(q);
            m[0] = mm, m[1] = w0 * rw0[1] + w1 * rw1[1] + w2 * rw2[1] + w3 * rw3[1];
        }
        float4 acc;
        acc.x = w0 * rw0[2 + 4 * hl] + w1 * rw1[2 + 4 * hl] + w2 * rw2[2 + 4 * hl] + w3 * rw3[2 + 4 * hl];
        acc.y = w0 * rw0[3 + 4 * hl] + w1 * rw1[3 + 4 * hl] + w2 * rw2[3 + 4 * hl] + w3 * rw3[3 + 4 * hl];
        acc.z = w0 * rw0[4 + 4 * hl] + w1 * rw1[4 + 4 * hl] + w2 * rw2[4 + 4 * hl] + w3 * rw3[4 + 4 * hl];
        acc.w = w0 * rw0[5 + 4 * hl] + w1 * rw1[5 + 4 * hl] + w2 * rw2[5 + 4 * hl] + w3 * rw3[5 + 4 * hl];
        *reinterpret_cast<float4*>(op(q) + 4 * hl) = acc;
    }
}

__device__ __forceinline__ float4 h4_f4(uint2 v) {
    const float2 a = unpack_f16(v.x), b = unpack_f16(v.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
// ---- merge chunks: one block of 128 threads a (request, query row). Chunk weights from the maxes, then thread t sums dims
// 4 (t & 15).. over chunks t >> 4, t >> 4 + 8, ... with 16-byte loads (8 in flight a thread), then RMS-norm and the sigmoid gate ----
constexpr int CMAX = 4096;  // chunks a request, at most
template <int L, bool HP>
__global__ void __launch_bounds__(128) attn_comb(const float* pml, const float* po, const __nv_bfloat16* __restrict__ qkv,  // pml, po: written by the previous kernel (no restrict: the loads must stay after the wait)
                                                 int nchunk, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ outp,
                                                 int hq, int hkv, const int* __restrict__ seq_lens, int window, int chunk, float vmul) {
    const int q = blockIdx.x % (L * hq), b = blockIdx.x / (L * hq);
    const int j = q / hq, head = q % hq;
    const int stride = nchunk;  // chunks allocated a query row
    {  // only this request's chunks hold results (the rest were never written); inputs only, read before waiting for attn_part
        const int seq = seq_lens[b];
        const int lo = window ? max(0, seq - window + 1) : 0;
        nchunk = min(nchunk, (seq + L - lo + chunk - 1) / chunk);
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qw = (2 * hq + 2 * hkv) * D;
    __shared__ float wgt[CMAX];
    __shared__ float redm[4], reds[4];
    __shared__ float4 accs[8][16];
    const float2* ml = reinterpret_cast<const float2*>(pml + ((size_t)b * L * hq + q) * stride * 2);
    const float* o = po + ((size_t)b * L * hq + q) * stride * D;
    const uint2* oh = reinterpret_cast<const uint2*>(po) + ((size_t)b * L * hq + q) * stride * (D / 4);  // ph: f16 partials, 4 halves = one uint2
    constexpr bool hp = HP;
    const int dl = tid & 15, cl = tid >> 4;
    float g[4] = {0.f, 0.f, 0.f, 0.f};  // the gate (an input): loaded before the wait
    if (tid < 16) {
        const __nv_bfloat16* gp = qkv + ((size_t)b * L + j) * qw + (hq + 2 * hkv) * D + head * D + 4 * tid;
        g[0] = __bfloat162float(gp[0]), g[1] = __bfloat162float(gp[1]), g[2] = __bfloat162float(gp[2]), g[3] = __bfloat162float(gp[3]);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");  // launched early (programmatic dependence): wait for attn_part's results
    // one round of loads: this thread's (max, sum) pairs (chunks tid, tid + 128, ..: up to 4 held in registers) and the first 8 of its
    // chunks' partial outputs (chunks cl, cl + 8, ..), in flight together
    constexpr int NR = 4, NP = 8;
    float2 mlr[NR];
    float4 pv[NP];
    float mm = -INFINITY;
#pragma unroll
    for (int k = 0; k < NR; k++) {
        const int c = tid + 128 * k;
        mlr[k] = make_float2(-INFINITY, 0.f);
        if (c < nchunk) mlr[k] = ml[c];
        mm = fmaxf(mm, mlr[k].x);
    }
#pragma unroll
    for (int i = 0; i < NP; i++) {
        const int c = cl + 8 * i;
        pv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < nchunk) pv[i] = hp ? h4_f4(oh[(size_t)c * (D / 4) + dl]) : *reinterpret_cast<const float4*>(o + (size_t)c * D + 4 * dl);
    }
    float sum = 0.f;
    if (nchunk > 128 * NR) {  // very many chunks: the plain passes
        for (int c = tid + 128 * NR; c < nchunk; c += 128) mm = fmaxf(mm, ml[c].x);
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, k));
    if (lane == 0) redm[warp] = mm;
    __syncthreads();
    mm = fmaxf(fmaxf(redm[0], redm[1]), fmaxf(redm[2], redm[3]));
#pragma unroll
    for (int k = 0; k < NR; k++) {
        const int c = tid + 128 * k;
        if (c < nchunk) {
            const float w = mlr[k].x == -INFINITY ? 0.f : exp2f(mlr[k].x - mm);
            wgt[c] = w;
            sum += w * mlr[k].y;
        }
    }
    if (nchunk > 128 * NR) {
        for (int c = tid + 128 * NR; c < nchunk; c += 128) {
            const float2 m = ml[c];
            const float w = m.x == -INFINITY ? 0.f : exp2f(m.x - mm);
            wgt[c] = w;
            sum += w * m.y;
        }
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    if (lane == 0) reds[warp] = sum;
    __syncthreads();
    sum = (reds[0] + reds[1]) + (reds[2] + reds[3]);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int i = 0; i < NP; i++) {
        const int c = cl + 8 * i;
        if (c < nchunk) {
            const float w = wgt[c];
            acc.x += w * pv[i].x, acc.y += w * pv[i].y, acc.z += w * pv[i].z, acc.w += w * pv[i].w;
        }
    }
#pragma unroll 8
    for (int c = cl + 8 * NP; c < nchunk; c += 8) {
        const float4 v = hp ? h4_f4(oh[(size_t)c * (D / 4) + dl]) : *reinterpret_cast<const float4*>(o + (size_t)c * D + 4 * dl);
        const float w = wgt[c];
        acc.x += w * v.x, acc.y += w * v.y, acc.z += w * v.z, acc.w += w * v.w;
    }
    accs[cl][dl] = acc;
    __syncthreads();
    if (tid < 16) {
        float4 v = accs[0][tid];
#pragma unroll
        for (int k = 1; k < 8; k++) {
            const float4 u = accs[k][tid];
            v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
        }
        const float sc = *v_scale * vmul / sum;
        v.x *= sc, v.y *= sc, v.z *= sc, v.w *= sc;
        float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
        for (int k = 8; k; k >>= 1) ss += __shfl_xor_sync(0x0000ffffu, ss, k);
        const float r = rsqrtf(ss / D + EPS);
        __nv_bfloat16* op = outp + ((size_t)b * L + j) * hq * D + head * D + 4 * tid;
        op[0] = __float2bfloat16_rn(v.x * r / (1.f + __expf(-g[0])));
        op[1] = __float2bfloat16_rn(v.y * r / (1.f + __expf(-g[1])));
        op[2] = __float2bfloat16_rn(v.z * r / (1.f + __expf(-g[2])));
        op[3] = __float2bfloat16_rn(v.w * r / (1.f + __expf(-g[3])));
    }
}

// attn_comb with NT threads (NT / 16 chunk lanes): the full-layer merge at batch x q_len <= 8 (d1 full 250 chunks on 16 CTAs, v1 full
// 179 chunks on 128 CTAs) is a serial L2 round trip per 8 x 8 chunks with 128 threads; NT 512 / 256 issue the whole row in 1-2 rounds.
template <int L, int NT>
__global__ void __launch_bounds__(NT) attn_comb_n(const float* pml, const float* po, const __nv_bfloat16* __restrict__ qkv,
                                                  int nchunk, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ outp,
                                                  int hq, int hkv, const int* __restrict__ seq_lens, int window, int chunk, float vmul) {
    constexpr int NW = NT / 32, CL = NT / 16, NR = (512 + NT - 1) / NT, NP = 8;
    const int q = blockIdx.x % (L * hq), b = blockIdx.x / (L * hq);
    const int j = q / hq, head = q % hq;
    const int stride = nchunk;
    {
        const int seq = seq_lens[b];
        const int lo = window ? max(0, seq - window + 1) : 0;
        nchunk = min(nchunk, (seq + L - lo + chunk - 1) / chunk);
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qw = (2 * hq + 2 * hkv) * D;
    __shared__ float wgt[CMAX];
    __shared__ float redm[NW], reds[NW];
    __shared__ float4 accs[CL][16];
    const float2* ml = reinterpret_cast<const float2*>(pml + ((size_t)b * L * hq + q) * stride * 2);
    const float* o = po + ((size_t)b * L * hq + q) * stride * D;
    const int dl = tid & 15, cl = tid >> 4;
    float g[4] = {0.f, 0.f, 0.f, 0.f};
    if (tid < 16) {
        const __nv_bfloat16* gp = qkv + ((size_t)b * L + j) * qw + (hq + 2 * hkv) * D + head * D + 4 * tid;
        g[0] = __bfloat162float(gp[0]), g[1] = __bfloat162float(gp[1]), g[2] = __bfloat162float(gp[2]), g[3] = __bfloat162float(gp[3]);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float2 mlr[NR];
    float4 pv[NP];
    float mm = -INFINITY;
#pragma unroll
    for (int k = 0; k < NR; k++) {
        const int c = tid + NT * k;
        mlr[k] = make_float2(-INFINITY, 0.f);
        if (c < nchunk) mlr[k] = ml[c];
        mm = fmaxf(mm, mlr[k].x);
    }
#pragma unroll
    for (int i = 0; i < NP; i++) {
        const int c = cl + CL * i;
        pv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < nchunk) pv[i] = *reinterpret_cast<const float4*>(o + (size_t)c * D + 4 * dl);
    }
    float sum = 0.f;
    if (nchunk > NT * NR) {
        for (int c = tid + NT * NR; c < nchunk; c += NT) mm = fmaxf(mm, ml[c].x);
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, k));
    if (lane == 0) redm[warp] = mm;
    __syncthreads();
    mm = redm[0];
#pragma unroll
    for (int w = 1; w < NW; w++) mm = fmaxf(mm, redm[w]);
#pragma unroll
    for (int k = 0; k < NR; k++) {
        const int c = tid + NT * k;
        if (c < nchunk) {
            const float w = mlr[k].x == -INFINITY ? 0.f : exp2f(mlr[k].x - mm);
            wgt[c] = w;
            sum += w * mlr[k].y;
        }
    }
    if (nchunk > NT * NR) {
        for (int c = tid + NT * NR; c < nchunk; c += NT) {
            const float2 m = ml[c];
            const float w = m.x == -INFINITY ? 0.f : exp2f(m.x - mm);
            wgt[c] = w;
            sum += w * m.y;
        }
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    if (lane == 0) reds[warp] = sum;
    __syncthreads();
    sum = reds[0];
#pragma unroll
    for (int w = 1; w < NW; w++) sum += reds[w];
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int i = 0; i < NP; i++) {
        const int c = cl + CL * i;
        if (c < nchunk) {
            const float w = wgt[c];
            acc.x += w * pv[i].x, acc.y += w * pv[i].y, acc.z += w * pv[i].z, acc.w += w * pv[i].w;
        }
    }
#pragma unroll 4
    for (int c = cl + CL * NP; c < nchunk; c += CL) {
        const float4 v = *reinterpret_cast<const float4*>(o + (size_t)c * D + 4 * dl);
        const float w = wgt[c];
        acc.x += w * v.x, acc.y += w * v.y, acc.z += w * v.z, acc.w += w * v.w;
    }
    accs[cl][dl] = acc;
    __syncthreads();
    if (tid < 16) {
        float4 v = accs[0][tid];
#pragma unroll
        for (int k = 1; k < CL; k++) {
            const float4 u = accs[k][tid];
            v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
        }
        const float sc = *v_scale * vmul / sum;
        v.x *= sc, v.y *= sc, v.z *= sc, v.w *= sc;
        float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
        for (int k = 8; k; k >>= 1) ss += __shfl_xor_sync(0x0000ffffu, ss, k);
        const float r = rsqrtf(ss / D + EPS);
        __nv_bfloat16* op = outp + ((size_t)b * L + j) * hq * D + head * D + 4 * tid;
        op[0] = __float2bfloat16_rn(v.x * r / (1.f + __expf(-g[0])));
        op[1] = __float2bfloat16_rn(v.y * r / (1.f + __expf(-g[1])));
        op[2] = __float2bfloat16_rn(v.z * r / (1.f + __expf(-g[2])));
        op[3] = __float2bfloat16_rn(v.w * r / (1.f + __expf(-g[3])));
    }
}

// ---- merge for few chunks (<= 32): one warp a (request, query row), no block barriers. Lane = 8 c + d: dims 8 d.. (two float4), chunks c, c + 4, ..
template <int L, bool HP>
__global__ void __launch_bounds__(128) attn_comb_w(const float* pml, const float* po, const __nv_bfloat16* __restrict__ qkv, int nchunk,
                                                   const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ outp, int hq, int hkv,
                                                   const int* __restrict__ seq_lens, int window, int chunk, float vmul, int rows_total) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const bool valid = r < rows_total;
    const int rr = valid ? r : 0;
    const int q = rr % (L * hq), b = rr / (L * hq);
    const int j = q / hq, head = q % hq;
    const int stride = nchunk;
    const int seq = seq_lens[b];
    const int lo = window ? max(0, seq - window + 1) : 0;
    const int ncv = min(nchunk, (seq + L - lo + chunk - 1) / chunk);
    const int qw = (2 * hq + 2 * hkv) * D;
    const int cl = lane >> 3, dl = lane & 7;
    // the gate (an input): this lane's 8 dims, loaded before the wait
    const uint4 graw = *reinterpret_cast<const uint4*>(qkv + ((size_t)b * L + j) * qw + (hq + 2 * hkv) * D + head * D + 8 * dl);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const float2* ml = reinterpret_cast<const float2*>(pml + ((size_t)b * L * hq + q) * stride * 2);
    const float* o = po + ((size_t)b * L * hq + q) * stride * D;
    const uint4* oh = reinterpret_cast<const uint4*>(po) + ((size_t)b * L * hq + q) * stride * (D / 8);  // ph: f16 partials, 8 halves = one uint4
    constexpr bool hp = HP;
    float4 pv[8][2];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int c = cl + 4 * i;
        pv[i][0] = pv[i][1] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < ncv) {
            if (hp) {
                const uint4 h = oh[(size_t)c * (D / 8) + dl];
                pv[i][0] = h4_f4(make_uint2(h.x, h.y)), pv[i][1] = h4_f4(make_uint2(h.z, h.w));
            } else {
                pv[i][0] = *reinterpret_cast<const float4*>(o + (size_t)c * D + 8 * dl);
                pv[i][1] = *reinterpret_cast<const float4*>(o + (size_t)c * D + 8 * dl + 4);
            }
        }
    }
    const float2 m = lane < ncv ? ml[lane] : make_float2(-INFINITY, 0.f);
    float mm = m.x;
#pragma unroll
    for (int k = 16; k; k >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, k));
    const float w = m.x == -INFINITY ? 0.f : exp2f(m.x - mm);
    float sum = w * m.y;
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int c = cl + 4 * i;
        const float wc = __shfl_sync(0xffffffffu, w, c & 31);
        if (c < ncv) {
            acc[0] += wc * pv[i][0].x, acc[1] += wc * pv[i][0].y, acc[2] += wc * pv[i][0].z, acc[3] += wc * pv[i][0].w;
            acc[4] += wc * pv[i][1].x, acc[5] += wc * pv[i][1].y, acc[6] += wc * pv[i][1].z, acc[7] += wc * pv[i][1].w;
        }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
        acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], 8);
        acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], 16);
    }
    const float sc = *v_scale * vmul / sum;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) acc[e] *= sc, ss += acc[e] * acc[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rs = rsqrtf(ss / D + EPS);
    if (valid && cl == 0) {
        const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&graw);
        __align__(16) __nv_bfloat16 ob[8];
#pragma unroll
        for (int e = 0; e < 8; e++) ob[e] = __float2bfloat16_rn(acc[e] * rs / (1.f + __expf(-__bfloat162float(gb[e]))));
        *reinterpret_cast<uint4*>(outp + ((size_t)b * L + j) * hq * D + head * D + 8 * dl) = *reinterpret_cast<const uint4*>(ob);
    }
}

}  // namespace okca

template <int L>
static void launch_comb_w(int rows, cudaStream_t st, torch::Tensor& pml, torch::Tensor& po, torch::Tensor& qkv, int64_t nchunk,
                          torch::Tensor& v_scale, torch::Tensor& out, int64_t hq, int64_t hkv, torch::Tensor& seq_lens, int64_t window,
                          int64_t chunk, float vmul, bool pdl, int ph) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((rows + 3) / 4), cfg.blockDim = dim3(128), cfg.dynamicSmemBytes = 0, cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;  // measured 2026-10-23 22:42 (pod): the early-launched merge costs 1.6 us on verify-32 sliding, helps at b1/b16
    cudaLaunchKernelEx(&cfg, ph ? okca::attn_comb_w<L, true> : okca::attn_comb_w<L, false>, (const float*)pml.data_ptr<float>(), (const float*)po.data_ptr<float>(),
                       (const __nv_bfloat16*)qkv.data_ptr(), (int)nchunk, (const float*)v_scale.data_ptr<float>(),
                       (__nv_bfloat16*)out.data_ptr(), (int)hq, (int)hkv, (const int*)seq_lens.data_ptr<int>(), (int)window, (int)chunk, vmul, rows);
}

template <int L>
static void launch_comb(int blocks, cudaStream_t st, torch::Tensor& pml, torch::Tensor& po, torch::Tensor& qkv, int64_t nchunk,
                        torch::Tensor& v_scale, torch::Tensor& out, int64_t hq, int64_t hkv, torch::Tensor& seq_lens, int64_t window,
                        int64_t chunk, float vmul, int ph) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks), cfg.blockDim = dim3(128), cfg.dynamicSmemBytes = 0, cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, ph ? okca::attn_comb<L, true> : okca::attn_comb<L, false>, (const float*)pml.data_ptr<float>(), (const float*)po.data_ptr<float>(),
                       (const __nv_bfloat16*)qkv.data_ptr(), (int)nchunk, (const float*)v_scale.data_ptr<float>(),
                       (__nv_bfloat16*)out.data_ptr(), (int)hq, (int)hkv, (const int*)seq_lens.data_ptr<int>(), (int)window, (int)chunk, vmul);
}

template <int L, int NT>
static void launch_comb_n(int blocks, cudaStream_t st, torch::Tensor& pml, torch::Tensor& po, torch::Tensor& qkv, int64_t nchunk,
                          torch::Tensor& v_scale, torch::Tensor& out, int64_t hq, int64_t hkv, torch::Tensor& seq_lens, int64_t window,
                          int64_t chunk, float vmul) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks), cfg.blockDim = dim3(NT), cfg.dynamicSmemBytes = 0, cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, okca::attn_comb_n<L, NT>, (const float*)pml.data_ptr<float>(), (const float*)po.data_ptr<float>(),
                       (const __nv_bfloat16*)qkv.data_ptr(), (int)nchunk, (const float*)v_scale.data_ptr<float>(),
                       (__nv_bfloat16*)out.data_ptr(), (int)hq, (int)hkv, (const int*)seq_lens.data_ptr<int>(), (int)window, (int)chunk, vmul);
}

torch::Tensor forward(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
                      torch::Tensor v_scale, torch::Tensor page_table, torch::Tensor seq_lens, int64_t batch, int64_t L, int64_t page,
                      int64_t window, double theta, double qk_scale, double sm_scale, int64_t chunk, int64_t nchunk, int64_t hq,
                      int64_t hkv, int64_t vsel, int64_t csel, int64_t pdl) {
    using namespace okca;
    TORCH_CHECK(L == 1 || L == 8, "q_len 1 or 8");
    TORCH_CHECK(hq == G * hkv && hkv % 2 == 0, "heads: 8 query heads a KV head, KV heads in pairs");
    auto out = torch::empty({batch, L, hq * D}, qkv.options());
    TORCH_CHECK(nchunk <= CMAX, "too many chunks");
    TORCH_CHECK(page > 0 && (page & (page - 1)) == 0, "page size a power of two");
    auto pml = torch::empty({batch, L * hq, nchunk, 2}, qkv.options().dtype(torch::kFloat32));
    auto po = torch::empty({batch, L * hq, nchunk, D}, qkv.options().dtype(torch::kFloat32));
    Args a{(const __nv_bfloat16*)qkv.data_ptr(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(), page_table.data_ptr<int>(),
           seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
           pml.data_ptr<float>(), po.data_ptr<float>(), (int)page_table.size(1), (int)page, (int)nchunk, (int)chunk, (int)window, (float)theta,
           (float)qk_scale, (float)sm_scale, (int)hq, (int)hkv, __builtin_ctz((unsigned)page),
           // f16 partials on verify full at batch >= 16 only: pod 2026-10-24 (attn3_work LEDGER, h repeat) v16 full -3.0..-3.7 us, v32 full -4.8..-5.6 us;
           // batch 1 and sliding lose 0.2..1.1 us, so they keep f32
           (L == 8 && window == 0 && batch >= 16 && vsel != 1) ? 1 : 0};
    auto st = at::cuda::getCurrentCUDAStream();
    dim3 grid(nchunk, batch, hkv / 2);
    if (L == 1) {  // decode: the mma.sync kernel (keys split across warps) beats the 64-row wgmma tile with 8 live rows
        const bool deep = csel & 1;  // 4-stage ring at 2 CTAs an SM instead of 3 stages at 3
        constexpr int s1 = part_smem_mma<1, 3>(), s2 = part_smem_mma<1, 4>();
        static bool once = [&] {
            cudaFuncSetAttribute(attn_part_mma<1, 3, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, s1);
            cudaFuncSetAttribute(attn_part_mma<1, 4, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, s2);
            return true;
        }();
        (void)once;
        if (deep) attn_part_mma<1, 4, 2><<<grid, WARPS_D * 32, s2, st>>>(a);
        else attn_part_mma<1, 3, 3><<<grid, WARPS_D * 32, s1, st>>>(a);
#ifndef NOCOMB
        // full layer, batch x q_len <= 8, > 64 chunks: wide merge CTAs (layer-hc-attn pod session 2/3: d1 full -0.9, v1 full -1.3 us)
        if (!window && batch <= 8 && nchunk > 64) launch_comb_n<1, 512>(batch * hq, st, pml, po, qkv, nchunk, v_scale, out, hq, hkv, seq_lens, window, chunk, 1.f);
        else launch_comb<1>(batch * hq, st, pml, po, qkv, nchunk, v_scale, out, hq, hkv, seq_lens, window, chunk, 1.f, 0);
#endif
    } else {
        float vmul = 1.f;
        if (vsel == 1) {  // two warpgroups a CTA, 128-byte rows
            static bool oncew = [&] { cudaFuncSetAttribute(attn_part8w, cudaFuncAttributeMaxDynamicSharedMemorySize, PART8W_SMEM); return true; }();
            (void)oncew;
            attn_part8w<<<dim3(nchunk, batch, hkv / 2), WARPS_W * 32, PART8W_SMEM, st>>>(a);
        } else {  // one warpgroup (one KV head) a CTA
            static bool once = [&] {
                cudaFuncSetAttribute(attn_part8<false, 3, 5>, cudaFuncAttributeMaxDynamicSharedMemorySize, part8_smem(3));
                cudaFuncSetAttribute(attn_part8<false, 3, 5, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, part8_smem(3, 2));
                cudaFuncSetAttribute(attn_part8<true, 3, 5>, cudaFuncAttributeMaxDynamicSharedMemorySize, part8_smem(3));
                cudaFuncSetAttribute(attn_part8<false, 4, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, part8_smem(4));
                cudaFuncSetAttribute(attn_part8<true, 4, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, part8_smem(4));
                return true;
            }();
            (void)once;
            const dim3 g8(nchunk * hkv, batch);
            if (window || vsel == 4) {  // sliding (and scaled caches): integer V conversion, V / 256
                vmul = 256.f;
                if (csel & 1) attn_part8<true, 4, 4><<<g8, WARPS * 32, part8_smem(4), st>>>(a);
                else attn_part8<true, 3, 5><<<g8, WARPS * 32, part8_smem(3), st>>>(a);
            } else {
                if (csel & 1) attn_part8<false, 4, 4><<<g8, WARPS * 32, part8_smem(4), st>>>(a);
                // K128 at verify full, batch 16..31 (pod w2h K3: v16 full 120.6 vs 126.95 us; v32 full no gain: keeps the 64-key loop)
                else if (batch >= 16 && batch < 32) attn_part8<false, 3, 5, true><<<g8, WARPS * 32, part8_smem(3, 2), st>>>(a);
                else attn_part8<false, 3, 5><<<g8, WARPS * 32, part8_smem(3), st>>>(a);
            }
        }
#ifndef NOCOMB
        // full layer, batch x q_len <= 8, > 64 chunks: wide merge CTAs (layer-hc-attn pod session 2/3: d1 full -0.9, v1 full -1.3 us)
        if (!window && batch == 1 && nchunk > 64 && !a.ph) launch_comb_n<8, 256>(batch * 8 * hq, st, pml, po, qkv, nchunk, v_scale, out, hq, hkv, seq_lens, window, chunk, vmul);
        else if (nchunk <= 32) launch_comb_w<8>(batch * 8 * hq, st, pml, po, qkv, nchunk, v_scale, out, hq, hkv, seq_lens, window, chunk, vmul, pdl != 0, a.ph);
        else launch_comb<8>(batch * 8 * hq, st, pml, po, qkv, nchunk, v_scale, out, hq, hkv, seq_lens, window, chunk, vmul, a.ph);
#endif
    }
    return out;
}

"""

_CPP = """
#include <torch/extension.h>
torch::Tensor forward(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
                      torch::Tensor v_scale, torch::Tensor page_table, torch::Tensor seq_lens, int64_t batch, int64_t L, int64_t page,
                      int64_t window, double theta, double qk_scale, double sm_scale, int64_t chunk, int64_t nchunk, int64_t hq, int64_t hkv, int64_t vsel, int64_t csel, int64_t pdl);
torch::Tensor dbg();
"""

_mod = None
_SMS = None
# Static per-card tables (no timing at run time). _PARAMS are the defaults, measured on the H100 (judge's method, NOTES.md); _CARD_PARAMS override them per card
# from lab runs: cap8 = most keys a verify chunk of a full layer, capd = the same for decode full layers at batch >= 32, wd1 = CTAs an SM the chunk of a
# batch-1 decode full layer targets, csel1/csel8 = ring/occupancy variant of the decode / verify kernels (0 or 1).
_PARAMS = dict(cap8=4096, capd=1024, wd1=1, csel1=0, csel8=0, pdlrows=4096)  # pdlrows: verify sliding rows from which the merge is not launched early
_CARD_PARAMS = {"H100": {}, "H200": {"wd1": 2}}  # H200 (own pod, 14 reps): batch-1 decode full 15.7 us at 2 CTAs an SM vs 16.1 at 1; the H100 prefers 1
_P = _PARAMS


def _ext():
    global _mod, _SMS
    if _mod is None:
        _mod = load_inline(name="okc_aw_s1k", cpp_sources=_CPP, cuda_sources=_CUDA, functions=["forward"] + (["dbg"] if "g_dbg" in _CUDA else []),
                           extra_cuda_cflags=["-O3", "-Xptxas", "-v"], verbose=True)
        _SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        global _P
        _P = dict(_PARAMS)
        _P.update(_CARD_PARAMS.get("H200" if "H200" in torch.cuda.get_device_name() else "H100", {}))
    return _mod


_VSEL = None  # local experiments: force the verify kernel (0 single head, 1 two warpgroups)


def _csel(cfg, data):  # ring/occupancy variant (bit 0: deeper ring at fewer CTAs an SM); tables per card from lab checks
    return _P["csel1"] if cfg["q_len"] == 1 else _P["csel8"]


def _vsel(cfg, data):
    if _VSEL is not None: return int(_VSEL)
    # measured 2026-10-23 (H100 local, judge's method; H200 in-SM times match within 3%): see NOTES.md
    return 0
LIB8 = False  # verify blocks (L = 8) through the image's FA3 path (parity fallback; off: our wgmma kernel)
if LIB8 or False:  # the FA3 path, for the fallback or as the lab's pairing partner
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
    from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
    FP8 = torch.float8_e4m3fn
    _NORMS, _ROPE = {}, {}

    def _cos_sin(theta, d, device):
        if theta not in _ROPE:
            inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
            fr = torch.einsum("i,j -> ij", torch.arange(1 << 21, dtype=torch.float, device=device), inv)
            _ROPE[theta] = torch.cat((fr.cos(), fr.sin()), dim=-1)
        return _ROPE[theta]

    def _lib_fn(data):
        cfg = data["config"]
        batch, length = cfg["batch"], cfg["q_len"]
        hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
        tokens = batch * length
        qkv = data["qkv"].view(tokens, -1)
        key = (hq, hkv, d)
        if key not in _NORMS:
            _NORMS[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=1e-5)
        if cfg["rope_theta"]:
            q, k = _NORMS[key](qkv, data["positions"], _cos_sin(cfg["rope_theta"], d, qkv.device))
        else:
            q, k = _NORMS[key](qkv)
        v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
        k_cache, v_cache = data["k_cache"], data["v_cache"]
        scaled = cfg["kv_scale"] != 1.0
        k = k.reshape(tokens, hkv * d)
        if scaled:
            k, v = k / data["k_scale"], v / data["v_scale"]
        store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8), k_cache.view(-1, hkv * d).view(torch.uint8),
                    v_cache.view(-1, hkv * d).view(torch.uint8), data["cache_loc"], reserved_skip_index=-1)
        window = cfg["window"]
        descale = {}
        if scaled:
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv), v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
        out = flash_attn_with_kvcache(q=q.view(tokens, hq, d).to(FP8), k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
                                      cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
                                      softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                                      window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"], **descale)
        if isinstance(out, tuple):
            out = out[0]
        gate = qkv[:, (hq + 2 * hkv) * d:]
        o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=1e-5, has_norm=True)
        return o.view(batch, length, hq * d)


def kernel_fn(data):
    cfg = data["config"]
    if LIB8 and cfg["q_len"] != 1 and not (cfg["window"] and cfg["batch"] <= 2):  # ours wins verify on small sliding batches
        return _lib_fn(data)
    m = _ext()
    batch, L, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    window = cfg["window"]
    span = (window - 1 + L) if window else data["page_table"].shape[1] * page  # the most keys a request can attend
    csel = _csel(cfg, data)
    vsel = _vsel(cfg, data) if L == 8 else 0  # verify kernel: 0 one warpgroup (KV head) a CTA, 1 two warpgroups a CTA
    if L == 8 and cfg["kv_scale"] != 1.0: vsel = 4  # scaled cache: integer V conversion keeps the f16 O in range
    pairs = cfg["num_kv_heads"] // (1 if vsel in (0, 3, 4) and L == 8 else 2)  # CTAs a chunk: one per KV-head pair, or one per KV head (single-head verify kernel)
    # CTAs an SM the chunk size targets. Lab sweep 2026-10-23 (H100, judge's method): small sliding batches want fewer, longer
    # chunks (per-CTA fixed costs); batch-1 full and batch-32 sliding want two CTAs an SM.
    waves = 1 if window else (_P["wd1"] if batch == 1 else 2)  # decode (batch-1 full: w1 16.2 us vs w2 17.4 after the merge rewrite): lab 2026-10-23 (H100) sliding 1 CTA an SM at every batch
    if L == 8: waves = 3 if (batch == 1 and not window) or (window and batch >= 16) else 2
    if not window and batch == 1: waves = float('0') or waves  # local sweeps
    if window: waves = float('0') or waves  # local sweeps  # lab table 2026-10-23 (H100): v0 w2 / w3
    chunk = max(64, min(_P["cap8"] if L == 8 else 2048, -(-(batch * pairs * span) // int(_SMS * waves)) + 63 & ~63))
    if L == 1 and not window and batch >= 32: chunk = min(chunk, _P["capd"])  # lab 2026-10-23 (H100): decode-32 full 274 us at 1024 vs 289 at 2048
    if L == 1 and not window and batch == 16: chunk = min(chunk, 1664)  # attn_work s1: 96.4 / 95.4 vs 100.4 / 103.4 us
    nchunk = -(-span // chunk)
    # the verify merge kernel is launched early (PDL) unless the sliding layer has >= 4096 rows (batch >= 32): measured 2026-10-23 (pod, verify sliding)
    pdl = 0 if (L == 8 and window and batch * 8 * cfg["num_q_heads"] >= _P["pdlrows"]) else 1
    qkv = data["qkv"].reshape(batch * L, -1).contiguous()
    return m.forward(qkv, data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], data["page_table"],
                     data["seq_lens"], batch, L, page, window, float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]),
                     float(cfg["sm_scale"]), chunk, nchunk, cfg["num_q_heads"], cfg["num_kv_heads"], vsel, csel, pdl)


# ---------------- av8 (2026-10-28): the layer entry sub_n170_rrc's attention block, verbatim (our own code: FP8 PV part8 with the
# e4m3-ones row-sum columns, attn_v8 producer/consumer verify-full kernel, wide merges). Dispatched only at tp8 heads (16, 2); every
# other case keeps this file's original path below. ----------------
_AV8_CUDA = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#define TK8 64

namespace okca {

constexpr int D = 64;
constexpr int HQ = 16;
constexpr int HKV = 2;
constexpr int G = HQ / HKV;
constexpr int TK = 64;
constexpr int ROWB = HKV * D;
constexpr int STAGE = 2 * TK * ROWB;
constexpr int MAXCH = 2048;
constexpr float EPS = 1e-5f;

__device__ __forceinline__ void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(g)); }
__device__ __forceinline__ void cp16h(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(s), "l"(g)); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
    return r;
}
__device__ __forceinline__ void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v)); }
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ uint32_t e4m3x2_f16x2(uint32_t v) {
    uint32_t r;
    asm volatile("{ .reg .b16 h; mov.b32 {h, _}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ uint32_t e4m3x2_f16x2_s(uint32_t v) {
    uint32_t x = __byte_perm(v, 0, 0x1404), y = (x >> 1) & 0x3F803F80u;
    return y | (x & 0x80008000u);
}
template <bool VA>
__device__ __forceinline__ uint32_t cvt2(uint32_t v) { return VA ? e4m3x2_f16x2_s(v) : e4m3x2_f16x2(v); }
__device__ __forceinline__ uint8_t f32_e4m3(float x) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(x));
    return (uint8_t)(r & 0xff);
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16hz(uint32_t s, const void* g, bool in) {  // zero-fills when !in (no stale bytes under FP8 V)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" ::"r"(s), "l"(g), "r"(in ? 16 : 0));
}
__device__ __forceinline__ void cp16z(uint32_t s, const void* g, bool in) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(g), "r"(in ? 16 : 0));
}
// f16x2 a = (k0, k1), b = (k2, k3) -> e4m3 bytes k0..k3 (rn, satfinite: FA3's P rounding)
__device__ __forceinline__ uint32_t e4m3x4_f16(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("{ .reg .b16 l, h; cvt.rn.satfinite.e4m3x2.f16x2 l, %1; cvt.rn.satfinite.e4m3x2.f16x2 h, %2; mov.b32 %0, {l, h}; }" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t e4m3x4_f32(float a, float b, float c, float d) {  // bytes a, b, c, d (low to high)
    uint32_t r;
    asm("{ .reg .b16 l, h; cvt.rn.satfinite.e4m3x2.f32 l, %2, %1; cvt.rn.satfinite.e4m3x2.f32 h, %4, %3; mov.b32 %0, {l, h}; }"
        : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
    return r;
}
// decode O^T = V^T P^T on m16n8k32 e4m3: A rows g / g+8 = two V dims (a0 / a1, keys at k 0..15), B = P^T (head g, k 0..15); k 16..31 zero
__device__ __forceinline__ void mma_e4m3t(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%6}, {%7,%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(0u), "r"(b0));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ float ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ uint32_t ex2_f16x2(uint32_t x) {
    uint32_t r;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
__device__ __forceinline__ uint32_t add_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint64_t sw128_desc(uint32_t addr) {
    return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

__device__ __forceinline__ uint32_t max_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t fma_f16x2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ float2 unpack_f16(uint32_t v) { return __half22float2(*reinterpret_cast<const __half2*>(&v)); }
template <int N>
__device__ __forceinline__ void pin32(uint32_t (&d)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) asm volatile("" : "+r"(d[i])::"memory");
}
__device__ __forceinline__ void wg_qk16(uint32_t (&d)[16], uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
                 : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wg_pv16(uint32_t (&d)[16], uint32_t* a, uint64_t db) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
                   "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
                 : "l"(db));
}

__device__ __forceinline__ void wg_pv8(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
template <int N>
__device__ __forceinline__ void pinf(float (&d)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i])::"memory");
}
// V^T (K-major B of the e4m3 wgmma, 64-B swizzle as the K tile) from the staged FP8 V tile [key][64 B]: ldmatrix.trans b16 + byte
// permute. Inside each 16-key group the keys run (2t, 2t+1, 8+2t, 9+2t) at logical k 4t..4t+3: the order the S accumulator hands P over.
__device__ __forceinline__ void vtrans8(uint32_t vb, uint32_t vt, int warp, int lane) {
    const int g = lane >> 2, t = lane & 3, mi = lane >> 3, rr = lane & 7;
    const int key = 16 * warp + 8 * (mi & 1) + rr;
#pragma unroll
    for (int pr = 0; pr < 2; pr++) {
        const int cc = 2 * pr + (mi >> 1);
        uint32_t r[4];
        ldsm_x4_t(r, vb + key * D + ((cc ^ ((key >> 1) & 3)) * 16));
#pragma unroll
        for (int q = 0; q < 2; q++) {
            const int n0 = 16 * (2 * pr + q) + 2 * g, n1 = n0 + 1;
            sts32(vt + n0 * 64 + ((warp ^ ((n0 >> 1) & 3)) * 16) + 4 * t, __byte_perm(r[2 * q], r[2 * q + 1], 0x6420));
            sts32(vt + n1 * 64 + ((warp ^ ((n1 >> 1) & 3)) * 16) + 4 * t, __byte_perm(r[2 * q], r[2 * q + 1], 0x7531));
        }
    }
}

__device__ __forceinline__ void rope2(float& x0, float& x1, int i, int p, float theta) {
    const float inv = exp2f(-(float)(2 * i) / D * __log2f(theta));
    const float ang = (float)p * inv;
    const float k = rintf(ang * 0.159154943091895336f);
    float r = fmaf(-k, 6.28318548202514648f, ang);
    r = fmaf(-k, -1.74845553e-07f, r);
    float s, c;
    s = __sinf(r), c = __cosf(r);
    const float a = x0 * c - x1 * s, b = x0 * s + x1 * c;
    x0 = a, x1 = b;
}

__device__ __forceinline__ void rope2f(float& x0, float& x1, float inv, int p) {
    const float ang = (float)p * inv;
    const float k = rintf(ang * 0.159154943091895336f);
    float r = fmaf(-k, 6.28318548202514648f, ang);
    r = fmaf(-k, -1.74845553e-07f, r);
    float sn, cs;
    sn = __sinf(r), cs = __cosf(r);
    const float a = x0 * cs - x1 * sn, b = x0 * sn + x1 * cs;
    x0 = a, x1 = b;
}

struct Args {
    const __nv_bfloat16* qkv;
    uint8_t* kc;
    uint8_t* vc;
    const int* page_table;
    const int* seq_lens;
    const int64_t* cache_loc;
    const float* k_scale;
    const float* v_scale;
    float* pml;
    float* po;
    int max_pages, page, nchunk, chunk;
    float theta, qk_scale, sm_scale;
    int pshift;
    float* ws;  // attn_v8 in-kernel merge workspace (O, l, counters; self-clean)
    __nv_bfloat16* out;
    int* segc;  // attn_v8 flat split: partial slots a request
    int fs_batch;
};

constexpr int WARPS = 4;
constexpr int TKV = TK8;
constexpr int STG8 = 2 * TKV * D;
constexpr int VT = TKV * D * 2;
constexpr int QT = 64 * D;
constexpr int part8_smem(int sv) { return sv * STG8 + VT + QT; }

__device__ __forceinline__ uint64_t sw64_desc(uint32_t addr) {
    return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}

// WIN: the sliding window (2048) or 0 (full layer); PG: page size 1 (the judged loads), else the page shift from Args
// PH: the partial O stored as the f16 the wgmma accumulated (bit-exact; half the bytes): verify full at batch >= 16 (ATT-2)
template <bool VA, int SV, int MB, int WIN, bool PG, bool PH = false>
__global__ void __launch_bounds__(WARPS * 32, MB) attn_part8(Args a) {
    asm volatile("griddepcontrol.wait;" ::: "memory");  // ov-shorter U
    const int pshift = PG ? 0 : a.pshift;
    constexpr int L = 8;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    const int b = blockIdx.y, c = blockIdx.x / HKV, z = blockIdx.x % HKV;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int nq = HQ, rowg = HKV * D;
    constexpr int NI = (L + WARPS - 1) / WARPS;
    float2 pk[NI], pvv[NI];
    int64_t ploc[NI];
    if (c == 0) {
        const __nv_bfloat16* qb = a.qkv + (size_t)b * L * ((2 * HQ + 2 * HKV) * D);
#pragma unroll
        for (int q = 0; q < NI; q++) {
            const int j = warp + q * WARPS;
            if (j < L) {
                const __nv_bfloat16* kin = qb + (size_t)j * ((2 * HQ + 2 * HKV) * D) + (HQ + z) * D;
                const __nv_bfloat16* vin = kin + HKV * D;
                pk[q] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kin + 2 * lane));
                pvv[q] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vin + 2 * lane));
                ploc[q] = a.cache_loc[b * L + j];
            }
        }
    }
    uint2 qraw[2][4];
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const __nv_bfloat16* qin = a.qkv + ((size_t)b * L + 2 * warp + hh) * ((2 * HQ + 2 * HKV) * D) + (G * z + g) * D;
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) qraw[hh][s4] = *reinterpret_cast<const uint2*>(qin + s4 * 16 + 4 * t);
    }
    const int seq = a.seq_lens[b];
    const int hi = seq + L;
    const int lo = WIN ? max(0, seq - WIN + 1) : 0;
    const int k1 = hi - c * a.chunk, k0 = max(lo, k1 - a.chunk);
    const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t sbase = sraw;
    if (sraw & 1023u) __trap();
    const uint32_t vt = sbase + SV * STG8;
    const uint32_t qt = vt + VT;
    const float ksc = *a.k_scale, vsc = *a.v_scale;
    const int qw = (2 * HQ + 2 * HKV) * D;
    const __nv_bfloat16* qkv_b = a.qkv + (size_t)b * L * qw;
    auto gq = [&](int q) { return (q >> 3) * nq + G * z + (q & 7); };
    auto mlp = [&](int q) { return a.pml + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * 2; };
    auto op = [&](int q) { return a.po + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * D; };

    asm volatile("griddepcontrol.launch_dependents;");
    if (k1 <= lo) {
        for (int i = tid; i < L * G; i += blockDim.x) mlp(i)[0] = -INFINITY, mlp(i)[1] = 0.f;
        return;
    }
    const float rks = 1.f / ksc, rvs = 1.f / vsc;
    if (k1 == hi) {
#pragma unroll
        for (int q = 0; q < NI; q++) {
            const int j = warp + q * WARPS;
            if (j >= L) continue;
            float x0 = pk[q].x, x1 = pk[q].y;
            float ss = x0 * x0 + x1 * x1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float r = rsqrtf(ss / D + EPS);
            x0 *= r, x1 *= r;
            if (WIN) rope2(x0, x1, lane, seq + j, a.theta);
            const int64_t row = ploc[q];
            uint8_t* kd = a.kc + (size_t)row * rowg + z * D;
            uint8_t* vd = a.vc + (size_t)row * rowg + z * D;
            kd[2 * lane] = f32_e4m3(x0 * rks), kd[2 * lane + 1] = f32_e4m3(x1 * rks);
            vd[2 * lane] = f32_e4m3(pvv[q].x * rvs);
            vd[2 * lane + 1] = f32_e4m3(pvv[q].y * rvs);
        }
    }
    __syncthreads();
    const int gc = tid & 3, gks = tid >> 2;
    const int nst = (k1 - k0 + TKV - 1) / TKV;
    const uint8_t* kcp = a.kc + (size_t)z * D + gc * 16;
    const uint8_t* vcp = a.vc + (size_t)z * D + gc * 16;
    const int* ptb = a.page_table + (size_t)b * a.max_pages;
    const bool pg1 = pshift == 0;
    const int nrel = k1 - k0;
    const uint32_t dsto = sbase + gks * D + ((gc ^ ((gks >> 1) & 3)) * 16);
    auto row_of = [&](int st, int h) {
        const int p = k0 + st * TKV + gks + 32 * h;
        int r = 0;
        if (st < nst && p < k1) r = pg1 ? ptb[p] : (ptb[p >> pshift] << pshift) + (p & ((1 << pshift) - 1));
        return r;
    };
    auto issue = [&](int st, uint32_t so, int2 row) {
        if (st < nst) {
#pragma unroll
            for (int h = 0; h < TKV / 32; h++) {
                {
                    const bool in = st * TKV + gks + 32 * h < nrel;
                    const size_t off = in ? (size_t)(uint32_t)(h ? row.y : row.x) * (uint32_t)rowg : 0;
                    const uint32_t dst = dsto + so + h * 32 * D;
                    cp16hz(dst, kcp + off, in);
                    cp16hz(dst + TKV * D, vcp + off, in);
                }
            }
        }
        cp_commit();
    };

    {
        int2 pre[SV - 1];
#pragma unroll
        for (int st = 0; st < SV - 1; st++) pre[st] = make_int2(row_of(st, 0), row_of(st, 1));
#pragma unroll
        for (int st = 0; st < SV - 1; st++) issue(st, st * STG8, pre[st]);
    }
    int2 nxt = make_int2(row_of(SV - 1, 0), row_of(SV - 1, 1));
    uint32_t rc = 0, ri = (SV - 1) * STG8;

    uint32_t qa[2][4];
    float inv8[8];
    if (WIN) {
        const float l2t = __log2f(a.theta);
#pragma unroll
        for (int i = 0; i < 8; i++) inv8[i] = exp2f(-(float)(2 * ((i >> 1) * 8 + 2 * t + (i & 1))) / D * l2t);
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int j = 2 * warp + hh, head = G * z + g;
        const __nv_bfloat16* qin = qkv_b + (size_t)j * qw + head * D;
        float v[16];
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) {
            const uint2 w = qraw[hh][s4];
            v[s4 * 4 + 0] = __uint_as_float(w.x << 16), v[s4 * 4 + 1] = __uint_as_float(w.x & 0xffff0000u);
            v[s4 * 4 + 2] = __uint_as_float(w.y << 16), v[s4 * 4 + 3] = __uint_as_float(w.y & 0xffff0000u);
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) ss += v[e] * v[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rr = rsqrtf(ss / D + EPS);
#pragma unroll
        for (int e = 0; e < 16; e++) v[e] *= rr;
        if (WIN)
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++)
#pragma unroll
                for (int e = 0; e < 4; e += 2) rope2f(v[s4 * 4 + e], v[s4 * 4 + e + 1], inv8[s4 * 2 + e / 2], seq + j);
#pragma unroll
        for (int st = 0; st < 2; st++) {
            uint32_t l4 = 0, h4 = 0;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                l4 |= (uint32_t)f32_e4m3(v[st * 8 + e]) << (8 * e);
                h4 |= (uint32_t)f32_e4m3(v[st * 8 + 4 + e]) << (8 * e);
            }
            qa[st][hh] = l4, qa[st][2 + hh] = h4;
        }
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int r = 16 * warp + g + 8 * hh;
#pragma unroll
        for (int cc = 0; cc < 4; cc++) sts32(qt + r * D + ((cc ^ ((r >> 1) & 3)) * 16) + 4 * t, (cc & 1) ? qa[cc >> 1][2 + hh] : qa[cc >> 1][hh]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const float lscale = ksc * a.qk_scale * a.sm_scale * 1.44269504f;

    float mx[2] = {-INFINITY, -INFINITY}, sm[2] = {0.f, 0.f};
    float o32[32];
#pragma unroll
    for (int i = 0; i < 32; i++) o32[i] = 0.f;

    constexpr int VKPW = TKV / 4, VLPK = 32 / VKPW, VCPL = 4 / VLPK;
    const int vkey = VKPW * warp + lane / VLPK, vpart = lane % VLPK;
    uint32_t vrd[VCPL], vwr0[VCPL], vwr1[VCPL];
#pragma unroll
    for (int q = 0; q < VCPL; q++) {
        const int cc = VCPL * vpart + q;
        vrd[q] = vkey * D + ((cc ^ ((vkey >> 1) & 3)) * 16);
        vwr0[q] = vt + vkey * 128 + (((2 * cc) ^ (vkey & 7)) * 16);
        vwr1[q] = vt + vkey * 128 + (((2 * cc + 1) ^ (vkey & 7)) * 16);
    }
    int st0 = 0;
    {
        int ngrp = 0;
        if constexpr (TKV == 64 && SV == 3)
        if (!WIN && pshift == 0) {
            const int kmax = min(k1, seq + 1);
            const int nfull = max(0, (kmax - k0) / TKV);
            ngrp = max(0, (nfull - SV) / SV);
        }
        for (int grp = 0; grp < ngrp; grp++) {
#pragma unroll
            for (int phs = 0; phs < SV; phs++) {
        const int st = SV * grp + phs;
        cp_wait<SV - 2>();
        __syncthreads();
        {
            const uint32_t so = ((phs + SV - 1) % SV) * STG8;
#pragma unroll
            for (int h = 0; h < TKV / 32; h++) {
                const size_t off = (size_t)(uint32_t)(h ? nxt.y : nxt.x) * (uint32_t)rowg;
                const uint32_t dst = dsto + so + h * 32 * D;
                cp16h(dst, kcp + off);
                cp16h(dst + TKV * D, vcp + off);
            }
            cp_commit();
        }
        {
            const int* pp = ptb + k0 + (st + SV) * TKV + gks;
            nxt = make_int2(pp[0], pp[32]);
        }
        const uint32_t kb = sbase + phs * STG8, vb = kb + TKV * D;
        const int pbase = k0 + st * TKV;
        vtrans8(vb, vt, warp, lane);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();

            uint32_t s16[TKV / 4];
            pinf(o32);
            wg_fence();
            wg_qk16(s16, sw64_desc(qt), sw64_desc(kb), 0);
            wg_qk16(s16, sw64_desc(qt + 32), sw64_desc(kb + 32), 1);
            wg_commit();
            wg_wait<0>();
            pin32(s16);
            const int jlo = 2 * warp, jhi = 2 * warp + 1;
            const int lo_max = WIN ? max(0, seq + jhi - WIN + 1) : 0;
            const bool interior = true;
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                if (!interior) {
                    const int j = 2 * warp + hh;
                    const int p = seq + j;
                    const int lo_j = WIN ? max(0, p - WIN + 1) : 0;
#pragma unroll
                    for (int n = 0; n < TKV / 8; n++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int kp = pbase + 8 * n + 2 * t + e;
                            if (kp < lo_j || kp > p || kp >= k1)
                                s16[2 * n + hh] = e ? (s16[2 * n + hh] & 0x0000FFFFu) | 0xFC000000u : (s16[2 * n + hh] & 0xFFFF0000u) | 0x0000FC00u;
                        }
                }
                uint32_t m2 = s16[hh];
#pragma unroll
                for (int n = 1; n < TKV / 8; n++) m2 = max_f16x2(m2, s16[2 * n + hh]);
                const float2 mf = unpack_f16(m2);
                float rowmax = fmaxf(mf.x, mf.y);
                rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 1));
                rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 2));
                const float mnew = fmaxf(mx[hh], rowmax * lscale);
                const float alpha = mnew == -INFINITY ? 1.f : ex2(mx[hh] - mnew);
                const float nm = mnew == -INFINITY ? 0.f : -mnew + 8.f;  // FA3 FP8 Max_offset 8: P <= 256 in E4M3
                float rs = 0.f;
                const uint32_t ls2 = pack_f16(lscale, lscale), nm2 = pack_f16(nm, nm);
                uint32_t acc2 = 0u;
#pragma unroll
                for (int n = 0; n < TKV / 8; n++) {
                    const uint32_t h = ex2_f16x2(fma_f16x2(s16[2 * n + hh], ls2, nm2));
                    s16[2 * n + hh] = h;
                    acc2 = add_f16x2(acc2, h);
                }
                {
                    const float2 f = unpack_f16(acc2);
                    rs = f.x + f.y;
                }
                sm[hh] = sm[hh] * alpha + rs;
                mx[hh] = mnew;
                if (alpha != 1.f) {
#pragma unroll
                    for (int n = 0; n < 8; n++) o32[4 * n + 2 * hh] *= alpha, o32[4 * n + 2 * hh + 1] *= alpha;
                }
            }
            {
                uint32_t pa[2][4];  // P (f16, unrounded sums above) -> E4M3 A fragments, k32 slab ks = keys 32ks..32ks+31
#pragma unroll
                for (int ks = 0; ks < 2; ks++)
#pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        pa[ks][hh] = e4m3x4_f16(s16[8 * ks + hh], s16[8 * ks + 2 + hh]);
                        pa[ks][2 + hh] = e4m3x4_f16(s16[8 * ks + 4 + hh], s16[8 * ks + 6 + hh]);
                    }
                pinf(o32);
                wg_fence();
                wg_pv8(o32, pa[0], sw64_desc(vt));
                wg_pv8(o32, pa[1], sw64_desc(vt + 32));
                wg_commit();
                wg_wait<0>();
                pinf(o32);
            }
            }
        }
        st0 = SV * ngrp;
    }
    for (int st = st0; st < nst; st++) {
        cp_wait<SV - 2>();
        __syncthreads();
        issue(st + SV - 1, ri, nxt);
        ri = (ri + STG8 == SV * STG8) ? 0 : ri + STG8;
        nxt = make_int2(row_of(st + SV, 0), row_of(st + SV, 1));
        const uint32_t kb = sbase + rc, vb = kb + TKV * D;
        rc = (rc + STG8 == SV * STG8) ? 0 : rc + STG8;
        const int pbase = k0 + st * TKV;
        vtrans8(vb, vt, warp, lane);  // out-of-range keys were zero-filled by cp.async
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();

            uint32_t s16[TKV / 4];
            pinf(o32);
            wg_fence();
            wg_qk16(s16, sw64_desc(qt), sw64_desc(kb), 0);
            wg_qk16(s16, sw64_desc(qt + 32), sw64_desc(kb + 32), 1);
            wg_commit();
            wg_wait<0>();
            pin32(s16);
            const int jlo = 2 * warp, jhi = 2 * warp + 1;
            const int lo_max = WIN ? max(0, seq + jhi - WIN + 1) : 0;
            const bool interior = pbase >= lo_max && pbase + TKV - 1 <= seq + jlo && pbase + TKV <= k1;
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                if (!interior) {
                    const int j = 2 * warp + hh;
                    const int p = seq + j;
                    const int lo_j = WIN ? max(0, p - WIN + 1) : 0;
#pragma unroll
                    for (int n = 0; n < TKV / 8; n++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int kp = pbase + 8 * n + 2 * t + e;
                            if (kp < lo_j || kp > p || kp >= k1)
                                s16[2 * n + hh] = e ? (s16[2 * n + hh] & 0x0000FFFFu) | 0xFC000000u : (s16[2 * n + hh] & 0xFFFF0000u) | 0x0000FC00u;
                        }
                }
                uint32_t m2 = s16[hh];
#pragma unroll
                for (int n = 1; n < TKV / 8; n++) m2 = max_f16x2(m2, s16[2 * n + hh]);
                const float2 mf = unpack_f16(m2);
                float rowmax = fmaxf(mf.x, mf.y);
                rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 1));
                rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 2));
                const float mnew = fmaxf(mx[hh], rowmax * lscale);
                const float alpha = mnew == -INFINITY ? 1.f : ex2(mx[hh] - mnew);
                const float nm = mnew == -INFINITY ? 0.f : -mnew + 8.f;  // FA3 FP8 Max_offset 8: P <= 256 in E4M3
                float rs = 0.f;
                const uint32_t ls2 = pack_f16(lscale, lscale), nm2 = pack_f16(nm, nm);
                uint32_t acc2 = 0u;
#pragma unroll
                for (int n = 0; n < TKV / 8; n++) {
                    const uint32_t h = ex2_f16x2(fma_f16x2(s16[2 * n + hh], ls2, nm2));
                    s16[2 * n + hh] = h;
                    acc2 = add_f16x2(acc2, h);
                }
                {
                    const float2 f = unpack_f16(acc2);
                    rs = f.x + f.y;
                }
                sm[hh] = sm[hh] * alpha + rs;
                mx[hh] = mnew;
                if (alpha != 1.f) {
#pragma unroll
                    for (int n = 0; n < 8; n++) o32[4 * n + 2 * hh] *= alpha, o32[4 * n + 2 * hh + 1] *= alpha;
                }
            }
            {
                uint32_t pa[2][4];  // P (f16, unrounded sums above) -> E4M3 A fragments, k32 slab ks = keys 32ks..32ks+31
#pragma unroll
                for (int ks = 0; ks < 2; ks++)
#pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        pa[ks][hh] = e4m3x4_f16(s16[8 * ks + hh], s16[8 * ks + 2 + hh]);
                        pa[ks][2 + hh] = e4m3x4_f16(s16[8 * ks + 4 + hh], s16[8 * ks + 6 + hh]);
                    }
                pinf(o32);
                wg_fence();
                wg_pv8(o32, pa[0], sw64_desc(vt));
                wg_pv8(o32, pa[1], sw64_desc(vt + 32));
                wg_commit();
                wg_wait<0>();
                pinf(o32);
            }
    }
    cp_wait<0>();
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int q = (2 * warp + hh) * G + g;
        // back to production's partial convention (P offset -6; VA: V / 256), so the merges are unchanged
        constexpr float OSC = VA ? 2.384185791015625e-07f : 6.103515625e-05f;
        float ss = sm[hh] * 6.103515625e-05f;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (t == 0) {
            float* m = mlp(q);
            m[0] = mx[hh], m[1] = ss;
        }
        if constexpr (PH) {
            uint32_t* dh = reinterpret_cast<uint32_t*>(a.po) + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * (D / 2);
#pragma unroll
            for (int n = 0; n < 8; n++) dh[4 * n + t] = pack_f16(o32[4 * n + 2 * hh] * OSC, o32[4 * n + 2 * hh + 1] * OSC);
        } else {
            float* dst = op(q);
#pragma unroll
            for (int n = 0; n < 8; n++) *reinterpret_cast<float2*>(dst + 8 * n + 2 * t) = make_float2(o32[4 * n + 2 * hh] * OSC, o32[4 * n + 2 * hh + 1] * OSC);
        }
    }
}




// ---- attn_v8 (A-ver, 2026-10-28): verify (q_len 8) full layers, page size 1, batch >= 16. One CTA = one request chunk and BOTH KV heads
// (whole 128-B K / V rows). Warp-specialized: warpgroups 0 / 1 consume KV head 0 / 1 (QK = SS wgmma, V^T double-buffered, lazy-offset
// softmax, FP8 PV whose 8 extra columns of e4m3 ones give the row sums, PV left in flight under the next tile's QK); warpgroup 2 produces
// (page rows + cp.async 16 B into a V8S-stage ring, full / empty mbarriers). P = 2^(s lscale - d), d = the row's running max at its last
// move minus OFF, moved only when a score passes d + 8 (P <= 256 in E4M3). Partials in production's convention (f16, offset -6).
constexpr int V8OFF = 7;  // SCH needs the 7-octave headroom (E4M3 subnormals are linear): DESIGN-ATTN-V10 section 4
constexpr int V8MAXB = 512;
constexpr int V8ST = 4 * TKV * D;   // stage: K h0, K h1, V h0, V h1 (64 keys x 64 B each, SW64)
constexpr int V8VT = 72 * 64;       // one V^T buffer: 64 dims + 8 rows of ones, 64 keys each
constexpr int v8_smem(int var) { return ((var & 32) ? 5 : 4) * (V8ST + 16) + 2 * QT + 4 * V8VT + 64; }
__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
    asm volatile("{\n.reg .pred p;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra LAB_WAIT;\n}" ::"r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory"); }
__device__ __forceinline__ uint32_t gt_f16x2(uint32_t a, uint32_t b) {  // 1 if either half of a > that half of b
    uint32_t r;
    asm("{ .reg .pred p, q; setp.gt.f16x2 p|q, %1, %2; or.pred p, p, q; selp.u32 %0, 1, 0, p; }" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ void wg_qk16z(uint32_t (&d)[16], uint64_t da, uint64_t db) {  // first k32: D = A B (fresh outputs)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1;"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
                 : "l"(da), "l"(db));
}
// 2^x on the FMA pipe (f16x2): x clamped to >= -14 (smaller P round to 0 in E4M3 anyway), n = round(x) by the 1536 magic add, 2^f on
// [-0.5, 0.5] by a degree-2 fit (rel err 2.3e-3), 2^n built in the exponent bits ((n + 15) << 10 per half, no borrow for n in [-14, 9])
__device__ __forceinline__ uint32_t ex2p_f16x2(uint32_t x) {
    x = max_f16x2(x, 0xCB00CB00u);
    const uint32_t t = add_f16x2(x, 0x66006600u);
    const uint32_t f = add_f16x2(x, add_f16x2(t, 0xE600E600u) ^ 0x80008000u);
    const uint32_t p = fma_f16x2(fma_f16x2(f, 0x33A133A1u, 0x39A139A1u), f, 0x3C003C00u);
    return mul_f16x2(p, (t - 0x65F165F1u) << 10);
}
__device__ __forceinline__ float f16r(float x) { return __half2float(__float2half_rn(x)); }
__device__ __forceinline__ uint32_t v8_lds32(uint32_t a) {
    uint32_t r;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
    return r;
}
__device__ __forceinline__ void wg_qk16rs(uint32_t (&d)[16], const uint32_t (&a)[4], uint64_t db, int scale_d) {  // A (Q, e4m3) from registers
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wg_pv9(float (&d)[36], const uint32_t (&a)[4], uint64_t db) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

template <int OFF, int VAR>
__global__ void __launch_bounds__(384, 2) attn_v8(Args a) {
    constexpr bool LOADONLY = VAR & 1, NOEXP = VAR & 2, LEANP = VAR & 4, TURN = VAR & 8, DEEP = VAR & 16, RES = VAR & 64, NOTR = VAR & 128, PT = VAR & 256, PT2 = VAR & 512, MERGE = VAR & 4096, QKA = VAR & 8192, MERGE2 = VAR & 16384, STAMP = VAR & 32768, NOPV = VAR & 65536, NOQK = VAR & 131072, DS1 = VAR & 262144, DS2 = VAR & 524288, EF = VAR & 1048576, STAMP2 = VAR & 2097152, AQ = VAR & 4194304, NOTR2 = VAR & 8388608, QKRS = VAR & 16777216, PF = VAR & 33554432, FS = VAR & 67108864;  // FS: flat split: G = gridDim.x CTAs over all requests' 64-key tiles (largest remainder), a request's CTAs each take ceil(tiles / n) tiles; partial slots a request in a.segc  // PF: QK(i) and PV(i-1) issued together, wait_group 1 retires the QK only, tile i's softmax runs under PV(i-1) (P double-buffered; the rare rescale behind its own wait_group 0)  // NOTR2: PT transposers skip the transpose work (ablation, wrong outputs); QKRS: Q as the QK wgmma's register A operand (no Q smem reads)  // AQ: only consumer warpgroup 1 runs the QK-ahead loop (its exponentials start ~500 cycles before warpgroup 0's each tile: the two MUFU bursts no longer overlap)  // DS1: WG1 starts 1000 cycles late (one-time phase offset); DS2: CTAs with (c >> 2) & 1 start 500 cycles late; EF: exponentials with the current offset before the running-max check (recomputed on the rare move); STAMP2: absolute clocks of tile 24 + %smid  // STAMP: per-phase %clock sums a warp into a.ws (diagnostic); NOPV / NOQK: wgmma ablations (wrong outputs)  // MERGE2: f16 partials + the request's last chunk merges them  // QKA (needs PT): QK(i + 1) issued under tile i's exponentials  // MERGE: fixed-reference atomic merge + last-CTA finalize
    constexpr int NPOLY = 2 * ((VAR >> 10) & 3);  // per row half: exponential pairs n < NPOLY on the FMA pipe (of 8)  // PT2: every producer warp loads and transposes its 16-key slice of tile i - 3
    constexpr bool PTX = PT || PT2;  // PT: producer warps 2-3 build V^T (loads by warps 0-1)  // NOTR: no V transpose / fence / WG barrier in the consumers (ablation)  // RES: rows folded into 16K (L2-resident gather: times the compute chain)
    constexpr int V8S = (VAR & 32) ? 5 : 4;  // ring stages
    asm volatile("griddepcontrol.wait;" ::: "memory");
    constexpr int L = 8;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    int b = blockIdx.y, c = blockIdx.x, chunk = a.chunk;
    const int tid = threadIdx.x, lane = tid & 31, wg = tid >> 7, w = (tid >> 5) & 3, g = lane >> 2, t = lane & 3;
    const int nq = HQ, rowg = HKV * D, qw = (2 * HQ + 2 * HKV) * D;
    const int z = wg & 1;  // the consumer warpgroup's KV head
    if constexpr (FS) {  // warp 0: the split of the G CTAs over the requests' 64-key tiles (largest remainder); every CTA computes the same assignment
        volatile int* fsv = reinterpret_cast<volatile int*>(smem_raw + V8S * V8ST + 2 * QT + 4 * V8VT + 16 * V8S + 48);
        if (tid < 32) {
            const int B = a.fs_batch, G = (int)gridDim.x, cl = (int)blockIdx.x;
            const int t0 = lane < B ? (a.seq_lens[lane] + L + TKV - 1) / TKV : 0, t1 = lane + 32 < B ? (a.seq_lens[lane + 32] + L + TKV - 1) / TKV : 0;
            int N = t0 + t1;
#pragma unroll
            for (int o = 16; o; o >>= 1) N += __shfl_xor_sync(0xffffffffu, N, o);
            const long long x0 = (long long)t0 * G, x1 = (long long)t1 * G;
            int n0 = (int)(x0 / N), n1 = (int)(x1 / N);
            const int f0 = (int)(x0 - (long long)n0 * N), f1 = (int)(x1 - (long long)n1 * N);
            if (t0 > 0 && n0 == 0) n0 = 1;
            if (t1 > 0 && n1 == 0) n1 = 1;
            int S = n0 + n1;
#pragma unroll
            for (int o = 16; o; o >>= 1) S += __shfl_xor_sync(0xffffffffu, S, o);
            int R = G - S;
            if (R > 0) {  // the R largest remainders get one more CTA (ties: the lower index)
                int r0 = 0, r1 = 0;
                for (int j = 0; j < 32; j++) {
                    const int g0 = __shfl_sync(0xffffffffu, f0, j), g1 = __shfl_sync(0xffffffffu, f1, j);
                    const bool e0 = j < B, e1 = j + 32 < B;
                    r0 += (e0 && (g0 > f0 || (g0 == f0 && j < lane))) + (e1 && (g1 > f0 || (g1 == f0 && j + 32 < lane)));
                    r1 += (e0 && (g0 > f1 || (g0 == f1 && j < lane + 32))) + (e1 && (g1 > f1 || (g1 == f1 && j + 32 < lane + 32)));
                }
                if (lane < B && r0 < R) n0++;
                if (lane + 32 < B && r1 < R) n1++;
            }
            while (R < 0) {  // more forced singles than CTAs (rare): the request with the most CTAs gives one up
                int m = max(n0, n1);
#pragma unroll
                for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
                const unsigned bl0 = __ballot_sync(0xffffffffu, n0 == m), bl1 = __ballot_sync(0xffffffffu, n1 == m);
                if (bl0) { if (lane == __ffs(bl0) - 1) n0--; }
                else if (lane == __ffs(bl1) - 1) n1--;
                R++;
            }
            n0 = min(n0, a.nchunk), n1 = min(n1, a.nchunk);
            int p0 = n0, p1 = n1;  // inclusive prefix sums (requests 0..31, then 32..63)
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y0 = __shfl_up_sync(0xffffffffu, p0, o), y1 = __shfl_up_sync(0xffffffffu, p1, o);
                if (lane >= o) p0 += y0, p1 += y1;
            }
            p1 += __shfl_sync(0xffffffffu, p0, 31);
            const int s0 = p0 - n0, s1 = p1 - n1;
            const unsigned h0 = __ballot_sync(0xffffffffu, n0 > 0 && s0 <= cl && cl < s0 + n0), h1 = __ballot_sync(0xffffffffu, n1 > 0 && s1 <= cl && cl < s1 + n1);
            const int l0 = h0 ? __ffs(h0) - 1 : 0, l1 = h1 ? __ffs(h1) - 1 : 0;
            const int ss = h0 ? __shfl_sync(0xffffffffu, s0, l0) : __shfl_sync(0xffffffffu, s1, l1);
            const int nn = h0 ? __shfl_sync(0xffffffffu, n0, l0) : __shfl_sync(0xffffffffu, n1, l1);
            if (lane == 0) fsv[0] = h0 ? l0 : (h1 ? l1 + 32 : -1), fsv[1] = cl - ss, fsv[2] = nn, fsv[3] = (h0 || h1) ? 1 : 0;
        }
        __syncthreads();
        if (!fsv[3]) return;  // beyond the assigned CTAs (the slot cap bound)
        b = fsv[0], c = fsv[1];
        const int nb = fsv[2];
        chunk = TKV * ((((a.seq_lens[b] + L + TKV - 1) / TKV) + nb - 1) / nb);
        if (c == 0 && tid == 0) a.segc[b] = nb;
    }
    const int seq = a.seq_lens[b];
    const int hi = seq + L;
    const int k1 = hi - c * chunk, k0 = max(0, k1 - chunk);
    auto gq = [&](int q) { return (q >> 3) * nq + G * z + (q & 7); };
    auto mlp = [&](int q) { return a.pml + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * 2; };
    asm volatile("griddepcontrol.launch_dependents;");
    if (k1 <= 0) {
        if (wg < 2) for (int i = tid & 127; i < L * G; i += 128) mlp(i)[0] = -INFINITY, mlp(i)[1] = 0.f;
        return;
    }
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem_raw);
    if (sb & 1023u) __trap();
    const uint32_t sq = sb + V8S * V8ST, svt = sq + 2 * QT, sbar = svt + 4 * V8VT;  // (V8S x 16 KB, Q tiles, V^T, barriers)  // full[s] at sbar + 8 s, empty[s] at sbar + 8 (V8S + s)
    const int nrel = k1 - k0, nst = (nrel + TKV - 1) / TKV;
    if (tid == 0)
    {
        for (int s2 = 0; s2 < V8S; s2++) mbar_init(sbar + 8 * s2, PT ? 64 : 128), mbar_init(sbar + 8 * (V8S + s2), PT ? 320 : PT2 ? 384 : 256);
        if constexpr (PTX) for (int s2 = 0; s2 < 2; s2++) mbar_init(sbar + 16 * V8S + 8 * s2, PT ? 64 : 128), mbar_init(sbar + 16 * V8S + 16 + 8 * s2, 256);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const float ksc = *a.k_scale, vsc = *a.v_scale;
    const __nv_bfloat16* qkv_b = a.qkv + (size_t)b * L * qw;
    if (wg < 2) {
        if (k1 == hi) {  // this chunk holds the 8 new tokens: write their (normed) K and V, FP8, before any producer copy
            const float rks = 1.f / ksc, rvs = 1.f / vsc;
#pragma unroll
            for (int q = 0; q < 2; q++) {
                const int j = w + 4 * q;
                const __nv_bfloat16* kin = qkv_b + (size_t)j * qw + (HQ + z) * D;
                const __nv_bfloat16* vin = kin + HKV * D;
                const float2 pk = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kin + 2 * lane));
                const float2 pv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vin + 2 * lane));
                const int64_t row = a.cache_loc[b * L + j];
                float x0 = pk.x, x1 = pk.y;
                float ss = x0 * x0 + x1 * x1;
#pragma unroll
                for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float r = rsqrtf(ss / D + EPS);
                x0 *= r, x1 *= r;
                uint8_t* kd = a.kc + (size_t)row * rowg + z * D;
                uint8_t* vd = a.vc + (size_t)row * rowg + z * D;
                kd[2 * lane] = f32_e4m3(x0 * rks), kd[2 * lane + 1] = f32_e4m3(x1 * rks);
                vd[2 * lane] = f32_e4m3(pv.x * rvs), vd[2 * lane + 1] = f32_e4m3(pv.y * rvs);
            }
        }
        const uint32_t qt = sq + z * QT;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {  // Q rows (token 2w + hh, head G z + g): rmsnorm, E4M3, SW64 A tile
            const __nv_bfloat16* qin = qkv_b + (size_t)(2 * w + hh) * qw + (G * z + g) * D;
            float v[16];
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) {
                const uint2 x = *reinterpret_cast<const uint2*>(qin + s4 * 16 + 4 * t);
                v[s4 * 4 + 0] = __uint_as_float(x.x << 16), v[s4 * 4 + 1] = __uint_as_float(x.x & 0xffff0000u);
                v[s4 * 4 + 2] = __uint_as_float(x.y << 16), v[s4 * 4 + 3] = __uint_as_float(x.y & 0xffff0000u);
            }
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 16; e++) ss += v[e] * v[e];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            const float rr = rsqrtf(ss / D + EPS);
            const int r = 16 * w + g + 8 * hh;
#pragma unroll
            for (int cc = 0; cc < 4; cc++) {
                uint32_t x = 0;
#pragma unroll
                for (int e = 0; e < 4; e++) x |= (uint32_t)f32_e4m3(v[cc * 4 + e] * rr) << (8 * e);
                sts32(qt + r * D + ((cc ^ ((r >> 1) & 3)) * 16) + 4 * t, x);
            }
        }
        {  // rows 64..71 of both V^T buffers of this head: e4m3 ones, so the PV wgmma also produces the row sums
            const uint32_t v0 = svt + z * 2 * V8VT + 64 * 64 + 4 * (tid & 127);
            sts32(v0, 0x38383838u), sts32(v0 + V8VT, 0x38383838u);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (PT2 && wg == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
        constexpr int LAG = V8S - 1;
        const int pw = (tid >> 5) & 3, ln = lane;
        const int pt = tid - 256, kq = pt >> 3, cc = pt & 7, lkey = 4 * pw + (ln & 3) + 16 * ((ln >> 2) & 3);
        const uint32_t dko = (cc >> 2) * (TKV * D) + kq * D + (((cc & 3) ^ ((kq >> 1) & 3)) << 4);
        const uint8_t* kcp = a.kc + cc * 16;
        const uint8_t* vcp = a.vc + cc * 16;
        const int* ptl = a.page_table + (size_t)b * a.max_pages + k0 + lkey;
        auto rowl = [&](int i2) { return (ln < 16 && i2 < nst && i2 * TKV + lkey < nrel) ? ptl[i2 * TKV] : -1; };
        auto trans = [&](int j) {  // tile j's V (both heads) -> V^T[j & 1], this warp's 16-key slice; then the stage is free
            const int sj = j % V8S;
            mbar_wait(sbar + 8 * sj, (j / V8S) & 1);
            if constexpr (!LOADONLY) {
                if (j >= 2) mbar_wait(sbar + 16 * V8S + 16 + 8 * (j & 1), ((j >> 1) + 1) & 1);
                const uint32_t so = sb + sj * V8ST;
#pragma unroll
                for (int hz = 0; hz < 2; hz++) vtrans8(so + 2 * TKV * D + hz * TKV * D, svt + hz * 2 * V8VT + (j & 1) * V8VT, pw, lane);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbar_arrive(sbar + 16 * V8S + 8 * (j & 1));
            }
            mbar_arrive(sbar + 8 * (V8S + sj));
        };
        int nx = rowl(0), st = 0;
        uint32_t ph = 0;
        for (int i = 0; i < nst; i++) {
            const int cur = nx;
            nx = rowl(i + 1);
            if (i >= V8S) mbar_wait(sbar + 8 * (V8S + st), ph ^ 1);
            const uint32_t so = sb + st * V8ST + dko;
#pragma unroll
            for (int m = 0; m < 4; m++) {
                const int rw = __shfl_sync(0xffffffffu, cur, (ln >> 3) + 4 * m);
                const bool in = rw >= 0;
                const uint32_t rr = RES ? (uint32_t)rw & 16383u : (uint32_t)rw;
                const size_t off = in ? (size_t)rr * 128u : 0;
                cp16z(so + 1024 * m, kcp + off, in);
                cp16z(so + 2 * TKV * D + 1024 * m, vcp + off, in);
            }
            cp_arrive(sbar + 8 * st);
            if (++st == V8S) st = 0, ph ^= 1;
            if (i >= LAG) trans(i - LAG);
        }
        for (int j = max(0, nst - LAG); j < nst; j++) trans(j);
        cp_wait<0>();
        return;
    }
    if (PT && wg == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
        const int pw = (tid >> 5) & 3, ln = lane;
        if (pw < 2) {  // loaders: 64 threads, chunk cc of keys kq + 8 m (kq = 4 pw + (ln >> 3)); lane l holds key 4 pw + (l & 3) + 8 (l >> 2)'s row
            const int pt = tid - 256, kq = pt >> 3, cc = pt & 7, lkey = 4 * pw + (ln & 3) + 8 * (ln >> 2);
            const uint32_t dko = (cc >> 2) * (TKV * D) + kq * D + (((cc & 3) ^ ((kq >> 1) & 3)) << 4);
            const uint8_t* kcp = a.kc + cc * 16;
            const uint8_t* vcp = a.vc + cc * 16;
            const int* ptl = a.page_table + (size_t)b * a.max_pages + k0 + lkey;
            auto rowl = [&](int i2) { return (i2 < nst && i2 * TKV + lkey < nrel) ? ptl[i2 * TKV] : -1; };
            int nx = rowl(0), st = 0;
            uint32_t ph = 0;
            for (int i = 0; i < nst; i++) {
                const int cur = nx;
                nx = rowl(i + 1);
                if (i >= V8S) mbar_wait(sbar + 8 * (V8S + st), ph ^ 1);
                const uint32_t so = sb + st * V8ST + dko;
#pragma unroll
                for (int m = 0; m < 8; m++) {
                    const int rw = __shfl_sync(0xffffffffu, cur, (ln >> 3) + 4 * m);
                    const bool in = rw >= 0;
                    const uint32_t rr = RES ? (uint32_t)rw & 16383u : (uint32_t)rw;
                    const size_t off = in ? (size_t)rr * 128u : 0;
                    cp16z(so + 512 * m, kcp + off, in);
                    cp16z(so + 2 * TKV * D + 512 * m, vcp + off, in);
                }
                cp_arrive(sbar + 8 * st);
                if (++st == V8S) st = 0, ph ^= 1;
            }
            cp_wait<0>();
        } else {  // transposers: V(j) of both heads -> V^T[j & 1] (warp tw: key slices 2 tw, 2 tw + 1), then the stage is free for the loaders
            const int tw = pw - 2;
            int st = 0;
            uint32_t ph = 0;
            for (int j = 0; j < nst; j++) {
                mbar_wait(sbar + 8 * st, ph);
                if constexpr (!LOADONLY) {
                    if (j >= 2) mbar_wait(sbar + 16 * V8S + 16 + 8 * (j & 1), ((j >> 1) + 1) & 1);
                    const uint32_t so = sb + st * V8ST;
                    if constexpr (!NOTR2) {
#pragma unroll
                    for (int hz = 0; hz < 2; hz++)
#pragma unroll
                        for (int sl = 0; sl < 2; sl++) vtrans8(so + 2 * TKV * D + hz * TKV * D, svt + hz * 2 * V8VT + (j & 1) * V8VT, 2 * tw + sl, lane);
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbar_arrive(sbar + 16 * V8S + 8 * (j & 1));
                }
                mbar_arrive(sbar + 8 * (V8S + st));
                if (++st == V8S) st = 0, ph ^= 1;
            }
        }
        return;
    }
    if (wg == 2) {  // producer: page rows and cp.async, one 16-B chunk of a key's 128-B row a lane; keys kq + 16 m
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
        const int pt = tid - 256, kq = pt >> 3, cc = pt & 7;
        const uint32_t dko = (cc >> 2) * (TKV * D) + kq * D + (((cc & 3) ^ ((kq >> 1) & 3)) << 4);
        const uint8_t* kcp = a.kc + cc * 16;
        const uint8_t* vcp = a.vc + cc * 16;
        const int* ptb = a.page_table + (size_t)b * a.max_pages + k0 + kq;
        if constexpr (DEEP) {  // page rows PD tiles ahead: lane l < 16 of a producer warp loads key 4 wp + (l & 3) + 16 (l >> 2), shuffled out
            constexpr int PD = 6;
            const int ln = pt & 31, lkey = 4 * (pt >> 5) + (ln & 3) + 16 * ((ln >> 2) & 3);
            const int* ptl = a.page_table + (size_t)b * a.max_pages + k0 + lkey;
            auto rowl = [&](int i2) { return (ln < 16 && i2 < nst && i2 * TKV + lkey < nrel) ? ptl[i2 * TKV] : -1; };
            int q[PD];
#pragma unroll
            for (int p2 = 0; p2 < PD; p2++) q[p2] = rowl(p2);
            int st = 0;
            uint32_t ph = 0;
            for (int i = 0; i < nst; i++) {
                const int cur = q[0];
#pragma unroll
                for (int p2 = 0; p2 < PD - 1; p2++) q[p2] = q[p2 + 1];
                q[PD - 1] = rowl(i + PD);
                if (i >= V8S) mbar_wait(sbar + 8 * (V8S + st), ph ^ 1);
                const uint32_t so = sb + st * V8ST + dko;
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const int rw = __shfl_sync(0xffffffffu, cur, (ln >> 3) + 4 * m);
                    const bool in = rw >= 0;
                    const size_t off = in ? (size_t)(uint32_t)rw * 128u : 0;
                    cp16z(so + 1024 * m, kcp + off, in);
                    cp16z(so + 2 * TKV * D + 1024 * m, vcp + off, in);
                }
                cp_arrive(sbar + 8 * st);
                if (++st == V8S) st = 0, ph ^= 1;
            }
        } else if constexpr (LEANP) {
        const int nfull = nrel / TKV;  // tiles with all 64 keys in range: no predicates (only a request's first chunk can end in a partial tile)
        auto rows = [&](int i2, int (&r)[4]) {
            if (i2 < nfull) {
#pragma unroll
                for (int m = 0; m < 4; m++) r[m] = ptb[i2 * TKV + 16 * m];
            } else {
#pragma unroll
                for (int m = 0; m < 4; m++) r[m] = i2 * TKV + kq + 16 * m < nrel ? ptb[i2 * TKV + 16 * m] : -1;
            }
        };
        int nx[4];
        rows(0, nx);
        int st = 0;
        uint32_t ph = 0;
        for (int i = 0; i < nst; i++) {
            int cur[4];
#pragma unroll
            for (int m = 0; m < 4; m++) cur[m] = nx[m];
            if (i + 1 < nst) rows(i + 1, nx);
            if (i >= V8S) mbar_wait(sbar + 8 * (V8S + st), ph ^ 1);
            const uint32_t so = sb + st * V8ST + dko;
            if (i < nfull) {
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const uint32_t rw = RES ? (uint32_t)cur[m] & 16383u : (uint32_t)cur[m];
                    cp16(so + 1024 * m, kcp + (size_t)rw * 128u);
                    cp16(so + 2 * TKV * D + 1024 * m, vcp + (size_t)rw * 128u);
                }
            } else {
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const bool in = cur[m] >= 0;
                    const size_t off = in ? (size_t)(uint32_t)cur[m] * (uint32_t)rowg : 0;
                    cp16z(so + 1024 * m, kcp + off, in);
                    cp16z(so + 2 * TKV * D + 1024 * m, vcp + off, in);
                }
            }
            cp_arrive(sbar + 8 * st);
            if (++st == V8S) st = 0, ph ^= 1;
        }
        } else {
        int nx[4];
#pragma unroll
        for (int m = 0; m < 4; m++) nx[m] = kq + 16 * m < nrel ? ptb[16 * m] : -1;
        int st = 0;
        uint32_t ph = 0;
        for (int i = 0; i < nst; i++) {
            int cur[4];
#pragma unroll
            for (int m = 0; m < 4; m++) cur[m] = nx[m];
            if (i + 1 < nst)
#pragma unroll
                for (int m = 0; m < 4; m++) nx[m] = (i + 1) * TKV + kq + 16 * m < nrel ? ptb[(i + 1) * TKV + 16 * m] : -1;
            if (i >= V8S) mbar_wait(sbar + 8 * (V8S + st), ph ^ 1);
            const uint32_t so = sb + st * V8ST + dko;
#pragma unroll
            for (int m = 0; m < 4; m++) {
                const bool in = cur[m] >= 0;
                const size_t off = in ? (size_t)(uint32_t)cur[m] * (uint32_t)rowg : 0;
                cp16z(so + 1024 * m, kcp + off, in);
                cp16z(so + 2 * TKV * D + 1024 * m, vcp + off, in);
            }
            cp_arrive(sbar + 8 * st);
            if (++st == V8S) st = 0, ph ^= 1;
        }
        }
        cp_wait<0>();
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;");
    const uint32_t qt = sq + z * QT, vtz = svt + z * 2 * V8VT, kz = z * TKV * D, vz = 2 * TKV * D + z * TKV * D;
    uint32_t qa[2][4];
    if constexpr (QKRS) {
#pragma unroll
        for (int ks = 0; ks < 2; ks++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int r = 16 * w + g + 8 * (j & 1), cc = 2 * ks + (j >> 1);
                qa[ks][j] = v8_lds32(qt + r * D + ((cc ^ ((r >> 1) & 3)) << 4) + 4 * t);
            }
    } else {
#pragma unroll
        for (int ks = 0; ks < 2; ks++)
#pragma unroll
            for (int j = 0; j < 4; j++) qa[ks][j] = 0u;
    }
    const float lscale = ksc * a.qk_scale * a.sm_scale * 1.44269504f;
    const uint32_t ls2 = pack_f16(8.f * lscale, 8.f * lscale);
    const float rls = 1.f / lscale;
    float o[36];
#pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float dr[2] = {0.f, 0.f}, dlim[2] = {-INFINITY, -INFINITY};  // row offset d (log2, f16-exact); raw-score threshold (d + 8) / lscale
    uint32_t nd2[2] = {0x64386438u, 0x64386438u}, thr2[2] = {0xFC00FC00u, 0xFC00FC00u}, run[2] = {0xFC00FC00u, 0xFC00FC00u};
    uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    int st = 0;
    uint32_t ph = 0, vb = 0;
    uint32_t tsum[6] = {0u, 0u, 0u, 0u, 0u, 0u}, tl = 0u;
    auto clk = [] { uint32_t r; asm volatile("mov.u32 %0, %%clock;" : "=r"(r)); return r; };
    if constexpr (STAMP) tl = clk();
    auto stamp = [&](int k) { if constexpr (STAMP) { const uint32_t t = clk(); tsum[k] += t - tl; tl = t; } };
    uint32_t tw2 = 0u, te2 = 0u;
    if constexpr (DS1) {
        const uint32_t off = (z ? 1000u : 0u) + ((DS2 && ((c >> 2) & 1)) ? 500u : 0u);
        if (off) { const uint32_t t0 = clk(); while (clk() - t0 < off) {} }
    }
    if constexpr (PF) {
        static_assert(PT && !TURN && !LOADONLY && !QKA && !AQ && !EF && !NOPV && !NOQK, "PF: plain PT consumers");
        uint32_t pb[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
        auto pfstep = [&](const int i, uint32_t (&pc)[2][4], uint32_t (&pp)[2][4]) {  // pc: P(i) written here; pp: P(i - 1), read by PV(i - 1)
            const uint32_t so = sb + st * V8ST;
            mbar_wait(sbar + 8 * st, ph);
            stamp(0);
            uint32_t s16[TKV / 4];
            wg_fence();  // orders the exps' writes of pp before PV(i - 1) reads them
            if constexpr (QKRS) {
                wg_qk16rs(s16, qa[0], sw64_desc(so + kz), 0);
                wg_qk16rs(s16, qa[1], sw64_desc(so + kz + 32), 1);
            } else {
                wg_qk16z(s16, sw64_desc(qt), sw64_desc(so + kz));
                wg_qk16(s16, sw64_desc(qt + 32), sw64_desc(so + kz + 32), 1);
            }
            wg_commit();
            if (i > 0) {
                mbar_wait(sbar + 16 * V8S + 8 * (vb ^ 1), ((i - 1) >> 1) & 1);  // the transposers' V^T of tile i - 1
                wg_pv9(o, pp[0], sw64_desc(vtz + (vb ^ 1) * V8VT));
                wg_pv9(o, pp[1], sw64_desc(vtz + (vb ^ 1) * V8VT + 32));
                wg_commit();
                wg_wait<1>();  // QK(i) done; PV(i - 1) stays in flight under this tile's softmax (o is not touched below)
            } else {
                wg_wait<0>();
            }
            pin32(s16);
    #pragma unroll
            for (int e = 0; e < 8; e++) asm volatile("" ::"r"(pc[e >> 2][e & 3]) : "memory");  // P(i - 2) (pc) was PV(i - 2)'s operand: free only now
            stamp(1);
            mbar_arrive(sbar + 8 * (V8S + st));  // K of the stage consumed (QK(i) done)
            if (i >= 2) mbar_arrive(sbar + 16 * V8S + 16 + 8 * vb);  // PV(i - 2) retired: V^T[i & 1] free
            const int pbase = k0 + i * TKV;
            if (!(pbase + TKV - 1 <= seq + 2 * w && pbase + TKV <= k1)) {
    #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const int p = seq + 2 * w + hh;
    #pragma unroll
                    for (int n = 0; n < TKV / 8; n++)
    #pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int kp = pbase + 8 * n + 2 * t + e;
                            if (kp > p || kp >= k1)
                                s16[2 * n + hh] = e ? (s16[2 * n + hh] & 0x0000FFFFu) | 0xFC000000u : (s16[2 * n + hh] & 0xFFFF0000u) | 0x0000FC00u;
                        }
                }
            }
            uint32_t mv = 0;
    #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                uint32_t m = run[hh];
    #pragma unroll
                for (int n = 0; n < TKV / 8; n += 2) m = max_f16x2(m, max_f16x2(s16[2 * n + hh], s16[2 * n + 2 + hh]));
                run[hh] = m;
                mv |= gt_f16x2(m, thr2[hh]);
            }
            if (__any_sync(0xffffffffu, mv)) {  // rare: every PV must land before O is rescaled
                wg_wait<0>();
                pinf(o);
    #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const float2 f = unpack_f16(run[hh]);
                    float rm = fmaxf(f.x, f.y);
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
                    if (rm > dlim[hh]) {
                        const float dn = rintf(8.f * (rm * lscale - (float)OFF)) * 0.125f;
                        const float al = ex2(dr[hh] - dn);
    #pragma unroll
                        for (int n = 0; n < 9; n++) o[4 * n + 2 * hh] *= al, o[4 * n + 2 * hh + 1] *= al;
                        dr[hh] = dn;
                        nd2[hh] = pack_f16(1080.f - 8.f * dn, 1080.f - 8.f * dn);
                        dlim[hh] = f16r((dn + 8.f) * rls);
                        thr2[hh] = pack_f16(dlim[hh], dlim[hh]);
                    }
                }
                pinf(o);
            }
            stamp(2);
    #pragma unroll
            for (int hh = 0; hh < 2; hh++)
    #pragma unroll
                for (int n = 0; n < TKV / 8; n++) s16[2 * n + hh] = ex2_f16x2(fma_f16x2(s16[2 * n + hh], ls2, nd2[hh]));
    #pragma unroll
            for (int ks = 0; ks < 2; ks++)
    #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    pc[ks][hh] = e4m3x4_f16(s16[8 * ks + hh], s16[8 * ks + 2 + hh]);
                    pc[ks][2 + hh] = e4m3x4_f16(s16[8 * ks + 4 + hh], s16[8 * ks + 6 + hh]);
                }
            stamp(3);
            if (++st == V8S) st = 0, ph ^= 1;
            vb ^= 1;
            stamp(5);
        };
        pinf(o);
        pfstep(0, pa, pb);
        for (int i = 1; i < nst; i += 2) {
            pfstep(i, pb, pa);
            if (i + 1 < nst) pfstep(i + 1, pa, pb);
        }
        {  // the last tile's PV
            const int li = nst - 1;
            const uint32_t vl = (uint32_t)(li & 1);
            mbar_wait(sbar + 16 * V8S + 8 * vl, (li >> 1) & 1);
            wg_fence();
            if (li & 1) {
                wg_pv9(o, pb[0], sw64_desc(vtz + vl * V8VT));
                wg_pv9(o, pb[1], sw64_desc(vtz + vl * V8VT + 32));
            } else {
                wg_pv9(o, pa[0], sw64_desc(vtz + vl * V8VT));
                wg_pv9(o, pa[1], sw64_desc(vtz + vl * V8VT + 32));
            }
            wg_commit();
        }
    } else if (QKA || (AQ && z == 1)) {
    if constexpr (QKA || AQ) static_assert(PT && !TURN && !LOADONLY, "QKA / AQ: PT consumers only");
        uint32_t sA[TKV / 4], sB[TKV / 4];
        int sq1 = 0, sti = 0;  // stage of the next QK's tile, stage of the current tile
        uint32_t pq1 = 0;
        auto issue_qk = [&](uint32_t (&sx)[TKV / 4]) {
            mbar_wait(sbar + 8 * sq1, pq1);
            const uint32_t so1 = sb + sq1 * V8ST;
            wg_fence();
            wg_qk16z(sx, sw64_desc(qt), sw64_desc(so1 + kz));
            wg_qk16(sx, sw64_desc(qt + 32), sw64_desc(so1 + kz + 32), 1);
            wg_commit();
            if (++sq1 == V8S) sq1 = 0, pq1 ^= 1;
        };
        auto step = [&](int i, uint32_t (&s16)[TKV / 4], uint32_t (&sn)[TKV / 4]) {
            const uint32_t vt = vtz + (i & 1) * V8VT;
            wg_wait<0>();  // QK(i) and PV(i - 1)
#pragma unroll
            for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3])::"memory");
            pinf(o);
            pin32(s16);
            mbar_arrive(sbar + 8 * (V8S + sti));
            if (++sti == V8S) sti = 0;
            if (i >= 1) mbar_arrive(sbar + 16 * V8S + 16 + 8 * ((i - 1) & 1));
            const int pbase = k0 + i * TKV;
            if (!(pbase + TKV - 1 <= seq + 2 * w && pbase + TKV <= k1)) {
    #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const int p = seq + 2 * w + hh;
    #pragma unroll
                    for (int n = 0; n < TKV / 8; n++)
    #pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int kp = pbase + 8 * n + 2 * t + e;
                            if (kp > p || kp >= k1)
                                s16[2 * n + hh] = e ? (s16[2 * n + hh] & 0x0000FFFFu) | 0xFC000000u : (s16[2 * n + hh] & 0xFFFF0000u) | 0x0000FC00u;
                        }
                }
            }
            uint32_t mv = 0;
    #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                uint32_t m = run[hh];
    #pragma unroll
                for (int n = 0; n < TKV / 8; n += 2) m = max_f16x2(m, max_f16x2(s16[2 * n + hh], s16[2 * n + 2 + hh]));
                run[hh] = m;
                mv |= gt_f16x2(m, thr2[hh]);
            }
            if (__any_sync(0xffffffffu, mv)) {  // rare: a row's max passed d + 8 (or its first finite score): move d, rescale O and the sums
    #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const float2 f = unpack_f16(run[hh]);
                    float rm = fmaxf(f.x, f.y);
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
                    if (rm > dlim[hh]) {
                        const float dn = rintf(8.f * (rm * lscale - (float)OFF)) * 0.125f;
                        const float al = ex2(dr[hh] - dn);
    #pragma unroll
                        for (int n = 0; n < 9; n++) o[4 * n + 2 * hh] *= al, o[4 * n + 2 * hh + 1] *= al;
                        dr[hh] = dn;
                        nd2[hh] = pack_f16(1080.f - 8.f * dn, 1080.f - 8.f * dn);
                        dlim[hh] = f16r((dn + 8.f) * rls);
                        thr2[hh] = pack_f16(dlim[hh], dlim[hh]);
                    }
                }
            }
            if (i + 1 < nst) issue_qk(sn);  // after the rare O rescale: nothing touches o while this QK is in flight
            {  // exponentials straight into the P fragments: S is not written while the next QK is in flight (C7515)
                auto ex = [&](uint32_t x, int hh) { return ex2_f16x2(fma_f16x2(x, ls2, nd2[hh])); };
#pragma unroll
                for (int ks = 0; ks < 2; ks++)
#pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        pa[ks][hh] = e4m3x4_f16(ex(s16[8 * ks + hh], hh), ex(s16[8 * ks + 2 + hh], hh));
                        pa[ks][2 + hh] = e4m3x4_f16(ex(s16[8 * ks + 4 + hh], hh), ex(s16[8 * ks + 6 + hh], hh));
                    }
            }
            mbar_wait(sbar + 16 * V8S + 8 * (i & 1), (i >> 1) & 1);
            pinf(o);
            wg_fence();
            wg_pv9(o, pa[0], sw64_desc(vt));
            wg_pv9(o, pa[1], sw64_desc(vt + 32));
            wg_commit();
        };
        pinf(o);  // the zero init stays here: sunk into the first QK's pipeline stage it serializes every wgmma (C7515)
        issue_qk(sA);
        for (int i = 0; i < nst; i += 2) {
            step(i, sA, sB);
            if (i + 1 < nst) step(i + 1, sB, sA);
        }
    } else {
        const uint32_t dq_lo = (uint32_t)(sw64_desc(qt) & 0xffffffffu), dk_lo = (uint32_t)(sw64_desc(sb + kz) & 0xffffffffu), dv_lo = (uint32_t)(sw64_desc(vtz) & 0xffffffffu);
        const uint32_t dhi = (uint32_t)(sw64_desc(0) >> 32);
        auto mk = [&](uint32_t lo) { return ((uint64_t)dhi << 32) | lo; };
        int i = 0;
        for (;;) {
#pragma unroll
            for (int j = 0; j < 4; j++) {  // UNR: 4x over the V8S = 4 stage ring, stage / parity / V^T buffer static
 // nst >= 1 (k1 > k0): no zero-trip path into the epilogue, whose o reads would land before the last PV's wait (C7514)
            const uint32_t so = sb + j * V8ST;
            mbar_wait(sbar + 8 * j, ph);
            if constexpr (LOADONLY) {
                mbar_arrive(sbar + 8 * (V8S + j));
                continue;
            }
            stamp(0);
            uint32_t s16[TKV / 4];
            if constexpr (NOQK) {
#pragma unroll
                for (int e = 0; e < TKV / 4; e++) asm volatile("mov.b32 %0, 0;" : "=r"(s16[e]));
            } else if constexpr (QKRS) {
            wg_fence();
            wg_qk16rs(s16, qa[0], mk(dk_lo + j * (V8ST >> 4)), 0);
            wg_qk16rs(s16, qa[1], mk(dk_lo + j * (V8ST >> 4) + 2), 1);
            wg_commit();
            } else {
            wg_fence();  // (o is not touched here: PV(i - 1) may still be accumulating into it)
            wg_qk16z(s16, mk(dq_lo), mk(dk_lo + j * (V8ST >> 4)));
            wg_qk16(s16, mk(dq_lo + 2), mk(dk_lo + j * (V8ST >> 4) + 2), 1);
            wg_commit();
            }
            const uint32_t vt = vtz + (j & 1) * V8VT;
            if constexpr (!NOTR && !PTX) {
                vtrans8(so + vz, vt, w, lane);  // V^T[vb]: its last reader PV(i - 2) finished at tile i - 1's wait
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                nbar(1 + z, 128);  // every warp's V^T rows written
            }
            wg_wait<0>();  // QK(i) and PV(i - 1) done (one wait: a wait<1> for PV(i - 1) alone made ptxas serialize every wgmma, C7514)
    #pragma unroll
            for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3])::"memory");
            pinf(o);
            pin32(s16);
            stamp(1);
            mbar_arrive(sbar + 8 * (V8S + j));  // K (QK done) and V (transposed) of the stage consumed
            if constexpr (PTX) if (i >= 1) mbar_arrive(sbar + 16 * V8S + 16 + 8 * ((j & 1) ^ 1));  // PV(i - 1) done: V^T[(i - 1) & 1] free
            const int pbase = k0 + i * TKV;
            if (!(pbase + TKV - 1 <= seq + 2 * w && pbase + TKV <= k1)) {
    #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const int p = seq + 2 * w + hh;
    #pragma unroll
                    for (int n = 0; n < TKV / 8; n++)
    #pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int kp = pbase + 8 * n + 2 * t + e;
                            if (kp > p || kp >= k1)
                                s16[2 * n + hh] = e ? (s16[2 * n + hh] & 0x0000FFFFu) | 0xFC000000u : (s16[2 * n + hh] & 0xFFFF0000u) | 0x0000FC00u;
                        }
                }
            }
            if constexpr (EF) {  // exponentials with the current offset first (the MUFU stream starts right after the QK wait); the max check after
                auto expall = [&] {
    #pragma unroll
                    for (int ks = 0; ks < 2; ks++)
    #pragma unroll
                        for (int hh = 0; hh < 2; hh++) {
                            pa[ks][hh] = e4m3x4_f16(ex2_f16x2(fma_f16x2(s16[8 * ks + hh], ls2, nd2[hh])), ex2_f16x2(fma_f16x2(s16[8 * ks + 2 + hh], ls2, nd2[hh])));
                            pa[ks][2 + hh] = e4m3x4_f16(ex2_f16x2(fma_f16x2(s16[8 * ks + 4 + hh], ls2, nd2[hh])), ex2_f16x2(fma_f16x2(s16[8 * ks + 6 + hh], ls2, nd2[hh])));
                        }
                };
                if constexpr (STAMP2) tw2 = clk();
                expall();
                stamp(2);
                uint32_t mv = 0;
    #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    uint32_t m = run[hh];
    #pragma unroll
                    for (int n = 0; n < TKV / 8; n += 2) m = max_f16x2(m, max_f16x2(s16[2 * n + hh], s16[2 * n + 2 + hh]));
                    run[hh] = m;
                    mv |= gt_f16x2(m, thr2[hh]);
                }
                if (__any_sync(0xffffffffu, mv)) {  // rare: move d, rescale O and the sums, redo this tile's P at the new offset
    #pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        const float2 f = unpack_f16(run[hh]);
                        float rm = fmaxf(f.x, f.y);
                        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
                        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
                        if (rm > dlim[hh]) {
                            const float dn = rintf(8.f * (rm * lscale - (float)OFF)) * 0.125f;
                            const float al = ex2(dr[hh] - dn);
    #pragma unroll
                            for (int n = 0; n < 9; n++) o[4 * n + 2 * hh] *= al, o[4 * n + 2 * hh + 1] *= al;
                            dr[hh] = dn;
                            nd2[hh] = pack_f16(1080.f - 8.f * dn, 1080.f - 8.f * dn);
                            dlim[hh] = f16r((dn + 8.f) * rls);
                            thr2[hh] = pack_f16(dlim[hh], dlim[hh]);
                        }
                    }
                    expall();
                }
                if constexpr (STAMP2) te2 = clk();
            } else {
            uint32_t mv = 0;
    #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                uint32_t m = run[hh];
    #pragma unroll
                for (int n = 0; n < TKV / 8; n += 2) m = max_f16x2(m, max_f16x2(s16[2 * n + hh], s16[2 * n + 2 + hh]));
                run[hh] = m;
                mv |= gt_f16x2(m, thr2[hh]);
            }
            if (__any_sync(0xffffffffu, mv)) {  // rare: a row's max passed d + 8 (or its first finite score): move d, rescale O and the sums
    #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const float2 f = unpack_f16(run[hh]);
                    float rm = fmaxf(f.x, f.y);
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
                    if (rm > dlim[hh]) {
                        const float dn = rintf(8.f * (rm * lscale - (float)OFF)) * 0.125f;
                        const float al = ex2(dr[hh] - dn);
    #pragma unroll
                        for (int n = 0; n < 9; n++) o[4 * n + 2 * hh] *= al, o[4 * n + 2 * hh + 1] *= al;
                        dr[hh] = dn;
                        nd2[hh] = pack_f16(1080.f - 8.f * dn, 1080.f - 8.f * dn);
                        dlim[hh] = f16r((dn + 8.f) * rls);
                        thr2[hh] = pack_f16(dlim[hh], dlim[hh]);
                    }
                }
            }
            stamp(2);
            if constexpr (TURN) asm volatile("bar.sync %0, 256;" ::"r"(3 + z) : "memory");  // my turn on the MUFU
            if constexpr (STAMP2) tw2 = clk();
    #pragma unroll
            for (int hh = 0; hh < 2; hh++)
    #pragma unroll
                for (int n = 0; n < TKV / 8; n++)  // SCH: f16 1024 + round(8 x + 56), clamped below: the low byte is the e4m3 code
                    s16[2 * n + hh] = max_f16x2(fma_f16x2(s16[2 * n + hh], ls2, nd2[hh]), 0x64006400u);
    #pragma unroll
            for (int ks = 0; ks < 2; ks++)
    #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    pa[ks][hh] = __byte_perm(s16[8 * ks + hh], s16[8 * ks + 2 + hh], 0x6420);
                    pa[ks][2 + hh] = __byte_perm(s16[8 * ks + 4 + hh], s16[8 * ks + 6 + hh], 0x6420);
                }
            if constexpr (STAMP2) te2 = clk();
            }
            if constexpr (TURN) if (z == 0 || i + 1 < nst) asm volatile("bar.arrive %0, 256;" ::"r"(4 - z) : "memory");  // the other warpgroup's turn
            stamp(3);
            if constexpr (PTX) mbar_wait(sbar + 16 * V8S + 8 * (j & 1), (j >> 1) & 1);  // the transposers' V^T of this tile
            stamp(4);
            if constexpr (NOPV) {
                asm volatile("" ::"r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]), "r"(pa[1][0]), "r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]) : "memory");
            } else {
            pinf(o);
            wg_fence();
            wg_pv9(o, pa[0], mk(dv_lo + (j & 1) * (V8VT >> 4)));
            wg_pv9(o, pa[1], mk(dv_lo + (j & 1) * (V8VT >> 4) + 2));
            wg_commit();
            }
            if (++i >= nst) goto done_loop;
            stamp(5);
            if constexpr (STAMP2) if (i == 24 && lane == 0 && w == 0) {
                uint32_t smid;
                asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
                uint32_t* sp = reinterpret_cast<uint32_t*>(a.ws) + (((size_t)b * a.nchunk + c) * 2 + z) * 4;
                sp[0] = tw2, sp[1] = te2, sp[2] = smid, sp[3] = 1u;
            }
            }
            ph ^= 1;
        }
        done_loop:;
    }
    wg_wait<0>();
    pinf(o);
    if constexpr (STAMP) {  // per warp: cycles in each phase over the chunk, tiles, flag -> a.ws[(((b nchunk + c) 2 + z) 4 + w) 8 + k]
        if (lane == 0) {
            uint32_t* sp = reinterpret_cast<uint32_t*>(a.ws) + ((((size_t)b * a.nchunk + c) * 2 + z) * 4 + w) * 8;
#pragma unroll
            for (int k = 0; k < 6; k++) sp[k] = tsum[k];
            sp[6] = (uint32_t)nst, sp[7] = 1u;
        }
    }
    if constexpr (MERGE) {  // QK-norm bounds every logit (|s lscale| <= ~68): each chunk adds 2^d (O, l) of its rows at the reference 2^0
        float* wso = a.ws;
        float* wsl = a.ws + (size_t)V8MAXB * L * nq * D;
        int* wsc = reinterpret_cast<int*>(wsl + V8MAXB * L * nq);
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int q = (2 * w + hh) * G + g;
            const size_t R = (size_t)b * L * nq + gq(q);
            const float2 f = unpack_f16(run[hh]);
            float rm = fmaxf(f.x, f.y);
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
            if (rm != -INFINITY) {
                const float fr = ex2(dr[hh]);
                float* wo = wso + R * D + 2 * t;
#pragma unroll
                for (int n = 0; n < 8; n++)
                    asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(wo + 8 * n), "f"(o[4 * n + 2 * hh] * fr), "f"(o[4 * n + 2 * hh + 1] * fr) : "memory");
                if (t == 0) atomicAdd(wsl + R, o[32 + 2 * hh] * fr);
            }
        }
        __threadfence();
        nbar(5, 256);
        volatile int* flag = reinterpret_cast<volatile int*>(smem_raw + (sbar - sb) + 16 * V8S + 32);
        if (tid == 0) *flag = atomicAdd(wsc + b, 1) == min(a.nchunk, (hi + a.chunk - 1) / a.chunk) - 1;
        nbar(5, 256);
        if (*flag) {  // the request's last chunk: normalize, rmsnorm x sigmoid(gate), BF16 out; zero the rows and the counter
            __threadfence();
            const int rr = tid >> 1, hf = tid & 1, j = rr / nq, head = rr % nq;
            const size_t R = (size_t)b * L * nq + rr;
            float v[32];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const float4 x = __ldcg(reinterpret_cast<const float4*>(wso + R * D + 32 * hf + 4 * k));
                v[4 * k] = x.x, v[4 * k + 1] = x.y, v[4 * k + 2] = x.z, v[4 * k + 3] = x.w;
            }
            const float sc = vsc / __ldcg(wsl + R);
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 32; e++) v[e] *= sc, ss += v[e] * v[e];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            const float rs = rsqrtf(ss / D + EPS);
            const __nv_bfloat16* gp = qkv_b + (size_t)j * qw + (HQ + 2 * HKV) * D + head * D + 32 * hf;
            __nv_bfloat16* op = a.out + ((size_t)b * L + j) * HQ * D + head * D + 32 * hf;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint4 graw = *reinterpret_cast<const uint4*>(gp + 8 * k);
                const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&graw);
                __align__(16) __nv_bfloat16 ob[8];
#pragma unroll
                for (int e = 0; e < 8; e++) ob[e] = __float2bfloat16_rn(v[8 * k + e] * rs / (1.f + __expf(-__bfloat162float(gb[e]))));
                *reinterpret_cast<uint4*>(op + 8 * k) = *reinterpret_cast<const uint4*>(ob);
            }
#pragma unroll
            for (int k = 0; k < 8; k++) __stcg(reinterpret_cast<float4*>(wso + R * D + 32 * hf + 4 * k), make_float4(0.f, 0.f, 0.f, 0.f));
            if (hf == 0) __stcg(wsl + R, 0.f);
            if (tid == 0) wsc[b] = 0;
        }
        return;
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int q = (2 * w + hh) * G + g;
        const float2 f = unpack_f16(run[hh]);
        float rm = fmaxf(f.x, f.y);
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
        const float mo = rm * lscale;
        const float cv = rm == -INFINITY ? 0.f : ex2(dr[hh] - mo - 6.f);  // to production's convention: O, l relative to 2^(m - 6)
        if (t == 0) {
            float* m = mlp(q);
            m[0] = mo, m[1] = o[32 + 2 * hh] * cv;
        }
        uint32_t* dh = reinterpret_cast<uint32_t*>(a.po) + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * (D / 2);
#pragma unroll
        for (int n = 0; n < 8; n++) dh[4 * n + t] = pack_f16(o[4 * n + 2 * hh] * cv, o[4 * n + 2 * hh + 1] * cv);
    }
    if constexpr (MERGE2) {  // the request's last chunk merges every chunk's f16 partial (as attn_comb_w) and writes the output
        int* wsc = reinterpret_cast<int*>(a.ws + (size_t)V8MAXB * L * nq * (D + 1));
        __threadfence();
        nbar(5, 256);
        volatile int* flag = reinterpret_cast<volatile int*>(smem_raw + (sbar - sb) + 16 * V8S + 32);
        const int ncv = min(a.nchunk, (hi + a.chunk - 1) / a.chunk);
        if (tid == 0) *flag = atomicAdd(wsc + b, 1) == ncv - 1;
        nbar(5, 256);
        if (*flag) {
            __threadfence();
            const int rr = tid >> 1, hf = tid & 1, j = rr / nq, head = rr % nq;
            const size_t R = (size_t)b * L * nq + rr;
            const float2* ml = reinterpret_cast<const float2*>(a.pml) + R * a.nchunk;
            const __half* ph = reinterpret_cast<const __half*>(a.po) + R * a.nchunk * D + 32 * hf;
            float mm = -INFINITY;
            for (int cc = 0; cc < ncv; cc++) mm = fmaxf(mm, __ldcg(&ml[cc].x));
            float v[32], sum = 0.f;
#pragma unroll
            for (int e = 0; e < 32; e++) v[e] = 0.f;
            for (int cc = 0; cc < ncv; cc++) {
                const float2 m2 = __ldcg(&ml[cc]);
                const float wc = m2.x == -INFINITY ? 0.f : exp2f(m2.x - mm);
                sum += wc * m2.y;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint4 x = __ldcg(reinterpret_cast<const uint4*>(ph + (size_t)cc * D + 8 * k));
                    const float2 f0 = unpack_f16(x.x), f1 = unpack_f16(x.y), f2 = unpack_f16(x.z), f3 = unpack_f16(x.w);
                    v[8 * k] += wc * f0.x, v[8 * k + 1] += wc * f0.y, v[8 * k + 2] += wc * f1.x, v[8 * k + 3] += wc * f1.y;
                    v[8 * k + 4] += wc * f2.x, v[8 * k + 5] += wc * f2.y, v[8 * k + 6] += wc * f3.x, v[8 * k + 7] += wc * f3.y;
                }
            }
            const float sc = vsc / sum;
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 32; e++) v[e] *= sc, ss += v[e] * v[e];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            const float rs = rsqrtf(ss / D + EPS);
            const __nv_bfloat16* gp = qkv_b + (size_t)j * qw + (HQ + 2 * HKV) * D + head * D + 32 * hf;
            __nv_bfloat16* op = a.out + ((size_t)b * L + j) * HQ * D + head * D + 32 * hf;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint4 graw = *reinterpret_cast<const uint4*>(gp + 8 * k);
                const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&graw);
                __align__(16) __nv_bfloat16 ob[8];
#pragma unroll
                for (int e = 0; e < 8; e++) ob[e] = __float2bfloat16_rn(v[8 * k + e] * rs / (1.f + __expf(-__bfloat162float(gb[e]))));
                *reinterpret_cast<uint4*>(op + 8 * k) = *reinterpret_cast<const uint4*>(ob);
            }
            if (tid == 0) wsc[b] = 0;
        }
    }
}

constexpr int WARPS_D = 8;
template <int L, int SD>
constexpr int part_smem_mma() { return SD * STAGE + (L == 1 ? WARPS_D * 16 * D * 2 : HKV * TK * D * 2); }

template <int L, int SD, int MB, int WIN, bool PG>
__global__ void __launch_bounds__(WARPS_D * 32, MB) attn_part_mma(Args a) {
    asm volatile("griddepcontrol.wait;" ::: "memory");  // ov-shorter U
    const int pshift = PG ? 0 : a.pshift;
    constexpr int KW = 16;
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int rows[MAXCH];
    const int b = blockIdx.y, c = blockIdx.x, z = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int hk = warp & 1, wsub = warp >> 1;
    const int nq = HQ, rowg = HKV * D;
    constexpr int NI = (L * HKV + WARPS_D - 1) / WARPS_D;
    float2 pk[NI], pvv[NI];
    int64_t ploc[NI];
    if (c == 0) {
        const __nv_bfloat16* qb = a.qkv + (size_t)b * L * ((2 * HQ + 2 * HKV) * D);
#pragma unroll
        for (int q = 0; q < NI; q++) {
            const int i = warp + q * WARPS_D;
            if (i < L * HKV) {
                const int j = i / HKV, h = 2 * z + i % HKV;
                const __nv_bfloat16* kin = qb + (size_t)j * ((2 * HQ + 2 * HKV) * D) + (HQ + h) * D;
                const __nv_bfloat16* vin = kin + HKV * D;
                pk[q] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kin + 2 * lane));
                pvv[q] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vin + 2 * lane));
                ploc[q] = a.cache_loc[b * L + j];
            }
        }
    }
    uint2 qraw[2][4];
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int r = g + 8 * hh;
        const int j = 0, head = G * (2 * z + hk) + (r & 7);
        const bool live = r < 8;
        const __nv_bfloat16* qin = a.qkv + ((size_t)b * L + j) * ((2 * HQ + 2 * HKV) * D) + head * D;
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) {
            qraw[hh][s4] = make_uint2(0, 0);
            if (live) qraw[hh][s4] = *reinterpret_cast<const uint2*>(qin + s4 * 16 + 4 * t);
        }
    }
    const int seq = a.seq_lens[b];
    const int hi = seq + L;
    const int lo = WIN ? max(0, seq - WIN + 1) : 0;
    const int k1 = hi - c * a.chunk, k0 = max(lo, k1 - a.chunk);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t vt = sbase + SD * STAGE + warp * 16 * D * 2;
    const float ksc = *a.k_scale, vsc = *a.v_scale;
    const int qw = (2 * HQ + 2 * HKV) * D;
    const __nv_bfloat16* qkv_b = a.qkv + (size_t)b * L * qw;
    auto gq = [&](int q) { return (q / HQ) * nq + HQ * z + q % HQ; };
    auto mlp = [&](int q) { return a.pml + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * 2; };
    auto op = [&](int q) { return a.po + (((size_t)b * L * nq + gq(q)) * a.nchunk + c) * D; };

    asm volatile("griddepcontrol.launch_dependents;");
    if (k1 <= lo) {
        for (int i = tid; i < L * HQ; i += blockDim.x) mlp(i)[0] = -INFINITY, mlp(i)[1] = 0.f;
        return;
    }
    const float rks = 1.f / ksc, rvs = 1.f / vsc;
    if (k1 == hi) {
#pragma unroll
        for (int q = 0; q < NI; q++) {
            const int i = warp + q * WARPS_D;
            if (i >= L * HKV) continue;
            const int j = i / HKV, h = 2 * z + i % HKV;
            float x0 = pk[q].x, x1 = pk[q].y;
            float ss = x0 * x0 + x1 * x1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float r = rsqrtf(ss / D + EPS);
            x0 *= r, x1 *= r;
            if (WIN) rope2(x0, x1, lane, seq + j, a.theta);
            const int64_t row = ploc[q];
            uint8_t* kd = a.kc + (size_t)row * rowg + h * D;
            uint8_t* vd = a.vc + (size_t)row * rowg + h * D;
            kd[2 * lane] = f32_e4m3(x0 * rks), kd[2 * lane + 1] = f32_e4m3(x1 * rks);
            vd[2 * lane] = f32_e4m3(pvv[q].x * rvs);
            vd[2 * lane + 1] = f32_e4m3(pvv[q].y * rvs);
        }
    }
    for (int i = tid; i < k1 - k0; i += blockDim.x) {
        const int p = k0 + i;
        rows[i] = (a.page_table[(size_t)b * a.max_pages + (p >> pshift)] << pshift) + (p & ((1 << pshift) - 1));
    }
    __syncthreads();
    const int gc = tid & 7, gks = tid >> 3;
    const int nst = (k1 - k0 + TK - 1) / TK;
    auto issue = [&](int st) {
        if (st < nst) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int key = 16 * wsub + 8 * hk + 4 * h + (lane >> 3), i = st * TK + key;
                {
                    const bool in = k0 + i < k1;
                    const size_t r = in ? (size_t)rows[i] * rowg + 2 * z * D + gc * 16 : 0;
                    const uint32_t dst = sbase + (st % SD) * STAGE + key * ROWB + ((gc ^ (key & 7)) * 16);
                    cp16z(dst, a.kc + r, in);
                    cp16z(dst + TK * ROWB, a.vc + r, in);
                }
            }
        }
        cp_commit();
    };

#pragma unroll
    for (int st = 0; st < SD - 1; st++) issue(st);

    uint32_t qa[2][4];
    uint32_t qa16[4][2];
    float inv8[8];
    if (WIN) {
        const float l2t = __log2f(a.theta);
#pragma unroll
        for (int i = 0; i < 8; i++) inv8[i] = exp2f(-(float)(2 * ((i >> 1) * 8 + 2 * t + (i & 1))) / D * l2t);
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int r = g + 8 * hh;
        const int j = 0, head = G * (2 * z + hk) + (r & 7);
        const bool live = r < 8;
        const __nv_bfloat16* qin = qkv_b + (size_t)j * qw + head * D;
        float v[16];
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) {
            const uint2 w = qraw[hh][s4];
            v[s4 * 4 + 0] = __uint_as_float(w.x << 16), v[s4 * 4 + 1] = __uint_as_float(w.x & 0xffff0000u);
            v[s4 * 4 + 2] = __uint_as_float(w.y << 16), v[s4 * 4 + 3] = __uint_as_float(w.y & 0xffff0000u);
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) ss += v[e] * v[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rr = rsqrtf(ss / D + EPS);
#pragma unroll
        for (int e = 0; e < 16; e++) v[e] *= rr;
        if (WIN)
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++)
#pragma unroll
                for (int e = 0; e < 4; e += 2) rope2f(v[s4 * 4 + e], v[s4 * 4 + e + 1], inv8[s4 * 2 + e / 2], seq + j);
        if (hh == 0)
#pragma unroll
            for (int c = 0; c < 4; c++) qa16[c][0] = pack_f16(v[4 * c], v[4 * c + 1]), qa16[c][1] = pack_f16(v[4 * c + 2], v[4 * c + 3]);
#pragma unroll
        for (int st = 0; st < 2; st++) {
            uint32_t l4 = 0, h4 = 0;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                l4 |= (uint32_t)f32_e4m3(v[st * 8 + e]) << (8 * e);
                h4 |= (uint32_t)f32_e4m3(v[st * 8 + 4 + e]) << (8 * e);
            }
            qa[st][hh] = l4, qa[st][2 + hh] = h4;
        }
    }
    const float lscale = ksc * a.qk_scale * a.sm_scale * 1.44269504f;

    // o[cc]: O^T rows dim 16cc + 2g (0, 1) and 16cc + 2g + 1 (2, 3), columns heads 2t (0, 2) and 2t + 1 (1, 3)
    float mx[2] = {-INFINITY, -INFINITY}, sm[2] = {0.f, 0.f}, o[4][4];
#pragma unroll
    for (int n = 0; n < 4; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    const int kofs = 16 * wsub;

    for (int st = 0; st < nst; st++) {
        cp_wait<SD - 2>();
        asm volatile("bar.sync %0, 64;" ::"r"(1 + wsub) : "memory");
        issue(st + SD - 1);
        const uint32_t kb = sbase + (st % SD) * STAGE, vb = kb + TK * ROWB;
        const int pbase = k0 + st * TK + kofs;
        (void)vt;
        constexpr int NN = KW / 8;
        float s[NN][4];
#pragma unroll
        for (int n = 0; n < NN; n++) {
            uint32_t bk[4];
            const int lrow = kofs + 8 * n + (lane & 7);
            ldsm_x4(bk, kb + lrow * ROWB + (((hk * 4 + (lane >> 3)) ^ (lrow & 7)) * 16));
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint32_t af[4] = {qa16[c][0], 0u, qa16[c][1], 0u};
                mma_f16(s[n], af, e4m3x2_f16x2(bk[c]), e4m3x2_f16x2(bk[c] >> 16));
            }
        }
        const int jlo = 0, jhi = 0;
        const int lo_max = WIN ? max(0, seq + jhi - WIN + 1) : 0;
        const bool interior = pbase >= lo_max && pbase + KW - 1 <= seq + jlo && pbase + KW <= k1;
        constexpr int HH = 1;
#pragma unroll
        for (int hh = 0; hh < HH; hh++) {
            float rowmax = -INFINITY;
            if (interior) {
#pragma unroll
                for (int n = 0; n < NN; n++) rowmax = fmaxf(rowmax, fmaxf(s[n][2 * hh], s[n][2 * hh + 1]));
            } else {
                const int r = g + 8 * hh;
                const int j = 0;
                const int p = seq + j;
                const int lo_j = WIN ? max(0, p - WIN + 1) : 0;
#pragma unroll
                for (int n = 0; n < NN; n++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int kp = pbase + 8 * n + 2 * t + e;
                        if (kp < lo_j || kp > p || kp >= k1) s[n][2 * hh + e] = -INFINITY;
                        rowmax = fmaxf(rowmax, s[n][2 * hh + e]);
                    }
            }
            rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 1));
            rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffffu, rowmax, 2));
            const float mnew = fmaxf(mx[hh], rowmax * lscale);
            const float alpha = mnew == -INFINITY ? 1.f : ex2(mx[hh] - mnew);
            const float nm = mnew == -INFINITY ? 0.f : -mnew + 8.f;  // FA3 FP8 Max_offset 8
            float rs = 0.f;
#pragma unroll
            for (int n = 0; n < NN; n++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float pv = ex2(fmaf(s[n][2 * hh + e], lscale, nm));
                    s[n][2 * hh + e] = pv;
                    rs += pv;
                }
            sm[hh] = sm[hh] * alpha + rs;
            mx[hh] = mnew;
            {
                const float a0 = __shfl_sync(0xffffffffu, alpha, 8 * t), a1 = __shfl_sync(0xffffffffu, alpha, 8 * t + 4);  // heads 2t, 2t+1
                if (a0 != 1.f || a1 != 1.f)
#pragma unroll
                    for (int n = 0; n < 4; n++) o[n][0] *= a0, o[n][1] *= a1, o[n][2] *= a0, o[n][3] *= a1;
            }
        }
        {
            // P (FP32, summed unrounded above) -> E4M3 B = P^T, keys (2t, 2t+1, 8+2t, 9+2t) at logical k 4t..4t+3; A = V^T rows from
            // the FP8 stage by ldmatrix.trans + byte permute (dims 16cc + 2g and 16cc + 2g + 1, the same key order)
            const uint32_t pb = e4m3x4_f32(s[0][0], s[0][1], s[1][0], s[1][1]);
            const int mi = lane >> 3, rr = lane & 7;
            const int key = kofs + 8 * (mi & 1) + rr;
#pragma unroll
            for (int pr = 0; pr < 2; pr++) {
                const int cc = 2 * pr + (mi >> 1);
                uint32_t bv[4];
                ldsm_x4_t(bv, vb + key * ROWB + (((hk * 4 + cc) ^ (key & 7)) * 16));
#pragma unroll
                for (int q = 0; q < 2; q++)
                    mma_e4m3t(o[2 * pr + q], __byte_perm(bv[2 * q], bv[2 * q + 1], 0x6420), __byte_perm(bv[2 * q], bv[2 * q + 1], 0x7531), pb);
            }
        }
        __syncwarp();
    }
    cp_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    float ss = sm[0] * 0.00390625f;  // back to P <= 1 (offset 8 removed); O below likewise
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    float* rw = red + ((hk * 8 + g) * 4 + wsub) * 68;
    if (t == 0) rw[0] = mx[0], rw[1] = ss;
#pragma unroll
    for (int cc = 0; cc < 4; cc++) {
        float* r0 = red + ((hk * 8 + 2 * t) * 4 + wsub) * 68 + 4 + 16 * cc + 2 * g;
        float* r1 = red + ((hk * 8 + 2 * t + 1) * 4 + wsub) * 68 + 4 + 16 * cc + 2 * g;
        *reinterpret_cast<float2*>(r0) = make_float2(o[cc][0] * 0.00390625f, o[cc][2] * 0.00390625f);
        *reinterpret_cast<float2*>(r1) = make_float2(o[cc][1] * 0.00390625f, o[cc][3] * 0.00390625f);
    }
    __syncthreads();
    const int row = 2 * warp + (lane >> 4), hl = lane & 15;
    const float* r0 = red + row * 4 * 68;
    const float* r1 = r0 + 68;
    const float* r2 = r0 + 136;
    const float* r3 = r0 + 204;
    const float m0 = r0[0], m1 = r1[0], m2 = r2[0], m3 = r3[0];
    const float mm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    const float w0 = m0 == -INFINITY ? 0.f : exp2f(m0 - mm), w1 = m1 == -INFINITY ? 0.f : exp2f(m1 - mm);
    const float w2 = m2 == -INFINITY ? 0.f : exp2f(m2 - mm), w3 = m3 == -INFINITY ? 0.f : exp2f(m3 - mm);
    if (hl == 0) {
        float* m = mlp(row);
        m[0] = mm, m[1] = w0 * r0[1] + w1 * r1[1] + w2 * r2[1] + w3 * r3[1];
    }
    const float4 v0 = *reinterpret_cast<const float4*>(r0 + 4 + 4 * hl), v1 = *reinterpret_cast<const float4*>(r1 + 4 + 4 * hl);
    const float4 v2 = *reinterpret_cast<const float4*>(r2 + 4 + 4 * hl), v3 = *reinterpret_cast<const float4*>(r3 + 4 + 4 * hl);
    float4 acc;
    acc.x = w0 * v0.x + w1 * v1.x + w2 * v2.x + w3 * v3.x;
    acc.y = w0 * v0.y + w1 * v1.y + w2 * v2.y + w3 * v3.y;
    acc.z = w0 * v0.z + w1 * v1.z + w2 * v2.z + w3 * v3.z;
    acc.w = w0 * v0.w + w1 * v1.w + w2 * v2.w + w3 * v3.w;
    *reinterpret_cast<float4*>(op(row) + 4 * hl) = acc;
}

// A-dec fw2 (10-28): decode full layers at batch >= 16 as ONE flat pass: the requests' 64-key tiles laid end to end and split equally
// over 2 CTAs a SM. 2 producer warps stream the K / V rows into an FW_S-stage mbarrier ring that runs across request boundaries (no
// per-chunk prologue, no wave tail); each tile's page rows arrive by one bulk copy FW_PD tiles ahead (no copy waits on a table read).
// 8 consumer warps issue no copies; each takes 16 keys of one KV head: S^T = K Q^T (keys as the MMA rows: 4 f16 MMAs, no zero rows),
// P^T in f16 by movmatrix, O^T = V^T P^T as f16 MMAs (no zero k half). One partial a (request, CTA) segment, merged by
// attn_comb<1, 0, true>. Exact: FP8 K / V converted exactly, f16 Q (rmsnorm), f16 P, FP32 softmax state and O.
constexpr int FW_C = 8, FW_P = 2, FW_S = 3, FW_PD = 6, FW_PS = FW_PD + 2, FW_MAXB = 64;
constexpr int FW_PSLOT = 384;  // page rows of a tile: a 16-byte aligned window of up to 68 entries, slots 128-byte aligned
constexpr int FW_RED = HKV * 8 * 4 * 68 * 4;  // epilogue scratch (the attn_part_mma red layout)
constexpr int fw_smem() { return 1024 + FW_S * STAGE + FW_PS * FW_PSLOT + FW_RED; }  // + 1024: the ring base aligned up
__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
#if __CUDA_ARCH__ >= 900
    asm volatile("{\n.reg .pred p;\nFW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra FW_%=;\n}" ::"r"(b), "r"(par) : "memory");
#else  // correctness builds on sm_89
    asm volatile("{\n.reg .pred p;\nFW_%=:\nmbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra FW_%=;\n}" ::"r"(b), "r"(par) : "memory");
#endif
}
__device__ __forceinline__ void cp_mb_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ void fw_fetch(uint32_t dst, const int* src, int bytes, uint32_t bar) {
#if __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar)
                 : "memory");
#else
    for (int i = 0; i < bytes / 4; i++) sts32(dst + 4 * i, (uint32_t)src[i]);
    mb_arrive(bar);
#endif
}
__device__ __forceinline__ uint32_t e4m3x2_f16x2_hi(uint32_t v) {  // the high byte pair (F2FP on .H1: no shift)
    uint32_t r;
    asm("{ .reg .b16 h; mov.b32 {_, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ uint32_t movt(uint32_t x) {
    uint32_t r;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t r;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
    return r;
}

__global__ void __launch_bounds__((FW_C + FW_P) * 32, 2) attn_part_fw(Args a, int B, int* __restrict__ segc) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int tt[FW_MAXB + 1], sq[FW_MAXB];
    __shared__ __align__(8) uint64_t mbar[2 * FW_S + FW_PS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the ring at a 1024-byte aligned base: its placement must not depend on the static shared size (that moved d32 full by 9%)
    const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023) & ~1023u, pixb = sbase + FW_S * STAGE;
    const uint32_t fullb = (uint32_t)__cvta_generic_to_shared(mbar), emptyb = fullb + 8 * FW_S, pbarb = emptyb + 8 * FW_S;
    if (warp == 0) {  // tiles a request (keys 0..seq: the cache and the new token), prefix sums
        const int s0 = lane < B ? a.seq_lens[lane] : -1, s1 = lane + 32 < B ? a.seq_lens[lane + 32] : -1;
        int x0 = s0 >= 0 ? (s0 + TK) / TK : 0, x1 = s1 >= 0 ? (s1 + TK) / TK : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y0 = __shfl_up_sync(0xffffffffu, x0, o), y1 = __shfl_up_sync(0xffffffffu, x1, o);
            if (lane >= o) x0 += y0, x1 += y1;
        }
        x1 += __shfl_sync(0xffffffffu, x0, 31);
        if (lane < B) tt[lane + 1] = x0, sq[lane] = s0;
        if (lane + 32 < B) tt[lane + 33] = x1, sq[lane + 32] = s1;
        if (lane == 0) tt[0] = 0;
        if (lane < FW_S) mb_init(fullb + 8 * lane, FW_P * 32), mb_init(emptyb + 8 * lane, FW_C);
        if (lane < FW_PS) mb_init(pbarb + 8 * lane, 1);
    }
    __syncthreads();
    const int N = tt[B], NG = gridDim.x, c = blockIdx.x;
    const int t0 = (int)((long long)c * N / NG), t1 = (int)((long long)(c + 1) * N / NG);
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    if (t0 >= t1) return;
    int jb = 0;  // request of tile t0
    while (t0 >= tt[jb + 1]) jb++;

    if (warp >= FW_C) {  // ---- producers: warp pw copies rows 32 pw .. 32 pw + 31 of every tile, 16 B a lane (whole 128-B rows)
        const int pw = warp - FW_C, ch = lane & 7, r8 = lane >> 3;
        const long long mp = a.max_pages, lim = ((long long)B * mp + 3) & ~3LL;
        int fb = jb, ft = t0;  // the page-row fetch cursor (lane 0 of warp 0)
        auto fetch = [&]() {
            while (ft >= tt[fb + 1]) fb++;
            const int p = (ft - tt[fb]) * TK, n = min(TK, sq[fb] + 1 - p);
            const long long e0 = fb * mp + p, w0 = e0 & ~3LL, w1 = min(lim, (e0 + n + 3) & ~3LL);
            const int s = (ft - t0) % FW_PS;
            fw_fetch(pixb + s * FW_PSLOT, a.page_table + w0, (int)(w1 - w0) * 4, pbarb + 8 * s);
            ft++;
        };
        const bool fl = pw == 0 && lane == 0;
        if (fl)
            for (int u = 0; u < FW_PD && ft < t1; u++) fetch();
        int st = 0, ps = 0;
        uint32_t ph = 0, pph = 0;
        for (int tv = t0; tv < t1; tv++) {
            if (fl && ft < t1) fetch();
            while (tv >= tt[jb + 1]) jb++;
            const int p0 = (tv - tt[jb]) * TK, hi = sq[jb] + 1;
            const int dl = (int)((jb * mp + p0) & 3);
            mb_wait(pbarb + 8 * ps, pph);
            if (tv - t0 >= FW_S) mb_wait(emptyb + 8 * st, ph ^ 1);
            const uint32_t kb = sbase + st * STAGE, pr = pixb + ps * FW_PSLOT + 4 * (dl + 32 * pw + r8);
            if (p0 + TK <= hi) {  // every row cached (all but a request's last tile)
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const int key = 32 * pw + 4 * k + r8;
                    const uint32_t off = lds32(pr + 16 * k) * ROWB + ch * 16;  // caches below 4 GB (host check)
                    const uint32_t dst = kb + key * ROWB + ((ch ^ (key & 7)) << 4);
                    cp16(dst, a.kc + off);
                    cp16(dst + TK * ROWB, a.vc + off);
                }
            } else {  // the request's last tile: rows past its keys zero-filled (no stale bytes under the masked scores)
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const int key = 32 * pw + 4 * k + r8;
                    const bool in = p0 + key < hi;
                    const uint32_t off = in ? lds32(pr + 16 * k) * ROWB + ch * 16 : 0;
                    const uint32_t dst = kb + key * ROWB + ((ch ^ (key & 7)) << 4);
                    cp16z(dst, a.kc + off, in);
                    cp16z(dst + TK * ROWB, a.vc + off, in);
                }
            }
            cp_mb_arrive(fullb + 8 * st);
            asm volatile("bar.sync 2, %0;" ::"n"(FW_P * 32) : "memory");  // both producers past page slot ps before the fetcher refills it
            if (++st == FW_S) st = 0, ph ^= 1;
            if (++ps == FW_PS) ps = 0, pph ^= 1;
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        return;
    }

    // ---- consumers: warp (wsub, hk) = KV head hk, keys 16 wsub .. 16 wsub + 15 of every tile. Lane (g, t): S^T rows keys g / g + 8,
    // columns query heads 2t / 2t + 1 of the group; O^T rows dims 16 cc + 2 g / + 1 (the attn_part_mma O^T layout), same columns.
    const int hk = warp & 1, wsub = warp >> 1;
    const int qw = (2 * HQ + 2 * HKV) * D;
    const float ksc = *a.k_scale, vsc = *a.v_scale;
    const float lscale = ksc * a.qk_scale * a.sm_scale * 1.44269504f;
    float* red = reinterpret_cast<float*>(smem + (sbase - sraw) + FW_S * STAGE + FW_PS * FW_PSLOT);
    const int mi = lane >> 3, rr = lane & 7;
    uint32_t ko0 = (16 * wsub + rr) * ROWB + (((hk * 4 + mi) ^ rr) << 4);  // K rows g / g + 8 (ldmatrix)
    uint32_t ko1 = ko0 + 8 * ROWB;
    const uint32_t vkey = 16 * wsub + 8 * (mi & 1) + rr;
    uint32_t vo0 = TK * ROWB + vkey * ROWB + (((hk * 4 + (mi >> 1)) ^ rr) << 4);  // V rows (ldmatrix.trans), chunks 2 pr + mi / 2
    uint32_t vo1 = TK * ROWB + vkey * ROWB + (((hk * 4 + 2 + (mi >> 1)) ^ rr) << 4);
    asm volatile("" : "+r"(ko0), "+r"(ko1), "+r"(vo0), "+r"(vo1));  // kept in registers (not re-derived from the lane every tile)
    int st = 0;
    uint32_t ph = 0;
    for (int tv = t0; tv < t1;) {
        while (tv >= tt[jb + 1]) jb++;
        const int ta = tt[jb], tb = tt[jb + 1], te = min(tb, t1), seq = sq[jb];
        uint32_t qa16[4][2];  // Q^T B fragments: head g of the group, dims 16 cc + 4 t (+1) / (+2, +3)
        {
            const __nv_bfloat16* qin = a.qkv + (size_t)jb * qw + (G * hk + g) * D;
            float v[16];
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) {
                const uint2 w = *reinterpret_cast<const uint2*>(qin + s4 * 16 + 4 * t);
                v[s4 * 4 + 0] = __uint_as_float(w.x << 16), v[s4 * 4 + 1] = __uint_as_float(w.x & 0xffff0000u);
                v[s4 * 4 + 2] = __uint_as_float(w.y << 16), v[s4 * 4 + 3] = __uint_as_float(w.y & 0xffff0000u);
            }
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 16; e++) ss += v[e] * v[e];
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            const float r = rsqrtf(ss / D + EPS);
#pragma unroll
            for (int cc = 0; cc < 4; cc++) qa16[cc][0] = pack_f16(v[4 * cc] * r, v[4 * cc + 1] * r), qa16[cc][1] = pack_f16(v[4 * cc + 2] * r, v[4 * cc + 3] * r);
        }
        float mx0 = -INFINITY, mx1 = -INFINITY, sm0 = 0.f, sm1 = 0.f, o[4][4];
#pragma unroll
        for (int n = 0; n < 4; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
        int pk = -1;  // the new token's key in the request's last tile, when this CTA holds it and this warp's 16 keys contain it
        uint32_t kq = 0, vq = 0;  // its K / V bytes of dims 2 lane, 2 lane + 1 of head hk
        {
            const int kl = seq - (tb - 1 - ta) * TK;
            if (tb <= t1 && (kl >> 4) == wsub) {  // K (rmsnorm) / V to FP8, into the cache once
                const __nv_bfloat16* kin = a.qkv + (size_t)jb * qw + (HQ + hk) * D;
                const float2 kx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kin + 2 * lane));
                const float2 vx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kin + HKV * D + 2 * lane));
                float s2 = kx.x * kx.x + kx.y * kx.y;
#pragma unroll
                for (int ofs = 16; ofs; ofs >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, ofs);
                const float r = rsqrtf(s2 / D + EPS), rks = 1.f / ksc, rvs = 1.f / vsc;
                kq = f32_e4m3(kx.x * r * rks) | ((uint32_t)f32_e4m3(kx.y * r * rks) << 8);
                vq = f32_e4m3(vx.x * rvs) | ((uint32_t)f32_e4m3(vx.y * rvs) << 8);
                const int64_t row = a.cache_loc[jb];
                *reinterpret_cast<uint16_t*>(a.kc + (size_t)row * ROWB + hk * D + 2 * lane) = (uint16_t)kq;
                *reinterpret_cast<uint16_t*>(a.vc + (size_t)row * ROWB + hk * D + 2 * lane) = (uint16_t)vq;
                pk = kl;
            }
        }
        for (; tv < te; tv++) {
            mb_wait(fullb + 8 * st, ph);
            const uint32_t kb = sbase + st * STAGE;
            if (pk >= 0 && tv == tb - 1) {  // the new token into the staged rows (the copy read its cache row before it was written)
                const uint32_t so = pk * ROWB + (((hk * 4 + (lane >> 3)) ^ (pk & 7)) << 4) + ((2 * lane) & 15);
                asm volatile("st.shared.u16 [%0], %1;" ::"r"(kb + so), "h"((uint16_t)kq) : "memory");
                asm volatile("st.shared.u16 [%0], %1;" ::"r"(kb + TK * ROWB + so), "h"((uint16_t)vq) : "memory");
                __syncwarp();
            }
            float s[4] = {0.f, 0.f, 0.f, 0.f};
            {
                uint32_t k0[4], k1[4];  // FP8 K: rows keys g / g + 8, bytes 4 t .. 4 t + 3 of 16-dim block j of head hk
                ldsm_x4(k0, kb + ko0);
                ldsm_x4(k1, kb + ko1);
#pragma unroll
                for (int cc = 0; cc < 4; cc++) {
                    const uint32_t af[4] = {e4m3x2_f16x2(k0[cc]), e4m3x2_f16x2(k1[cc]), e4m3x2_f16x2_hi(k0[cc]), e4m3x2_f16x2_hi(k1[cc])};
                    mma_f16(s, af, qa16[cc][0], qa16[cc][1]);
                }
            }
            const int pbase = (tv - ta) * TK + 16 * wsub;
            if (pbase + 15 > seq) {
                if (pbase + g > seq) s[0] = s[1] = -INFINITY;
                if (pbase + g + 8 > seq) s[2] = s[3] = -INFINITY;
            }
            float m0 = fmaxf(s[0], s[2]), m1 = fmaxf(s[1], s[3]);
#pragma unroll
            for (int ofs = 4; ofs < 32; ofs <<= 1) {
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, ofs));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, ofs));
            }
            const float n0 = fmaxf(mx0, m0 * lscale), n1 = fmaxf(mx1, m1 * lscale);
            const float a0 = n0 == -INFINITY ? 1.f : ex2(mx0 - n0), a1 = n1 == -INFINITY ? 1.f : ex2(mx1 - n1);
            const float z0 = n0 == -INFINITY ? 0.f : -n0, z1 = n1 == -INFINITY ? 0.f : -n1;
            const float p0 = ex2(fmaf(s[0], lscale, z0)), p1 = ex2(fmaf(s[1], lscale, z1));
            const float p2 = ex2(fmaf(s[2], lscale, z0)), p3 = ex2(fmaf(s[3], lscale, z1));
            sm0 = sm0 * a0 + (p0 + p2), sm1 = sm1 * a1 + (p1 + p3);
            mx0 = n0, mx1 = n1;
            if (a0 != 1.f || a1 != 1.f)
#pragma unroll
                for (int n = 0; n < 4; n++) o[n][0] *= a0, o[n][1] *= a1, o[n][2] *= a0, o[n][3] *= a1;
            const uint32_t pb0 = movt(pack_f16(p0, p1)), pb1 = movt(pack_f16(p2, p3));  // P^T B fragments: keys 2t / 2t + 1, 8 + 2t / 9 + 2t, head g
#pragma unroll
            for (int pr = 0; pr < 2; pr++) {
                uint32_t bv[4];
                ldsm_x4_t(bv, kb + (pr ? vo1 : vo0));
#pragma unroll
                for (int q = 0; q < 2; q++) {
                    const uint32_t e0 = __byte_perm(bv[2 * q], bv[2 * q + 1], 0x6420), e1 = __byte_perm(bv[2 * q], bv[2 * q + 1], 0x7531);
                    const uint32_t af[4] = {e4m3x2_f16x2(e0), e4m3x2_f16x2(e1), e4m3x2_f16x2_hi(e0), e4m3x2_f16x2_hi(e1)};
                    mma_f16(o[2 * pr + q], af, pb0, pb1);
                }
            }
            __syncwarp();
            if (lane == 0) mb_arrive(emptyb + 8 * st);
            if (++st == FW_S) st = 0, ph ^= 1;
        }
        {  // segment end: the 4 key groups of each head merged, one partial at slot c - (the CTA holding the request's first tile)
#pragma unroll
            for (int ofs = 4; ofs < 32; ofs <<= 1) sm0 += __shfl_xor_sync(0xffffffffu, sm0, ofs), sm1 += __shfl_xor_sync(0xffffffffu, sm1, ofs);
            if (g == 0) {
                float* rw = red + ((hk * 8 + 2 * t) * 4 + wsub) * 68;
                rw[0] = mx0, rw[1] = sm0, rw[68 * 4] = mx1, rw[68 * 4 + 1] = sm1;
            }
#pragma unroll
            for (int cc = 0; cc < 4; cc++) {
                float* r0 = red + ((hk * 8 + 2 * t) * 4 + wsub) * 68 + 4 + 16 * cc + 2 * g;
                float* r1 = red + ((hk * 8 + 2 * t + 1) * 4 + wsub) * 68 + 4 + 16 * cc + 2 * g;
                *reinterpret_cast<float2*>(r0) = make_float2(o[cc][0], o[cc][2]);
                *reinterpret_cast<float2*>(r1) = make_float2(o[cc][1], o[cc][3]);
            }
            asm volatile("bar.sync 1, %0;" ::"n"(FW_C * 32) : "memory");
            // slot: the segment's rank among the CTAs holding tiles of jb (N < NG: CTAs hold <= 1 tile and some none, so by tile)
            const int cf = (int)(((long long)(ta + 1) * NG - 1) / N);
            const int slot = N >= NG ? c - cf : t0 - ta;
            const int row = 2 * warp + (lane >> 4), hl = lane & 15;
            const float* r0 = red + row * 4 * 68;
            const float* r1 = r0 + 68;
            const float* r2 = r0 + 136;
            const float* r3 = r0 + 204;
            const float q0 = r0[0], q1 = r1[0], q2 = r2[0], q3 = r3[0];
            const float mm = fmaxf(fmaxf(q0, q1), fmaxf(q2, q3));
            const float w0 = q0 == -INFINITY ? 0.f : exp2f(q0 - mm), w1 = q1 == -INFINITY ? 0.f : exp2f(q1 - mm);
            const float w2 = q2 == -INFINITY ? 0.f : exp2f(q2 - mm), w3 = q3 == -INFINITY ? 0.f : exp2f(q3 - mm);
            const size_t ri = ((size_t)jb * HQ + row) * a.nchunk + slot;
            if (hl == 0) a.pml[2 * ri] = mm, a.pml[2 * ri + 1] = w0 * r0[1] + w1 * r1[1] + w2 * r2[1] + w3 * r3[1];
            const float4 v0 = *reinterpret_cast<const float4*>(r0 + 4 + 4 * hl), v1 = *reinterpret_cast<const float4*>(r1 + 4 + 4 * hl);
            const float4 v2 = *reinterpret_cast<const float4*>(r2 + 4 + 4 * hl), v3 = *reinterpret_cast<const float4*>(r3 + 4 + 4 * hl);
            float4 acc;
            acc.x = w0 * v0.x + w1 * v1.x + w2 * v2.x + w3 * v3.x;
            acc.y = w0 * v0.y + w1 * v1.y + w2 * v2.y + w3 * v3.y;
            acc.z = w0 * v0.z + w1 * v1.z + w2 * v2.z + w3 * v3.z;
            acc.w = w0 * v0.w + w1 * v1.w + w2 * v2.w + w3 * v3.w;
            *reinterpret_cast<float4*>(a.po + ri * D + 4 * hl) = acc;
            if (slot == 0 && tid == 0) segc[jb] = N >= NG ? (int)(((long long)tb * NG - 1) / N) - cf + 1 : tb - ta;  // partials of jb
            asm volatile("bar.sync 1, %0;" ::"n"(FW_C * 32) : "memory");  // red is reused by the next segment
        }
    }
}

constexpr int CMAX = 4096;
template <int L, int WIN, bool FL = false>  // FL: the flat part kernel's partials (segment count a request in segc)
__global__ void __launch_bounds__(128) attn_comb(const float* pml, const float* po, const __nv_bfloat16* __restrict__ qkv,
                                                 int nchunk, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ outp,
                                                 const int* __restrict__ seq_lens, int chunk, float vmul, const int* __restrict__ segc) {
    constexpr int hq = HQ, hkv = HKV, window = WIN;
    const int q = blockIdx.x % (L * hq), b = blockIdx.x / (L * hq);
    const int j = q / hq, head = q % hq;
    const int stride = nchunk;
    if (!FL) {
        const int seq = seq_lens[b];
        const int lo = window ? max(0, seq - window + 1) : 0;
        nchunk = min(nchunk, (seq + L - lo + chunk - 1) / chunk);
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qw = (2 * hq + 2 * hkv) * D;
    __shared__ float wgt[CMAX];
    __shared__ float redm[4], reds[4];
    __shared__ float4 accs[8][16];
    const float2* ml = reinterpret_cast<const float2*>(pml + ((size_t)b * L * hq + q) * stride * 2);
    const float* o = po + ((size_t)b * L * hq + q) * stride * D;
    const int dl = tid & 15, cl = tid >> 4;
    float g[4] = {0.f, 0.f, 0.f, 0.f};
    if (tid < 16) {
        const __nv_bfloat16* gp = qkv + ((size_t)b * L + j) * qw + (hq + 2 * hkv) * D + head * D + 4 * tid;
        g[0] = __bfloat162float(gp[0]), g[1] = __bfloat162float(gp[1]), g[2] = __bfloat162float(gp[2]), g[3] = __bfloat162float(gp[3]);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (FL) nchunk = segc[b];
    constexpr int NR = 4, NP = 8;
    float2 mlr[NR];
    float4 pv[NP];
    float mm = -INFINITY;
#pragma unroll
    for (int k = 0; k < NR; k++) {
        const int c = tid + 128 * k;
        mlr[k] = make_float2(-INFINITY, 0.f);
        if (c < nchunk) mlr[k] = ml[c];
        mm = fmaxf(mm, mlr[k].x);
    }
#pragma unroll
    for (int i = 0; i < NP; i++) {
        const int c = cl + 8 * i;
        pv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < nchunk) pv[i] = *reinterpret_cast<const float4*>(o + (size_t)c * D + 4 * dl);
    }
    float sum = 0.f;
    if (nchunk > 128 * NR) {
        for (int c = tid + 128 * NR; c < nchunk; c += 128) mm = fmaxf(mm, ml[c].x);
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, k));
    if (lane == 0) redm[warp] = mm;
    __syncthreads();
    mm = fmaxf(fmaxf(redm[0], redm[1]), fmaxf(redm[2], redm[3]));
#pragma unroll
    for (int k = 0; k < NR; k++) {
        const int c = tid + 128 * k;
        if (c < nchunk) {
            const float w = mlr[k].x == -INFINITY ? 0.f : exp2f(mlr[k].x - mm);
            wgt[c] = w;
            sum += w * mlr[k].y;
        }
    }
    if (nchunk > 128 * NR) {
        for (int c = tid + 128 * NR; c < nchunk; c += 128) {
            const float2 m = ml[c];
            const float w = m.x == -INFINITY ? 0.f : exp2f(m.x - mm);
            wgt[c] = w;
            sum += w * m.y;
        }
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    if (lane == 0) reds[warp] = sum;
    __syncthreads();
    sum = (reds[0] + reds[1]) + (reds[2] + reds[3]);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int i = 0; i < NP; i++) {
        const int c = cl + 8 * i;
        if (c < nchunk) {
            const float w = wgt[c];
            acc.x += w * pv[i].x, acc.y += w * pv[i].y, acc.z += w * pv[i].z, acc.w += w * pv[i].w;
        }
    }
#pragma unroll 8
    for (int c = cl + 8 * NP; c < nchunk; c += 8) {
        const float4 v = *reinterpret_cast<const float4*>(o + (size_t)c * D + 4 * dl);
        const float w = wgt[c];
        acc.x += w * v.x, acc.y += w * v.y, acc.z += w * v.z, acc.w += w * v.w;
    }
    accs[cl][dl] = acc;
    __syncthreads();
    if (tid < 16) {
        float4 v = accs[0][tid];
#pragma unroll
        for (int k = 1; k < 8; k++) {
            const float4 u = accs[k][tid];
            v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
        }
        const float sc = *v_scale * vmul / sum;
        v.x *= sc, v.y *= sc, v.z *= sc, v.w *= sc;
        float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
        for (int k = 8; k; k >>= 1) ss += __shfl_xor_sync(0x0000ffffu, ss, k);
        const float r = rsqrtf(ss / D + EPS);
        __nv_bfloat16* op = outp + ((size_t)b * L + j) * hq * D + head * D + 4 * tid;
        op[0] = __float2bfloat16_rn(v.x * r / (1.f + __expf(-g[0])));
        op[1] = __float2bfloat16_rn(v.y * r / (1.f + __expf(-g[1])));
        op[2] = __float2bfloat16_rn(v.z * r / (1.f + __expf(-g[2])));
        op[3] = __float2bfloat16_rn(v.w * r / (1.f + __expf(-g[3])));
    }
}

// attn_comb with NT threads (NT / 16 chunk lanes): the full-layer merge at batch x q_len <= 8 (d1 full 250 chunks on 16 CTAs, v1 full
// 179 chunks on 128 CTAs) is a serial L2 round trip per 8 x 8 chunks with 128 threads; NT 512 / 256 issue the whole row in 1-2 rounds.
template <int L, int WIN, int NT>
__global__ void __launch_bounds__(NT) attn_comb_n(const float* pml, const float* po, const __nv_bfloat16* __restrict__ qkv,
                                                  int nchunk, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ outp,
                                                  const int* __restrict__ seq_lens, int chunk, float vmul) {
    constexpr int hq = HQ, window = WIN, NW = NT / 32, CL = NT / 16, NR = (512 + NT - 1) / NT, NP = 8;
    const int q = blockIdx.x % (L * hq), b = blockIdx.x / (L * hq);
    const int j = q / hq, head = q % hq;
    const int stride = nchunk;
    {
        const int seq = seq_lens[b];
        const int lo = window ? max(0, seq - window + 1) : 0;
        nchunk = min(nchunk, (seq + L - lo + chunk - 1) / chunk);
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qw = (2 * hq + 2 * HKV) * D;
    __shared__ float wgt[CMAX];
    __shared__ float redm[NW], reds[NW];
    __shared__ float4 accs[CL][16];
    const float2* ml = reinterpret_cast<const float2*>(pml + ((size_t)b * L * hq + q) * stride * 2);
    const float* o = po + ((size_t)b * L * hq + q) * stride * D;
    const int dl = tid & 15, cl = tid >> 4;
    float g[4] = {0.f, 0.f, 0.f, 0.f};
    if (tid < 16) {
        const __nv_bfloat16* gp = qkv + ((size_t)b * L + j) * qw + (hq + 2 * HKV) * D + head * D + 4 * tid;
        g[0] = __bfloat162float(gp[0]), g[1] = __bfloat162float(gp[1]), g[2] = __bfloat162float(gp[2]), g[3] = __bfloat162float(gp[3]);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float2 mlr[NR];
    float4 pv[NP];
    float mm = -INFINITY;
#pragma unroll
    for (int k = 0; k < NR; k++) {
        const int c = tid + NT * k;
        mlr[k] = make_float2(-INFINITY, 0.f);
        if (c < nchunk) mlr[k] = ml[c];
        mm = fmaxf(mm, mlr[k].x);
    }
#pragma unroll
    for (int i = 0; i < NP; i++) {
        const int c = cl + CL * i;
        pv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < nchunk) pv[i] = *reinterpret_cast<const float4*>(o + (size_t)c * D + 4 * dl);
    }
    float sum = 0.f;
    if (nchunk > NT * NR) {
        for (int c = tid + NT * NR; c < nchunk; c += NT) mm = fmaxf(mm, ml[c].x);
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, k));
    if (lane == 0) redm[warp] = mm;
    __syncthreads();
    mm = redm[0];
#pragma unroll
    for (int w = 1; w < NW; w++) mm = fmaxf(mm, redm[w]);
#pragma unroll
    for (int k = 0; k < NR; k++) {
        const int c = tid + NT * k;
        if (c < nchunk) {
            const float w = mlr[k].x == -INFINITY ? 0.f : exp2f(mlr[k].x - mm);
            wgt[c] = w;
            sum += w * mlr[k].y;
        }
    }
    if (nchunk > NT * NR) {
        for (int c = tid + NT * NR; c < nchunk; c += NT) {
            const float2 m = ml[c];
            const float w = m.x == -INFINITY ? 0.f : exp2f(m.x - mm);
            wgt[c] = w;
            sum += w * m.y;
        }
    }
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    if (lane == 0) reds[warp] = sum;
    __syncthreads();
    sum = reds[0];
#pragma unroll
    for (int w = 1; w < NW; w++) sum += reds[w];
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int i = 0; i < NP; i++) {
        const int c = cl + CL * i;
        if (c < nchunk) {
            const float w = wgt[c];
            acc.x += w * pv[i].x, acc.y += w * pv[i].y, acc.z += w * pv[i].z, acc.w += w * pv[i].w;
        }
    }
#pragma unroll 4
    for (int c = cl + CL * NP; c < nchunk; c += CL) {
        const float4 v = *reinterpret_cast<const float4*>(o + (size_t)c * D + 4 * dl);
        const float w = wgt[c];
        acc.x += w * v.x, acc.y += w * v.y, acc.z += w * v.z, acc.w += w * v.w;
    }
    accs[cl][dl] = acc;
    __syncthreads();
    if (tid < 16) {
        float4 v = accs[0][tid];
#pragma unroll
        for (int k = 1; k < CL; k++) {
            const float4 u = accs[k][tid];
            v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
        }
        const float sc = *v_scale * vmul / sum;
        v.x *= sc, v.y *= sc, v.z *= sc, v.w *= sc;
        float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
        for (int k = 8; k; k >>= 1) ss += __shfl_xor_sync(0x0000ffffu, ss, k);
        const float r = rsqrtf(ss / D + EPS);
        __nv_bfloat16* op = outp + ((size_t)b * L + j) * hq * D + head * D + 4 * tid;
        op[0] = __float2bfloat16_rn(v.x * r / (1.f + __expf(-g[0])));
        op[1] = __float2bfloat16_rn(v.y * r / (1.f + __expf(-g[1])));
        op[2] = __float2bfloat16_rn(v.z * r / (1.f + __expf(-g[2])));
        op[3] = __float2bfloat16_rn(v.w * r / (1.f + __expf(-g[3])));
    }
}

template <int L, int WIN, bool PH = false, bool FL = false>  // FL: attn_v8 flat split (partial slots a request in segc)
__global__ void __launch_bounds__(128) attn_comb_w(const float* pml, const float* po, const __nv_bfloat16* __restrict__ qkv, int nchunk,
                                                   const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ outp,
                                                   const int* __restrict__ seq_lens, int chunk, float vmul, int rows_total, const int* __restrict__ segc) {
    constexpr int hq = HQ, hkv = HKV, window = WIN;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const bool valid = r < rows_total;
    const int rr = valid ? r : 0;
    const int q = rr % (L * hq), b = rr / (L * hq);
    const int j = q / hq, head = q % hq;
    const int stride = nchunk;
    const int seq = seq_lens[b];
    const int lo = window ? max(0, seq - window + 1) : 0;
    const int ncv = FL ? min(nchunk, segc[b]) : min(nchunk, (seq + L - lo + chunk - 1) / chunk);
    const int qw = (2 * hq + 2 * hkv) * D;
    const int cl = lane >> 3, dl = lane & 7;
    const uint4 graw = *reinterpret_cast<const uint4*>(qkv + ((size_t)b * L + j) * qw + (hq + 2 * hkv) * D + head * D + 8 * dl);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const float2* ml = reinterpret_cast<const float2*>(pml + ((size_t)b * L * hq + q) * stride * 2);
    const float* o = po + ((size_t)b * L * hq + q) * stride * D;
    float4 pv[8][2];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int c = cl + 4 * i;
        pv[i][0] = pv[i][1] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < ncv) {
            if constexpr (PH) {  // f16 partials: 8 halves a lane
                const uint4 w = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(po) + (((size_t)b * L * hq + q) * stride + c) * D + 8 * dl);
                const float2 f0 = unpack_f16(w.x), f1 = unpack_f16(w.y), f2 = unpack_f16(w.z), f3 = unpack_f16(w.w);
                pv[i][0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                pv[i][1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            } else {
                pv[i][0] = *reinterpret_cast<const float4*>(o + (size_t)c * D + 8 * dl);
                pv[i][1] = *reinterpret_cast<const float4*>(o + (size_t)c * D + 8 * dl + 4);
            }
        }
    }
    const float2 m = lane < ncv ? ml[lane] : make_float2(-INFINITY, 0.f);
    float mm = m.x;
#pragma unroll
    for (int k = 16; k; k >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, k));
    const float w = m.x == -INFINITY ? 0.f : exp2f(m.x - mm);
    float sum = w * m.y;
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int c = cl + 4 * i;
        const float wc = __shfl_sync(0xffffffffu, w, c & 31);
        if (c < ncv) {
            acc[0] += wc * pv[i][0].x, acc[1] += wc * pv[i][0].y, acc[2] += wc * pv[i][0].z, acc[3] += wc * pv[i][0].w;
            acc[4] += wc * pv[i][1].x, acc[5] += wc * pv[i][1].y, acc[6] += wc * pv[i][1].z, acc[7] += wc * pv[i][1].w;
        }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
        acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], 8);
        acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], 16);
    }
    const float sc = *v_scale * vmul / sum;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) acc[e] *= sc, ss += acc[e] * acc[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rs = rsqrtf(ss / D + EPS);
    if (valid && cl == 0) {
        const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&graw);
        __align__(16) __nv_bfloat16 ob[8];
#pragma unroll
        for (int e = 0; e < 8; e++) ob[e] = __float2bfloat16_rn(acc[e] * rs / (1.f + __expf(-__bfloat162float(gb[e]))));
        *reinterpret_cast<uint4*>(outp + ((size_t)b * L + j) * hq * D + head * D + 8 * dl) = *reinterpret_cast<const uint4*>(ob);
    }
}

}

template <typename K, typename... A>
static void launch_nt(K kern, int blocks, int nt, cudaStream_t st, bool pdl, A... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks), cfg.blockDim = dim3(nt), cfg.dynamicSmemBytes = 0, cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kern, args...);
}

template <typename K, typename... A>
static void launch(K kern, int blocks, cudaStream_t st, bool pdl, A... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks), cfg.blockDim = dim3(128), cfg.dynamicSmemBytes = 0, cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;  // measured 2026-10-23 22:42 (pod): the early-launched merge costs 1.6 us on verify-32 sliding, helps at b1/b16
    cudaLaunchKernelEx(&cfg, kern, args...);
}

static bool g_part_pdl = false;
static int g_v8 = 0;  // attn_v8 variant index (-1: the attn_part8 path)
static constexpr int V8VARS[] = {83886336};
template <auto K>
static void part(dim3 grid, int threads, int smem, cudaStream_t st, const okca::Args& a) {
    static const bool set = cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess;
    (void)set;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid, cfg.blockDim = dim3(threads), cfg.dynamicSmemBytes = smem, cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = g_part_pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, K, a);
}

static std::vector<torch::Tensor> run_attn(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
                      torch::Tensor v_scale, torch::Tensor page_table, torch::Tensor seq_lens, int64_t batch, int64_t L, int64_t page,
                      int64_t window, double theta, double qk_scale, double sm_scale, int64_t chunk, int64_t nchunk, int64_t hq,
                      int64_t hkv, int64_t vsel, int64_t pdl, bool comb) {
    using namespace okca;
    TORCH_CHECK(L == 1 || L == 8, "q_len 1 or 8");
    TORCH_CHECK(hq == HQ && hkv == HKV && (window == 0 || window == 2048), "built for 16 query / 2 KV heads, window 2048 or full");
    auto out = torch::empty({batch, L, hq * D}, qkv.options());
    TORCH_CHECK(nchunk <= CMAX, "too many chunks");
    TORCH_CHECK(page > 0 && (page & (page - 1)) == 0, "page size a power of two");
    const bool fw = comb && L == 1 && window == 0 && page == 1 && batch >= 16 && batch <= FW_MAXB && k_cache.numel() < (1LL << 32);  // A-dec fw2 (32-bit row offsets)
    const int fwg = 2 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    if (fw) nchunk = fwg;  // partial slots a row: a request's segments (<= CTAs)
    auto pml = torch::empty({batch, L * hq, nchunk, 2}, qkv.options().dtype(torch::kFloat32));
    auto po = torch::empty({batch, L * hq, nchunk, D}, qkv.options().dtype(torch::kFloat32));
    Args a{(const __nv_bfloat16*)qkv.data_ptr(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(), page_table.data_ptr<int>(),
           seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
           pml.data_ptr<float>(), po.data_ptr<float>(), (int)page_table.size(1), (int)page, (int)nchunk, (int)chunk, (float)theta,
           (float)qk_scale, (float)sm_scale, __builtin_ctz((unsigned)page)};
    auto st = at::cuda::getCurrentCUDAStream();
    float vmul = L == 8 && (window || vsel == 4) ? 256.f : 1.f;  // s2 verify kernel: scaled cache -> integer V path keeps the f16 O in range
    const int rows = batch * L * hq;
    g_part_pdl = batch * L <= 8;
    if (fw) {
        auto segc = torch::empty({batch}, qkv.options().dtype(torch::kInt32));
        static const bool fwset = cudaFuncSetAttribute(attn_part_fw, cudaFuncAttributeMaxDynamicSharedMemorySize, fw_smem()) == cudaSuccess;
        (void)fwset;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(fwg), cfg.blockDim = dim3((FW_C + FW_P) * 32), cfg.dynamicSmemBytes = fw_smem(), cfg.stream = st;
        cudaLaunchKernelEx(&cfg, attn_part_fw, a, (int)batch, segc.data_ptr<int>());
        launch(attn_comb<1, 0, true>, rows, st, true, (const float*)pml.data_ptr<float>(), (const float*)po.data_ptr<float>(),
               (const __nv_bfloat16*)qkv.data_ptr(), (int)nchunk, (const float*)v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(),
               (const int*)seq_lens.data_ptr<int>(), 1, vmul, (const int*)segc.data_ptr<int>());
        return {out, pml, po};
    }
    auto run = [&](auto win, auto pg) {
        constexpr int W = decltype(win)::value;
        constexpr bool P = decltype(pg)::value;
        // verify 16 / 32 full (comb_w path): f16 partials (pod hca session 2: v16 full -2.3, v32 full -1.2 us; with the wide merge -2.9 / -3.2)
        const bool ph = P && L == 8 && W == 0 && vsel != 4 && batch >= 16 && nchunk <= 32;
        bool v8 = false, v8m = false, v8fs = false;  // v8m: attn_v8 merged in-kernel (no comb launch); v8fs: flat split (segc merge)
        auto v8segc = torch::empty({batch}, qkv.options().dtype(torch::kInt32));  // attn_v8 flat split: partial slots a request
        a.segc = v8segc.data_ptr<int>(), a.fs_batch = (int)batch;
        if constexpr (W == 0 && P) if (ph && chunk % 64 == 0 && g_v8 >= 0 && (!(V8VARS[g_v8] & (4096 | 16384)) || (a.ws && batch <= V8MAXB))) {
            if (g_v8 == 0) part<attn_v8<V8OFF, 83886336>>(dim3(fwg), 384, v8_smem(83886336), st, a);
            v8 = true;
            v8m = V8VARS[g_v8] & (4096 | 16384);
            v8fs = V8VARS[g_v8] & 67108864;
        }
        if (v8) {}
        else if (L == 1) part<attn_part_mma<1, 3, 3, W, P>>(dim3(nchunk, batch, 1), WARPS_D * 32, part_smem_mma<1, 3>(), st, a);
        else if (W || vsel == 4) part<attn_part8<true, 3, 5, W, P>>(dim3(nchunk * HKV, batch), WARPS * 32, part8_smem(3), st, a);
        else if constexpr (W == 0) {
            if constexpr (P) if (ph) { part<attn_part8<false, 3, 5, 0, P, true>>(dim3(nchunk * HKV, batch), WARPS * 32, part8_smem(3), st, a); }
            if (!ph) part<attn_part8<false, 3, 5, 0, P>>(dim3(nchunk * HKV, batch), WARPS * 32, part8_smem(3), st, a);
        }
        auto args = std::make_tuple((const float*)pml.data_ptr<float>(), (const float*)po.data_ptr<float>(), (const __nv_bfloat16*)qkv.data_ptr(),
                                    (int)nchunk, (const float*)v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(),
                                    (const int*)seq_lens.data_ptr<int>(), (int)chunk, vmul);
        if (v8m) return;  // attn_v8 merged in-kernel
        if (!comb) return;  // ov-fewer: the merge runs in the o-proj gvb
        std::apply([&](auto... x) {
            // full layer, batch x q_len <= 8 (d1 full 250 chunks on 16 CTAs, v1 full 179 on 128): wide merge CTAs (pod hca session 2:
            // d1 full -0.9, v1 full -1.3 us, 3 runs vs noise copy -0.1)
            if constexpr (W == 0) if (batch * L <= 8 && nchunk > 64) {
                if (L == 1) launch_nt(attn_comb_n<1, W, 512>, rows, 512, st, true, x...);
                else launch_nt(attn_comb_n<8, W, 256>, rows, 256, st, true, x...);
                return;
            }
            if (L == 1) launch(attn_comb<1, W>, rows, st, true, x..., (const int*)nullptr);
            else if (v8fs) { if constexpr (W == 0 && P) launch(attn_comb_w<8, W, true, true>, (rows + 3) / 4, st, pdl != 0, x..., rows, (const int*)v8segc.data_ptr<int>()); }
            else if (ph) { if constexpr (W == 0 && P) launch(attn_comb_w<8, W, true>, (rows + 3) / 4, st, pdl != 0, x..., rows, (const int*)nullptr); }
            else if (nchunk <= 32) launch(attn_comb_w<8, W>, (rows + 3) / 4, st, pdl != 0, x..., rows, (const int*)nullptr);
            else launch(attn_comb<8, W>, rows, st, true, x..., (const int*)nullptr);
        }, args);
    };
    using T0 = std::integral_constant<int, 0>;
    using TW = std::integral_constant<int, 2048>;
    if (window && page == 1) run(TW{}, std::true_type{});
    else if (window) run(TW{}, std::false_type{});
    else if (page == 1) run(T0{}, std::true_type{});
    else run(T0{}, std::false_type{});
    return {out, pml, po};
}

torch::Tensor forward(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
                      torch::Tensor v_scale, torch::Tensor page_table, torch::Tensor seq_lens, int64_t batch, int64_t L, int64_t page,
                      int64_t window, double theta, double qk_scale, double sm_scale, int64_t chunk, int64_t nchunk, int64_t hq,
                      int64_t hkv, int64_t vsel, int64_t pdl) {
    return run_attn(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, batch, L, page, window, theta, qk_scale,
                    sm_scale, chunk, nchunk, hq, hkv, vsel, pdl, true)[0];
}

std::vector<torch::Tensor> forward_part(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                      torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table, torch::Tensor seq_lens, int64_t batch,
                      int64_t L, int64_t page, int64_t window, double theta, double qk_scale, double sm_scale, int64_t chunk,
                      int64_t nchunk, int64_t hq, int64_t hkv, int64_t vsel, int64_t pdl) {
    auto r = run_attn(qkv, cache_loc, k_cache, v_cache, k_scale, v_scale, page_table, seq_lens, batch, L, page, window, theta, qk_scale,
                      sm_scale, chunk, nchunk, hq, hkv, vsel, pdl, false);
    return {r[1], r[2]};
}
'''

_AV8_CPP = '''
#include <torch/extension.h>
torch::Tensor forward(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
                      torch::Tensor v_scale, torch::Tensor page_table, torch::Tensor seq_lens, int64_t batch, int64_t L, int64_t page,
                      int64_t window, double theta, double qk_scale, double sm_scale, int64_t chunk, int64_t nchunk, int64_t hq, int64_t hkv, int64_t vsel, int64_t pdl);
std::vector<torch::Tensor> forward_part(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
                      torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table, torch::Tensor seq_lens, int64_t batch,
                      int64_t L, int64_t page, int64_t window, double theta, double qk_scale, double sm_scale, int64_t chunk,
                      int64_t nchunk, int64_t hq, int64_t hkv, int64_t vsel, int64_t pdl);
'''


_av8_mods = {}


def _av8():
    name = "okc_av8_attn"
    if name not in _av8_mods:
        _av8_mods[name] = load_inline(name=name, cpp_sources=_AV8_CPP, cuda_sources=_AV8_CUDA, functions=["forward", "forward_part"],
                                      extra_cuda_cflags=["-O3"], verbose=False)
    return _av8_mods[name]


_AV8_SMS = None
_AV8_CHUNK = {(1, 1, False): 384, (16, 1, False): 1792, (32, 1, True): 256}


def _av8_forward(qkv, data, sms, part_only=False):
    """The attention board's chunk policy (c18, lab tables 2026-10-23 on the H100)."""
    cfg = data["config"]
    batch, L, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    span = (window - 1 + L) if window else data["page_table"].shape[1] * page  # the most keys a request can attend
    pairs = cfg["num_kv_heads"] // (1 if L == 8 else 2)
    waves = 1 if window else 2  # H200 table wd1 = 2 (batch-1 decode full layers)
    if L == 8:
        waves = 3 if (batch == 1 and not window) or (window and batch >= 16) else 2
    chunk = max(64, min(4096 if L == 8 else 2048, -(-(batch * pairs * span) // int(sms * waves)) + 63 & ~63))
    if L == 1 and not window and batch >= 32:
        chunk = min(chunk, 1024)
    if window or 65536 <= span <= 131072:
        chunk = _AV8_CHUNK.get((batch, L, bool(window)), chunk)
    if L == 8 and not window and batch >= 16 and page == 1 and cfg["kv_scale"] == 1.0:  # attn_v8: one CTA a chunk for both KV heads, 2 a SM
        chunk = 64 * -(-span // (64 * 32))  # attn_v8 flat split (aver2fs): 32 partial slots a request, CTAs assigned over the requests' tiles in-kernel
    nchunk = -(-span // chunk)
    pdl = 0 if (L == 8 and window and batch * 8 * cfg["num_q_heads"] >= 4096) else 1
    vsel = 4 if (L == 8 and cfg["kv_scale"] != 1.0) else 0  # s2 verify kernel: scaled cache -> integer V path keeps the f16 O in range
    if part_only:  # ov-fewer: partials only; the merge runs in the o-proj gvb (merge arguments returned with them)
        pml, po = _av8().forward_part(qkv, data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                                       data["page_table"], data["seq_lens"], batch, L, page, window, float(cfg["rope_theta"]),
                                       float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), chunk, nchunk, cfg["num_q_heads"],
                                       cfg["num_kv_heads"], vsel, pdl)
        return pml, po, nchunk, chunk, L, window, 256.0 if (L == 8 and (window or vsel == 4)) else 1.0
    return _av8().forward(qkv, data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], data["page_table"],
                           data["seq_lens"], batch, L, page, window, float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]),
                           float(cfg["sm_scale"]), chunk, nchunk, cfg["num_q_heads"], cfg["num_kv_heads"], vsel, pdl).view(batch * L, -1)




_kernel_fn_s1k = kernel_fn


def kernel_fn(data):
    cfg = data["config"]
    if cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2:
        global _AV8_SMS
        if _AV8_SMS is None:
            _AV8_SMS = torch.cuda.get_device_properties(data["qkv"].device).multi_processor_count
        batch, L = cfg["batch"], cfg["q_len"]
        qkv = data["qkv"].reshape(batch * L, -1).contiguous()
        return _av8_forward(qkv, data, _AV8_SMS).view(batch, L, -1)
    return _kernel_fn_s1k(data)


# >>> from vjeux/okc-2026 f35a41ee (muse_attention_decode.py, md5 bfb1aaa3), Apache-2.0 (see the notice at the top of this file); edits: def kernel_fn renamed _vj_kernel_fn; line 1 (the okc marker) dropped; SCH / SKEW / F16S edits marked in the CUDA text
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
#ifndef FL8ST
#define FL8ST 3   // b9 labs 3 + 5: ring stages of the flat q_len 8 instance, 3 vs 4 = -0.69 / -0.90 us at v32f / v16f (paired, A/A +-0.15); 5 stages halve the CTAs a SM (+16 / +31 us)
#endif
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
  static constexpr int STAGES = F ? ((L == 1) ? 3 : FL8ST) : 3;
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
  int sk, skK, skF;     // modified from vjeux/okc-2026 f35a41ee (SKEW, ours): on, weight delta (16 +- K), splits that are first on an SM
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

// modified from vjeux/okc-2026 f35a41ee (SCH, ours): SCH switches. SCH_SB = 32: sliding q_len 8 plans use the SCH instances (0: off); SCH_OFS = octaves the stored offset sits below the first tile's row max
// (P of that max = 2^SCH_OFS: keeps the small-P tail on e4m3's normal codes; emulation tools/attn-vj/emu_vj.py).
#ifndef SCH_SB
#define SCH_SB 224
#endif
// modified from vjeux/okc-2026 f35a41ee (SCHF, ours): SCH_SBF = the SB bits of the non-flat FULL q_len 8 plans (0: plain instances as in boba6)
#ifndef SCH_SBF
#define SCH_SBF 224
#endif
// modified from vjeux/okc-2026 f35a41ee (SCH, ours): SCH_SBFL = the MODE bits of the flat (producer / consumer) q_len 8 instance (v16f / v32f at the block; 0: plain)
#ifndef SCH_SBFL
#define SCH_SBFL 224
#endif
// modified from vjeux/okc-2026 f35a41ee (BFM, ours): OKC_BFM8 = 1: q_len 8 merge workspace rows in bf16 (see the helpers ld_acc8 / zero_acc8, the red site in segment)
#ifndef OKC_BFM8
#define OKC_BFM8 1
#endif
#ifndef SCH_OFS
#define SCH_OFS 2.f
#endif
// modified from vjeux/okc-2026 f35a41ee (SCH, ours): SCH helpers. code = low byte of f16(1024 + round(8 (x - cr) + 56)) = the e4m3 bit pattern of 2^(x - cr) (Schraudolph); a clamp at 1024 keeps
// scores far below the offset at code 0 (P = 0). k8 = f16x2(8 ssc), cd = f16x2(1080 - 8 cr) with cr on the 1/8 grid (an exact integer in f16).
__device__ __forceinline__ uint32_t sch_cd(float cr) {
  __half2 h = __floats2half2_rn(1080.f - 8.f * cr, 1080.f - 8.f * cr);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t sch_k8(float ssc) {
  __half2 h = __floats2half2_rn(8.f * ssc, 8.f * ssc);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t sch4(float x0, float x1, float x2, float x3, uint32_t k8, uint32_t cd) {
  uint32_t r;
  asm("{\n\t.reg .b32 a, b;\n\t"
      "cvt.rn.f16x2.f32 a, %2, %1;\n\t"
      "cvt.rn.f16x2.f32 b, %4, %3;\n\t"
      "fma.rn.f16x2 a, a, %5, %6;\n\t"
      "fma.rn.f16x2 b, b, %5, %6;\n\t"
      "max.f16x2 a, a, %7;\n\t"
      "max.f16x2 b, b, %7;\n\t"
      "prmt.b32 %0, a, b, 0x6420;\n\t}"
      : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3), "r"(k8), "r"(cd), "r"(0x64006400u));
  return r;
}
// modified from vjeux/okc-2026 f35a41ee (F16S, ours): f16x2 score helpers. cvt_h2 packs (lo, hi) to f16x2; hmax2 = max.f16x2; h2max_f32 folds the two halves to one f32; sch4h = sch4 on ready-made f16x2 pairs.
__device__ __forceinline__ uint32_t cvt_h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ float h2max_f32(uint32_t m) {
  float r;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tmax.f16 l, l, h;\n\tcvt.f32.f16 %0, l;\n\t}" : "=f"(r) : "r"(m));
  return r;
}
__device__ __forceinline__ uint32_t sch4h(uint32_t a, uint32_t b, uint32_t k8, uint32_t cd) {
  uint32_t r;
  asm("{\n\t.reg .b32 x, y;\n\t"
      "fma.rn.f16x2 x, %1, %3, %4;\n\t"
      "fma.rn.f16x2 y, %2, %3, %4;\n\t"
      "max.f16x2 x, x, %5;\n\t"
      "max.f16x2 y, y, %5;\n\t"
      "prmt.b32 %0, x, y, 0x6420;\n\t}"
      : "=r"(r) : "r"(a), "r"(b), "r"(k8), "r"(cd), "r"(0x64006400u));
  return r;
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
// modified from vjeux/okc-2026 f35a41ee (F16S, ours): D[64x64] f16 (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor): 16 registers, 2 columns of a row per register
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
__device__ __forceinline__ void reg_fence_u(uint32_t& r) { asm volatile("" : "+r"(r)::"memory"); }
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
// modified from vjeux/okc-2026 f35a41ee (BFM, ours): bf16 merge workspace helpers (row = 64 floats of stride, the first 128 B hold 64 bf16 in lane order: word 8 tig + t = dims 8 t + 2 tig + {0, 1})
__device__ __forceinline__ void red_bf16x8(float* a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" ::"l"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
template <bool BFM>
__device__ __forceinline__ void ld_acc8(const float* acc, const int part, float4& a, float4& b) {
  if constexpr (BFM) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(acc - part * 8) + part;
    const uint32_t u0 = __ldcg(w), u1 = __ldcg(w + 8), u2 = __ldcg(w + 16), u3 = __ldcg(w + 24);
    a = make_float4(__uint_as_float(u0 << 16), __uint_as_float(u0 & 0xffff0000u), __uint_as_float(u1 << 16), __uint_as_float(u1 & 0xffff0000u));
    b = make_float4(__uint_as_float(u2 << 16), __uint_as_float(u2 & 0xffff0000u), __uint_as_float(u3 << 16), __uint_as_float(u3 & 0xffff0000u));
  } else {
    a = __ldcg(reinterpret_cast<const float4*>(acc));
    b = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
  }
}
template <bool BFM>
__device__ __forceinline__ void zero_acc8(float* acc, const int part) {
  if constexpr (BFM) {
    uint32_t* w = reinterpret_cast<uint32_t*>(acc - part * 8) + part;
    w[0] = 0u; w[8] = 0u; w[16] = 0u; w[24] = 0u;
  } else {
    *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
    *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
}

// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
// cold instruction cache (an 8-way unrolled version cost ~2x the instructions).
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  constexpr bool BFM = (L == 8) && OKC_BFM8;
  if (p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      float4 xa, xb;
      ld_acc8<BFM>(acc, part, xa, xb);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      zero_acc8<BFM>(acc, part);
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
        ld_acc8<BFM>(acc, part, xa[c], xb[c]);
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        zero_acc8<BFM>(acc, part);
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
        ld_acc8<BFM>(acc, part, xa[u], xb[u]);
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
        zero_acc8<BFM>(acc, part);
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
  constexpr bool BFM = (L == 8) && OKC_BFM8;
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
      ld_acc8<BFM>(acc, part, xa[u], xb[u]);
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        zero_acc8<BFM>(acc, part);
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
  constexpr bool SCH = (L == 8) && (MODE & 32) != 0;   // modified from vjeux/okc-2026 f35a41ee (SCH, ours)
  constexpr bool SCH2 = SCH && (MODE & 64) != 0;    // modified from vjeux/okc-2026 f35a41ee (F16S, ours): f16x2 row max + P code
  constexpr bool F16S = SCH2 && (MODE & 128) != 0;  // modified from vjeux/okc-2026 f35a41ee (F16S, ours): f16 accumulators for QK^T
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
  const uint32_t sch_k8v = SCH ? sch_k8(ssc) : 0u;   // modified from vjeux/okc-2026 f35a41ee (SCH, ours)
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
    uint32_t sh[16];   // modified from vjeux/okc-2026 f35a41ee (F16S, ours): f16x2 scores (F16S: the wgmma output; SCH2: converted from s)
    wgmma_fence();
    
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      
      if constexpr (F16S) {   // modified from vjeux/okc-2026 f35a41ee (F16S, ours)
        wgmma_m64n64k32_e4m3_ss_h(sh, qdesc0, kd, 0);
        wgmma_m64n64k32_e4m3_ss_h(sh, qd2, kd2, 1);
      } else {
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
      }
     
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
    if constexpr (F16S) {   // modified from vjeux/okc-2026 f35a41ee (F16S, ours)
#pragma unroll
      for (int e = 0; e < 16; ++e) reg_fence_u(sh[e]);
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
        if constexpr (F16S) {   // modified from vjeux/okc-2026 f35a41ee (F16S, ours): lanes of the f16x2 register outside [vlo, vhi] become -inf (0xFC00)
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int pos = t0 + 8 * nt + 2 * tig;
            const uint32_t keep = ((pos >= vlo && pos <= vhi) ? 0x0000FFFFu : 0u) | ((pos + 1 >= vlo && pos + 1 <= vhi) ? 0xFFFF0000u : 0u);
            sh[2 * nt + hf] = (sh[2 * nt + hf] & keep) | (0xFC00FC00u & ~keep);
          }
        } else {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
        }
      }
    }
    // after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
    constexpr bool PCHK = WS && !SCH;   // modified from vjeux/okc-2026 f35a41ee (SCH, ours): the packed-P check is the MUFU path's; SCH runs the row-max offset test
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if constexpr (SCH2) {   // modified from vjeux/okc-2026 f35a41ee (F16S, ours): row maxima on the f16x2 pairs (14 max.f16x2 + the half folds)
      if constexpr (!F16S) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          sh[2 * nt] = cvt_h2(s[4 * nt], s[4 * nt + 1]);
          sh[2 * nt + 1] = cvt_h2(s[4 * nt + 2], s[4 * nt + 3]);
        }
      }
      uint32_t ml = sh[0], mh = sh[1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) {
        ml = hmax2(ml, sh[2 * nt]);
        mh = hmax2(mh, sh[2 * nt + 1]);
      }
      mlo = h2max_f32(ml);
      mhi = h2max_f32(mh);
    } else if (!chk) {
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
      if constexpr (SCH) { dlo = rintf(8.f * (dlo - SCH_OFS)) * 0.125f; dhi = rintf(8.f * (dhi - SCH_OFS)) * 0.125f; }   // modified from vjeux/okc-2026 f35a41ee (SCH, ours)
      cr[0] = dlo; cr[1] = dhi;
      
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
         mlo = quad_max(mlo); mhi = quad_max(mhi);    // (warp-uniform branch: full-mask shuffles)
        
        float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        if constexpr (SCH) { nlo = fmaxf(cr[0], rintf(8.f * (mlo - SCH_OFS)) * 0.125f); nhi = fmaxf(cr[1], rintf(8.f * (mhi - SCH_OFS)) * 0.125f); }   // modified from vjeux/okc-2026 f35a41ee (SCH, ours)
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
      const uint32_t sch_cl = SCH ? sch_cd(dlo) : 0u, sch_ch = SCH ? sch_cd(dhi) : 0u;   // modified from vjeux/okc-2026 f35a41ee (SCH, ours)
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        for (;;) {   // (repeated once after a rare offset move; otherwise a single pass)
        if constexpr (SCH) {   // modified from vjeux/okc-2026 f35a41ee (SCH, ours): P bytes by integer/f16 code, no MUFU
          if constexpr (SCH2) {   // modified from vjeux/okc-2026 f35a41ee (F16S, ours): sh[2 nt + hf] = columns 8 nt + 2 tig, +1 of row g + 8 hf; half kk = nt 4 kk .. 4 kk + 3
            const uint32_t* hv = sh + 8 * kk;
            pa[kk][0] = sch4h(hv[0], hv[2], sch_k8v, sch_cl);
            pa[kk][1] = sch4h(hv[1], hv[3], sch_k8v, sch_ch);
            pa[kk][2] = sch4h(hv[4], hv[6], sch_k8v, sch_cl);
            pa[kk][3] = sch4h(hv[5], hv[7], sch_k8v, sch_ch);
          } else {
          pa[kk][0] = sch4(sv[0], sv[1], sv[4], sv[5], sch_k8v, sch_cl);
          pa[kk][1] = sch4(sv[2], sv[3], sv[6], sv[7], sch_k8v, sch_ch);
          pa[kk][2] = sch4(sv[8], sv[9], sv[12], sv[13], sch_k8v, sch_cl);
          pa[kk][3] = sch4(sv[10], sv[11], sv[14], sv[15], sch_k8v, sch_ch);
          }
        } else {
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
          if constexpr (LSYNCN || LSYNC) {   // every warp's V^T for this tile written (and visible to the async proxy)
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
    if constexpr (L == 1) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else {
      if constexpr (OKC_BFM8) {   // modified from vjeux/okc-2026 f35a41ee (BFM, ours): bf16 row in lane order, two 16-byte reds
        uint32_t w[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          const __nv_bfloat162 h2 = __floats2bfloat162_rn(o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
          w[t] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        red_bf16x8(acc + 8 * tig, w[0], w[1], w[2], w[3]);
        red_bf16x8(acc + 8 * tig + 4, w[4], w[5], w[6], w[7]);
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
    if constexpr ((MODE & 16) != 0) { if (((n_keys + 63) >> 6) >= 3 * p.n_splits) nact = p.n_splits; }   // SKEW: every split holds >= 1 tile (T >= 3 n_splits)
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

// modified from vjeux/okc-2026 f35a41ee (SKEW, ours, MODE & 16): first-wave splits (the F lowest blockIdx, first on their SM and favoured by the warp schedulers) take a larger share of the tiles.
// start tile of split c out of T tiles: floor(T * W(c) / W(n)), W cumulative weights; c >= n_splits -> T. Neighbours evaluate the same expression, so the ranges tile
// [0, T) exactly (monotone in c). Valid for T >= 3 * n_splits and K <= 8 (the caller falls back to equal chunks otherwise).
__device__ __forceinline__ int sk_tile(const Params& p, int c, int T) {
  if (c >= p.n_splits) return T;
  const int F = p.skF, wA = 16 + p.skK, wB = 16 - p.skK;
  const int Wc = c <= F ? c * wA : F * wA + (c - F) * wB;
  const int Wt = F * wA + (p.n_splits - F) * wB;
  return __float2int_rd(__fdividef((float)T * (float)Wc, (float)Wt));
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
    if constexpr ((MODE & 16) != 0) {   // SKEW
      const int T = (n_keys + 63) >> 6;
      if (T >= 3 * p.n_splits) {
        start = lo + sk_tile(p, split, T) * 64;
        end = min(seq + L, lo + sk_tile(p, split + 1, T) * 64);
      }
    }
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

typedef void (*KernFnT)(const Params);
// modified from vjeux/okc-2026 f35a41ee (SCHF, ours): the SKEW instance carries the launch's SB bits
template <int L, int SB>
KernFnT sk_inst() {
  if constexpr (L == 8) return attn_kernel<L, false, 27 | SB>;
  else return nullptr;
}

template <int L, int SB>
void launch_sb(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool pdl) {
  Params p = p0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0, occ_sk = 0;   // the coop ONE / SPEC / SPEC-ONE instances
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode (1 plain split-KV, 2 clusters, 3 cooperative)
  // modified from vjeux/okc-2026 f35a41ee (SCH, ours): SB = 32 builds every non-cluster instance with the SCH softmax (sliding q_len 8 plans); cluster mode keeps the plain instance
  static const KernFn kn[4] = {attn_kernel<L, false, 2>, attn_kernel<L, false, 1 | SB>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3 | SB>};
  static const KernFn kn1[4] = {0, attn_kernel<L, false, 5 | SB>, 0, attn_kernel<L, false, 7 | SB>};
  static const KernFn ksp[4] = {0, attn_kernel<L, false, 9 | SB>, 0, attn_kernel<L, false, 11 | SB>};
  static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13 | SB>, 0, attn_kernel<L, false, 15 | SB>};
  static const KernFn ksk = sk_inst<L, SB>();   // SKEW instance (L == 8 only)
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true, (L == 8 ? SCH_SBFL : 0)>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    if (ksk) {
      cudaFuncSetAttribute(ksk, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sk, ksk, Cfg<L, false>::NTX, sm_n);
    }
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true, (L == 8 ? SCH_SBFL : 0)>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  // the cooperative finalize waits for every split of a request: only when the whole grid is resident
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  const bool cl = cs > 1;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true, (L == 8 ? SCH_SBFL : 0)> : kn[cl ? 2 : (q.coop ? 3 : 1)];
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
  if (ksk && p.sk && q.coop && !p.flat && !cl && kern == ksp[3]) kern = ksk;   // SKEW: the plan asks for weighted ranges
  if (q.coop && !p.flat && !cl) {
    // the instance actually launched must hold the whole grid, else its grid barrier would wait forever
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
    if (ksk && kern == ksk) { occ_k = occ_sk; plain = ksp[1]; }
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

// modified from vjeux/okc-2026 f35a41ee (SCH, ours): the sliding-window q_len 8 plans run the SCH instances
template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool pdl) {
  if constexpr (L == 8 && SCH_SB != 0) {
    if (p0.window != 0) {
      launch_sb<L, SCH_SB>(p0, grid, stream, cs, pdl);
      return;
    }
    // modified from vjeux/okc-2026 f35a41ee (SCHF, ours): full plans on the per-request (non-flat) kernels
    if (SCH_SBF != 0 && !p0.flat) {
      launch_sb<L, SCH_SBF>(p0, grid, stream, cs, pdl);
      return;
    }
  }
  launch_sb<L, 0>(p0, grid, stream, cs, pdl);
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
  p.sk = (int)((tma >> 7) & 1); p.skK = (int)((tma >> 8) & 63); p.skF = (int)((tma >> 20) & 1023);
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
        name=f"okc_attn_v298{tag}_90a",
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
    if plan.get("sk"):   # modified from vjeux/okc-2026 f35a41ee (SKEW, ours): weighted ranges, weight 16 +- skK, first skF splits heavier
        tma |= (1 << 7) | ((int(plan.get("skK", 0)) & 63) << 8) | ((int(plan.get("skF", 0)) & 1023) << 20)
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
# <<< end of the block from vjeux/okc-2026 f35a41ee


# ---------------------------------------------------------------------------------------------------------------------------------
# BOBA dispatch (ours). _VJ_CASES = (batch bucket, q_len, sliding) cases run by the vjeux kernel above; every other case keeps av10's path.
# Selection basis: attn/BOBA.md (same-run lab: av10 vs vjeux per case, then the judged candidate check).
# ---------------------------------------------------------------------------------------------------------------------------------
_kernel_fn_av10 = kernel_fn
_VJ_CASES = {
    (1, 1, True),
    (1, 1, False),
    (16, 1, True),
    (16, 1, False),
    (32, 1, True),
    (32, 1, False),
    (1, 8, True),
    (1, 8, False),
    (16, 8, True),
    (32, 8, True),
    (16, 8, False),   # b9: flat q_len 8 + SCH stack (lab 2 55d5929e: paired vs av10 v16f -6.30 us, v32f -7.94 us)
    (32, 8, False),
}


def _vj_bucket(b):
    return 1 if b == 1 else (16 if b <= 16 else 32)


def _vj_sel(cfg):
    return (_vj_bucket(cfg["batch"]), cfg["q_len"], bool(cfg["window"])) in _VJ_CASES


def kernel_fn(data):
    cfg = data["config"]
    if _vj_sel(cfg) and _supported(cfg) and _fits(data):
        return _vj_kernel_fn(data)
    return _kernel_fn_av10(data)
