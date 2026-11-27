# okc: problem=muse_decode_layer
"""Muse Spark Open decoder layer on one H200 (TP8/EP8), following SGLang's MuseSpark1xDecoderLayer, with the
local experts replaced by a custom NVFP4 x BF16 grouped kernel:

  routing -> per-expert route lists (prep), activations gathered stage-major (gather),
  w13 + silu*mul and w2 + post-norm sums of squares, each one persistent kernel that streams every
  active expert's weights once through a TMA (cp.async.bulk) shared-memory ring and dequantizes
  E2M1 x E4M3 to BF16 in registers for mma.sync, then the weighted post-expert-norm sum (finalize).

Everything else is SGLang's own modules, as in the baseline."""

import ctypes
from typing import TypedDict

import numpy as np

import os
import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch import nn
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace moe {

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// e4m3 byte b (normal, positive) -> bf16 bits of value * 2^100 duplicated in both halves: (b << 4) + (220 << 7)
__device__ __forceinline__ uint32_t scale_fast(uint32_t word, int byte) {
    uint32_t dup;  // bytes [b, 0, b, 0]
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(dup) : "r"(word), "r"(0x4040u | (uint32_t)byte | ((uint32_t)byte << 8)));
    return dup * 16u + 0x6E006E00u;
}

// exact for subnormal e4m3 too
__device__ __forceinline__ uint32_t scale_exact(uint32_t word, int byte) {
    uint32_t b = (word >> (8 * byte)) & 0xFF;
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short)b));
    __half2 hh = *reinterpret_cast<__half2*>(&h2);
    float a = __low2float(hh) * 0x1p100f;
    __nv_bfloat162 x = __floats2bfloat162_rn(a, a);
    return *reinterpret_cast<uint32_t*>(&x);
}

// two e4m3 bytes (lo: row g, hi: row g+8) -> two bf16x2 of (value * 2^100), each duplicated
__device__ __forceinline__ void scales2(uint32_t two, uint32_t& sg, uint32_t& sg8) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short)two));
    __half2 hh = *reinterpret_cast<__half2*>(&h2);
    float a = __low2float(hh) * 0x1p100f, b = __high2float(hh) * 0x1p100f;
    __nv_bfloat162 x = __floats2bfloat162_rn(a, a), y = __floats2bfloat162_rn(b, b);
    sg = *reinterpret_cast<uint32_t*>(&x);
    sg8 = *reinterpret_cast<uint32_t*>(&y);
}

// Word layout for bytes p = 0..3 (lo/hi nibble = even/odd k): signs of pair p at bits 15-p (lo) and 31-p (hi);
// magnitudes of pair 0 at [8:6]/[24:22], pair 1 at [11:9]/[27:25], pair 2 at [5:3]/[21:19], pair 3 at [2:0]/[18:16].
// -> 4 bf16x2 of (code * 2^-126)
__device__ __forceinline__ void deq4(uint32_t q, uint32_t* o) {
    o[0] = q & 0x81C081C0u;
    o[1] = ((q << 1) & 0x80008000u) | ((q >> 3) & 0x01C001C0u);
    o[2] = ((q << 2) & 0x80008000u) | ((q << 3) & 0x01C001C0u);
    o[3] = ((q << 3) & 0x80008000u) | ((q << 6) & 0x01C001C0u);
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n }"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void tma_load_1d(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(d), "l"(src), "r"(bytes), "r"(b) : "memory");
}

constexpr int WBYTES = 4608;   // per stage: 64 rows x 128 k = 4 KB codes + 512 B scales
constexpr int NST = 32;        // stages per 64-row block (K = 4096)
constexpr int KDIM = 4096;

// Stage-major activations: Xs[ks][r][128] bf16, 16-byte unit u of row r stored at unit u ^ (r & 7).
__device__ __forceinline__ size_t xs_index(int ks, int r, int rstride, int e) {
    int u = e >> 3;
    return ((size_t)ks * rstride + r) * 128 + (((u ^ (r & 7)) << 3) | (e & 7));
}

// Routing, one warp per token (lane holds experts lane + 32 j): score = sigmoid(mult * logit), top 8 by score + bias
// (ties to the lower id), weights = score / (sum of the 8 scores + 1e-15) -> topk_ids / topk_w [T, 8].
// grid ceil(T / 8), 256 threads.
// One token's routing by one warp (lane holds experts lane + 32 j): score = sigmoid(mult * logit), top 8 by
// score + bias (ties to the lower id), weights = score / (sum of the 8 scores + 1e-15). logits rows of ld floats;
// lo_off != 0: the row holds hi | lo partial logits (summed here).
__device__ __forceinline__ void route_token(const float* __restrict__ logits, int ld, int lo_off,
                                            const float* __restrict__ bias, float mult, int t,
                                            int* topk_ids, float* topk_w) {
    const int lane = threadIdx.x & 31;
    float sc[8], bs[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float* lg = logits + (size_t)t * ld + lane + 32 * j;
        const float x = lo_off ? lg[0] + lg[lo_off] : lg[0];
        sc[j] = 1.f / (1.f + expf(-x * mult));
        bs[j] = sc[j] + bias[lane + 32 * j];
    }
    int my_id = 0;
    float my_w = 0.f, wsum = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = -INFINITY;
        int bj = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (bs[j] > bv) { bv = bs[j]; bj = j; }
        int be = lane + 32 * bj;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        float mine = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (lane == (be & 31) && j == (be >> 5)) { mine = sc[j]; bs[j] = -INFINITY; }
        const float sv = __shfl_sync(0xffffffffu, mine, be & 31);
        wsum += sv;
        if (lane == k) { my_id = be; my_w = sv; }
    }
    if (lane < 8) {
        topk_ids[t * 8 + lane] = my_id;
        topk_w[t * 8 + lane] = my_w / (wsum + 1e-15f);
    }
}

// Routing, one warp per token. grid ceil(T / 8), 256 threads.
__global__ void __launch_bounds__(256) route_kernel(const float* __restrict__ logits, int ld, int lo_off,
                                                    const float* __restrict__ bias, float mult, int T,
                                                    int* __restrict__ topk_ids, float* __restrict__ topk_w,
                                                    int* __restrict__ ws, int ws_n) {
    if (blockIdx.x == 0)  // the experts' work-queue workspace must be zero when they start
        for (int i = threadIdx.x; i < ws_n; i += blockDim.x) ws[i] = 0;
    const int t = (int)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (t < T) route_token(logits, ld, lo_off, bias, mult, t, topk_ids, topk_w);
}

// Routing -> per-expert route lists. One CTA.
__global__ void prep_kernel(const int* __restrict__ topk_ids, const float* __restrict__ topk_w,
                            const int* __restrict__ local_start, int T, int xr,
                            int* __restrict__ offsets, int* __restrict__ route_tok, float* __restrict__ route_w,
                            int* __restrict__ tok_route, int* __restrict__ order, int* __restrict__ meta,
                            float* __restrict__ ss) {
    __shared__ int cnt[32], off[33], pos[32], npass[32];
    const int tid = threadIdx.x;
    if (tid < 32) { cnt[tid] = 0; pos[tid] = 0; }
    __syncthreads();
    const int ls = local_start[0];
    const int n = T * 8;
    for (int i = tid; i < n; i += blockDim.x) {
        int e = (topk_ids[i] - ls) & 255;
        if (e < 32) atomicAdd(&cnt[e], 1);
        ss[i] = 0.f;
    }
    __syncthreads();
    if (tid < 32) {
        int c = cnt[tid];
        int x = c;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, d); if (tid >= d) x += y; }
        off[tid] = x - c;
        offsets[tid] = x - c;
        if (tid == 31) { off[32] = x; offsets[32] = x; }
        int rank = 0;
        for (int j = 0; j < 32; ++j) { int cj = cnt[j]; rank += (cj > c) || (cj == c && j < tid); }
        if (c > 0) order[rank] = tid;
        unsigned act = __ballot_sync(0xffffffffu, c > 0);
        npass[rank] = (c + xr - 1) / xr;
        __syncwarp();
        int pb = npass[tid], xs = pb;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffffu, xs, d); if (tid >= d) xs += y; }
        meta[8 + tid] = xs - pb;
        if (tid == 31) meta[4] = xs;
        if (tid == 0) meta[0] = __popc(act);
    }
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) {
        int e = (topk_ids[i] - ls) & 255;
        int r = -1;
        if (e < 32) { r = off[e] + atomicAdd(&pos[e], 1); route_tok[r] = i >> 3; route_w[r] = topk_w[i]; }
        tok_route[i] = r;
    }
}

// p [T, 4096] -> rmsnorm(p) * pre_w (eps 1e-5, the pre-expert norm) -> Xs13 (stage-major, swizzled) for each local
// route. Grid T*8, 256 threads.
__global__ void __launch_bounds__(256) gather_kernel(const __nv_bfloat16* __restrict__ p, const float* __restrict__ pre_w,
                                                     const int* __restrict__ tok_route, int rstride,
                                                     __nv_bfloat16* __restrict__ xs, float* __restrict__ yz) {
    const int i = blockIdx.x;
    const int r = tok_route[i];
    if (r < 0) return;
    const int t = i >> 3, tid = threadIdx.x;
    if (yz) {  // the split w2 accumulates into this route's row of y
        float4* yr = reinterpret_cast<float4*>(yz + (size_t)r * KDIM);
        #pragma unroll
        for (int k = 0; k < 4; ++k) yr[tid + 256 * k] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __shared__ float red[8];
    // 4096 elements = 512 units of 8; 256 threads x 2 units
    uint4 v[2];
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        v[k] = *reinterpret_cast<const uint4*>(p + (size_t)t * KDIM + (tid + 256 * k) * 8);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(h[j]);
            ss += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float rs = rsqrtf(tot * (1.f / KDIM) + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int u = tid + 256 * k;
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
        const float4 w0 = *reinterpret_cast<const float4*>(pre_w + u * 8);
        const float4 w1 = *reinterpret_cast<const float4*>(pre_w + u * 8 + 4);
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(h[j]);
            __nv_bfloat162 b = __floats2bfloat162_rn(f.x * rs * wv[2 * j], f.y * rs * wv[2 * j + 1]);
            ow[j] = *reinterpret_cast<uint32_t*>(&b);
        }
        const int ks = u >> 4, uu = u & 15;
        *reinterpret_cast<uint4*>(xs + xs_index(ks, r, rstride, uu * 8)) = o;
    }
}

// MODE 0: w13 (8192 rows, 16-row tiles of 8 gate + 8 up) -> inter (stage-major Xs) = silu(g) * u
// MODE 1: w2 (4096 rows) -> y fp32 [R, 4096], ss[r] += sum((y * pen)^2)
// item = (pass of up to xr routes of one expert, 64-row block); CTAs take items round-robin.
// One 128-k stage of a warp's 16-row tile against NG groups of 8 routes (A = dequantized weights, B = routes).
template <int NG, bool EXACT>
__device__ __forceinline__ void stage_mma(const uint8_t* st, const uint8_t* xst, uint32_t w_off, uint32_t s_offw,
                                          const int* xoff_a, const int* xoff_b, float (*acc)[4]) {
    const uint32_t scl = *reinterpret_cast<const uint32_t*>(st + s_offw);
    #pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
        const uint4 w = *reinterpret_cast<const uint4*>(st + w_off + kc * 512);
        const uint32_t sg = EXACT ? scale_exact(scl, kc) : scale_fast(scl, kc);
        const uint32_t sg8 = EXACT ? scale_exact(scl, 2 + kc) : scale_fast(scl, 2 + kc);
        uint32_t r0w[4], r0x[4], r8w[4], r8x[4];
        deq4(w.x, r0w);
        deq4(w.y, r0x);
        deq4(w.z, r8w);
        deq4(w.w, r8x);
        uint32_t A[4][4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            A[j][0] = bf16x2_mul(r0w[2 * j], sg);
            A[j][2] = bf16x2_mul(r0w[2 * j + 1], sg);
            A[j][1] = bf16x2_mul(r8w[2 * j], sg8);
            A[j][3] = bf16x2_mul(r8w[2 * j + 1], sg8);
            A[j + 2][0] = bf16x2_mul(r0x[2 * j], sg);
            A[j + 2][2] = bf16x2_mul(r0x[2 * j + 1], sg);
            A[j + 2][1] = bf16x2_mul(r8x[2 * j], sg8);
            A[j + 2][3] = bf16x2_mul(r8x[2 * j + 1], sg8);
        }
        #pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
            const uint4 xa = *reinterpret_cast<const uint4*>(xst + xoff_a[gi] + kc * 128);
            const uint4 xb = *reinterpret_cast<const uint4*>(xst + xoff_b[gi] + kc * 128);
            // one group: two accumulator chains (acc[0], acc[1]) for the alternating k steps
            float* c0 = acc[gi];
            float* c1 = NG == 1 ? acc[1] : acc[gi];
            mma_bf16(c0, A[0], xa.x, xa.y);
            mma_bf16(c1, A[1], xa.z, xa.w);
            mma_bf16(c0, A[2], xb.x, xb.y);
            mma_bf16(c1, A[3], xb.z, xb.w);
        }
    }
}

// MODE 0: w13 (8192 rows, 16-row tiles of 8 gate + 8 up) -> inter (stage-major Xs) = silu(g) * u
// MODE 1: w2 (4096 rows) -> y fp32 [R, 4096], ss[r] += sum((y * pen)^2)
// item = (pass of up to xr <= 32 routes of one expert, 64-row block); CTAs take items round-robin.
// A pipeline slot holds HALVES consecutive 128-k stages: [weights x HALVES][activations x HALVES].
// xr <= 32 (at most four groups of 8 routes).
template <int MODE, bool EXACT, int HALVES, int KSPLIT>
__global__ void __launch_bounds__(160, 4) gemm_kernel(
    const uint8_t* __restrict__ wpk, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ xs,
    int rstride, int xr, int depth, const int* __restrict__ offsets, const int* __restrict__ order,
    const int* __restrict__ meta, void* __restrict__ out) {
    constexpr int NRB = MODE == 0 ? 128 : 64;
    constexpr int ksplit = KSPLIT;
    constexpr int NSLOT = NST / HALVES / KSPLIT;  // slots per unit
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(8) uint64_t full[16], empty[16];
    __shared__ int s_off[33], s_order[32], s_pbase[33];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int stage_bytes = HALVES * (WBYTES + xr * 256);
    if (tid < 33) s_off[tid] = offsets[tid];
    if (tid < 32) { s_order[tid] = order[tid]; s_pbase[tid] = meta[8 + tid]; }
    if (tid == 0) {
        s_pbase[32] = meta[4];
        for (int i = 0; i < depth; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 4); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int n_active = meta[0];
    const int n_items = s_pbase[32] * NRB * ksplit;  // units
    const int my_items = n_items > (int)blockIdx.x ? (n_items - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
    const int n_stages = my_items * NSLOT;
    // items of expert rank q: NRB * npass_q, ordered (rowblock, pass) with pass fastest
    auto locate = [&](int item, int& e, int& r0, int& nr, int& rb) {
        int q = 0;
        while (q + 1 < n_active && s_pbase[q + 1] * NRB <= item) ++q;
        const int np = s_pbase[q + 1] - s_pbase[q];
        const int local = item - s_pbase[q] * NRB;
        rb = local / np;
        const int pass = local - rb * np;
        e = s_order[q];
        r0 = s_off[e] + pass * xr;
        nr = min(xr, s_off[e + 1] - r0);
    };
    int i_item = -1, i_e = 0, i_r0 = 0, i_nr = 0, i_rb = 0, i_part = 0;
    auto issue = [&](int s, int slot) {
        if (s >= n_stages) return;
        const int j = s / NSLOT;
        if (j != i_item) {
            i_item = j;
            const int unit = (int)blockIdx.x + j * (int)gridDim.x;
            locate(unit / ksplit, i_e, i_r0, i_nr, i_rb);
            i_part = unit - (unit / ksplit) * ksplit;
        }
        const int ks = (i_part * NSLOT + (s - j * NSLOT)) * HALVES;
        uint8_t* dst = smem + slot * stage_bytes;
        mbar_expect_tx(&full[slot], HALVES * (WBYTES + i_nr * 256));
        tma_load_1d(dst, wpk + ((size_t)(i_e * NRB + i_rb) * NST + ks) * WBYTES, HALVES * WBYTES, &full[slot]);
        #pragma unroll
        for (int h = 0; h < HALVES; ++h)
            tma_load_1d(dst + HALVES * WBYTES + h * xr * 256, xs + ((size_t)(ks + h) * rstride + i_r0) * 128,
                        i_nr * 256, &full[slot]);
    };
    // warp 4 produces: stage s goes into slot s % depth once the 4 consumer warps released the slot's previous round
    if (warp == 4) {
        if (lane == 0)
            for (int s = 0; s < n_stages; ++s) {
                const int sl = s % depth, round = s / depth;
                if (round > 0) mbar_wait(&empty[sl], (round - 1) & 1);
                issue(s, sl);
            }
        return;
    }

    float acc[4][4];
    int xoff_a[4], xoff_b[4];
    int e = 0, r0 = 0, nr = 0, rb = 0, ng = 1;
    float gscale = 0.f;
    const uint32_t w_off = warp * 1024 + lane * 16;
    const uint32_t s_offw = 4096 + warp * 128 + lane * 4;
    int slot = 0;
    uint32_t parity = 0;
    for (int s = 0; s < n_stages; ++s) {
        const int ks = s % NSLOT;
        if (ks == 0) {
            locate(((int)blockIdx.x + (s / NSLOT) * (int)gridDim.x) / ksplit, e, r0, nr, rb);
            ng = (nr + 7) >> 3;
            gscale = gs[e];
            #pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                const int row = gi * 8 + g;
                const int rowc = row < nr ? row : 0;
                const int key = (r0 + rowc) & 7;
                xoff_a[gi] = rowc * 256 + (((2 * t) ^ key) << 4);
                xoff_b[gi] = rowc * 256 + (((2 * t + 1) ^ key) << 4);
                #pragma unroll
                for (int b = 0; b < 4; ++b) acc[gi][b] = 0.f;
            }
        }
        mbar_wait(&full[slot], parity);
        const uint8_t* st = smem + slot * stage_bytes;
        const uint8_t* xst = st + HALVES * WBYTES;
        if (HALVES == 2) {
            if (ng == 1) {
                stage_mma<1, EXACT>(st, xst, w_off, s_offw, xoff_a, xoff_b, acc);
                stage_mma<1, EXACT>(st + WBYTES, xst + xr * 256, w_off, s_offw, xoff_a, xoff_b, acc);
            } else if (ng == 2) {
                stage_mma<2, EXACT>(st, xst, w_off, s_offw, xoff_a, xoff_b, acc);
                stage_mma<2, EXACT>(st + WBYTES, xst + xr * 256, w_off, s_offw, xoff_a, xoff_b, acc);
            } else if (ng == 3) {
                stage_mma<3, EXACT>(st, xst, w_off, s_offw, xoff_a, xoff_b, acc);
                stage_mma<3, EXACT>(st + WBYTES, xst + xr * 256, w_off, s_offw, xoff_a, xoff_b, acc);
            } else {
                stage_mma<4, EXACT>(st, xst, w_off, s_offw, xoff_a, xoff_b, acc);
                stage_mma<4, EXACT>(st + WBYTES, xst + xr * 256, w_off, s_offw, xoff_a, xoff_b, acc);
            }
        } else if (ng == 1) stage_mma<1, EXACT>(st, xst, w_off, s_offw, xoff_a, xoff_b, acc);
        else if (ng == 2) stage_mma<2, EXACT>(st, xst, w_off, s_offw, xoff_a, xoff_b, acc);
        else if (ng == 3) stage_mma<3, EXACT>(st, xst, w_off, s_offw, xoff_a, xoff_b, acc);
        else stage_mma<4, EXACT>(st, xst, w_off, s_offw, xoff_a, xoff_b, acc);
        if (ks == NSLOT - 1) {
            if (ng == 1) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) acc[0][b] += acc[1][b];
            }
            const int tile = rb * 4 + warp;
            #pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                if (gi < ng) {
                    const int ra = gi * 8 + 2 * t, rbb = ra + 1;
                    float c0 = acc[gi][0] * gscale, c1 = acc[gi][1] * gscale;
                    float c2 = acc[gi][2] * gscale, c3 = acc[gi][3] * gscale;
                    if (MODE == 0) {
                        __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
                        const int i = tile * 8 + g;
                        if (ra < nr) o[xs_index(i >> 7, r0 + ra, rstride, i & 127)] = __float2bfloat16(c0 / (1.f + __expf(-c0)) * c2);
                        if (rbb < nr) o[xs_index(i >> 7, r0 + rbb, rstride, i & 127)] = __float2bfloat16(c1 / (1.f + __expf(-c1)) * c3);
                    } else {
                        float* o = reinterpret_cast<float*>(out);
                        const int f = tile * 16 + g;
                        if (ksplit == 1) {
                            if (ra < nr) { o[(size_t)(r0 + ra) * 4096 + f] = c0; o[(size_t)(r0 + ra) * 4096 + f + 8] = c2; }
                            if (rbb < nr) { o[(size_t)(r0 + rbb) * 4096 + f] = c1; o[(size_t)(r0 + rbb) * 4096 + f + 8] = c3; }
                        } else {
                            if (ra < nr) { atomicAdd(o + (size_t)(r0 + ra) * 4096 + f, c0); atomicAdd(o + (size_t)(r0 + ra) * 4096 + f + 8, c2); }
                            if (rbb < nr) { atomicAdd(o + (size_t)(r0 + rbb) * 4096 + f, c1); atomicAdd(o + (size_t)(r0 + rbb) * 4096 + f + 8, c3); }
                        }
                    }
                }
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[slot]);
        if (++slot == depth) { slot = 0; parity ^= 1; }
    }
}

// out[t] = sum over t's local routes r of w_r * rmsnorm(y_r * pen) (eps 1e-8), bf16, in one pass over y (kept in
// registers). Grid T, 512 threads, 8 features each.
__global__ void __launch_bounds__(512) finalize_kernel(const float* __restrict__ y, const int* __restrict__ tok_route,
                                                       const float* __restrict__ route_w, const float* __restrict__ pen,
                                                       __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float red[8][16];
    __shared__ float sc[8];
    const int f = tid * 8;
    const float4 p0 = *reinterpret_cast<const float4*>(pen + f), p1 = *reinterpret_cast<const float4*>(pen + f + 4);
    const float pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    int rs[8];
    float v[8][8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        rs[k] = tok_route[t * 8 + k];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[k][i] = 0.f;
        if (rs[k] >= 0) {
            const float4 a = *reinterpret_cast<const float4*>(y + (size_t)rs[k] * 4096 + f);
            const float4 b = *reinterpret_cast<const float4*>(y + (size_t)rs[k] * 4096 + f + 4);
            v[k][0] = a.x; v[k][1] = a.y; v[k][2] = a.z; v[k][3] = a.w;
            v[k][4] = b.x; v[k][5] = b.y; v[k][6] = b.z; v[k][7] = b.w;
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float q = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { const float x = v[k][i] * pv[i]; q += x * x; }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) q += __shfl_xor_sync(0xffffffffu, q, m);
        if (lane == 0) red[k][warp] = q;
    }
    __syncthreads();
    if (tid < 8) {
        float tot = 0.f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot += red[tid][w];
        sc[tid] = rs[tid] >= 0 ? route_w[rs[tid]] * rsqrtf(tot * (1.f / 4096.f) + 1e-8f) : 0.f;
    }
    __syncthreads();
    float o[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float w = sc[k];
        #pragma unroll
        for (int i = 0; i < 8; ++i) o[i] += w * v[k][i];
    }
    uint4 pk;
    uint32_t* pw = reinterpret_cast<uint32_t*>(&pk);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(o[2 * i] * pv[2 * i], o[2 * i + 1] * pv[2 * i + 1]);
        pw[i] = *reinterpret_cast<uint32_t*>(&b2);
    }
    *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + f) = pk;
}

template <int MODE, bool EXACT, int HALVES, int KSPLIT>
void launch_gemm_k(int grid, int smem, cudaStream_t stream, const uint8_t* wpk, const float* gs, const __nv_bfloat16* xs,
                   int rstride, int xr, int depth, const int* offsets, const int* order, const int* meta, void* out) {
    static int attr = 0;
    if (smem > attr) {
        cudaFuncSetAttribute(gemm_kernel<MODE, EXACT, HALVES, KSPLIT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = smem;
    }
    gemm_kernel<MODE, EXACT, HALVES, KSPLIT><<<grid, 160, smem, stream>>>(wpk, gs, xs, rstride, xr, depth, offsets, order,
                                                                           meta, out);
}

template <int MODE, bool EXACT, int HALVES>
void launch_gemm(int grid, int smem, cudaStream_t stream, const uint8_t* wpk, const float* gs, const __nv_bfloat16* xs,
                 int rstride, int xr, int depth, int ksplit, const int* offsets, const int* order, const int* meta,
                 void* out) {
    if (MODE == 1 && ksplit == 8)
        launch_gemm_k<MODE, EXACT, HALVES, 8>(grid, smem, stream, wpk, gs, xs, rstride, xr, depth, offsets, order, meta, out);
    else if (MODE == 1 && ksplit == 4)
        launch_gemm_k<MODE, EXACT, HALVES, 4>(grid, smem, stream, wpk, gs, xs, rstride, xr, depth, offsets, order, meta, out);
    else if (MODE == 1 && ksplit == 2)
        launch_gemm_k<MODE, EXACT, HALVES, 2>(grid, smem, stream, wpk, gs, xs, rstride, xr, depth, offsets, order, meta, out);
    else
        launch_gemm_k<MODE, EXACT, HALVES, 1>(grid, smem, stream, wpk, gs, xs, rstride, xr, depth, offsets, order, meta, out);
}

}  // namespace moe

namespace attn {

constexpr int STEP = 32;                      // tokens per warp step
constexpr int STAGE_BYTES = STEP * 256;       // K then V, 32 rows x 128 B each (fp8)

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_fp8(float* c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(0), "r"(a2), "r"(0), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(0), "r"(a2), "r"(0), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void e4m3x4_to_f16x4(uint32_t x, uint32_t& lo, uint32_t& hi) {
    asm("{\n .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n }"
        : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t f32x2_to_f16x2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// Split-KV decode attention (one query per sequence), 16 query heads over 2 KV heads, head dim 64, FP8 cache
// rows of 128 B (both KV heads). grid (splits, B), WARPS independent warps per CTA, each writing a partial:
// o [B][P][16][64] (unnormalized), ml [B][P][32] (running max in log2 units, then the sum), P = splits * WARPS.
// Per warp step of 32 tokens: QK^T in FP8 (m16n8k32, rows 0-7 = the KV head's 8 query heads), online softmax,
// then each head's V converted to f16 into the consumed K slot and PV in f16 (m16n8k16, ldmatrix.trans).
template <int WARPS, int STAGES>
__global__ void __launch_bounds__(32 * WARPS) decode_kernel(
    const uint8_t* __restrict__ q, int q_stride, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ page_table, int pt_stride, int page_shift, const int* __restrict__ seqlens, int window,
    const float* __restrict__ k_scale, float sm_scale, int num_splits, float* __restrict__ o_part,
    float* __restrict__ ml_part) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int b = blockIdx.y, split = blockIdx.x;
    const int L = seqlens[b];
    const int start = window > 0 ? max(0, L - window) : 0;
    int chunk = (L - start + num_splits - 1) / num_splits;
    chunk = (chunk + STEP - 1) / STEP * STEP;
    const int lo = start + split * chunk;
    const int hi = min(lo + chunk, L);
    uint8_t* ws = smem + warp * STAGES * STAGE_BYTES;
    const uint32_t ws_addr = (uint32_t)__cvta_generic_to_shared(ws);

    uint32_t qa[2][2][2];  // [kv head][k step][a0, a2] e4m3
    {
        const uint8_t* qb = q + (size_t)b * q_stride;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                #pragma unroll
                for (int half = 0; half < 2; ++half)
                    qa[h][ks][half] = *reinterpret_cast<const uint32_t*>(qb + (8 * h + g) * 64 + 32 * ks + 16 * half + 4 * t);
    }
    const float scale = sm_scale * k_scale[0] * 1.4426950408889634f;
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};
    float o_acc[2][8][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int n = 0; n < 8; ++n)
            #pragma unroll
            for (int c = 0; c < 4; ++c) o_acc[h][n][c] = 0.f;

    const int n_steps = hi > lo ? (hi - lo + STEP - 1) / STEP : 0;
    const int my_steps = n_steps > warp ? (n_steps - warp + WARPS - 1) / WARPS : 0;
    const int* pt = page_table + (size_t)b * pt_stride;
    const int pmask = (1 << page_shift) - 1;
    auto lane_row = [&](int i) {
        const int j = lo + (warp + i * WARPS) * STEP + lane;
        return j < hi ? (pt[j >> page_shift] << page_shift) + (j & pmask) : -1;
    };
    // 8 lanes per 128-byte row: lane loads unit (lane & 7) of rows (lane >> 3) + 4k; unit u of row r at u ^ (r & 7)
    auto issue = [&](int row_mine, int stage) {
        const uint32_t kbase = ws_addr + stage * STAGE_BYTES;
        const int u = lane & 7;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = (lane >> 3) + 4 * k;
            const int row = __shfl_sync(0xffffffffu, row_mine, r);
            const uint32_t off = r * 128 + ((u ^ (r & 7)) << 4);
            const size_t src = (size_t)(row < 0 ? 0 : row) * 128 + u * 16;
            cp_async16(kbase + off, kc + src, row < 0 ? 0 : 16);
            cp_async16(kbase + STEP * 128 + off, vc + src, row < 0 ? 0 : 16);
        }
    };
    int pf_row = my_steps > 0 ? lane_row(0) : -1;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < my_steps) {
            const int cur = pf_row;
            pf_row = s + 1 < my_steps ? lane_row(s + 1) : -1;
            issue(cur, s);
        }
        cp_commit();
    }
    int stage = 0;
    for (int i = 0; i < my_steps; ++i) {
        {
            const int nx = i + STAGES - 1;
            int ns = stage + STAGES - 1;
            if (ns >= STAGES) ns -= STAGES;
            if (nx < my_steps) {
                const int cur = pf_row;
                pf_row = nx + 1 < my_steps ? lane_row(nx + 1) : -1;
                issue(cur, ns);
            }
            cp_commit();
        }
        cp_wait<STAGES - 1>();
        __syncwarp();
        const uint32_t kb = ws_addr + stage * STAGE_BYTES;
        uint8_t* kgen = ws + stage * STAGE_BYTES;
        const uint8_t* vrow = kgen + STEP * 128 + lane * 128;
        const int j0 = lo + (warp + i * WARPS) * STEP;
        uint32_t pa[2][2][2];  // [head][k16 chunk][a0, a2] f16 probabilities
        float alpha[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float s[4][4];
            #pragma unroll
            for (int q8 = 0; q8 < 4; ++q8) {
                uint32_t b0, b1, b2, b3;
                const int r = q8 * 8 + (lane & 7), u = 4 * h + (lane >> 3);
                ldsm_x4(kb + r * 128 + ((u ^ (r & 7)) << 4), b0, b1, b2, b3);
                s[q8][0] = s[q8][1] = s[q8][2] = s[q8][3] = 0.f;
                mma_fp8(s[q8], qa[h][0][0], qa[h][0][1], b0, b1);
                mma_fp8(s[q8], qa[h][1][0], qa[h][1][1], b2, b3);
            }
            float mx = -INFINITY;
            #pragma unroll
            for (int q8 = 0; q8 < 4; ++q8)
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int tok = j0 + q8 * 8 + 2 * t + c;
                    const float v = tok < hi ? s[q8][c] * scale : -INFINITY;
                    s[q8][c] = v;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float m_new = fmaxf(m_run[h], mx);
            alpha[h] = exp2f(m_run[h] - m_new);
            m_run[h] = m_new;
            float psum = 0.f;
            #pragma unroll
            for (int q8 = 0; q8 < 4; ++q8) {
                const float p0 = exp2f(s[q8][0] - m_new), p1 = exp2f(s[q8][1] - m_new);
                psum += p0 + p1;
                pa[h][q8 >> 1][q8 & 1] = f32x2_to_f16x2(p0, p1);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            l_run[h] = l_run[h] * alpha[h] + psum;
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            // this lane's token: V of head h (64 fp8 = 4 units) -> f16 (8 units) into the K slot, row = lane (128 B)
            __syncwarp();
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int us = 4 * h + u;
                const uint4 x = *reinterpret_cast<const uint4*>(vrow + ((us ^ (lane & 7)) << 4));
                uint4 h0, h1;
                e4m3x4_to_f16x4(x.x, h0.x, h0.y);
                e4m3x4_to_f16x4(x.y, h0.z, h0.w);
                e4m3x4_to_f16x4(x.z, h1.x, h1.y);
                e4m3x4_to_f16x4(x.w, h1.z, h1.w);
                *reinterpret_cast<uint4*>(kgen + lane * 128 + (((2 * u) ^ (lane & 7)) << 4)) = h0;
                *reinterpret_cast<uint4*>(kgen + lane * 128 + (((2 * u + 1) ^ (lane & 7)) << 4)) = h1;
            }
            __syncwarp();
            #pragma unroll
            for (int n = 0; n < 8; ++n)
                #pragma unroll
                for (int c = 0; c < 4; ++c) o_acc[h][n][c] *= alpha[h];
            #pragma unroll
            for (int kc2 = 0; kc2 < 2; ++kc2)
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int r = kc2 * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int u = np * 2 + (lane >> 4);
                    uint32_t b0, b1, b2, b3;
                    ldsm_x4_t(kb + r * 128 + ((u ^ (r & 7)) << 4), b0, b1, b2, b3);
                    mma_f16(o_acc[h][2 * np], pa[h][kc2][0], pa[h][kc2][1], b0, b1);
                    mma_f16(o_acc[h][2 * np + 1], pa[h][kc2][0], pa[h][kc2][1], b2, b3);
                }
        }
        __syncwarp();
        if (++stage == STAGES) stage = 0;
    }
    cp_wait<0>();
    // merge the CTA's warps: o [warp][16][64], m [warp][16], l [warp][16] in the (now idle) stage buffers
    __syncthreads();
    float* so = reinterpret_cast<float*>(smem);
    float* sm = so + WARPS * 1024;
    float* sl = sm + WARPS * 16;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float* op = so + (warp * 16 + 8 * h + g) * 64 + 2 * t;
        #pragma unroll
        for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(op + n * 8) = make_float2(o_acc[h][n][0], o_acc[h][n][1]);
        if (t == 0) { sm[warp * 16 + 8 * h + g] = m_run[h]; sl[warp * 16 + 8 * h + g] = l_run[h]; }
    }
    __syncthreads();
    const int pidx = b * num_splits + split;
    for (int i = threadIdx.x; i < 16 * 16; i += 32 * WARPS) {  // (head, 4-dim group)
        const int head = i >> 4, d = (i & 15) * 4;
        float M = -INFINITY;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) M = fmaxf(M, sm[w * 16 + head]);
        float l = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            const float mw = sm[w * 16 + head];
            const float wt = mw == -INFINITY ? 0.f : exp2f(mw - M);
            l += wt * sl[w * 16 + head];
            const float4 o = *reinterpret_cast<const float4*>(so + (w * 16 + head) * 64 + d);
            acc.x += wt * o.x; acc.y += wt * o.y; acc.z += wt * o.z; acc.w += wt * o.w;
        }
        *reinterpret_cast<float4*>(o_part + ((size_t)pidx * 16 + head) * 64 + d) = acc;
        if (d == 0) { ml_part[(size_t)pidx * 32 + head] = M; ml_part[(size_t)pidx * 32 + 16 + head] = l; }
    }
}

// Merge the partials of one (query, head), then the per-head RMSNorm x sigmoid(gate). grid (T, 16), 256 threads.
// Pass 1: the max over partials; pass 2: 16 partial groups x 16 lanes of 4 dims accumulate independently.
__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ o_part, const float* __restrict__ ml_part,
                                                      int P, const __nv_bfloat16* __restrict__ gate, int gate_stride,
                                                      const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out) {
    const int qi = blockIdx.x, head = blockIdx.y;
    const int tid = threadIdx.x, pg = tid >> 4, d = (tid & 15) * 4;
    __shared__ float s_red[8], s_l[16];
    __shared__ float4 s_o[16][16];
    const float* ml = ml_part + (size_t)qi * P * 32;
    float M = -INFINITY;
    for (int p = tid; p < P; p += 256) M = fmaxf(M, ml[p * 32 + head]);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, m));
    if ((tid & 31) == 0) s_red[tid >> 5] = M;
    __syncthreads();
    M = s_red[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) M = fmaxf(M, s_red[i]);
    const float* ob = o_part + ((size_t)qi * P * 16 + head) * 64 + d;
    float l = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 4
    for (int p = pg; p < P; p += 16) {
        const float m = ml[p * 32 + head];
        const float w = m == -INFINITY ? 0.f : exp2f(m - M);
        l += w * ml[p * 32 + 16 + head];
        const float4 o = *reinterpret_cast<const float4*>(ob + (size_t)p * 1024);
        acc.x += w * o.x; acc.y += w * o.y; acc.z += w * o.z; acc.w += w * o.w;
    }
    if ((tid & 15) == 0) s_l[pg] = l;
    s_o[pg][tid & 15] = acc;
    __syncthreads();
    if (tid < 16) {
        float Lsum = 0.f;
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            Lsum += s_l[i];
            const float4 x = s_o[i][tid];
            o.x += x.x; o.y += x.y; o.z += x.z; o.w += x.w;
        }
        const float inv = v_scale[0] / Lsum;
        o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
        float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
        #pragma unroll
        for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(0x0000ffffu, ss, m);
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const int dd = tid * 4;
        const __nv_bfloat16* gp = gate + (size_t)qi * gate_stride + head * 64 + dd;
        const uint2 graw = *reinterpret_cast<const uint2*>(gp);
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
        auto sig = [](float x) { return 1.f / (1.f + __expf(-x)); };
        __nv_bfloat162 lo = __floats2bfloat162_rn(o.x * r * sig(g0.x), o.y * r * sig(g0.y));
        __nv_bfloat162 hi = __floats2bfloat162_rn(o.z * r * sig(g1.x), o.w * r * sig(g1.y));
        uint2 st;
        st.x = *reinterpret_cast<uint32_t*>(&lo);
        st.y = *reinterpret_cast<uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(out + (size_t)qi * 1024 + head * 64 + dd) = st;
    }
}

template <int WARPS, int STAGES>
void launch_decode(int splits, int B, cudaStream_t stream, const uint8_t* q, int q_stride, const uint8_t* kc,
                   const uint8_t* vc, const int* pt, int pt_stride, int page_shift, const int* seqlens, int window,
                   const float* k_scale, float sm_scale, float* o_part, float* ml_part) {
    const int smem = WARPS * STAGES * STAGE_BYTES;
    static int attr = 0;
    if (smem > attr) {
        cudaFuncSetAttribute(decode_kernel<WARPS, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = smem;
    }
    decode_kernel<WARPS, STAGES><<<dim3(splits, B), 32 * WARPS, smem, stream>>>(
        q, q_stride, kc, vc, pt, pt_stride, page_shift, seqlens, window, k_scale, sm_scale, splits, o_part, ml_part);
}

}  // namespace attn

namespace gv {

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n }"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load_1d(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
    uint32_t b = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(b) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    uint32_t b = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(b) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}
__device__ __forceinline__ float2 ld_dsmem2(uint32_t addr) {
    float2 v;
    asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(addr));
    return v;
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

constexpr int WST = 16384;  // weight bytes per stage: 64 rows x 128 k bf16, in mma A-fragment order

// Streams this CTA's unit, W stages [st0, st0 + n_stages) of 64-row block rb, against x (2D tensor map, box 64 k x TP
// rows, 128 B swizzle, rows >= T zero-filled; 2 boxes per stage), and leaves the [16 rows x TP] tile of each warp
// in acc. W repacked: [N/64][K/128] stages of 16 KB = [warp tile 16 rows][k16 step 8][lane 32][16 B].
// Weight copies for the first stages go out before the grid dependency wait (they do not depend on earlier kernels).
template <int NT, int KW = 1>
__device__ __forceinline__ void mainloop(const uint8_t* __restrict__ wp, const CUtensorMap* xmap, int nkst, int rb,
                                         int st0, int n_stages, int depth, uint32_t sbase, uint64_t* full,
                                         float (&acc)[NT][4]) {
    constexpr int TP = NT * 8;
    constexpr int XB = TP * 128;
    constexpr int SLOT = WST + 2 * XB;
    const int tid = threadIdx.x, warp = (tid >> 5) & 3, lane = tid & 31, kg = tid >> 7;
    if (tid == 0) {
        for (int i = 0; i < depth; ++i) mbar_init(&full[i], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const uint8_t* wsrc = wp + ((size_t)rb * nkst + st0) * WST;
    const int pre = n_stages < depth ? n_stages : depth;
    if (tid == 0)
        for (int s = 0; s < pre; ++s) {
            mbar_expect_tx(&full[s], SLOT);
            tma_load_1d(sbase + s * SLOT, wsrc + (size_t)s * WST, WST, &full[s]);
        }
    pdl_wait();
    if (tid == 0)
        for (int s = 0; s < pre; ++s) {
            tma_load_2d(sbase + s * SLOT + WST, xmap, (st0 + s) * 128, 0, &full[s]);
            tma_load_2d(sbase + s * SLOT + WST + XB, xmap, (st0 + s) * 128 + 64, 0, &full[s]);
        }
    pdl_launch();
    float a2[2][NT][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int n = 0; n < NT; ++n)
            #pragma unroll
            for (int c = 0; c < 4; ++c) a2[h][n][c] = 0.f;
    const int xr = lane & 7, xc = lane >> 3;
    int slot = 0;
    uint32_t parity = 0;
    for (int s = 0; s < n_stages; ++s) {
        mbar_wait(&full[slot], parity);
        const uint32_t ws = sbase + slot * SLOT + warp * 4096 + lane * 16;
        const uint32_t xs = sbase + slot * SLOT + WST;
        #pragma unroll
        for (int jj = 0; jj < 8 / KW; jj += 2) {
            const int j = kg * (8 / KW) + jj;
            uint4 w0, w1;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w) : "r"(ws + j * 512));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w) : "r"(ws + (j + 1) * 512));
            const int kc = 2 * j + xc;
            const uint32_t xh = xs + (kc >> 3) * XB;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int row = n * 8 + xr;
                uint32_t b0, b1, b2, b3;
                ldsm_x4(xh + row * 128 + (((kc & 7) ^ (row & 7)) << 4), b0, b1, b2, b3);
                mma_bf16(a2[0][n], w0, b0, b1);
                mma_bf16(a2[1][n], w1, b2, b3);
            }
        }
        __syncthreads();
        if (tid == 0 && s + depth < n_stages) {
            mbar_expect_tx(&full[slot], SLOT);
            tma_load_1d(sbase + slot * SLOT, wsrc + (size_t)(s + depth) * WST, WST, &full[slot]);
            tma_load_2d(sbase + slot * SLOT + WST, xmap, (st0 + s + depth) * 128, 0, &full[slot]);
            tma_load_2d(sbase + slot * SLOT + WST + XB, xmap, (st0 + s + depth) * 128 + 64, 0, &full[slot]);
        }
        if (++slot == depth) { slot = 0; parity ^= 1; }
    }
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[n][c] = a2[0][n][c] + a2[1][n][c];
}

// Exact 12-bit BF16 storage: low byte plus sign/exponent-window nibble.
// Values outside the per-64-row window retain their original bits in an escape list.
__device__ __forceinline__ uint4 decode12(uint32_t ws, int j, int lane, uint32_t eb) {
    uint32_t l0, l1, nb;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(l0), "=r"(l1) : "r"(ws + j * 256 + lane * 8));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(nb) : "r"(ws + 2048 + j * 128 + lane * 4));
    const uint32_t h0 = (nb & 0x07070707u) + eb + ((nb << 4) & 0x80808080u);
    const uint32_t h1 = ((nb >> 4) & 0x07070707u) + eb + (nb & 0x80808080u);
    return make_uint4(__byte_perm(l0, h0, 0x5140), __byte_perm(l0, h0, 0x7362),
                      __byte_perm(l1, h1, 0x5140), __byte_perm(l1, h1, 0x7362));
}

template <int NT, int KW = 1>
__device__ __forceinline__ void mainloop12(const uint8_t* __restrict__ wp, const CUtensorMap* xmap, int nkst, int rb,
                                         int st0, int n_stages, int depth, uint32_t sbase, uint64_t* full,
                                         uint32_t eb, float (&acc)[NT][4]) {
    constexpr int WST = 12288;
    constexpr int TP = NT * 8;
    constexpr int XB = TP * 128;
    constexpr int SLOT = WST + 2 * XB;
    const int tid = threadIdx.x, warp = (tid >> 5) & 3, lane = tid & 31, kg = tid >> 7;
    if (tid == 0) {
        for (int i = 0; i < depth; ++i) mbar_init(&full[i], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const uint8_t* wsrc = wp + ((size_t)rb * nkst + st0) * WST;
    const int pre = n_stages < depth ? n_stages : depth;
    if (tid == 0)
        for (int s = 0; s < pre; ++s) {
            mbar_expect_tx(&full[s], SLOT);
            tma_load_1d(sbase + s * SLOT, wsrc + (size_t)s * WST, WST, &full[s]);
        }
    pdl_wait();
    if (tid == 0)
        for (int s = 0; s < pre; ++s) {
            tma_load_2d(sbase + s * SLOT + WST, xmap, (st0 + s) * 128, 0, &full[s]);
            tma_load_2d(sbase + s * SLOT + WST + XB, xmap, (st0 + s) * 128 + 64, 0, &full[s]);
        }
    pdl_launch();
    float a2[2][NT][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int n = 0; n < NT; ++n)
            #pragma unroll
            for (int c = 0; c < 4; ++c) a2[h][n][c] = 0.f;
    const int xr = lane & 7, xc = lane >> 3;
    int slot = 0;
    uint32_t parity = 0;
    for (int s = 0; s < n_stages; ++s) {
        mbar_wait(&full[slot], parity);
        const uint32_t ws = sbase + slot * SLOT + warp * 3072;
        const uint32_t xs = sbase + slot * SLOT + WST;
        #pragma unroll
        for (int jj = 0; jj < 8 / KW; jj += 2) {
            const int j = kg * (8 / KW) + jj;
            const uint4 w0 = decode12(ws, j, lane, eb);
            const uint4 w1 = decode12(ws, j + 1, lane, eb);
            const int kc = 2 * j + xc;
            const uint32_t xh = xs + (kc >> 3) * XB;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int row = n * 8 + xr;
                uint32_t b0, b1, b2, b3;
                ldsm_x4(xh + row * 128 + (((kc & 7) ^ (row & 7)) << 4), b0, b1, b2, b3);
                mma_bf16(a2[0][n], w0, b0, b1);
                mma_bf16(a2[1][n], w1, b2, b3);
            }
        }
        __syncthreads();
        if (tid == 0 && s + depth < n_stages) {
            mbar_expect_tx(&full[slot], SLOT);
            tma_load_1d(sbase + slot * SLOT, wsrc + (size_t)(s + depth) * WST, WST, &full[slot]);
            tma_load_2d(sbase + slot * SLOT + WST, xmap, (st0 + s + depth) * 128, 0, &full[slot]);
            tma_load_2d(sbase + slot * SLOT + WST + XB, xmap, (st0 + s + depth) * 128 + 64, 0, &full[slot]);
        }
        if (++slot == depth) { slot = 0; parity ^= 1; }
    }
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[n][c] = a2[0][n][c] + a2[1][n][c];
}

// acc tiles -> red [TP tokens][64 rows] fp32 at smem base (after the ring is drained)
template <int NT>
__device__ __forceinline__ void stage_tile(float* red, const float (&acc)[NT][4]) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int rl = warp * 16 + g;
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int tk = n * 8 + 2 * t;
        red[tk * 64 + rl] = acc[n][0];
        red[(tk + 1) * 64 + rl] = acc[n][1];
        red[tk * 64 + rl + 8] = acc[n][2];
        red[(tk + 1) * 64 + rl + 8] = acc[n][3];
    }
}

// k groups 1.. of a KW-group CTA hand their partial tiles to group 0 (smem past the [TP][64] tile)
template <int NT, int KW>
__device__ __forceinline__ void merge_kgroups(float* red, float (&acc)[NT][4]) {
    if constexpr (KW > 1) {
        const int tid = threadIdx.x, lane = tid & 31, rt = (tid >> 5) & 3, kg = tid >> 7;
        const int g = lane >> 2, t = lane & 3, rl = rt * 16 + g;
        float* part = red + NT * 8 * 64;
        if (kg > 0) {
            float* d = part + (kg - 1) * NT * 8 * 64;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int tk = n * 8 + 2 * t;
                d[tk * 64 + rl] = acc[n][0];
                d[(tk + 1) * 64 + rl] = acc[n][1];
                d[tk * 64 + rl + 8] = acc[n][2];
                d[(tk + 1) * 64 + rl + 8] = acc[n][3];
            }
        }
        __syncthreads();
        if (kg == 0) {
            #pragma unroll
            for (int q = 1; q < KW; ++q) {
                const float* d = part + (q - 1) * NT * 8 * 64;
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int tk = n * 8 + 2 * t;
                    acc[n][0] += d[tk * 64 + rl];
                    acc[n][1] += d[(tk + 1) * 64 + rl];
                    acc[n][2] += d[tk * 64 + rl + 8];
                    acc[n][3] += d[(tk + 1) * 64 + rl + 8];
                }
            }
        }
    }
}

// cols 2*lane, 2*lane+1 of token tk, summed over the cluster's S partial tiles
__device__ __forceinline__ float2 reduce_pair(uint32_t red_a, int tk, int S) {
    const int lane = threadIdx.x & 31;
    const uint32_t off = red_a + (tk * 64 + 2 * lane) * 4;
    float2 v = make_float2(0.f, 0.f);
    for (int k = 0; k < S; ++k) {
        const float2 p = ld_dsmem2(mapa(off, k));
        v.x += p.x; v.y += p.y;
    }
    return v;
}

// Epilogue arguments of the dense GEMVs. EPI 0: y bf16. EPI 1 (o projection -> attention boundary): y fp32 = a and the
// row sums of this 64-column block st[rb][t] = {sum a^2, sum al*be*s*a, sum al^2*s^2, sum be^2*a^2} (s = stream, al/be =
// residual coefficients). EPI 2 (unpooler -> FFN boundary): y fp32 = f' = f * pw and st[rb][t] = {sum f'^2,
// sum al*be*s*f', 0, sum be^2*f'^2} (s = stream after the attention boundary).
struct Epi {
    void* y;
    int y_stride;
    const __nv_bfloat16* xg;  // input for exact escaped-weight corrections
    const int* esc;          // 320 ints per 64-row block
    const float* s;       // [T, 8192] fp32
    const float* al;      // [8192]
    const float* be;      // [8192]
    const float* pw;      // [N] (EPI 2)
    float* st;            // [N / 64][T][4]
};

// y[T, N] = x @ W^T. grid = (N/64) * S, cluster S (k splits of one 64-row block, reduced over DSMEM); 4 * KW warps
// (KW groups of 4 split each stage's k: more warps to hide the latency of the loads and MMAs at larger T).
template <int NT, int EPI, int KW, bool COMP = false>
__global__ void __launch_bounds__(128 * KW) gemv_kernel(const uint8_t* __restrict__ wp, const __grid_constant__ CUtensorMap xmap,
                                                   int T, int nkst, int S, int depth, const Epi ep) {
    constexpr int NW = 4 * KW;
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t full[16];
    const uint32_t sbase = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
    float* red = reinterpret_cast<float*>(smem_raw + (sbase - (uint32_t)__cvta_generic_to_shared(smem_raw)));
    const int rb = (int)blockIdx.x / S, ks = (int)blockIdx.x - rb * S;
    const int st0 = ks * nkst / S, st1 = (ks + 1) * nkst / S;
    __shared__ __align__(128) int eblk[COMP ? 320 : 1];
    __shared__ __align__(8) uint64_t ebar;
    uint32_t eb = 0;
    if constexpr (COMP) {
        eb = (uint32_t)ep.esc[rb * 320 + 33] * 0x01010101u;
        if (threadIdx.x == 0) {
            mbar_init(&ebar, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            mbar_expect_tx(&ebar, 1280);
            tma_load_1d((uint32_t)__cvta_generic_to_shared(eblk), ep.esc + rb * 320, 1280, &ebar);
        }
    }
    float acc[NT][4];
    if constexpr (COMP) {
        mainloop12<NT, KW>(wp, &xmap, nkst, rb, st0, st1 - st0, depth, sbase, full, eb, acc);
        mbar_wait(&ebar, 0);
    } else {
        mainloop<NT, KW>(wp, &xmap, nkst, rb, st0, st1 - st0, depth, sbase, full, acc);
    }
    merge_kgroups<NT, KW>(red, acc);
    if (threadIdx.x < 128) stage_tile<NT>(red, acc);
    if (S > 1) cluster_sync(); else __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = rb * 64 + 2 * lane;
    auto pair = [&](int tk) {
        float2 v = reduce_pair(sbase, tk, S);
        if constexpr (COMP) {
            const float vp = __uint_as_float((uint32_t)eblk[33] << 24);
            const int er0 = eblk[lane], er1 = eblk[lane + 1];
            // At most 125 entries plus three zero padding entries: issue four independent
            // correction-input loads together, so their L2 latency overlaps.
            for (int e = er0; e < er1; e += 4) {
                int key[4]; uint32_t bits[4]; unsigned short xb[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    key[i] = eblk[36 + 2 * (e + i)];
                    bits[i] = (uint32_t)eblk[37 + 2 * (e + i)];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    xb[i] = __ldcg(reinterpret_cast<const unsigned short*>(ep.xg) +
                                   (size_t)tk * nkst * 128 + (key[i] >> 1));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float xv = __uint_as_float((uint32_t)xb[i] << 16);
                    const float dv = e + i < er1 ? __uint_as_float(bits[i] << 16) - vp : 0.f;
                    if (key[i] & 1) v.y = fmaf(xv, dv, v.y); else v.x = fmaf(xv, dv, v.x);
                }
            }
        }
        return v;
    };
    if (EPI == 0) {
        for (int tk = ks + S * warp; tk < T; tk += NW * S) {
            const float2 v = pair(tk);
            *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(ep.y) + (size_t)tk * ep.y_stride + c) =
                __floats2bfloat162_rn(v.x, v.y);
        }
        if (S > 1) cluster_sync();
        return;
    }
    if (EPI == 3) {  // y bf16 = x W^T * pw, st[rb][t] = sum over the block's columns of (x W^T)^2
        const float2 w = *reinterpret_cast<const float2*>(ep.pw + c);
        for (int tk = ks + S * warp; tk < T; tk += NW * S) {
            const float2 v = pair(tk);
            *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(ep.y) + (size_t)tk * ep.y_stride + c) =
                __floats2bfloat162_rn(v.x * w.x, v.y * w.y);
            float q = v.x * v.x + v.y * v.y;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) q += __shfl_xor_sync(0xffffffffu, q, m);
            if (lane == 0) ep.st[(size_t)rb * T + tk] = q;
        }
        if (S > 1) cluster_sync();
        return;
    }
    const float2 a = *reinterpret_cast<const float2*>(ep.al + c);
    const float2 b = *reinterpret_cast<const float2*>(ep.be + c);
    const float2 w = EPI == 2 ? *reinterpret_cast<const float2*>(ep.pw + c) : make_float2(1.f, 1.f);
    // 4 tokens per pass so their stream loads overlap
    for (int tk0 = ks + S * warp; tk0 < T; tk0 += 4 * NW * S) {
        float2 vv[4], ss[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int tk = tk0 + NW * S * u;
            if (tk < T) {
                vv[u] = pair(tk);
                ss[u] = *reinterpret_cast<const float2*>(ep.s + (size_t)tk * 8192 + c);
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int tk = tk0 + NW * S * u;
            if (tk >= T) break;
            float2 v = vv[u];
            const float2 sv = ss[u];
            v.x *= w.x; v.y *= w.y;
            *reinterpret_cast<float2*>(reinterpret_cast<float*>(ep.y) + (size_t)tk * ep.y_stride + c) = v;
            float q0 = v.x * v.x + v.y * v.y;
            float q1 = a.x * b.x * sv.x * v.x + a.y * b.y * sv.y * v.y;
            float q2 = EPI == 1 ? a.x * a.x * sv.x * sv.x + a.y * a.y * sv.y * sv.y : 0.f;
            float q3 = b.x * b.x * v.x * v.x + b.y * b.y * v.y * v.y;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                q0 += __shfl_xor_sync(0xffffffffu, q0, m);
                q1 += __shfl_xor_sync(0xffffffffu, q1, m);
                if (EPI == 1) q2 += __shfl_xor_sync(0xffffffffu, q2, m);
                q3 += __shfl_xor_sync(0xffffffffu, q3, m);
            }
            if (lane == 0) *reinterpret_cast<float4*>(ep.st + ((size_t)rb * T + tk) * 4) = make_float4(q0, q1, q2, q3);
        }
    }
    if (S > 1) cluster_sync();
}

// Residual boundaries as elementwise passes, from the branch b's per-block row sums st [nblk][T][4] (see Epi):
//   r = rsqrt(sum0 / 8192 + 1e-8)              (the branch's post norm)
//   sum (al s + be r b)^2 = sum2 + 2 r sum1 + r^2 sum3
//   s' = al s + be r b,  out = s' * rsqrt(sum / 8192 + 1e-5) * w
// MODE 0 (attention boundary): sum2 comes with st; writes s' (fp32), out bf16 (and fp32 if out32), and this chunk's
// sum al2^2 s'^2 to c2[chunk][t] for the next boundary.
// MODE 1 (FFN boundary): sum2 = sum over chunks of c2; branch columns >= nb are zero; writes s' (fp32 stream), out bf16.
// grid T * 8 (1024 columns each), 256 threads.
__device__ __forceinline__ float4 ldg_f4_pdl(const float* p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float4 ldg_nc_f4_pdl(const float* p) {
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

template <int MODE>
__global__ void __launch_bounds__(256) boundary_kernel(const float* __restrict__ s, const float* __restrict__ b, int nb,
                                                       const float* __restrict__ st, int nblk, const float* __restrict__ al,
                                                       const float* __restrict__ be, const float* __restrict__ w,
                                                       const float* __restrict__ al2, float* __restrict__ s_out,
                                                       __nv_bfloat16* __restrict__ out, float* __restrict__ out32,
                                                       float* __restrict__ c2) {
    const int T = (int)gridDim.x >> 3;
    const int t = (int)blockIdx.x >> 3, chunk = (int)blockIdx.x & 7, c = chunk * 1024 + threadIdx.x * 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float4 red[8];
    __shared__ float redq[8];
    const float4 sv = ldg_f4_pdl(s + (size_t)t * 8192 + c);
    const float4 a = ldg_nc_f4_pdl(al + c);
    const float4 bb = ldg_nc_f4_pdl(be + c);
    const float4 wv = ldg_nc_f4_pdl(w + c);
    float4 a2;
    if constexpr (MODE == 0) a2 = ldg_nc_f4_pdl(al2 + c);
    float c2_v = 0.f;
    if constexpr (MODE == 1) { if (threadIdx.x < 8) c2_v = c2[threadIdx.x * T + t]; }
    pdl_wait();
    pdl_launch();
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = threadIdx.x; i < nblk; i += 256) {
        const float4 v = *reinterpret_cast<const float4*>(st + ((size_t)i * T + t) * 4);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if constexpr (MODE == 1) acc.z += c2_v;
    const float4 bv = c < nb ? ldg_f4_pdl(b + (size_t)t * nb + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        acc.x += __shfl_xor_sync(0xffffffffu, acc.x, m);
        acc.y += __shfl_xor_sync(0xffffffffu, acc.y, m);
        acc.z += __shfl_xor_sync(0xffffffffu, acc.z, m);
        acc.w += __shfl_xor_sync(0xffffffffu, acc.w, m);
    }
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    float4 sums = red[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) { sums.x += red[i].x; sums.y += red[i].y; sums.z += red[i].z; sums.w += red[i].w; }
    const float r = rsqrtf(sums.x * (1.f / 8192.f) + 1e-8f);
    const float tot = sums.z + 2.f * r * sums.y + r * r * sums.w;
    const float r2 = rsqrtf(tot * (1.f / 8192.f) + 1e-5f);
    float4 n;
    n.x = a.x * sv.x + bb.x * r * bv.x;
    n.y = a.y * sv.y + bb.y * r * bv.y;
    n.z = a.z * sv.z + bb.z * r * bv.z;
    n.w = a.w * sv.w + bb.w * r * bv.w;
    *reinterpret_cast<float4*>(s_out + (size_t)t * 8192 + c) = n;
    const float4 o = make_float4(n.x * r2 * wv.x, n.y * r2 * wv.y, n.z * r2 * wv.z, n.w * r2 * wv.w);
    __nv_bfloat162 lo = __floats2bfloat162_rn(o.x, o.y), hi = __floats2bfloat162_rn(o.z, o.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(out + (size_t)t * 8192 + c) = pk;
    if constexpr (MODE == 0) {
        if (out32) *reinterpret_cast<float4*>(out32 + (size_t)t * 8192 + c) = o;
        float q = a2.x * a2.x * n.x * n.x + a2.y * a2.y * n.y * n.y + a2.z * a2.z * n.z * n.z + a2.w * a2.w * n.w * n.w;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) q += __shfl_xor_sync(0xffffffffu, q, m);
        if (lane == 0) redq[warp] = q;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tq = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) tq += redq[i];
            c2[chunk * T + t] = tq;
        }
    }
}

// qkv projection + per-head epilogue. Row block rb = head: 0-15 q, 16-17 k, 18-19 v, 20-35 output gate.
// q, k: RMSNorm (eps 1e-5), interleaved RoPE from the fp32 cos|sin table when rope; q -> e4m3 q8 [T, 1024];
// k / k_scale, v / v_scale -> e4m3 into the cache rows at cache_loc; gate -> bf16 [T, 1024].
template <int NT>
__global__ void __launch_bounds__(128) qkv_kernel(const uint8_t* __restrict__ wp, const __grid_constant__ CUtensorMap xmap,
                                                  int T, int S, int depth, int rope, const int64_t* __restrict__ positions,
                                                  const float* __restrict__ cos_sin, const int64_t* __restrict__ cache_loc,
                                                  uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                                                  const float* __restrict__ k_scale, const float* __restrict__ v_scale,
                                                  uint8_t* __restrict__ q8, __nv_bfloat16* __restrict__ gate) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t full[16];
    const uint32_t sbase = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
    float* red = reinterpret_cast<float*>(smem_raw + (sbase - (uint32_t)__cvta_generic_to_shared(smem_raw)));
    constexpr int nkst = 64;
    const int rb = (int)blockIdx.x / S, ks = (int)blockIdx.x - rb * S;
    const int st0 = ks * nkst / S, st1 = (ks + 1) * nkst / S;
    float acc[NT][4];
    mainloop<NT>(wp, &xmap, nkst, rb, st0, st1 - st0, depth, sbase, full, acc);
    stage_tile<NT>(red, acc);
    if (S > 1) cluster_sync(); else __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int tk = ks + S * warp; tk < T; tk += 4 * S) {
        float2 v = reduce_pair(sbase, tk, S);
        if (rb < 18) {
            float ss = v.x * v.x + v.y * v.y;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
            const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            v.x *= r; v.y *= r;
            if (rope) {
                const float* cs = cos_sin + positions[tk] * 64;
                const float c = cs[lane], sn = cs[32 + lane];
                const float e = v.x, o = v.y;
                v.x = e * c - o * sn;
                v.y = e * sn + o * c;
            }
            if (rb < 16) {
                *reinterpret_cast<unsigned short*>(q8 + (size_t)tk * 1024 + rb * 64 + 2 * lane) = (unsigned short)e4m3x2(v.x, v.y);
            } else {
                const float inv = 1.f / k_scale[0];
                *reinterpret_cast<unsigned short*>(k_cache + cache_loc[tk] * 128 + (rb - 16) * 64 + 2 * lane) =
                    (unsigned short)e4m3x2(v.x * inv, v.y * inv);
            }
        } else if (rb < 20) {
            const float inv = 1.f / v_scale[0];
            *reinterpret_cast<unsigned short*>(v_cache + cache_loc[tk] * 128 + (rb - 18) * 64 + 2 * lane) =
                (unsigned short)e4m3x2(v.x * inv, v.y * inv);
        } else {
            *reinterpret_cast<__nv_bfloat162*>(gate + (size_t)tk * 1024 + (rb - 20) * 64 + 2 * lane) = __floats2bfloat162_rn(v.x, v.y);
        }
    }
    if (S > 1) cluster_sync();
}

// logits [T, 256] = h [T, 8192] @ W [256, 8192]^T in FP32 on CUDA cores (T <= 8). grid 128 = 16 row groups x 8 k
// slices of 1024, cluster 8 (the k slices, reduced over DSMEM); 256 threads: warp w -> rows 16 rg + 2w, +1,
// lane -> 4 consecutive k of every 128. Weights are loaded before the grid dependency wait.
__global__ void __launch_bounds__(256) router_f32_kernel(const float* __restrict__ W, const float* __restrict__ h, int T,
                                                         float* __restrict__ logits) {
    __shared__ __align__(16) float hs[8][1024];
    __shared__ float red[16][8];
    const int rg = (int)blockIdx.x >> 3, ks = (int)blockIdx.x & 7;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k0 = ks * 1024, r0 = rg * 16 + 2 * warp;
    float4 w[2][8];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int it = 0; it < 8; ++it)
            w[r][it] = __ldcs(reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * 8192 + k0 + it * 128 + lane * 4));
    pdl_wait();
    for (int i = threadIdx.x; i < T * 256; i += 256) {
        const int t = i >> 8, u = i & 255;
        *reinterpret_cast<float4*>(&hs[t][u * 4]) = *reinterpret_cast<const float4*>(h + (size_t)t * 8192 + k0 + u * 4);
    }
    __syncthreads();
    pdl_launch();
    float acc[2][8];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[r][t] = 0.f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const float4 hv = *reinterpret_cast<const float4*>(&hs[t][it * 128 + lane * 4]);
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                    acc[r][t] += w[r][it].x * hv.x + w[r][it].y * hv.y + w[r][it].z * hv.z + w[r][it].w * hv.w;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            float v = acc[r][t];
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0) red[2 * warp + r][t] = v;
        }
    cluster_sync();
    if ((int)threadIdx.x < 2 * T) {
        const int r = 2 * ks + (threadIdx.x & 1), t = threadIdx.x >> 1;
        const uint32_t off = (uint32_t)__cvta_generic_to_shared(&red[r][t]);
        float v = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float p;
            asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(p) : "r"(mapa(off, k)));
            v += p;
        }
        logits[t * 256 + rg * 16 + r] = v;
    }
    cluster_sync();
}

// logits [T, 256] = x [T, 8192] @ (W_hi + W_lo)^T with BF16 x, FP32 accumulation (T <= 64). W repacked as [512, 8192]:
// row block rb = hi rows 32 rb .. +31 then lo rows 32 rb .. +31. grid 8 * S, cluster S.
template <int NT>
__global__ void __launch_bounds__(128) router_mma_kernel(const uint8_t* __restrict__ wp, const __grid_constant__ CUtensorMap xmap,
                                                         int T, int S, int depth, float* __restrict__ logits) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t full[16];
    const uint32_t sbase = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
    float* red = reinterpret_cast<float*>(smem_raw + (sbase - (uint32_t)__cvta_generic_to_shared(smem_raw)));
    const int rb = (int)blockIdx.x / S, ks = (int)blockIdx.x - rb * S;
    const int st0 = ks * 64 / S, st1 = (ks + 1) * 64 / S;
    float acc[NT][4];
    mainloop<NT>(wp, &xmap, 64, rb, st0, st1 - st0, depth, sbase, full, acc);
    stage_tile<NT>(red, acc);
    if (S > 1) cluster_sync(); else __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int tk = ks + S * warp; tk < T; tk += 4 * S) {
        float2 v = reduce_pair(sbase, tk, S);
        v.x += __shfl_down_sync(0xffffffffu, v.x, 16);
        v.y += __shfl_down_sync(0xffffffffu, v.y, 16);
        if (lane < 16) *reinterpret_cast<float2*>(logits + tk * 256 + rb * 32 + 2 * lane) = v;
    }
    if (S > 1) cluster_sync();
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn = nullptr;

// [rows, cols] bf16 row-major (row stride in elements) -> tensor map with box (64 cols, box_rows rows), 128 B swizzle
CUtensorMap make_map(const void* ptr, int rows, int cols, int row_stride, int box_rows) {
    if (!encode_fn) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode_fn, 12000, cudaEnableDefault, &q);
    }
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)row_stride * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t es[2] = {1, 1};
    CUresult r = encode_fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
    return m;
}

inline int ring_depth(int NT, int ctas_per_sm) {
    const int slot = WST + 2 * NT * 8 * 128;
    int depth = (226 * 1024 / ctas_per_sm - 2048) / slot;
    return depth > 16 ? 16 : depth;
}

template <typename Kern, typename... Args>
void launch_t(Kern kern, int grid, int threads, int cluster, int smem, bool pdl, cudaStream_t stream, Args... args) {
    if (smem > 0) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (cluster > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    at[1].id = cudaLaunchAttributeClusterDimension;
    at[1].val.clusterDim.x = cluster;
    at[1].val.clusterDim.y = 1;
    at[1].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 2;
    cudaLaunchKernelEx(&cfg, kern, args...);
}

template <typename Kern, typename... Args>
void launch(Kern kern, int grid, int cluster, int smem, bool pdl, cudaStream_t stream, Args... args) {
    launch_t(kern, grid, 128, cluster, smem, pdl, stream, args...);
}

template <int NT, int EPI, bool COMP = false, typename... Args>
void launch_gemv(int kw, int grid, int cluster, int smem, bool pdl, cudaStream_t stream, Args... args) {
    if (kw == 2) launch_t(gemv_kernel<NT, EPI, 2, COMP>, grid, 256, cluster, smem, pdl, stream, args...);
    else launch_t(gemv_kernel<NT, EPI, 1, COMP>, grid, 128, cluster, smem, pdl, stream, args...);
}

}  // namespace gv

namespace wgm {

using gv::mbar_init;
using gv::mbar_expect_tx;
using gv::mbar_wait;
using gv::tma_load_1d;

constexpr int WB = moe::WBYTES;   // 64 rows x 128 k: 4 KB E2M1 codes + 512 B E4M3 scales (the moe repack)
constexpr int WB_PAD = 5120;      // A part of a pipeline slot; the B tiles after it stay 1024-aligned
constexpr int NST = moe::NST;     // 128-k stages per 64-row block
constexpr int KD = moe::KDIM;

// Routes in the wgmma B layout ("XW"): [K/64 blocks][ralloc rows][64] bf16. Within a 64-k block the k order is the
// repack's mma order (position m = 16 j + p of k16 step j holds k = 16 t + 4 j + q with p = 2t + q for q < 2,
// p = 8 + 2t + q - 2 otherwise), and the 16-byte chunk c of row r sits at c ^ (r & 7) (128B swizzle).
// Each expert's rows start at a multiple of 8.
__device__ __forceinline__ int xw_pos(int k) {  // k in [0, 64) -> mma position
    const int t = k >> 4, j = (k >> 2) & 3, q = k & 3;
    return 16 * j + (q < 2 ? 2 * t + q : 8 + 2 * t + q - 2);
}
__device__ __forceinline__ size_t xw_index(int k, int r, int ralloc) {
    const int m = xw_pos(k & 63);
    return ((size_t)(k >> 6) * ralloc + r) * 64 + ((((m >> 3) ^ (r & 7)) << 3) | (m & 7));
}

// K-major B tile: 128-byte rows, 128B swizzle, 8-row groups 1024 B apart
__device__ __forceinline__ uint64_t desc_b(uint32_t addr) {
    return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void keep(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }
__device__ __forceinline__ void keepf(float& r) { asm volatile("" : "+f"(r) :: "memory"); }

WGMMA_DEFS

// Routing -> padded per-expert route lists for the wgmma path. One CTA. Rows of expert e: off[e] .. off[e] + cnt[e] - 1,
// off[e] a multiple of 8; passes of up to nmax routes; experts ranked by count (order), pass prefix in meta[8 + rank].
__global__ void prep_kernel(const int* __restrict__ topk_ids, const float* __restrict__ topk_w,
                            const int* __restrict__ local_start, int T, int nmax, int* __restrict__ offsets,
                            int* __restrict__ cnts, float* __restrict__ route_w, int* __restrict__ tok_route,
                            int* __restrict__ order, int* __restrict__ meta) {
    __shared__ int cnt[32], off[33], pos[32], npass[32];
    const int tid = threadIdx.x;
    if (tid < 32) { cnt[tid] = 0; pos[tid] = 0; }
    __syncthreads();
    const int ls = local_start[0];
    const int n = T * 8;
    for (int i = tid; i < n; i += blockDim.x) {
        const int e = (topk_ids[i] - ls) & 255;
        if (e < 32) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid < 32) {
        const int c = cnt[tid];
        const int c8 = (c + 7) & ~7;
        int x = c8;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, d); if (tid >= d) x += y; }
        off[tid] = x - c8;
        offsets[tid] = x - c8;
        cnts[tid] = c;
        int rank = 0;
        for (int j = 0; j < 32; ++j) { int cj = cnt[j]; rank += (cj > c) || (cj == c && j < tid); }
        if (c > 0) order[rank] = tid;
        const unsigned act = __ballot_sync(0xffffffffu, c > 0);
        npass[rank] = (c + nmax - 1) / nmax;
        __syncwarp();
        int pb = npass[tid], xs = pb;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffffu, xs, d); if (tid >= d) xs += y; }
        meta[8 + tid] = xs - pb;
        if (tid == 31) meta[4] = xs;
        if (tid == 0) meta[0] = __popc(act);
    }
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) {
        const int e = (topk_ids[i] - ls) & 255;
        int r = -1;
        if (e < 32) { r = off[e] + atomicAdd(&pos[e], 1); route_w[r] = topk_w[i]; }
        tok_route[i] = r;
    }
}

// p [T, 4096] -> rmsnorm(p) * pre_w (eps 1e-5) -> XW rows of each local route (and zero its y row when yz).
// Grid T*8, 256 threads.
__global__ void __launch_bounds__(256) gather_kernel(const __nv_bfloat16* __restrict__ p, const float* __restrict__ pre_w,
                                                     const int* __restrict__ tok_route, int ralloc,
                                                     __nv_bfloat16* __restrict__ xw, float* __restrict__ yz) {
    const int i = blockIdx.x;
    const int r = tok_route[i];
    if (r < 0) return;
    const int t = i >> 3, tid = threadIdx.x;
    __shared__ float red[8];
    __shared__ __align__(16) __nv_bfloat16 row[KD];
    if (yz) {
        float4* yr = reinterpret_cast<float4*>(yz + (size_t)r * KD);
        #pragma unroll
        for (int k = 0; k < 4; ++k) yr[tid + 256 * k] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    uint4 v[2];
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        v[k] = *reinterpret_cast<const uint4*>(p + (size_t)t * KD + (tid + 256 * k) * 8);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __bfloat1622float2(h[j]); ss += f.x * f.x + f.y * f.y; }
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float rs = rsqrtf(tot * (1.f / KD) + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int u = tid + 256 * k;
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
        const float4 w0 = *reinterpret_cast<const float4*>(pre_w + u * 8);
        const float4 w1 = *reinterpret_cast<const float4*>(pre_w + u * 8 + 4);
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(h[j]);
            *reinterpret_cast<__nv_bfloat162*>(&row[u * 8 + 2 * j]) =
                __floats2bfloat162_rn(f.x * rs * wv[2 * j], f.y * rs * wv[2 * j + 1]);
        }
    }
    __syncthreads();
    // 64 blocks x 8 chunks of 8 positions; position m of block kb holds k = kb*64 + inverse(m)
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int u = tid + 256 * k;         // chunk index: block kb = u >> 3, chunk c = u & 7
        const int kb = u >> 3, c = u & 7;
        uint32_t o[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            uint16_t e2[2];
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int m = c * 8 + 2 * h + q, j = m >> 4, pp = m & 15;
                const int tt = pp < 8 ? (pp >> 1) : ((pp - 8) >> 1);
                const int qq = pp < 8 ? (pp & 1) : (pp & 1) + 2;
                e2[q] = reinterpret_cast<const uint16_t*>(row)[kb * 64 + 16 * tt + 4 * j + qq];
            }
            o[h] = (uint32_t)e2[0] | ((uint32_t)e2[1] << 16);
        }
        *reinterpret_cast<uint4*>(xw + ((size_t)kb * ralloc + r) * 64 + ((c ^ (r & 7)) << 3)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// One 64-k half of a stage: the 4 k16 A fragments of the warpgroup's 64-row block are dequantized into ring (one
// commit group of 4 wgmmas against the swizzled route tile in smem). The caller waits for the previous group before
// a ring is overwritten.
template <int N, bool EXACT>
__device__ __forceinline__ void half_wg(const uint8_t* st, int kc, uint32_t scl, uint32_t b_addr, uint32_t w_off,
                                        float* acc, uint32_t (&ring)[4][4]) {
    const uint4 w = *reinterpret_cast<const uint4*>(st + w_off + kc * 512);
    const uint32_t sg = EXACT ? moe::scale_exact(scl, kc) : moe::scale_fast(scl, kc);
    const uint32_t sg8 = EXACT ? moe::scale_exact(scl, 2 + kc) : moe::scale_fast(scl, 2 + kc);
    uint32_t r0w[4], r0x[4], r8w[4], r8x[4];
    moe::deq4(w.x, r0w);
    moe::deq4(w.y, r0x);
    moe::deq4(w.z, r8w);
    moe::deq4(w.w, r8x);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t* lo = j < 2 ? r0w : r0x;
        const uint32_t* hi = j < 2 ? r8w : r8x;
        const int jj = 2 * (j & 1);
        ring[j][0] = moe::bf16x2_mul(lo[jj], sg);
        ring[j][2] = moe::bf16x2_mul(lo[jj + 1], sg);
        ring[j][1] = moe::bf16x2_mul(hi[jj], sg8);
        ring[j][3] = moe::bf16x2_mul(hi[jj + 1], sg8);
    }
    const uint64_t desc = desc_b(b_addr);
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_rs<N>(acc, ring[j], desc + 2 * j);
    wg_commit();
}

template <int N, bool EXACT>
__device__ __forceinline__ void half_dispatch(int ncls, const uint8_t* st, int kc, uint32_t scl, uint32_t b_addr,
                                              uint32_t w_off, float* acc, uint32_t (&ring)[4][4]) {
    switch (ncls) {
        case 1: half_wg<8, EXACT>(st, kc, scl, b_addr, w_off, acc, ring); break;
        case 2: half_wg<16, EXACT>(st, kc, scl, b_addr, w_off, acc, ring); break;
        case 3: half_wg<24, EXACT>(st, kc, scl, b_addr, w_off, acc, ring); break;
        case 4: half_wg<32, EXACT>(st, kc, scl, b_addr, w_off, acc, ring); break;
        case 5: half_wg<40, EXACT>(st, kc, scl, b_addr, w_off, acc, ring); break;
        case 6: half_wg<48, EXACT>(st, kc, scl, b_addr, w_off, acc, ring); break;
        case 7: half_wg<56, EXACT>(st, kc, scl, b_addr, w_off, acc, ring); break;
        default: half_wg<64, EXACT>(st, kc, scl, b_addr, w_off, acc, ring); break;
    }
}

// MODE 0: w13 (8192 rows; 16-row tiles = 8 gate + 8 up rows) -> silu(g) * u into XW (the w2 routes)
// MODE 1: w2 (4096 rows) -> y fp32 [ralloc, 4096] (KSPLIT > 1: red.add into y zeroed by the gather)
// item = (expert, pass of up to nmax routes, 64-row block); unit = (item, k range); persistent CTAs, round-robin.
template <int MODE, bool EXACT, int KSPLIT>
__global__ void __launch_bounds__(128) wg_kernel(
    const uint8_t* __restrict__ wpk, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ xw, int ralloc,
    int nmax, int depth, const int* __restrict__ offsets, const int* __restrict__ cnts, const int* __restrict__ order,
    const int* __restrict__ meta, void* __restrict__ out) {
    constexpr int NRB = MODE == 0 ? 128 : 64;
    constexpr int NSLOT = NST / KSPLIT;
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t full[16];
    __shared__ int s_off[32], s_cnt[32], s_order[32], s_pbase[33];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const uint32_t sbase = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
    uint8_t* smem = smem_raw + (sbase - (uint32_t)__cvta_generic_to_shared(smem_raw));
    const int b_half = nmax * 128;
    const int slot_bytes = WB_PAD + 2 * b_half;
    if (tid < 32) { s_off[tid] = offsets[tid]; s_cnt[tid] = cnts[tid]; s_order[tid] = order[tid]; s_pbase[tid] = meta[8 + tid]; }
    if (tid == 0) {
        s_pbase[32] = meta[4];
        for (int i = 0; i < depth; ++i) mbar_init(&full[i], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int n_active = meta[0];
    const int n_units = s_pbase[32] * NRB * KSPLIT;
    const int my_units = n_units > (int)blockIdx.x ? (n_units - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
    const int n_stages = my_units * NSLOT;
    auto locate = [&](int item, int& e, int& r0, int& nr, int& rb) {
        int q = 0;
        while (q + 1 < n_active && s_pbase[q + 1] * NRB <= item) ++q;
        const int np = s_pbase[q + 1] - s_pbase[q];
        const int local = item - s_pbase[q] * NRB;
        rb = local / np;
        const int pass = local - rb * np;
        e = s_order[q];
        r0 = s_off[e] + pass * nmax;
        nr = min(nmax, s_cnt[e] - pass * nmax);
    };
    int i_unit = -1, i_e = 0, i_r0 = 0, i_nr = 0, i_rb = 0, i_part = 0;
    auto issue = [&](int s, int slot) {
        if (s >= n_stages) return;
        const int j = s / NSLOT;
        if (j != i_unit) {
            i_unit = j;
            const int unit = (int)blockIdx.x + j * (int)gridDim.x;
            locate(unit / KSPLIT, i_e, i_r0, i_nr, i_rb);
            i_part = unit - (unit / KSPLIT) * KSPLIT;
        }
        const int ks = i_part * NSLOT + (s - j * NSLOT);
        const int n8 = (i_nr + 7) & ~7;
        const uint32_t dst = sbase + slot * slot_bytes;
        mbar_expect_tx(&full[slot], WB + 2 * n8 * 128);
        tma_load_1d(dst, wpk + ((size_t)(i_e * NRB + i_rb) * NST + ks) * WB, WB, &full[slot]);
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            tma_load_1d(dst + WB_PAD + h * b_half, xw + ((size_t)(2 * ks + h) * ralloc + i_r0) * 64, n8 * 128, &full[slot]);
    };
    if (tid == 0)
        for (int s = 0; s < depth; ++s) issue(s, s);

    float acc[32];
    uint32_t ring0[4][4], ring1[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int k = 0; k < 4; ++k) { ring0[i][k] = 0u; ring1[i][k] = 0u; }
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
    int e = 0, r0 = 0, nr = 0, rb = 0, ncls = 0;
    float gscale = 0.f;
    const uint32_t w_off = warp * 1024 + lane * 16;
    const uint32_t s_offw = 4096 + warp * 128 + lane * 4;
    int slot = 0, prev_slot = -1;
    uint32_t parity = 0;
    for (int s = 0; s < n_stages; ++s) {
        const int ks = s % NSLOT;
        if (ks == 0) {
            locate(((int)blockIdx.x + (s / NSLOT) * (int)gridDim.x) / KSPLIT, e, r0, nr, rb);
            ncls = (nr + 7) >> 3;
            gscale = gs[e];
        }
        mbar_wait(&full[slot], parity);
        const uint8_t* st = smem + slot * slot_bytes;
        const uint32_t b_addr = sbase + slot * slot_bytes + WB_PAD;
        const uint32_t scl = *reinterpret_cast<const uint32_t*>(st + s_offw);
        half_dispatch<8, EXACT>(ncls, st, 0, scl, b_addr, w_off, acc, ring0);
        wg_wait<1>();   // the previous half (ring1, previous stage) is complete
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int k = 0; k < 4; ++k) keep(ring1[i][k]);
        if (prev_slot >= 0) {  // its wgmmas are done: hand the previous slot back to the producer
            __syncthreads();
            if (tid == 0) issue(s - 1 + depth, prev_slot);
        }
        half_dispatch<8, EXACT>(ncls, st, 1, scl, b_addr + b_half, w_off, acc, ring1);
        wg_wait<1>();   // ring0 is free again
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int k = 0; k < 4; ++k) keep(ring0[i][k]);
        prev_slot = slot;
        if (ks == NSLOT - 1) {
            wg_wait<0>();
            #pragma unroll
            for (int i = 0; i < 32; ++i) keepf(acc[i]);
            const int tile = rb * 4 + warp;
            #pragma unroll
            for (int jn = 0; jn < 8; ++jn) {
                if (jn < ncls) {
                    const int ra = jn * 8 + 2 * t, rbb = ra + 1;
                    const float c0 = acc[4 * jn] * gscale, c1 = acc[4 * jn + 1] * gscale;
                    const float c2 = acc[4 * jn + 2] * gscale, c3 = acc[4 * jn + 3] * gscale;
                    if (MODE == 0) {
                        __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
                        const int f = tile * 8 + g;
                        if (ra < nr) o[xw_index(f, r0 + ra, ralloc)] = __float2bfloat16(c0 / (1.f + __expf(-c0)) * c2);
                        if (rbb < nr) o[xw_index(f, r0 + rbb, ralloc)] = __float2bfloat16(c1 / (1.f + __expf(-c1)) * c3);
                    } else {
                        float* o = reinterpret_cast<float*>(out);
                        const int f = tile * 16 + g;
                        if (KSPLIT == 1) {
                            if (ra < nr) { o[(size_t)(r0 + ra) * KD + f] = c0; o[(size_t)(r0 + ra) * KD + f + 8] = c2; }
                            if (rbb < nr) { o[(size_t)(r0 + rbb) * KD + f] = c1; o[(size_t)(r0 + rbb) * KD + f + 8] = c3; }
                        } else {
                            if (ra < nr) { atomicAdd(o + (size_t)(r0 + ra) * KD + f, c0); atomicAdd(o + (size_t)(r0 + ra) * KD + f + 8, c2); }
                            if (rbb < nr) { atomicAdd(o + (size_t)(r0 + rbb) * KD + f, c1); atomicAdd(o + (size_t)(r0 + rbb) * KD + f + 8, c3); }
                        }
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 32; ++i) acc[i] = 0.f;
        }
        if (++slot == depth) { slot = 0; parity ^= 1; }
    }
    wg_wait<0>();
}

template <int MODE, bool EXACT, int KSPLIT>
void launch_k(int grid, int smem, cudaStream_t stream, const uint8_t* wpk, const float* gs, const __nv_bfloat16* xw,
              int ralloc, int nmax, int depth, const int* offsets, const int* cnts, const int* order, const int* meta,
              void* out) {
    static int attr = 0;
    if (smem > attr) {
        cudaFuncSetAttribute(wg_kernel<MODE, EXACT, KSPLIT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = smem;
    }
    wg_kernel<MODE, EXACT, KSPLIT><<<grid, 128, smem, stream>>>(wpk, gs, xw, ralloc, nmax, depth, offsets, cnts, order,
                                                                 meta, out);
}

template <int MODE, bool EXACT>
void launch(int grid, int smem, cudaStream_t stream, const uint8_t* wpk, const float* gs, const __nv_bfloat16* xw,
            int ralloc, int nmax, int depth, int ksplit, const int* offsets, const int* cnts, const int* order,
            const int* meta, void* out) {
    if (MODE == 1 && ksplit == 4)
        launch_k<MODE, EXACT, 4>(grid, smem, stream, wpk, gs, xw, ralloc, nmax, depth, offsets, cnts, order, meta, out);
    else if (MODE == 1 && ksplit == 2)
        launch_k<MODE, EXACT, 2>(grid, smem, stream, wpk, gs, xw, ralloc, nmax, depth, offsets, cnts, order, meta, out);
    else
        launch_k<MODE, EXACT, 1>(grid, smem, stream, wpk, gs, xw, ralloc, nmax, depth, offsets, cnts, order, meta, out);
}

}  // namespace wgm

// ---- fused persistent MoE (shared from muse_moe_w4a16 v11) ----
#define DEVI __device__ __forceinline__

namespace mw {

constexpr int KDIM = 4096;                 // H = I = 4096 (K of both GEMMs)
constexpr int NKB = KDIM / 64;             // 64-wide K blocks per row
constexpr int CHUNK = 1152;                // bytes per (unit, K block): 2 tiles x (512 B codes) + 2 x 64 B scales
constexpr long long UNIT_BYTES = (long long)NKB * CHUNK;
constexpr int UNITS1 = 2 * KDIM / 32;      // gemm1 units per expert
constexpr int UNITS2 = KDIM / 32;          // gemm2 units per expert

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t addr = smem_u32(bar);
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  } while (!ok);
}
DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy) : "memory");
}
DEVI void tma_load_a(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEVI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
DEVI void mbar_wait_a(uint32_t addr, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  } while (!ok);
}
DEVI void mbar_arrive_a(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}
DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
DEVI void bar_sync(int id, int count) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory"); }

// E2M1 -> bf16x2 holding e2m1 * 2^-126 (sign, exponent into the two exponent LSBs, mantissa MSB).
// A 32-bit word holds 8 codes: three outputs by plain shifts, one ("leftover", M E0 E1 S at bits
// 14 10 11 13) by one multiply: after >> 8 the bits sit at 6 2 3 5, and u * 1057 = u + (u << 5) +
// (u << 10) (disjoint copies, no carries) puts them at 6 7 8 15. A full-rate IMAD instead of the
// quarter-rate multiply-high.
DEVI uint32_t ext0(uint32_t w) { return w & 0x81C081C0u; }
DEVI uint32_t ext3(uint32_t w) { return (w << 3) & 0x81C081C0u; }
DEVI uint32_t ext6(uint32_t w) { return (w << 6) & 0x81C081C0u; }
DEVI uint32_t extL(uint32_t w) { return (((w >> 8) & 0x006C006Cu) * 1057u) & 0x81C081C0u; }
// Scale byte b (unsigned E5M3, exponent offset 224) -> bf16x2 {S, S} with S = sf * 2^119.
DEVI uint32_t scale2(uint32_t sw, uint32_t sel) {
  return prmt(sw, 0u, sel) * 16u + 0x70007000u;
}

struct FusedParams {
  const uint8_t* w1;          // packed gemm1 weights [E][UNITS1][NKB][CHUNK]
  const uint8_t* w2;          // packed gemm2 weights [E][UNITS2][NKB][CHUNK]
  const float* gs1;           // [E] global scale * 128
  const float* gs2;
  const __nv_bfloat16* x;     // [M, K]
  __nv_bfloat16* inter;       // [slots, I]
  __nv_bfloat16* y;           // [slots, H]
  const float* nw;            // 1 + post_norm_w [H]
  float* ss;                  // sum of squares of y * nw per slot
  const int* meta;            // [0] number of virtual experts
  int* counter;               // work queue position (zeroed by prep)
  int* done1;                 // per virtual expert: gemm1 units finished (zeroed by prep)
  const int* ve_expert;
  const int* ve_slot0;
  const int* ve_cnt;
  const int* ve_tok;          // [ve * CH + r] token of the ve's r-th slot
};

// One 64-wide K block of one unit (2 tiles of 16 rows) against NTA token tiles of 8: dequantize all
// four MMA steps of both tiles, then issue the MMAs. acc is [NA][2][NT][4]; with NA = 4 every MMA
// step accumulates into its own copy, which breaks the chain of dependent MMAs.
template <int NT, int NTA, int NA>
DEVI void mma_unit_kb(float* acc, uint32_t wq, uint32_t ws, const uint32_t (&bx)[NTA][4][2]) {
  const uint32_t sw = lds32(ws);
  uint32_t a[2][4][4];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const uint4 q = lds128(wq + t * 512);
    const uint32_t s_lo = scale2(sw, 0x4040u + 0x0101u * (2 * t));
    const uint32_t s_hi = scale2(sw, 0x4040u + 0x0101u * (2 * t + 1));
    a[t][0][0] = hmul2(ext0(q.x), s_lo); a[t][0][1] = hmul2(ext0(q.z), s_hi);
    a[t][0][2] = hmul2(ext3(q.x), s_lo); a[t][0][3] = hmul2(ext3(q.z), s_hi);
    a[t][1][0] = hmul2(ext6(q.x), s_lo); a[t][1][1] = hmul2(ext6(q.z), s_hi);
    a[t][1][2] = hmul2(extL(q.x), s_lo); a[t][1][3] = hmul2(extL(q.z), s_hi);
    a[t][2][0] = hmul2(ext0(q.y), s_lo); a[t][2][1] = hmul2(ext0(q.w), s_hi);
    a[t][2][2] = hmul2(ext3(q.y), s_lo); a[t][2][3] = hmul2(ext3(q.w), s_hi);
    a[t][3][0] = hmul2(ext6(q.y), s_lo); a[t][3][1] = hmul2(ext6(q.w), s_hi);
    a[t][3][2] = hmul2(extL(q.y), s_lo); a[t][3][3] = hmul2(extL(q.w), s_hi);
  }
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int n = 0; n < NTA; ++n)
        mma_bf16(acc + (((NA > 1 ? s % NA : 0) * 2 + t) * NT + n) * 4, a[t][s], bx[n][s][0], bx[n][s][1]);
}

// One stage for a consumer warp: its KPW K blocks of the stage. wq / ws: shared addresses of the
// lane's codes / scales in the warp's first K block, xa: the lane's activation fragment (token row
// gid of the first token tile) in that K block.
template <int NT, int NTA, int NA, int KPW, int XSTRIDE>
DEVI void run_stage(float* acc, uint32_t wq, uint32_t ws, uint32_t xa) {
#pragma unroll
  for (int kk = 0; kk < KPW; ++kk) {
    uint32_t bx[NTA][4][2];
#pragma unroll
    for (int n = 0; n < NTA; ++n) {
      const uint4 v0 = lds128(xa + n * 8 * XSTRIDE + kk * 128), v1 = lds128(xa + n * 8 * XSTRIDE + kk * 128 + 16);
      bx[n][0][0] = v0.x; bx[n][0][1] = v0.y; bx[n][1][0] = v0.z; bx[n][1][1] = v0.w;
      bx[n][2][0] = v1.x; bx[n][2][1] = v1.y; bx[n][3][0] = v1.z; bx[n][3][1] = v1.w;
    }
    mma_unit_kb<NT, NTA, NA>(acc, wq + kk * CHUNK, ws + kk * CHUNK, bx);
  }
}

// Persistent fused grouped GEMM. One block = NWN x NWK consumer warps + 1 producer warp. Work items
// come from one queue: gemm1 items (virtual expert ve, NWN units), then gemm2 items; the producer
// claims them in order, largest virtual experts first (prep orders them). A stage holds KBS K blocks
// of the item's NWN units plus the tokens' activation rows for those K blocks (bulk TMA into an
// NST-deep ring). Consumer warp (wn, wk) owns unit wn and K blocks [wk * KPW, (wk + 1) * KPW) of
// every stage; the NWK partial sums are reduced through shared memory at the end of an item.
template <int NWN, int NWK, int KBS, int NST, int CH, int NA>
__global__ void __launch_bounds__((NWN * NWK + 1) * 32) moe_fused_kernel(const FusedParams p) {
  constexpr int NW = NWN * NWK;
  constexpr int WST = KBS * CHUNK;                 // bytes per unit per stage
  constexpr int XSTRIDE = KBS * 128 + 16;          // padded activation row in smem
  constexpr int XOFF = NWN * WST;
  constexpr int STAGE = (XOFF + CH * XSTRIDE + 127) / 128 * 128;
  constexpr int S = NKB / KBS;                     // stages per item
  constexpr int KPW = KBS / NWK;
  constexpr int NT = (CH + 7) / 8;
  constexpr int NACC = 2 * NT * 4;
  constexpr int RPL = (CH + 31) / 32;              // activation rows per producer lane
  constexpr int IPV1 = UNITS1 / NWN, IPV2 = UNITS2 / NWN;
  static_assert(KBS % NWK == 0 && NST <= 8, "config");
  static_assert(NA == 1 || NT == 1, "split accumulators only with one token tile");

  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem);
  uint64_t* empty = full + NST;
  int4* imeta = reinterpret_cast<int4*>(smem + 128);  // [NST][2]
  float* red = reinterpret_cast<float*>(smem + 384);   // [2][NWN * (NWK - 1)][NACC][32]
  constexpr int RED_BYTES = NWK > 1 ? 2 * NWN * (NWK - 1) * NACC * 32 * 4 : 0;
  uint8_t* stages = smem + 384 + RED_BYTES;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gid = lane >> 2, c4 = lane & 3;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp == NW) {
    // producer warp
    const uint64_t pol_w = policy_evict_first();
    const uint64_t pol_x = policy_evict_last();
    const int n_ve = p.meta[0];
    const int n1 = n_ve * IPV1, ntot = n1 + n_ve * IPV2;
    const uint32_t sm_full = smem_u32(full), sm_empty = smem_u32(empty), sm_stages = smem_u32(stages);
    struct PM { int ph, ve, ug, e, m, slot0; int tok[RPL]; };
    // Metadata loads are issued one item ahead and work claims two items ahead, so the producer
    // never waits on them.
    auto load_meta = [&](int item) {
      PM mt;
      mt.ph = 0; mt.ve = 0; mt.ug = 0; mt.e = 0; mt.m = -1; mt.slot0 = 0;
#pragma unroll
      for (int j = 0; j < RPL; ++j) mt.tok[j] = 0;
      if (item < ntot) {
        mt.ph = item >= n1 ? 1 : 0;
        const int it = mt.ph ? item - n1 : item;
        mt.ve = mt.ph ? it / IPV2 : it / IPV1;
        mt.ug = mt.ph ? it % IPV2 : it % IPV1;
        mt.e = p.ve_expert[mt.ve];
        mt.m = p.ve_cnt[mt.ve];
        mt.slot0 = p.ve_slot0[mt.ve];
#pragma unroll
        for (int j = 0; j < RPL; ++j) {
          const int r = lane + 32 * j;
          if (!mt.ph && r < CH) mt.tok[j] = p.ve_tok[mt.ve * CH + r];
        }
      }
      return mt;
    };
    int pend = 0;
    if (lane == 0) pend = atomicAdd(p.counter, 1);
    PM cur = load_meta(__shfl_sync(0xffffffffu, pend, 0));
    if (lane == 0) pend = atomicAdd(p.counter, 1);
    PM nxt = load_meta(__shfl_sync(0xffffffffu, pend, 0));
    if (lane == 0) pend = atomicAdd(p.counter, 1);
    int slot = 0;
    uint32_t soff = 0, rp = 0;
    bool primed = false;
    while (true) {
      if (cur.m < 0) {
        if (primed) mbar_wait_a(sm_empty + slot * 8, rp ^ 1);
        if (lane == 0) {
          imeta[2 * slot] = make_int4(0, -1, 0, 0);
          mbar_arrive_a(sm_full + slot * 8);
        }
        break;
      }
      const uint8_t* wb = (cur.ph ? p.w2 + (long long)cur.e * (UNITS2 * UNIT_BYTES)
                                  : p.w1 + (long long)cur.e * (UNITS1 * UNIT_BYTES)) +
                          (long long)(cur.ug * NWN + (lane < NWN ? lane : 0)) * UNIT_BYTES;
      const __nv_bfloat16* xb[RPL];
#pragma unroll
      for (int j = 0; j < RPL; ++j)
        xb[j] = cur.ph ? p.inter + (long long)(cur.slot0 + lane + 32 * j) * KDIM : p.x + (long long)cur.tok[j] * KDIM;
      for (int ks = 0; ks < S; ++ks) {
        if (primed) mbar_wait_a(sm_empty + slot * 8, rp ^ 1);
        const uint32_t st = sm_stages + soff;
        if (lane == 0) {
          imeta[2 * slot] = make_int4(cur.e, cur.m, cur.slot0, cur.ug);
          imeta[2 * slot + 1] = make_int4(ks, cur.ph, cur.ve, 0);
#ifdef MOE_SKIP_LOADS
          mbar_arrive_a(sm_full + slot * 8);
#else
          mbar_arrive_expect_tx(&full[slot], (uint32_t)(NWN * WST + cur.m * KBS * 128));
#endif
        }
        __syncwarp();
#ifndef MOE_SKIP_LOADS
        if (lane < NWN) tma_load_a(st + lane * WST, wb + (long long)ks * WST, WST, sm_full + slot * 8, pol_w);
        if (ks == 0 && cur.ph) {
          // gemm2 reads the inter rows that gemm1 wrote for this virtual expert
#ifndef MOE_NO_DEP
          while (ld_acquire(p.done1 + cur.ve) < UNITS1) __nanosleep(32);
#endif
          __syncwarp();
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
#pragma unroll
        for (int j = 0; j < RPL; ++j) {
          const int r = lane + 32 * j;
          if (r < cur.m)
            tma_load_a(st + XOFF + r * XSTRIDE, xb[j] + ks * KBS * 64, KBS * 128, sm_full + slot * 8, pol_x);
        }
#endif
        if (++slot == NST) { slot = 0; soff = 0; rp ^= 1; primed = true; } else soff += STAGE;
      }
      cur = nxt;
      const int it = __shfl_sync(0xffffffffu, pend, 0);
      if (lane == 0) pend = atomicAdd(p.counter, 1);
      nxt = load_meta(it);
    }
    return;
  }

  // consumer warps
  const int wn = warp % NWN, wk = warp / NWN;
  float acc[NA][2][NT][4];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[a][t][n][i] = 0.f;

  const uint32_t sm_full = smem_u32(full), sm_empty = smem_u32(empty), sm_stages = smem_u32(stages);
  const uint32_t wq0 = sm_stages + wn * WST + (wk * KPW) * CHUNK + lane * 16;
  const uint32_t ws0 = sm_stages + wn * WST + (wk * KPW) * CHUNK + 1024 + lane * 4;
  const int xrow = CH >= 8 ? gid : (gid < CH ? gid : 0);
  const uint32_t xa0 = sm_stages + XOFF + xrow * XSTRIDE + (wk * KPW) * 128 + c4 * 32;
  int slot = 0;
  uint32_t soff = 0, phase = 0;
  int item_parity = 0;
  for (;;) {
    mbar_wait_a(sm_full + slot * 8, phase);
    const int4 im = imeta[2 * slot];
    const int4 im2 = imeta[2 * slot + 1];
    const int e = im.x, m = im.y, slot0 = im.z, ug = im.w;
    const int ks = im2.x, gph = im2.y, ve = im2.z;
    if (m < 0) break;
    float* accp = &acc[0][0][0][0];
#ifndef MOE_SKIP_COMPUTE
    const int nta = (m + 7) >> 3;
#define RUN(NA_) run_stage<NT, NA_, NA, KPW, XSTRIDE>(accp, wq0 + soff, ws0 + soff, xa0 + soff)
    if constexpr (NT >= 8) {
      switch (nta) {
        case 1: RUN(1); break;
        case 2: RUN(2); break;
        case 3: RUN(3); break;
        case 4: RUN(4); break;
        case 5: RUN(5); break;
        case 6: RUN(6); break;
        case 7: RUN(7); break;
        default: RUN(NT); break;
      }
    } else if constexpr (NT >= 4) {
      switch (nta) {
        case 1: RUN(1); break;
        case 2: RUN(2); break;
        case 3: RUN(3); break;
        default: RUN(NT); break;
      }
    } else if constexpr (NT >= 2) {
      if (nta <= 1) RUN(1); else RUN(NT);
    } else {
      RUN(1);
#ifdef MOE_DOUBLE_COMPUTE
      RUN(1);
#endif
    }
#undef RUN
#endif
    __syncwarp();
    if (lane == 0) mbar_arrive_a(sm_empty + slot * 8);
    if (++slot == NST) { slot = 0; soff = 0; phase ^= 1; } else soff += STAGE;

    if (ks == S - 1) {
      if (NA > 1) {
#pragma unroll
        for (int a = 1; a < NA; ++a)
#pragma unroll
          for (int i = 0; i < NACC; ++i) { accp[i] += accp[a * NACC + i]; accp[a * NACC + i] = 0.f; }
      }
      bool do_epi = true;
      if (NWK > 1) {
        const int buf = item_parity;
        item_parity ^= 1;
        constexpr int NR = NWN * (NWK - 1);
        if (wk > 0) {
          float* r = red + ((buf * NR + wn * (NWK - 1) + wk - 1) * NACC) * 32 + lane;
#pragma unroll
          for (int i = 0; i < NACC; ++i) r[i * 32] = accp[i];
        }
        bar_sync(1 + wn, NWK * 32);
        do_epi = wk == 0;
        if (do_epi) {
#pragma unroll
          for (int w2 = 1; w2 < NWK; ++w2) {
            const float* r2 = red + ((buf * NR + wn * (NWK - 1) + w2 - 1) * NACC) * 32 + lane;
#pragma unroll
            for (int i = 0; i < NACC; ++i) accp[i] += r2[i * 32];
          }
        }
      }
      if (do_epi) {
        const int unit = ug * NWN + wn;
        if (gph == 0) {
          const float gs = p.gs1[e];
#pragma unroll
          for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int tok = n * 8 + 2 * c4 + (i & 1);
              const int col = unit * 16 + gid + ((i >> 1) << 3);
              if (tok < m) {
                const float gt = acc[0][0][n][i] * gs, up = acc[0][1][n][i] * gs;
                p.inter[(long long)(slot0 + tok) * KDIM + col] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
              }
            }
          __threadfence();
          __syncwarp();
          if (lane == 0) {
            asm volatile("fence.proxy.async.global;" ::: "memory");
            atomicAdd(p.done1 + ve, 1);
          }
        } else {
          const float gs = p.gs2[e];
#pragma unroll
          for (int n = 0; n < NT; ++n) {
            if (n * 8 >= m) continue;
            float sq0 = 0.f, sq1 = 0.f;
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int tok = n * 8 + 2 * c4 + (i & 1);
                const int row = unit * 32 + t * 16 + gid + ((i >> 1) << 3);
                const float yv = acc[0][t][n][i] * gs;
                const float yw = yv * p.nw[row];
                if (i & 1) sq1 += yw * yw; else sq0 += yw * yw;
                if (tok < m) p.y[(long long)(slot0 + tok) * KDIM + row] = __float2bfloat16(yv);
              }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
              sq0 += __shfl_xor_sync(0xffffffffu, sq0, o);
              sq1 += __shfl_xor_sync(0xffffffffu, sq1, o);
            }
            if (gid == 0) {
              const int tok = n * 8 + 2 * c4;
              if (tok < m) atomicAdd(&p.ss[slot0 + tok], sq0);
              if (tok + 1 < m) atomicAdd(&p.ss[slot0 + tok + 1], sq1);
            }
          }
        }
      }
#pragma unroll
      for (int i = 0; i < NACC; ++i) accp[i] = 0.f;
    }
  }
}

template <int NWN, int NWK, int KBS, int NST, int CH, int NA>
void launch_fused(const FusedParams& p, cudaStream_t stream) {
  constexpr int NW = NWN * NWK;
  constexpr int WST = KBS * CHUNK;
  constexpr int XSTRIDE = KBS * 128 + 16;
  constexpr int STAGE = (NWN * WST + CH * XSTRIDE + 127) / 128 * 128;
  constexpr int NT = (CH + 7) / 8;
  constexpr int NACC = 2 * NT * 4;
  constexpr int RED_BYTES = NWK > 1 ? 2 * NWN * (NWK - 1) * NACC * 32 * 4 : 0;
  constexpr int SMEM = 384 + RED_BYTES + NST * STAGE;
  auto kern = moe_fused_kernel<NWN, NWK, KBS, NST, CH, NA>;
  static int grid = 0;
  if (grid == 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    int per_sm = 0, sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NW + 1) * 32, SMEM);
    grid = sms * (per_sm > 0 ? per_sm : 1);
    if (getenv("MOE_DEBUG"))
      fprintf(stderr, "fused<%d,%d,%d,%d,%d,%d> smem %d blocks/SM %d\n", NWN, NWK, KBS, NST, CH, NA, SMEM, per_sm);
  }
  kern<<<grid, (NW + 1) * 32, SMEM, stream>>>(p);
}

// Routing: group this GPU's (token, expert) pairs by expert into slots; split experts into
// virtual experts of at most ch tokens, ordered by size (largest first).
// With logits, the routing (one warp per token) runs first and writes ids / tw.
__global__ void __launch_bounds__(256) moe_prep_kernel(
    int* ids, float* tw, int n_pairs, const int* __restrict__ local_start, int lc,
    int ch, int max_ve,
    int* meta, int* ve_expert, int* ve_slot0, int* ve_cnt, int* ve_tok, int* tok_slot, float* route_w,
    float* ss, int* done1, const __nv_bfloat16* x, const float* __restrict__ logits, int ld, int lo_off,
    const float* __restrict__ bias) {
  constexpr int MAXV = 2048;
  if (logits) {
    for (int t = threadIdx.x >> 5; t < n_pairs / 8; t += 8)
      moe::route_token(logits, ld, lo_off, bias, 0.1767766952966369f, t, ids, tw);
    __syncthreads();
  }
  // pull the hidden states into L2 now; every gemm1 block reads them right after
  if (n_pairs <= 256)
    for (int t = threadIdx.x; t < n_pairs / 8; t += 256)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(x + (long long)t * KDIM), "r"(KDIM * 2) : "memory");
  __shared__ int cnt[256], fill[256], off[256], voff[256], wsum[2][8];
  __shared__ int bcnt[65], boff[65];
  __shared__ short vmap[MAXV];   // expert-major chunk index -> virtual expert index (by size, descending)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ls = local_start[0];
  cnt[tid] = 0; fill[tid] = 0;
  if (tid < 65) bcnt[tid] = 0;
  if (tid < 2) meta[1 + tid] = 0;
  for (int i = tid; i < max_ve; i += 256) done1[i] = 0;
  __syncthreads();
  for (int i = tid; i < n_pairs; i += 256) {
    const int e = (ids[i] - ls) & 255;
    if (e >= 0 && e < lc) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  // block exclusive scans of cnt and ceil(cnt / ch)
  const int c = tid < lc ? cnt[tid] : 0;
  const int v = (c + ch - 1) / ch;
  int ic = c, iv = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, ic, o), b = __shfl_up_sync(0xffffffffu, iv, o);
    if (lane >= o) { ic += a; iv += b; }
  }
  if (lane == 31) { wsum[0][warp] = ic; wsum[1][warp] = iv; }
  __syncthreads();
  int bc = 0, bv = 0;
  for (int w = 0; w < warp; ++w) { bc += wsum[0][w]; bv += wsum[1][w]; }
  off[tid] = bc + ic - c;
  voff[tid] = bv + iv - v;
  if (tid == 255) meta[0] = bv + iv;
  // chunk sizes histogram (sizes 1..min(ch, 64))
  for (int j = 0; j < v; ++j) atomicAdd(&bcnt[min(ch, c - j * ch)], 1);
  __syncthreads();
  if (tid == 0) {
    int run = 0;
    for (int m = 64; m >= 0; --m) { boff[m] = run; run += bcnt[m]; bcnt[m] = 0; }
  }
  __syncthreads();
  if (tid < lc) {
    for (int j = 0; j < v; ++j) {
      const int mc = min(ch, c - j * ch);
      const int ve = boff[mc] + atomicAdd(&bcnt[mc], 1);
      vmap[voff[tid] + j] = (short)ve;
      ve_expert[ve] = tid;
      ve_slot0[ve] = off[tid] + j * ch;
      ve_cnt[ve] = mc;
    }
  }
  __syncthreads();
  for (int i = tid; i < n_pairs; i += 256) {
    const int e = (ids[i] - ls) & 255;
    if (e >= 0 && e < lc) {
      const int pos = atomicAdd(&fill[e], 1);
      const int slot = off[e] + pos;
      ve_tok[vmap[voff[e] + pos / ch] * ch + pos % ch] = i >> 3;
      route_w[slot] = tw[i];
      tok_slot[i] = slot;
      ss[slot] = 0.f;
    } else {
      tok_slot[i] = -1;
    }
  }
}

// out[t] = sum_k w * rmsnorm(y * nw)
__global__ void __launch_bounds__(512) moe_finalize_kernel(
    const int* __restrict__ tok_slot, const float* __restrict__ route_w, const float* __restrict__ ss,
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ nw, __nv_bfloat16* __restrict__ out, float eps) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int t = blockIdx.x;
  const int n0 = threadIdx.x * 8;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  const float4 w0 = *reinterpret_cast<const float4*>(nw + n0);
  const float4 w1 = *reinterpret_cast<const float4*>(nw + n0 + 4);
  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    const int slot = tok_slot[t * 8 + k];
    if (slot < 0) continue;
    const float sc = route_w[slot] * rsqrtf(ss[slot] * (1.f / KDIM) + eps);
    const uint4 raw = *reinterpret_cast<const uint4*>(y + (long long)slot * KDIM + n0);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      acc[2 * i] += sc * f.x * wv[2 * i];
      acc[2 * i + 1] += sc * f.y * wv[2 * i + 1];
    }
  }
  uint4 o;
  __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) oh[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  *reinterpret_cast<uint4*>(out + (long long)t * KDIM + n0) = o;
}

}  // namespace mw

void mw_prep(torch::Tensor ids, torch::Tensor tw, torch::Tensor ls, int64_t lc, int64_t ch, int64_t max_ve,
              torch::Tensor meta, torch::Tensor ve_expert, torch::Tensor ve_slot0, torch::Tensor ve_cnt,
              torch::Tensor ve_tok, torch::Tensor tok_slot, torch::Tensor route_w, torch::Tensor ss,
              torch::Tensor done1, torch::Tensor x, torch::Tensor logits, torch::Tensor bias) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  mw::moe_prep_kernel<<<1, 256, 0, stream>>>(ids.data_ptr<int>(), tw.data_ptr<float>(), (int)ids.numel(), ls.data_ptr<int>(),
                                         (int)lc, (int)ch, (int)max_ve, meta.data_ptr<int>(),
                                         ve_expert.data_ptr<int>(), ve_slot0.data_ptr<int>(), ve_cnt.data_ptr<int>(),
                                         ve_tok.data_ptr<int>(), tok_slot.data_ptr<int>(), route_w.data_ptr<float>(),
                                         ss.data_ptr<float>(), done1.data_ptr<int>(),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                         logits.numel() ? logits.data_ptr<float>() : nullptr,
                                         logits.numel() ? (int)logits.size(1) : 0,
                                         logits.numel() && logits.size(1) == 512 ? 256 : 0,
                                         bias.data_ptr<float>());
}

void mw_fused(int64_t variant, torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2,
               torch::Tensor x, torch::Tensor inter, torch::Tensor y, torch::Tensor nw, torch::Tensor ss,
               torch::Tensor meta, torch::Tensor done1, torch::Tensor ve_expert, torch::Tensor ve_slot0,
               torch::Tensor ve_cnt, torch::Tensor ve_tok) {
  mw::FusedParams p;
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.nw = nw.data_ptr<float>();
  p.ss = ss.data_ptr<float>();
  p.meta = meta.data_ptr<int>();
  p.counter = meta.data_ptr<int>() + 1;
  p.done1 = done1.data_ptr<int>();
  p.ve_expert = ve_expert.data_ptr<int>();
  p.ve_slot0 = ve_slot0.data_ptr<int>();
  p.ve_cnt = ve_cnt.data_ptr<int>();
  p.ve_tok = ve_tok.data_ptr<int>();
  auto stream = c10::cuda::getCurrentCUDAStream();
  switch (variant) {
    // <NWN, NWK, KBS, NST, CH, NA>
    case 100: mw::launch_fused<1, 4, 8, 4, 1, 1>(p, stream); break;
    case 102: mw::launch_fused<1, 8, 16, 4, 1, 1>(p, stream); break;
    case 101: mw::launch_fused<1, 4, 8, 4, 1, 4>(p, stream); break;
    case 110: mw::launch_fused<1, 4, 8, 4, 8, 1>(p, stream); break;
    case 111: mw::launch_fused<1, 4, 8, 4, 8, 4>(p, stream); break;
    case 120: mw::launch_fused<8, 1, 4, 3, 32, 1>(p, stream); break;
    case 130: mw::launch_fused<4, 1, 4, 2, 64, 1>(p, stream); break;
    case 123: mw::launch_fused<4, 1, 4, 3, 32, 1>(p, stream); break;
#ifdef MOE_EXPERIMENTS
    case 103: mw::launch_fused<1, 8, 8, 8, 1, 1>(p, stream); break;
    case 104: mw::launch_fused<1, 16, 16, 6, 1, 1>(p, stream); break;
    case 105: mw::launch_fused<2, 4, 8, 4, 1, 1>(p, stream); break;
    case 106: mw::launch_fused<1, 4, 8, 8, 1, 1>(p, stream); break;
    case 107: mw::launch_fused<1, 8, 16, 8, 1, 1>(p, stream); break;
    case 108: mw::launch_fused<1, 2, 8, 4, 1, 1>(p, stream); break;
    case 109: mw::launch_fused<1, 4, 4, 8, 1, 1>(p, stream); break;
    case 112: mw::launch_fused<2, 4, 8, 4, 8, 1>(p, stream); break;
    case 113: mw::launch_fused<1, 8, 16, 4, 8, 1>(p, stream); break;
    case 114: mw::launch_fused<1, 4, 16, 3, 8, 1>(p, stream); break;
    case 115: mw::launch_fused<1, 4, 16, 3, 8, 4>(p, stream); break;
    case 116: mw::launch_fused<2, 2, 8, 4, 8, 1>(p, stream); break;
    case 117: mw::launch_fused<4, 1, 4, 4, 8, 1>(p, stream); break;
    case 118: mw::launch_fused<4, 1, 4, 4, 8, 4>(p, stream); break;
    case 121: mw::launch_fused<8, 2, 4, 3, 32, 1>(p, stream); break;
    case 122: mw::launch_fused<4, 2, 8, 2, 32, 1>(p, stream); break;
    case 124: mw::launch_fused<8, 1, 8, 2, 32, 1>(p, stream); break;
    case 131: mw::launch_fused<4, 2, 4, 2, 64, 1>(p, stream); break;
    case 132: mw::launch_fused<8, 1, 4, 2, 64, 1>(p, stream); break;
    case 133: mw::launch_fused<2, 2, 4, 3, 64, 1>(p, stream); break;
    case 134: mw::launch_fused<4, 1, 8, 2, 64, 1>(p, stream); break;
    case 125: mw::launch_fused<4, 2, 4, 3, 32, 1>(p, stream); break;
    case 126: mw::launch_fused<2, 2, 8, 3, 16, 1>(p, stream); break;
    case 127: mw::launch_fused<4, 1, 4, 4, 16, 1>(p, stream); break;
#endif
    default: TORCH_CHECK(false, "bad variant");
  }
}

void mw_finalize(torch::Tensor tok_slot, torch::Tensor route_w, torch::Tensor ss, torch::Tensor y, torch::Tensor nw,
                  torch::Tensor out, double eps) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int m = (int)out.size(0);
  mw::moe_finalize_kernel<<<m, 512, 0, stream>>>(tok_slot.data_ptr<int>(), route_w.data_ptr<float>(), ss.data_ptr<float>(),
                                             reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), nw.data_ptr<float>(),
                                             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
}

// ---- fused persistent MoE v14 (shared from muse_moe_w4a16: routing inside the kernel) ----
namespace mw14 {

constexpr int KDIM = 4096;                 // H = I = 4096 (K of both GEMMs)
constexpr int NKB = KDIM / 64;             // 64-wide K blocks per row
constexpr int CHUNK = 1152;                // bytes per (unit, K block): 2 tiles x (512 B codes) + 2 x 64 B scales
constexpr long long UNIT_BYTES = (long long)NKB * CHUNK;
constexpr int UNITS1 = 2 * KDIM / 32;      // gemm1 units per expert
constexpr int UNITS2 = KDIM / 32;          // gemm2 units per expert

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t addr = smem_u32(bar);
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  } while (!ok);
}
DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy) : "memory");
}
DEVI void tma_load_a(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
DEVI void tma_load_elect(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile(
      "{\n .reg .pred p;\n elect.sync _|p, 0xffffffff;\n"
      " @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n}\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
template <int CHUNK_ = CHUNK>
DEVI void tma_load_4_elect(uint32_t st, const uint8_t* wb_ks, uint32_t bar, uint64_t policy) {
  asm volatile(
      "{\n .reg .pred p;\n elect.sync _|p, 0xffffffff;\n"
      " @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %4, [%2], %3;\n"
      " @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0+%4], [%1+%5], %4, [%2], %3;\n"
      " @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0+%6], [%1+%7], %4, [%2], %3;\n"
      " @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0+%8], [%1+%9], %4, [%2], %3;\n}\n"
      :: "r"(st), "l"(wb_ks), "r"(bar), "l"(policy), "n"(4 * CHUNK_), "n"(16 * CHUNK_), "n"(8 * CHUNK_), "n"(32 * CHUNK_),
         "n"(12 * CHUNK_), "n"(48 * CHUNK_) : "memory");
}
DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEVI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
DEVI void sts32_if(bool pred, uint32_t a, int v) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %0, 0;\n @p st.shared.b32 [%1], %2;\n}\n"
               :: "r"((uint32_t)pred), "r"(a), "r"(v) : "memory");
}
DEVI void mbar_wait_a(uint32_t addr, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  } while (!ok);
}
DEVI void mbar_arrive_a(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}
DEVI void mbar_arrive_expect_tx_a(uint32_t addr, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
}
DEVI void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI void red_relaxed_add(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI void red_add_f32(float* p, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
DEVI int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
DEVI void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(p)), "r"(v) : "memory");
}
DEVI void red_release_cta_add(int* p, int v) {
  asm volatile("red.release.cta.shared::cta.add.u32 [%0], %1;" :: "r"(smem_u32(p)), "r"(v) : "memory");
}
DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// Routing helper for one chunk of 32 pairs (lane = pair, e = its local expert or 255): six ballots give
// every lane both the lanes holding its own expert (mine) and the lanes holding expert `lane` (of_lane).
DEVI void expert_lanes(int e, unsigned& mine, unsigned& of_lane, int lane) {
  unsigned bal[5];
  const unsigned loc = __ballot_sync(0xffffffffu, e != 255);
#pragma unroll
  for (int b = 0; b < 5; ++b) bal[b] = __ballot_sync(0xffffffffu, (e >> b) & 1);
  unsigned m = loc, l = loc;
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    m &= ((e >> b) & 1) ? bal[b] : ~bal[b];
    l &= ((lane >> b) & 1) ? bal[b] : ~bal[b];
  }
  mine = e != 255 ? m : 0u;
  of_lane = l;
}
#ifdef MOE_TIMING
DEVI long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#endif
constexpr int bits_for(int x) { return x <= 0 ? 0 : 1 + bits_for(x >> 1); }
DEVI void bar_sync(int id, int count) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory"); }

// E2M1 -> bf16x2 holding e2m1 * 2^-126 (sign, exponent into the two exponent LSBs, mantissa MSB).
// A 32-bit word holds 8 codes: three outputs by plain shifts, one ("leftover", M E0 E1 S at bits
// 14 10 11 13) by one multiply: after >> 8 the bits sit at 6 2 3 5, and u * 1057 = u + (u << 5) +
// (u << 10) (disjoint copies, no carries) puts them at 6 7 8 15. A full-rate IMAD instead of the
// quarter-rate multiply-high.
DEVI uint32_t ext0(uint32_t w) { return w & 0x81C081C0u; }
DEVI uint32_t ext3(uint32_t w) { return (w << 3) & 0x81C081C0u; }
DEVI uint32_t ext6(uint32_t w) { return (w << 6) & 0x81C081C0u; }
DEVI uint32_t extL(uint32_t w) { return (((w >> 8) & 0x006C006Cu) * 1057u) & 0x81C081C0u; }
// Scale byte b (unsigned E5M3, exponent offset 224) -> bf16x2 {S, S} with S = sf * 2^119.
DEVI uint32_t scale2(uint32_t sw, uint32_t sel) {
  return prmt(sw, 0u, sel) * 16u + 0x70007000u;
}
DEVI uint32_t lds16(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
DEVI uint32_t lds8(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u8 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
template <bool SCALE6>
DEVI uint32_t lds_sc(uint32_t a) {
  if constexpr (SCALE6) {
    const uint32_t lane = threadIdx.x & 31u;
    return prmt(lds16(a), lds8(a + 64u - lane), 0x7410u);
  } else {
    return lds32(a);
  }
}
template <bool SCALE6>
DEVI uint32_t scale_j(uint32_t w, int j, uint32_t skc) {
  if constexpr (SCALE6) return ((w >> (6 * j)) & 63u) * 0x00100010u + skc;
  else return scale2(w, 0x4040u + 0x0101u * j);
}

struct FusedParams {
  const uint8_t* w1;          // packed gemm1 weights [E][UNITS1][NKB][CHUNK]
  const uint8_t* w2;          // packed gemm2 weights [E][UNITS2][NKB][CHUNK]
  const float* gs1;           // [E] global scale * 128
  const float* gs2;
  const __nv_bfloat16* x;     // [M, K]
  __nv_bfloat16* xp;          // native B activations per virtual expert
  const int* ids;             // [M * 8] global expert ids
  const float* tw;            // [M * 8] routing weights
  __nv_bfloat16* inter;       // [slots, I]
  __nv_bfloat16* y;           // [slots, H]
  const float* nw;            // 1 + post_norm_w [H]
  float* ss;                  // sum of squares of y * nw per slot (zeroed by gemm1)
  int* tok_slot;              // [M * 8] slot of each (token, k) pair, -1 if not local (block 0 writes it)
  int* ws;                    // workspace, all zero between calls: [0] work queue position, [1] entries
                              // this call used (block 0 writes it), [2 + ve * S + g] gemm1 counters
  const int* ls_p;
  const float* rstat;
  const __nv_bfloat16* x_in;
  const float* pre_w;
  int rblk;
  uint32_t skc;
  int n_pairs, lc, M;
  float* ks_part;             // K-split partial sums [pairs][NW][NACC/4][32] float4 (see ksplit)
  int ks_thr;                 // K-split when the call has fewer (ve, unit group) items than this (0: never)
};

// One 64-wide K block of one unit (2 tiles of 16 rows) against NTA token tiles of 8: dequantize all
// four MMA steps of both tiles, then issue the MMAs. acc is [NA][2][NT][4]; with NA = 4 every MMA
// step accumulates into its own copy, which breaks the chain of dependent MMAs.
template <int NT, int NTA, int NA, bool SCALE6 = false>
DEVI void mma_unit_kb(float* acc, uint32_t wq, uint32_t ws, const uint32_t (&bx)[NTA][4][2], uint32_t skc = 0) {
  const uint32_t sw = lds_sc<SCALE6>(ws);
  uint32_t a[2][4][4];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const uint4 q = lds128(wq + t * 512);
    const uint32_t s_lo = scale_j<SCALE6>(sw, 2 * t, skc);
    const uint32_t s_hi = scale_j<SCALE6>(sw, 2 * t + 1, skc);
    a[t][0][0] = hmul2(ext0(q.x), s_lo); a[t][0][1] = hmul2(ext0(q.z), s_hi);
    a[t][0][2] = hmul2(ext3(q.x), s_lo); a[t][0][3] = hmul2(ext3(q.z), s_hi);
    a[t][1][0] = hmul2(ext6(q.x), s_lo); a[t][1][1] = hmul2(ext6(q.z), s_hi);
    a[t][1][2] = hmul2(extL(q.x), s_lo); a[t][1][3] = hmul2(extL(q.z), s_hi);
    a[t][2][0] = hmul2(ext0(q.y), s_lo); a[t][2][1] = hmul2(ext0(q.w), s_hi);
    a[t][2][2] = hmul2(ext3(q.y), s_lo); a[t][2][3] = hmul2(ext3(q.w), s_hi);
    a[t][3][0] = hmul2(ext6(q.y), s_lo); a[t][3][1] = hmul2(ext6(q.w), s_hi);
    a[t][3][2] = hmul2(extL(q.y), s_lo); a[t][3][3] = hmul2(extL(q.w), s_hi);
  }
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int n = 0; n < NTA; ++n)
        mma_bf16(acc + (((NA > 1 ? s % NA : 0) * 2 + t) * NT + n) * 4, a[t][s], bx[n][s][0], bx[n][s][1]);
}

// One stage for a consumer warp: its KPW K blocks of the stage. wq / ws: shared addresses of the
// lane's codes / scales in the warp's first K block, xa: the lane's activation fragment (token row
// gid of the first token tile) in that K block.
template <int NT, int NTA, int NA, int KPW, int XSTRIDE, int CHUNK_ = CHUNK, bool SCALE6 = false>
DEVI void run_stage(float* acc, uint32_t wq, uint32_t ws, uint32_t xa, uint32_t skc = 0) {
#pragma unroll
  for (int kk = 0; kk < KPW; ++kk) {
    uint32_t bx[NTA][4][2];
#pragma unroll
    for (int n = 0; n < NTA; ++n) {
      const uint4 v0 = lds128(xa + n * 8 * XSTRIDE + kk * 128), v1 = lds128(xa + n * 8 * XSTRIDE + kk * 128 + 16);
      bx[n][0][0] = v0.x; bx[n][0][1] = v0.y; bx[n][1][0] = v0.z; bx[n][1][1] = v0.w;
      bx[n][2][0] = v1.x; bx[n][2][1] = v1.y; bx[n][3][0] = v1.z; bx[n][3][1] = v1.w;
    }
    mma_unit_kb<NT, NTA, NA, SCALE6>(acc, wq + kk * CHUNK_, ws + kk * CHUNK_, bx, skc);
  }
}

template <int N> DEVI void wg_mma(float* d, const uint32_t* a, uint64_t desc);

template <> DEVI void wg_mma<16>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; "
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <> DEVI void wg_mma<24>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; "
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <> DEVI void wg_mma<32>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; "
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}


// Element offset in a fixed-CH native WGMMA B tile. K is permuted exactly
// as the packed weight fragments; storage is [k64,k16,k8half,token,8].
template <int CH> DEVI int native_b_offset(int k, int tok, int rows=CH) {
  const int seg = (k >> 6) * 8 + ((k >> 2) & 3) * 2 + ((k >> 1) & 1);
  return (seg * rows + tok) * 8 + ((k >> 4) & 3) * 2 + (k & 1);
}
template <int NT, int NTA, int KPW, int CH, int XOFF>
DEVI void run_stage_native(float* acc, uint32_t wq, uint32_t ws, uint32_t stage) {
  const uint32_t u_stage = __shfl_sync(0xffffffffu, stage, 0);
  const uint64_t desc_base = uint64_t((u_stage + XOFF) >> 4) | (uint64_t(CH) << 16) | (uint64_t(8) << 32);
  uint32_t sw = lds32(ws);
  uint4 q[2] = {lds128(wq), lds128(wq + 512)};
#pragma unroll
  for (int kk = 0; kk < KPW; ++kk) {
    uint32_t a[2][4][4];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const uint32_t s_lo = scale2(sw, 0x4040u + 0x0101u * (2 * t));
      const uint32_t s_hi = scale2(sw, 0x4040u + 0x0101u * (2 * t + 1));
      a[t][0][0] = hmul2(ext0(q[t].x), s_lo); a[t][0][1] = hmul2(ext0(q[t].z), s_hi);
      a[t][0][2] = hmul2(ext3(q[t].x), s_lo); a[t][0][3] = hmul2(ext3(q[t].z), s_hi);
      a[t][1][0] = hmul2(ext6(q[t].x), s_lo); a[t][1][1] = hmul2(ext6(q[t].z), s_hi);
      a[t][1][2] = hmul2(extL(q[t].x), s_lo); a[t][1][3] = hmul2(extL(q[t].z), s_hi);
      a[t][2][0] = hmul2(ext0(q[t].y), s_lo); a[t][2][1] = hmul2(ext0(q[t].w), s_hi);
      a[t][2][2] = hmul2(ext3(q[t].y), s_lo); a[t][2][3] = hmul2(ext3(q[t].w), s_hi);
      a[t][3][0] = hmul2(ext6(q[t].y), s_lo); a[t][3][1] = hmul2(ext6(q[t].w), s_hi);
      a[t][3][2] = hmul2(extL(q[t].y), s_lo); a[t][3][3] = hmul2(extL(q[t].w), s_hi);
    }

    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const uint64_t desc = desc_base + (kk * 8 + k16 * 2) * CH;
#pragma unroll
      for (int t = 0; t < 2; ++t) wg_mma<NTA * 8>(acc + t * NT * 4, a[t][k16], desc);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    if constexpr (KPW > 1) {
      if (kk + 1 < KPW) {
        sw = lds32(ws + (kk + 1) * CHUNK);
        q[0] = lds128(wq + (kk + 1) * CHUNK);
        q[1] = lds128(wq + (kk + 1) * CHUNK + 512);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16)
#pragma unroll
        for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(a[t][k16][r]));
  }
}

// Shared memory layout of moe_fused_kernel. The routing scratch (per-warp counts) aliases the stage
// ring, which is not in use yet while the routing runs.
template <int NWN, int NWK, int KBS, int NST, int CH, int RC>
struct FusedLayout {
  static constexpr bool SCALE6 = RC <= 256;
  static constexpr int CHUNK_ = SCALE6 ? 1120 : 1152;
  static constexpr long long UNIT_BYTES_ = (long long)NKB * CHUNK_;
  static constexpr int NW = NWN * NWK;
  static constexpr int WST = KBS * CHUNK_;
  static constexpr int XSTRIDE = KBS * 128 + 16;
  static constexpr int XOFF = NWN * WST;
  static constexpr int SKB_ = NWN * KBS;
  static constexpr int XSTRIDE_S_ = SKB_ * 128 + 16;
  static constexpr int XBYTES = (NWN == 4 && NWK == 1 && CH >= 8 && 8 * XSTRIDE_S_ > CH * XSTRIDE) ? 8 * XSTRIDE_S_ : CH * XSTRIDE;
  static constexpr int STAGE = (XOFF + XBYTES + 127) / 128 * 128;
  static constexpr int NT = (CH + 7) / 8;
  static constexpr int NACC = 2 * NT * 4;
  static constexpr int MAXVE = (32 + RC / CH + 1 + 3) & ~3;
  static constexpr int IMETA = (2 * NST * 8 + 15) / 16 * 16;          // [NST][2] int4
  static constexpr int RQ = 16;                                         // release ring entries
  static constexpr int ROUTE = IMETA + NST * 32;                        // misc, ve table, tokens, release ring
  static constexpr bool HAS_R = RC <= 512;
  static constexpr int RSC = (ROUTE + 16 + 4 * MAXVE + 2 * RC + 4 * RQ + 15) / 16 * 16;
  static constexpr int R_BYTES = RC / 2 < 256 ? RC / 2 : 256;
  static constexpr int RED = RSC + (HAS_R ? R_BYTES : 0);  // [2][NWN * (NWK - 1)][NACC][32]
  // 4-consumer configs: gemm2 items of ves with at most MS tokens are split into 1-unit items whose
  // stages hold SKB K blocks of that unit (same weight addressing; warp w takes K blocks [w*KBS, ...)),
  // reduced over the 4 warps through RSPL bytes (aliases the token table when that is big enough:
  // the producer no longer reads it once it hands out gemm2 items)
  static constexpr bool SPL = NWN == 4 && NWK == 1;
  static constexpr int SKB = NWN * KBS;
  static constexpr int XSTRIDE_S = SKB * 128 + 16;
  static constexpr int MS = (XBYTES / XSTRIDE_S) < 8 ? (XBYTES / XSTRIDE_S) : 8;
  static constexpr int RSPL = (NWN - 1) * 8 * 32 * 4;
  static constexpr bool RSPL_ALIAS = 2 * RC >= RSPL;
  static constexpr int RED_BYTES = NWK > 1 ? 2 * NWN * (NWK - 1) * NACC * 32 * 4 : (SPL && !RSPL_ALIAS ? RSPL : 0);
  // blocks per SM the shared memory allows at best; given to ptxas so it does not trade registers
  // (spills, recomputed addresses in the hot loop) for an occupancy the shared memory rules out
  static constexpr int STAGES = (RED + RED_BYTES + 127) / 128 * 128;   // TMA destinations, 128-byte aligned
  static constexpr int SMEM = STAGES + NST * STAGE;
  static constexpr int MINB = (233472 / (SMEM + 1024)) < 1 ? 1 : (233472 / (SMEM + 1024));
  // K-split configs (few registers) get a releaser warp; with 4 consumer warps it would cost the
  // third block per SM (5 warps on one scheduler need <= 96 registers per thread)
  static constexpr bool REL = NWK > 1;
  static constexpr int NWARPS = NW + 1 + (REL ? 1 : 0);   // consumers, producer, releaser
  static constexpr int RPER = (RC / 4 + NWARPS * 32 - 1) / (NWARPS * 32);   // id int4 per routing thread
  static_assert(4 * (32 + NWARPS * 32 + NWARPS * RPER * 128) <= NST * STAGE, "routing scratch fits in the stage ring");
};


// Persistent fused grouped GEMM. One block = NWN x NWK consumer warps + 1 producer warp.
// Routing first: every block derives the same tables in shared memory from the expert ids (local
// pairs grouped by expert in pair order into "slots"; experts split into virtual experts (ve) of at
// most CH tokens, largest first). Work items then come from one queue: gemm1 items (ve, NWN units),
// then gemm2 items; a gemm2 item waits until gemm1 has finished every unit of its ve. A stage holds
// KBS K blocks of the item's NWN units plus the tokens' activation rows for those K blocks (bulk
// TMA into an NST-deep ring). Consumer warp (wn, wk) owns unit wn and K blocks [wk * KPW, ...) of
// every stage; the NWK partial sums are reduced through shared memory at the end of an item.
// The last block to finish resets the workspace to zero for the next call.
template <int NWN, int NWK, int KBS, int NST, int CH, int NA, int RC>
__global__ void __launch_bounds__(FusedLayout<NWN, NWK, KBS, NST, CH, RC>::NWARPS * 32, FusedLayout<NWN, NWK, KBS, NST, CH, RC>::MINB)
moe_fused_kernel(FusedParams p) {
  using L = FusedLayout<NWN, NWK, KBS, NST, CH, RC>;
  constexpr bool SCALE6 = L::SCALE6;
  constexpr int CHUNK = L::CHUNK_;
  constexpr long long UNIT_BYTES = L::UNIT_BYTES_;
  constexpr int CLAIM_AHEAD = (CH == 1) ? 2 : 4;
  constexpr int NW = NWN * NWK;
  constexpr int NWARPS = L::NWARPS;
  constexpr bool REL = L::REL;
  constexpr bool NATIVE = RC >= 1024 && NWN == 4 && NWK == 1 && CH == 32;
  constexpr int RQ = L::RQ;
  constexpr int WST = L::WST;                      // bytes per unit per stage
  constexpr int XSTRIDE = L::XSTRIDE;              // padded activation row in smem
  constexpr int XOFF = L::XOFF;
  constexpr int STAGE = L::STAGE;
  constexpr int S = NKB / KBS;                     // stages per item
  constexpr int KPW = KBS / NWK;
  constexpr int NT = L::NT;
  constexpr int NACC = L::NACC;
  constexpr int RPL = (CH + 31) / 32;              // activation rows per producer lane
  constexpr int IPV1 = UNITS1 / NWN, IPV2 = UNITS2 / NWN;
  constexpr int MAXVE = L::MAXVE;
  constexpr bool SPL = L::SPL;
  constexpr int SKB = L::SKB, XSTRIDE_S = L::XSTRIDE_S, MS = L::MS;
  constexpr int SS = NKB / SKB;                    // stages per split item
  static_assert(!SPL || (MS >= 1 && NKB % SKB == 0 && MS * XSTRIDE_S <= L::XBYTES), "split items");
  static_assert(KBS % NWK == 0 && NST <= 8, "config");
  static_assert(NA == 1 || NT == 1, "split accumulators only with one token tile");

  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem);
  uint64_t* empty = full + NST;
  int4* imeta = reinterpret_cast<int4*>(smem + L::IMETA);
  float* red = reinterpret_cast<float*>(smem + L::RED);
  uint8_t* stages = smem + L::STAGES;
  int* r_off = reinterpret_cast<int*>(stages);                  // scratch: [32] first slot of each expert
  int* r_wb = r_off + 32;                                       // scratch: [NWARPS][32] per-warp counts / bases
  int* r_list = r_wb + NWARPS * 32;                             // scratch: [NWARPS][RPER * 128] local pairs
  int* r_misc = reinterpret_cast<int*>(smem + L::ROUTE);        // [0] number of ve
  int* r_ve = r_misc + 4;                                       // [MAXVE] expert | m << 8 | slot0 << 16
  short* tok_by_slot = reinterpret_cast<short*>(r_ve + MAXVE);  // [RC] token of each slot
  int* rq = reinterpret_cast<int*>(tok_by_slot + RC);           // [RQ] release ring: ve | round << 16
  int* rq_tail = r_misc + 1;                                    // entries claimed by consumers
  int* rq_head = r_misc + 2;                                    // entries published by the releaser
  int* n_exit = r_misc + 3;                                     // consumer warps finished
  float* s_r = reinterpret_cast<float*>(smem + L::RSC);

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gid = lane >> 2, c4 = lane & 3;
  const int p_ls = __ldg(p.ls_p);
  if (threadIdx.x == 0) {
    for (int s = 0; s < NST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NW); }
    if constexpr (CH == 1 && !REL) {
      r_misc[3] = 0;
    } else {
      r_misc[1] = r_misc[2] = r_misc[3] = 0;
      for (int i = 0; i < RQ; ++i) rq[i] = 0;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }

  // ---- routing (all warps) ----
#ifndef MOE_NO_ROUTE
  if constexpr (CH == 1) {
    if (warp == 0) {
      const int ep = lane < p.n_pairs ? p.ids[lane] - p_ls : 255;
      const bool loc = (unsigned)ep < (unsigned)p.lc;
      const unsigned mask = __ballot_sync(0xffffffffu, loc);
      const int slot = __popc(mask & ((1u << lane) - 1u));
      if (loc) r_ve[slot] = ep;
      if (blockIdx.x == 0 && lane < p.n_pairs) p.tok_slot[lane] = loc ? slot : -1;
      if (lane == 0) {
        const int n = __popc(mask);
        r_misc[0] = n | (n << 16);
      }
    }
    __syncthreads();
  } else {
    // Every thread keeps 4 * PER pairs in registers (all loads in flight at once: the ids come from
    // DRAM after a cold start); for each (j, k) a warp's 32 lanes hold one group of 32 pairs.
    constexpr int PER = L::RPER;
    constexpr bool SIMPLE = RC <= NWARPS * 32;
    const int n4 = p.n_pairs >> 2;
    int4 v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int q = threadIdx.x + j * NWARPS * 32;
      if constexpr (!SIMPLE)
        if (q < n4) v[j] = reinterpret_cast<const int4*>(p.ids)[q];
    }
    const unsigned lt = (1u << lane) - 1u;
    int cnt = 0;
    // PER == 1: rank every pair group straight from the registers (few groups per warp).
    // PER > 1: each warp first compacts its local pairs into a list in shared memory
    // (pair | e << 13), so the ranking below only costs per local pair.
    uint32_t rk[2] = {0u, 0u};                                  // PER == 1: ranks, 16 bits each
    int* wl = r_list + warp * (PER * 128);
    int nloc = 0;
    int single_e = 255, single_rank = 0;
    if constexpr (SIMPLE) {
      const int ep = threadIdx.x < p.n_pairs ? p.ids[threadIdx.x] - p_ls : 255;
      single_e = (unsigned)ep < (unsigned)p.lc ? ep : 255;
      unsigned mine, of_lane;
      expert_lanes(single_e, mine, of_lane, lane);
      single_rank = __popc(mine & lt);
      cnt = __popc(of_lane);
    } else if constexpr (PER == 1) {
      if (warp * 32 < n4) {
        const int q = threadIdx.x;
        const int e4[4] = {v[0].x - p_ls, v[0].y - p_ls, v[0].z - p_ls, v[0].w - p_ls};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int e = q < n4 && (unsigned)e4[k] < (unsigned)p.lc ? e4[k] : 255;
          unsigned mine, of_lane;
          expert_lanes(e, mine, of_lane, lane);
          const uint32_t r = (uint32_t)(__shfl_sync(0xffffffffu, cnt, e & 31) + __popc(mine & lt));
          rk[k >> 1] |= r << (16 * (k & 1));
          cnt += __popc(of_lane);
        }
      }
    } else {
      if (blockIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
          const int q = threadIdx.x + j * NWARPS * 32;
          if (q < n4) reinterpret_cast<int4*>(p.tok_slot)[q] = make_int4(-1, -1, -1, -1);
        }
      }
      const uint32_t wl_smem = smem_u32(wl);
#pragma unroll
      for (int j = 0; j < PER; ++j) {
        const int q = threadIdx.x + j * NWARPS * 32;
        if (j * NWARPS * 32 + warp * 32 < n4) {
          const int e4[4] = {v[j].x - p_ls, v[j].y - p_ls, v[j].z - p_ls, v[j].w - p_ls};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const bool loc = q < n4 && (unsigned)e4[k] < (unsigned)p.lc;
            const unsigned lm = __ballot_sync(0xffffffffu, loc);
            sts32_if(loc, wl_smem + (uint32_t)(nloc + __popc(lm & lt)) * 4u, (4 * q + k) | (e4[k] << 13));
            nloc += __popc(lm);
          }
        }
      }
      __syncwarp();
      // pass 1: each local pair's rank among the warp's pairs of its expert; lane l counts expert l
      for (int g = 0; g < nloc; g += 32) {
        const int idx = g + lane;
        const int ent = idx < nloc ? wl[idx] : 0;
        const int e = idx < nloc ? (ent >> 13) & 31 : 255;
        unsigned mine, of_lane;
        expert_lanes(e, mine, of_lane, lane);
        const int r = __shfl_sync(0xffffffffu, cnt, e & 31) + __popc(mine & lt);
        if (idx < nloc) wl[idx] = ent | (r << 18);
        cnt += __popc(of_lane);
      }
    }
    r_wb[warp * 32 + lane] = cnt;
    __syncthreads();
    if (warp == 0) {
      int run = 0;
#pragma unroll
      for (int w = 0; w < NWARPS; ++w) {
        const int c = r_wb[w * 32 + lane];
        r_wb[w * 32 + lane] = run;
        run += c;
      }
      int inc = run;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t2 = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t2;
      }
      const int off = inc - run;
      r_off[lane] = off;
      // virtual experts: full chunks of CH first (expert order), then the partial chunks by size
      const int F = (int)((unsigned)run / CH), rr = (int)((unsigned)run % CH);
      if constexpr (RC >= 2048 && CH == 32) {
        constexpr int IMIN = RC > 2048 ? MS : 24;
        const bool attach = F > 0 && rr > IMIN;
        const int nA = F + (attach ? 1 : 0);
        int ainc = nA;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int t2 = __shfl_up_sync(0xffffffffu, ainc, o);
          if (lane >= o) ainc += t2;
        }
        const int nAll = __shfl_sync(0xffffffffu, ainc, 31);
        const int tag = (nA > 1 ? 0x80 : 0) | lane;
#pragma unroll 1
        for (int j = 0; j < nA; ++j)
          r_ve[ainc - nA + j] = tag | ((j < F ? CH : rr) << 8) | ((off + j * CH) << 16);
        const bool inB = rr > 0 && !attach;
        const int key = inB ? rr : 0;
        unsigned gt = 0u, eq = 0xffffffffu;
#pragma unroll
        for (int b = bits_for(CH - 1) - 1; b >= 0; --b) {
          const unsigned bb = __ballot_sync(0xffffffffu, (key >> b) & 1);
          if ((key >> b) & 1) eq &= bb;
          else { gt |= eq & bb; eq &= ~bb; }
        }
        const int pos = __popc(gt) + __popc(eq & lt);
        if (inB) r_ve[nAll + pos] = lane | (rr << 8) | ((off + F * CH) << 16);
        const unsigned partial = __ballot_sync(0xffffffffu, inB);
        const unsigned bigp = __ballot_sync(0xffffffffu, inB && rr > MS);
        if (lane == 0) r_misc[0] = (nAll + __popc(partial)) | ((nAll + __popc(bigp)) << 16);
      } else {
        int finc = F;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int t2 = __shfl_up_sync(0xffffffffu, finc, o);
          if (lane >= o) finc += t2;
        }
        const int nF = __shfl_sync(0xffffffffu, finc, 31);
        for (int j = 0; j < F; ++j) r_ve[finc - F + j] = lane | (CH << 8) | ((off + j * CH) << 16);
        unsigned gt = 0u, eq = 0xffffffffu;
#pragma unroll
        for (int b = bits_for(CH - 1) - 1; b >= 0; --b) {
          const unsigned bb = __ballot_sync(0xffffffffu, (rr >> b) & 1);
          if ((rr >> b) & 1) eq &= bb;
          else { gt |= eq & bb; eq &= ~bb; }
        }
        const int pos = __popc(gt) + __popc(eq & lt);
        if (rr > 0) r_ve[nF + pos] = lane | (rr << 8) | ((off + F * CH) << 16);
        const unsigned partial = __ballot_sync(0xffffffffu, rr > 0);
        const unsigned bigp = __ballot_sync(0xffffffffu, rr > MS);
        if (lane == 0) r_misc[0] = (nF + __popc(partial)) | ((nF + __popc(bigp)) << 16);
      }
    }
    __syncthreads();
    // pass 2: slots
    const int base = r_off[lane] + r_wb[warp * 32 + lane];
    if constexpr (SIMPLE) {
      const int b = __shfl_sync(0xffffffffu, base, single_e & 31);
      const int slot = single_e != 255 ? b + single_rank : -1;
      if (slot >= 0) tok_by_slot[slot] = (short)(threadIdx.x >> 3);
      if (blockIdx.x == 0 && threadIdx.x < p.n_pairs) p.tok_slot[threadIdx.x] = slot;
    } else if constexpr (PER == 1) {
      if (warp * 32 < n4) {
        const int q = threadIdx.x;
        const int e4[4] = {v[0].x - p_ls, v[0].y - p_ls, v[0].z - p_ls, v[0].w - p_ls};
        int sl[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const bool loc = q < n4 && (unsigned)e4[k] < (unsigned)p.lc;
          const int b = __shfl_sync(0xffffffffu, base, e4[k] & 31);
          sl[k] = loc ? b + (int)((rk[k >> 1] >> (16 * (k & 1))) & 0xffffu) : -1;
          if (loc) tok_by_slot[sl[k]] = (short)(q >> 1);
        }
        if (blockIdx.x == 0 && q < n4) reinterpret_cast<int4*>(p.tok_slot)[q] = make_int4(sl[0], sl[1], sl[2], sl[3]);
      }
    } else {
      for (int g = 0; g < nloc; g += 32) {
        const int idx = g + lane;
        const int ent = idx < nloc ? wl[idx] : 0;
        const int b = __shfl_sync(0xffffffffu, base, (ent >> 13) & 31);
        if (idx < nloc) {
          const int pair = ent & 0x1fff, slot = b + (ent >> 18);
          tok_by_slot[slot] = (short)(pair >> 3);
          if (blockIdx.x == 0) p.tok_slot[pair] = slot;
        }
      }
    }
    __syncthreads();
  }
#else
  if (blockIdx.x == 0)
    for (int i = threadIdx.x; i < p.n_pairs; i += blockDim.x) p.tok_slot[i] = -1;
  __syncthreads();
#endif
  asm volatile("griddepcontrol.wait;" : "+l"(p.x), "+l"(p.rstat), "+l"(p.x_in) :: "memory");
  if constexpr (RC >= 512) {
    if (p.pre_w) {
      float* s_red = reinterpret_cast<float*>(stages);
      if (warp < 4) {
        const int tid = threadIdx.x;
        for (int t = (int)blockIdx.x; t < p.M; t += (int)gridDim.x) {
          const __nv_bfloat16* row_in = p.x_in + (long long)t * KDIM;
          __nv_bfloat16* row_out = const_cast<__nv_bfloat16*>(p.x) + (long long)t * KDIM;
          uint4 v[4];
          float ss = 0.f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            v[k] = *reinterpret_cast<const uint4*>(row_in + (tid + 128 * k) * 8);
            const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 f = __bfloat1622float2(h[j]);
              ss += f.x * f.x + f.y * f.y;
            }
          }
#pragma unroll
          for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
          if (lane == 0) s_red[warp] = ss;
          bar_sync(2, 128);
          const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
          const float rs = rsqrtf(tot * (1.f / KDIM) + 1e-5f);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int u = (tid + 128 * k) * 8;
            const float4 w0 = *reinterpret_cast<const float4*>(p.pre_w + u);
            const float4 w1 = *reinterpret_cast<const float4*>(p.pre_w + u + 4);
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
            uint4 o;
            uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 f = __bfloat1622float2(h[j]);
              const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * rs * wv[2 * j], f.y * rs * wv[2 * j + 1]);
              ow[j] = *reinterpret_cast<const uint32_t*>(&b);
            }
            *reinterpret_cast<uint4*>(row_out + u) = o;
          }
          bar_sync(2, 128);
          if (tid == 0) {
            asm volatile("fence.proxy.async.global;" ::: "memory");
            red_release_add(&p.ws[1], 1);
          }
        }
      }
      if (threadIdx.x == 0) {
        while (ld_acquire(&p.ws[1]) < p.M) __nanosleep(16);
      }
      __syncthreads();
    }
  }
  if (threadIdx.x == 0) {
    if constexpr (CH == 1) {
      if (blockIdx.x == 0) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.x), "r"(KDIM * 2) : "memory");
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.tw), "r"(32u) : "memory");
      }
    } else {
      for (int r = blockIdx.x; r < p.M; r += gridDim.x) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.x + (long long)r * KDIM), "r"(KDIM * 2) : "memory");
        if constexpr (RC < 1024)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.tw + r * 8), "r"(32u) : "memory");
      }
    }
  }
#ifdef MOE_EMPTY_QUEUE
  const int n_ve = 0;
#else
  const int n_ve = r_misc[0] & 0xffff;
#endif
#ifdef MOE_NO_SPLIT_ITEMS
  const int n_big = n_ve;
#else
  const int n_big = SPL ? min(r_misc[0] >> 16, n_ve) : n_ve;   // ves [n_big, n_ve) have <= MS tokens
#endif
  // done1[ve * S + g]: finished gemm1 units among units [g * UPG, (g + 1) * UPG) of ve, which produce the
  // inter columns that stage g of the ve's gemm2 items reads
  int* done1 = p.ws + 4;
  constexpr int UPG = UNITS1 / S;
  // K-split (non-native 4-warp variants): with fewer queue items than p.ks_thr, every (ve, unit group) item runs as
  // two half-K items (usually on two CTAs); the first finisher parks its fp32 partial sums in p.ks_part, the second
  // adds them and runs the epilogue. Halves the serial gemm1 -> gemm2 item chain when few experts are routed.
  constexpr bool KS_OK = !NATIVE && NWN == 4 && NWK == 1 && CH >= 8;
  const int ks_pairs = n_ve * IPV1 + n_big * IPV2;
  const bool ksplit = KS_OK && p.ks_thr > 0 && ks_pairs < p.ks_thr;   // small-ve gemm2 items are short already
  int* ks_cnt = done1 + n_ve * S;   // per pair: +1 per finisher, +2 when the first one's partial is published
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    p.ws[-4] = 1 + (n_ve * S + (ksplit ? ks_pairs : 0) + 3) / 4;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
  }

  if constexpr (NATIVE) {
    uint32_t* s_pack = reinterpret_cast<uint32_t*>(stages);
    for (int s_idx = (int)blockIdx.x; s_idx < n_big * S; s_idx += (int)gridDim.x) {
      const int ve = (int)((unsigned)s_idx / S), ks = (int)((unsigned)s_idx % S);
      const int v = r_ve[ve], m = (v >> 8) & 0xff, slot0 = v >> 16;
      if (m > 8) {
        if (warp < NW) {
          const int c4_p = (lane >> 1) & 3;
          const int seg_base = ((lane >> 3) << 3) | ((lane & 1) << 2);
          const int swz_mask = ((lane >> 3) << 1) | (lane & 1);
          uint32_t* sp_base = s_pack + seg_base * 128 + c4_p;
          const __nv_bfloat16* x_col = p.x + ks * 256 + lane * 8;
          const int u_end = (m > 16) ? 2 : 1;
          const int w_tok = (m > 16) ? (warp * 8) : (warp * 4);
#pragma unroll 1
          for (int u = 0; u < u_end; ++u) {
            uint4 v4[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int tok = w_tok + u * 4 + k;
              v4[k] = make_uint4(0, 0, 0, 0);
              if (tok < m) {
                const int t = tok_by_slot[slot0 + tok];
                v4[k] = *reinterpret_cast<const uint4*>(x_col + (long long)t * KDIM);
              }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int tok = w_tok + u * 4 + k;
              uint32_t* sp = sp_base + (tok ^ swz_mask) * 4;
              sp[0] = v4[k].x;
              sp[128] = v4[k].y;
              sp[256] = v4[k].z;
              sp[384] = v4[k].w;
            }
          }
          bar_sync(2, NW * 32);
          if (m > 24) {
            uint4* dst4 = reinterpret_cast<uint4*>(p.xp + (long long)ve * (CH * KDIM) + ks * (KBS * CH * 64)) + warp * 8 * 32 + lane;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint4* sp4 = reinterpret_cast<const uint4*>(s_pack) + (warp * 8 + 4 * h) * 32 + (lane ^ (warp * 2 + h));
#pragma unroll
              for (int j = 0; j < 4; ++j)
                dst4[(4 * h + j) * 32] = sp4[j * 32];
            }
          } else if (m > 16) {
            if (lane < 24) {
              uint4* dst4 = reinterpret_cast<uint4*>(p.xp + (long long)ve * (CH * KDIM) + ks * (KBS * 24 * 64)) + warp * 8 * 24 + lane;
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const uint4* sp4 = reinterpret_cast<const uint4*>(s_pack) + (warp * 8 + 4 * h) * 32 + (lane ^ (warp * 2 + h));
#pragma unroll
                for (int j = 0; j < 4; ++j)
                  dst4[(4 * h + j) * 24] = sp4[j * 32];
              }
            }
          } else {
            uint4* dst4 = reinterpret_cast<uint4*>(p.xp + (long long)ve * (CH * KDIM) + ks * (KBS * 16 * 64)) + warp * 8 * 16 + lane;
            const int sub_s = lane >> 4, tok = lane & 15;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int s = warp * 8 + j * 2 + sub_s;
              dst4[j * 32] = reinterpret_cast<const uint4*>(s_pack)[s * 32 + (tok ^ (s >> 2))];
            }
          }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          asm volatile("fence.proxy.async.global;" ::: "memory");
          red_release_add(done1 + s_idx, 1);
        }
      }
    }
  }

  if (warp == NW) {
    // producer warp
    const uint64_t pol_w = policy_evict_first();
    const uint64_t pol_x = policy_evict_last();
    const int n1 = n_ve * IPV1, n2a = n_big * IPV2;
    const int ntot = (ksplit ? 2 : 1) * (n1 + n2a) + (n_ve - n_big) * UNITS2;
    const uint32_t sm_full = smem_u32(full), sm_empty = smem_u32(empty), sm_stages = smem_u32(stages);
    struct PM { int ph, ve, ug, e, m, slot0, md, keep, kh; int tok[RPL]; };
    auto load_meta = [&](int item) {
      PM mt;
      mt.ph = 0; mt.ve = 0; mt.ug = 0; mt.e = 0; mt.m = -1; mt.slot0 = 0; mt.md = 0; mt.keep = 0; mt.kh = -1;
#pragma unroll
      for (int j = 0; j < RPL; ++j) mt.tok[j] = 0;
      if (item < ntot) {
        int it;
        if (ksplit) {   // the two K halves of an item are adjacent in the queue
          if (item < 2 * n1) { mt.ph = 0; it = item >> 1; mt.kh = item & 1; }
          else if (item < 2 * (n1 + n2a)) { mt.ph = 1; it = (item - 2 * n1) >> 1; mt.kh = (item - 2 * n1) & 1; }
          else { mt.ph = 1; it = item - 2 * n1 - n2a; }
        } else {
          mt.ph = item >= n1 ? 1 : 0;
          it = mt.ph ? item - n1 : item;
        }
        int v;
        if (SPL && it >= n2a && mt.ph) {
          // split gemm2 item: one unit
          const unsigned sit = (unsigned)(it - n2a);
          mt.md = 1;
          mt.ve = n_big + (int)(sit / UNITS2);
          mt.ug = (int)(sit % UNITS2);
          v = r_ve[mt.ve];
        } else {
          const unsigned uit = (unsigned)it;
          const int ve_raw = (int)(mt.ph ? (uit / IPV2) : (uit / IPV1));
          const int ug_raw = (int)(mt.ph ? (uit % IPV2) : (uit % IPV1));
          mt.ve = ve_raw;
          mt.ug = ug_raw;
          v = r_ve[ve_raw];
          if constexpr (NATIVE && RC >= 2048) {
            if (v & 0x80) {
              const int e_raw = v & 0xff;
              const int ipv = mt.ph ? IPV2 : IPV1;
              int ve0 = ve_raw, ve1 = ve_raw + 1;
              while (ve0 > 0 && (r_ve[ve0 - 1] & 0xff) == e_raw) --ve0;
              while (ve1 < n_big && (r_ve[ve1] & 0xff) == e_raw) ++ve1;
              const unsigned nA = (unsigned)(ve1 - ve0);
              const unsigned local_it = (unsigned)((ve_raw - ve0) * ipv + ug_raw);
              mt.ug = (int)(local_it / nA);
              const int rem = (int)(local_it % nA);
              mt.ve = ve0 + rem;
              mt.keep = rem + 1 < (int)nA;
              v = r_ve[mt.ve];
            }
          }
        }
        mt.e = (CH == 1) ? v : (v & ((NATIVE && RC >= 2048) ? 0x1f : 0xff));
        mt.m = (CH == 1) ? 1 : ((v >> 8) & 0xff);
        mt.slot0 = (CH == 1) ? mt.ve : (v >> 16);
        if constexpr (CH > 1) {
          if (!(NATIVE && mt.m > 8)) {
#pragma unroll
            for (int j = 0; j < RPL; ++j) {
              const int r = lane + 32 * j;
              if (!mt.ph) mt.tok[j] = tok_by_slot[mt.slot0 + (r < mt.m ? r : 0)];
            }
          }
        }
      }
      return mt;
    };
    // the first item of every block is blockIdx.x; later ones are claimed one item ahead, so the
    // producer never waits on a claim
    int it = blockIdx.x;
    int pend = 0;
    if (NWK == 1 && CH == 16 && RC == 512 && lane == 0) pend = atomicAdd(p.ws, 1);
    int slot = 0;
    uint32_t soff = 0, rp = 0;
    bool primed = false;
    unsigned g2_ready = 0u;   // gemm2 item: stages whose gemm1 counters were complete at its start
    while (true) {
      const PM cur = load_meta(it);
      if (cur.m < 0) {
        if constexpr (RC >= 1024) {
          if (lane == 0) {
            const int b = blockIdx.x;
            const int rem = p.n_pairs * 4 - b * 128;
            if (rem > 0) {
              const uint32_t bytes = (uint32_t)(rem < 128 ? rem : 128);
              asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)p.tok_slot + b * 128), "r"(bytes) : "memory");
              asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)p.tw + b * 128), "r"(bytes) : "memory");
            }

          }
        }
        if (primed) mbar_wait_a(sm_empty + slot * 8, rp ^ 1);
        if (lane == 0) {
          imeta[2 * slot] = make_int4(0, -1, 0, 0);
          mbar_arrive_a(sm_full + slot * 8);
          asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        break;
      }
      const uint8_t* e_base = cur.ph ? p.w2 + (long long)cur.e * (UNITS2 * UNIT_BYTES)
                                     : p.w1 + (long long)cur.e * (UNITS1 * UNIT_BYTES);
      const uint8_t* wb = (NWN == 4 && !(SPL && cur.md))
          ? e_base + (long long)cur.ug * (4 * UNIT_BYTES)
          : e_base + (long long)(cur.ug >> 2) * (4 * UNIT_BYTES) + (long long)(cur.ug & 3) * (4 * CHUNK);
      const int akb = cur.md ? SKB : KBS;                            // K blocks per stage
      const int xstr = cur.md ? XSTRIDE_S : XSTRIDE;
      const int nst = cur.md ? SS : (cur.kh >= 0 ? S / 2 : S);
      const int kb0s = cur.kh > 0 ? S / 2 : 0;                       // first stage of a K half
      const __nv_bfloat16* xb[RPL];
#pragma unroll
      const int b_ch = (cur.m + 7) & ~7;
      for (int j = 0; j < RPL; ++j)
        xb[j] = (NATIVE && cur.m > 8)
            ? ((cur.ph ? p.inter : p.xp) + (long long)cur.ve * (CH * KDIM))
            : (cur.ph ? p.inter + (long long)((NATIVE ? cur.ve * CH : cur.slot0) + (CH == 1 ? 0 : lane + 32 * j)) * KDIM
                      : (CH == 1 ? p.x : p.x + (long long)cur.tok[j] * KDIM));
      const uint32_t tx_bytes = (uint32_t)(NWN * WST + ((CH == 1) ? 1 : ((NATIVE && cur.m > 8) ? b_ch : cur.m)) * akb * 128);
      for (int ks = 0; ks < nst; ++ks) {
        if (primed) mbar_wait_a(sm_empty + slot * 8, rp ^ 1);
        const uint32_t st = sm_stages + soff;
        if (ks == 0 && lane == 0) {
          if constexpr (CH == 1) {
            imeta[2 * slot] = make_int4(cur.e, cur.ph, cur.ve, cur.ug);
          } else {
            imeta[2 * slot] = make_int4(cur.e, cur.m, cur.slot0, cur.ug);
            imeta[2 * slot + 1] = make_int4(cur.kh + 1, cur.ph, cur.ve, cur.md);
          }
        }
        if (lane == 0) {
#ifdef MOE_SKIP_LOADS
          mbar_arrive_a(sm_full + slot * 8);
#else
          mbar_arrive_expect_tx_a(sm_full + slot * 8, tx_bytes);
#endif
        }
#ifndef MOE_SKIP_LOADS
        if constexpr (NWN == 4) {
          if (!cur.md) {
            if (lane == 0) tma_load_a(st, wb + (long long)(kb0s + ks) * (4 * WST), 4 * WST, sm_full + slot * 8, (NATIVE && cur.keep) ? pol_x : pol_w);
          } else {
            tma_load_4_elect<CHUNK>(st, wb + (long long)ks * UNIT_BYTES, sm_full + slot * 8, pol_w);
          }
        } else {
          tma_load_4_elect<CHUNK>(st, wb + (long long)ks * UNIT_BYTES, sm_full + slot * 8, pol_w);
        }
        if (cur.ph || (NATIVE && cur.m > 8)) {
          const int g0 = cur.md ? ks * NWN : kb0s + ks, gn = cur.md ? NWN : 1;   // counter groups of this stage
          const int thr = cur.ph ? ((NATIVE && cur.m > 8) ? (UPG + 1) : UPG) : 1;
          bool g_wait = false;
#ifndef MOE_NO_DEP
#ifdef MOE_TIMING
          const long long tw0 = gtime();
#endif
          const unsigned need = ((1u << gn) - 1u) << g0;
          if (ks == 0) g2_ready = 0u;
          g_wait = (g2_ready & need) != need;
          if (g_wait) {
            for (;;) {
              g2_ready |= __ballot_sync(0xffffffffu, lane < S && !(g2_ready & (1u << lane)) && ld_acquire(done1 + cur.ve * S + lane) >= thr);
              if ((g2_ready & need) == need) break;
              __nanosleep(32);
            }
          }
#ifdef MOE_TIMING
          if (lane == 0) { tim[2] += gtime() - tw0; tim[3] += 1; }
#endif
#endif
          if (g_wait) asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        if (NATIVE && cur.m > 8) {
          if (lane == 0)
            tma_load_a(st + XOFF, xb[0] + ks * (KBS * b_ch * 64), KBS * b_ch * 128, sm_full + slot * 8, pol_x);
        } else if constexpr (CH == 1) {
          if (lane == 0)
            tma_load_a(st + XOFF, xb[0] + ks * (KBS * 64), KBS * 128, sm_full + slot * 8, pol_x);
        } else {
#pragma unroll
          for (int j = 0; j < RPL; ++j) {
            const int r = lane + 32 * j;
            if (r < cur.m)
              tma_load_a(st + XOFF + r * xstr, xb[j] + (kb0s + ks) * akb * 64, akb * 128, sm_full + slot * 8, pol_x);
          }
        }
#endif
        if (!(NWK == 1 && CH == 16 && RC == 512) && ks == (nst > CLAIM_AHEAD ? nst - CLAIM_AHEAD : 0) && lane == 0) pend = atomicAdd(p.ws, 1);
        if (++slot == NST) { slot = 0; soff = 0; rp ^= 1; primed = true; } else soff += STAGE;
      }
      it = (int)gridDim.x + __shfl_sync(0xffffffffu, pend, 0);
      if (NWK == 1 && CH == 16 && RC == 512 && lane == 0) pend = atomicAdd(p.ws, 1);
    }
  } else if (REL && warp == NW + 1) {
    // releaser: publishes finished gemm1 unit groups (done1[ve] += 1) for the gemm2 producers. A
    // gpu-scope release waits ~2 us under full HBM load until earlier stores are acknowledged, so it
    // happens here, once per batch (fence + relaxed adds), instead of stalling a consumer warp. The
    // consumers' stores are covered through their cta-scope release of the ring entry (cumulativity).
    if (lane == 0) {
      unsigned h = 0;
      for (;;) {
        const bool fin = ld_acquire_cta(n_exit) == NW;
        const int e0 = ld_acquire_cta(rq + (h & (RQ - 1)));
        if (((unsigned)e0 >> 16) == (h / RQ) + 1u) {
          ++h;
          const int e1 = ld_acquire_cta(rq + (h & (RQ - 1)));
          red_release_add(done1 + (e0 & 0xffff), 1);
          if (((unsigned)e1 >> 16) == (h / RQ) + 1u) {
            red_relaxed_add(done1 + (e1 & 0xffff), 1);
            ++h;
          }
          st_release_cta(rq_head, (int)h);
        } else if (fin) {
          break;
        } else {
          __nanosleep(64);
        }
      }
    }
  } else {
    // consumer warps
    const int wn = warp % NWN, wk = warp / NWN;
    float acc[NA][2][NT][4];
#pragma unroll
    for (int a = 0; a < NA; ++a)
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[a][t][n][i] = 0.f;

    const uint32_t sm_full = smem_u32(full), sm_empty = smem_u32(empty), sm_stages = smem_u32(stages);
    const uint32_t wq0 = sm_stages + wn * WST + (wk * KPW) * CHUNK + lane * 16;
    const uint32_t ws0 = sm_stages + wn * WST + (wk * KPW) * CHUNK + 1024 + lane * (SCALE6 ? 2 : 4);
    const int xrow = CH >= 8 ? gid : (gid < CH ? gid : 0);
    const uint32_t xa0 = sm_stages + XOFF + xrow * XSTRIDE + (wk * KPW) * 128 + c4 * 32;
    int slot = 0;
    uint32_t soff = 0, phase = 0;
    int item_parity = 0, rq_i = 0, rq_h = 0;
    float nwv[2][2];   // gemm2: 1 + post_norm_w of this lane's 4 output rows, loaded at the item's start
    float gsv = 0.f;   // the item's global scale, loaded at its start
    if constexpr (L::HAS_R) {
      if (p.rstat) {
        if constexpr (CH == 1) {
          if (warp == 0) {
            const float2 v = __ldg(reinterpret_cast<const float2*>(p.rstat) + lane);
            float a = v.x + v.y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) s_r[0] = rsqrtf(a * (1.f / KDIM) + 1e-5f);
          }
        } else {
          for (int t0 = warp * 8; t0 < p.M; t0 += NW * 8) {
            const int t = t0 + (lane >> 2);
            float a = 0.f;
            if (t < p.M) {
#pragma unroll 4
              for (int b = c4; b < KDIM / 64; b += 4) a += __ldg(p.rstat + b * p.M + t);
            }
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            if (t < p.M && c4 == 0) s_r[t] = rsqrtf(a * (1.f / KDIM) + 1e-5f);
          }
        }
        bar_sync(1, NW * 32);
      }
    }
    for (;;) {
      mbar_wait_a(sm_full + ((CH == 32) ? 0u : (uint32_t)(slot * 8)), (CH == 32) ? 0u : phase);
#ifdef MOE_TIMING
      if (warp == 0 && lane == 0 && tim[4] == 0) tim[4] = gtime();
#endif
      const int4 im = imeta[(CH == 32) ? 0 : (2 * slot)];
      const int4 im2 = (CH == 1) ? im : imeta[(CH == 32) ? 1 : (2 * slot + 1)];
      const int e = im.x, slot0 = im.z, ug = im.w;
      const int gph = im2.y, ve = im2.z, md = SPL ? im2.w : 0;
      const int ksp = KS_OK ? im2.x : 0;   // 0: whole K, 1 / 2: first / second K half
      if (im.y < 0) {
#ifdef MOE_TIMING
        if (warp == 0 && lane == 0) tim[5] = gtime();
#endif
        __syncwarp();
        if (lane == 0) red_release_cta_add(n_exit, 1);
        break;
      }
      const int m = (CH == 1) ? 1 : im.y;
      const bool epi_w = wk == 0 && !(SPL && md && wn > 0);
      if (epi_w) gsv = __ldg((gph ? p.gs2 : p.gs1) + e);
      if (gph == 1 && epi_w) {
        const int r0 = (md ? ug : ug * NWN + wn) * 32 + gid;
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
          for (int h = 0; h < 2; ++h) nwv[t][h] = __ldg(p.nw + r0 + t * 16 + h * 8);
      }
      float* accp = &acc[0][0][0][0];
      // The item's stages, specialized per token-tile count: one switch per item, so nothing merges
      // inside the stage loop (per-stage merges cost register moves of the untouched accumulators).
      // Split items (m <= MS <= 8) run the one-tile code, which does not use the row stride; only
      // their activation address differs (rows XSTRIDE_S apart, warp wn's K blocks of the stage).
      const int nst = md ? SS : (ksp ? S / 2 : S);
      const int nta = (SPL && md) ? 1 : (m + 7) >> 3;
      const uint32_t xb0 = (SPL && md) ? sm_stages + XOFF + (gid < MS ? gid : 0) * XSTRIDE_S + (wn * KBS) * 128 + c4 * 32 : xa0;
      auto item_stages = [&](auto ntac) {
        constexpr int NTA_ = decltype(ntac)::value;
        const int nst_ = (NATIVE && NTA_ > 1) ? S : nst;
        const uint32_t xbase = (NATIVE && NTA_ > 1) ? xa0 : xb0;
        if constexpr (NATIVE && NTA_ >= 2) {
          constexpr int B_CH = NTA_ * 8;
          uint32_t sw = lds32(ws0);
          uint4 q[2] = {lds128(wq0), lds128(wq0 + 512)};
          for (int ks = 0; ks < S; ++ks) {
            const uint32_t s = (uint32_t)(ks & 1), so = s * STAGE;
            const uint32_t u_stage = __shfl_sync(0xffffffffu, sm_stages + so, 0);
            const uint64_t desc_base = uint64_t((u_stage + XOFF) >> 4) | (uint64_t(B_CH) << 16) | (uint64_t(8) << 32);
#pragma unroll
            for (int kk = 0; kk < KPW; ++kk) {
              uint32_t a[2][4][4];
#pragma unroll
              for (int t = 0; t < 2; ++t) {
                const uint32_t s_lo = scale2(sw, 0x4040u + 0x0101u * (2 * t));
                const uint32_t s_hi = scale2(sw, 0x4040u + 0x0101u * (2 * t + 1));
                a[t][0][0] = hmul2(ext0(q[t].x), s_lo); a[t][0][1] = hmul2(ext0(q[t].z), s_hi);
                a[t][0][2] = hmul2(ext3(q[t].x), s_lo); a[t][0][3] = hmul2(ext3(q[t].z), s_hi);
                a[t][1][0] = hmul2(ext6(q[t].x), s_lo); a[t][1][1] = hmul2(ext6(q[t].z), s_hi);
                a[t][1][2] = hmul2(extL(q[t].x), s_lo); a[t][1][3] = hmul2(extL(q[t].z), s_hi);
                a[t][2][0] = hmul2(ext0(q[t].y), s_lo); a[t][2][1] = hmul2(ext0(q[t].w), s_hi);
                a[t][2][2] = hmul2(ext3(q[t].y), s_lo); a[t][2][3] = hmul2(ext3(q[t].w), s_hi);
                a[t][3][0] = hmul2(ext6(q[t].y), s_lo); a[t][3][1] = hmul2(ext6(q[t].w), s_hi);
                a[t][3][2] = hmul2(extL(q[t].y), s_lo); a[t][3][3] = hmul2(extL(q[t].w), s_hi);
              }
              asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
              for (int k16 = 0; k16 < 4; ++k16) {
                const uint64_t desc = desc_base + (kk * 8 + k16 * 2) * B_CH;
#pragma unroll
                for (int t = 0; t < 2; ++t) wg_mma<NTA_ * 8>(accp + t * NT * 4, a[t][k16], desc);
              }
              asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
              if (kk + 1 < KPW) {
                sw = lds32(ws0 + so + (kk + 1) * CHUNK);
                q[0] = lds128(wq0 + so + (kk + 1) * CHUNK);
                q[1] = lds128(wq0 + so + (kk + 1) * CHUNK + 512);
              } else if (ks + 1 < S) {
                const uint32_t s_nx = s ^ 1u, so_nx = s_nx * STAGE, ph_nx = (uint32_t)(((ks + 1) >> 1) & 1);
                mbar_wait_a(sm_full + s_nx * 8, ph_nx);
                sw = lds32(ws0 + so_nx);
                q[0] = lds128(wq0 + so_nx);
                q[1] = lds128(wq0 + so_nx + 512);
              }
              asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
              for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int k16 = 0; k16 < 4; ++k16)
#pragma unroll
                  for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(a[t][k16][r]));
            }
            __syncwarp();
#ifndef MOE_SKIP_EPI
            const bool hold_epi = !gph && (ks + 1 == S);
#else
            const bool hold_epi = false;
#endif
            if (lane == 0 && !hold_epi) mbar_arrive_a(sm_empty + s * 8);
          }
        } else if constexpr (CH == 32) {
          for (int ks = 0; ks < nst_; ++ks) {
            const uint32_t s = (uint32_t)(ks & 1), so = s * STAGE, ph = (uint32_t)((ks >> 1) & 1);
            if (ks > 0) mbar_wait_a(sm_full + s * 8, ph);
#ifndef MOE_SKIP_COMPUTE
            run_stage<NT, NTA_, NA, KPW, XSTRIDE, CHUNK, SCALE6>(accp, wq0 + so, ws0 + so, xbase + so, p.skc);
#endif
            __syncwarp();
            if (lane == 0) mbar_arrive_a(sm_empty + s * 8);
          }
        } else {
          for (int ks = 0; ks < nst_; ++ks) {
            if (ks > 0) mbar_wait_a(sm_full + slot * 8, phase);
#ifndef MOE_SKIP_COMPUTE
            run_stage<NT, NTA_, NA, KPW, XSTRIDE, CHUNK, SCALE6>(accp, wq0 + soff, ws0 + soff, xbase + soff, p.skc);
#endif
            __syncwarp();
            if (lane == 0) mbar_arrive_a(sm_empty + slot * 8);
            if (++slot == NST) { slot = 0; soff = 0; phase ^= 1; } else soff += STAGE;
          }
        }
      };
      using I1 = std::integral_constant<int, 1>;
      using I2 = std::integral_constant<int, NT >= 2 ? 2 : 1>;
      using I3 = std::integral_constant<int, NT >= 3 ? 3 : 1>;
      using I4 = std::integral_constant<int, NT >= 4 ? 4 : 1>;
      using I5 = std::integral_constant<int, NT >= 5 ? 5 : 1>;
      using I6 = std::integral_constant<int, NT >= 6 ? 6 : 1>;
      using I7 = std::integral_constant<int, NT >= 7 ? 7 : 1>;
      using IN = std::integral_constant<int, NT>;
      if constexpr (NT >= 8) {
        switch (nta) {
          case 1: item_stages(I1{}); break;
          case 2: item_stages(I2{}); break;
          case 3: item_stages(I3{}); break;
          case 4: item_stages(I4{}); break;
          case 5: item_stages(I5{}); break;
          case 6: item_stages(I6{}); break;
          case 7: item_stages(I7{}); break;
          default: item_stages(IN{}); break;
        }
      } else if constexpr (NT >= 4) {
        switch (nta) {
          case 1: item_stages(I1{}); break;
          case 2: item_stages(I2{}); break;
          case 3: item_stages(I3{}); break;
          default: item_stages(IN{}); break;
        }
      } else if constexpr (NT >= 2) {
        if (nta <= 1) item_stages(I1{}); else item_stages(IN{});
      } else {
        item_stages(I1{});
      }

      {
        if (NA > 1) {
#pragma unroll
          for (int a = 1; a < NA; ++a)
#pragma unroll
            for (int i = 0; i < NACC; ++i) { accp[i] += accp[a * NACC + i]; accp[a * NACC + i] = 0.f; }
        }
        bool do_epi = true;
        if (SPL && md) {
          // split item: warps 1..3 hand their partial sums (first token tile only) to warp 0
          float4* red_s = reinterpret_cast<float4*>(L::RSPL_ALIAS ? reinterpret_cast<float*>(tok_by_slot) : red);
          if (wn > 0) {
            float4* r = red_s + (wn - 1) * 2 * 32 + lane;
#pragma unroll
            for (int t = 0; t < 2; ++t)
              r[t * 32] = *reinterpret_cast<const float4*>(&acc[0][t][0][0]);
          }
          bar_sync(1, NW * 32);
          do_epi = wn == 0;
          if (do_epi) {
#pragma unroll
            for (int w2 = 1; w2 < NWN; ++w2) {
              const float4* r2 = red_s + (w2 - 1) * 2 * 32 + lane;
#pragma unroll
              for (int t = 0; t < 2; ++t) {
                const float4 v = r2[t * 32];
                acc[0][t][0][0] += v.x; acc[0][t][0][1] += v.y;
                acc[0][t][0][2] += v.z; acc[0][t][0][3] += v.w;
              }
            }
          }
        } else if (NWK > 1) {
          const int buf = item_parity;
          item_parity ^= 1;
          constexpr int NR = NWN * (NWK - 1);
          if constexpr (NWK <= 4) {
            constexpr int NACC4 = NACC / 4;
            float4* red4 = reinterpret_cast<float4*>(red);
            if (wk > 0) {
              float4* r = red4 + ((buf * NR + wn * (NWK - 1) + wk - 1) * NACC4) * 32 + lane;
#pragma unroll
              for (int i = 0; i < NACC4; ++i) r[i * 32] = reinterpret_cast<const float4*>(accp)[i];
            }
            bar_sync(1 + wn, NWK * 32);
            do_epi = wk == 0;
            if (do_epi) {
#pragma unroll
              for (int w2 = 1; w2 < NWK; ++w2) {
                const float4* r2 = red4 + ((buf * NR + wn * (NWK - 1) + w2 - 1) * NACC4) * 32 + lane;
#pragma unroll
                for (int i = 0; i < NACC4; ++i) {
                  const float4 v = r2[i * 32];
                  accp[4 * i + 0] += v.x; accp[4 * i + 1] += v.y;
                  accp[4 * i + 2] += v.z; accp[4 * i + 3] += v.w;
                }
              }
            }
          } else if constexpr (CH == 1) {
            float4* red4 = reinterpret_cast<float4*>(red);
            if (wk > 0 && c4 == 0) {
              red4[(buf * NR + wn * (NWK - 1) + wk - 1) * 8 + gid] =
                  make_float4(acc[0][0][0][0], acc[0][0][0][2], acc[0][1][0][0], acc[0][1][0][2]);
            }
            bar_sync(1 + wn, NWK * 32);
            do_epi = wk == 0;
            if (do_epi && c4 == 0) {
              const float4* r2 = red4 + (buf * NR + wn * (NWK - 1)) * 8 + gid;
#pragma unroll
              for (int w2 = 0; w2 < NWK - 1; ++w2) {
                const float4 v = r2[w2 * 8];
                acc[0][0][0][0] += v.x; acc[0][0][0][2] += v.y;
                acc[0][1][0][0] += v.z; acc[0][1][0][2] += v.w;
              }
            }
          } else {
            if (wk > 0) {
              float* r = red + ((buf * NR + wn * (NWK - 1) + wk - 1) * NACC) * 32 + lane;
#pragma unroll
              for (int i = 0; i < NACC; ++i) r[i * 32] = accp[i];
            }
            bar_sync(1 + wn, NWK * 32);
            do_epi = wk == 0;
            if (do_epi) {
#pragma unroll
              for (int w2 = 1; w2 < NWK; ++w2) {
                const float* r2 = red + ((buf * NR + wn * (NWK - 1) + w2 - 1) * NACC) * 32 + lane;
#pragma unroll
                for (int i = 0; i < NACC; ++i) accp[i] += r2[i * 32];
              }
            }
          }
        }
        if (KS_OK && ksp) {
          // half-K item: the pair's first finisher parks its partial sums, the second adds them (CTA-uniform)
          __shared__ int s_ks;
          const int pair = gph ? n_ve * IPV1 + ve * IPV2 + ug : ve * IPV1 + ug;
          float4* part = reinterpret_cast<float4*>(p.ks_part) + ((size_t)pair * NW + warp) * (NACC / 4) * 32 + lane;
          bar_sync(5, NW * 32);
          if (threadIdx.x == 0) s_ks = atomicAdd(ks_cnt + pair, 1);
          bar_sync(5, NW * 32);
          if (s_ks == 0) {
#pragma unroll
            for (int i = 0; i < NACC / 4; ++i) part[i * 32] = reinterpret_cast<const float4*>(accp)[i];
            bar_sync(5, NW * 32);
            if (threadIdx.x == 0) { __threadfence(); atomicAdd(ks_cnt + pair, 2); }
            do_epi = false;
          } else {
            if (threadIdx.x == 0) {
              while (ld_acquire(ks_cnt + pair) < 3) __nanosleep(32);
            }
            bar_sync(5, NW * 32);
#pragma unroll
            for (int i = 0; i < NACC / 4; ++i) {
              const float4 v = __ldcg(part + i * 32);
              accp[4 * i + 0] += v.x; accp[4 * i + 1] += v.y;
              accp[4 * i + 2] += v.z; accp[4 * i + 3] += v.w;
            }
          }
        }
#ifdef MOE_SKIP_EPI
        if (do_epi && gph == 0) {
          __syncwarp();
          if (lane == 0) atomicAdd(done1 + ve * S + (ug * NWN + wn) / UPG, 1);
        }
        if (false) {
#else
        if (do_epi) {
#endif
          const int unit = md ? ug : ug * NWN + wn;
          if (gph == 0) {
                        const int epi_slot = (CH == 32) ? (NST - 1) : (slot == 0 ? NST-1 : slot-1);
            __nv_bfloat16* epi_tile = reinterpret_cast<__nv_bfloat16*>(stages + epi_slot * STAGE + wn * WST);
            const float gs = gsv;
            if (NATIVE && m > 8) {
              uint32_t* epi32 = reinterpret_cast<uint32_t*>(epi_tile);
              const int seg0 = ((gid >> 2) * 2 + ((gid >> 1) & 1));
              const int c0 = gid & 1;
              if (m > 24) {
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                  for (int h = 0; h < 2; ++h) {
                    const float gt0 = acc[0][0][n][2 * h] * gs, up0 = acc[0][1][n][2 * h] * gs;
                    const float gt1 = acc[0][0][n][2 * h + 1] * gs, up1 = acc[0][1][n][2 * h + 1] * gs;
                    const float v0 = gt0 / (1.f + __expf(-gt0)) * up0;
                    const float v1 = gt1 / (1.f + __expf(-gt1)) * up1;
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                    epi32[((seg0 + 4 * h) * (CH / 2) + n * 4 + c4) * 2 + c0] = *reinterpret_cast<const uint32_t*>(&b2);
                  }
              } else if (m > 16) {
#pragma unroll
                for (int n = 0; n < 3; ++n)
#pragma unroll
                  for (int h = 0; h < 2; ++h) {
                    const float gt0 = acc[0][0][n][2 * h] * gs, up0 = acc[0][1][n][2 * h] * gs;
                    const float gt1 = acc[0][0][n][2 * h + 1] * gs, up1 = acc[0][1][n][2 * h + 1] * gs;
                    const float v0 = gt0 / (1.f + __expf(-gt0)) * up0;
                    const float v1 = gt1 / (1.f + __expf(-gt1)) * up1;
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                    epi32[((seg0 + 4 * h) * 12 + n * 4 + c4) * 2 + c0] = *reinterpret_cast<const uint32_t*>(&b2);
                  }
              } else {
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                  for (int h = 0; h < 2; ++h) {
                    const float gt0 = acc[0][0][n][2 * h] * gs, up0 = acc[0][1][n][2 * h] * gs;
                    const float gt1 = acc[0][0][n][2 * h + 1] * gs, up1 = acc[0][1][n][2 * h + 1] * gs;
                    const float v0 = gt0 / (1.f + __expf(-gt0)) * up0;
                    const float v1 = gt1 / (1.f + __expf(-gt1)) * up1;
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                    epi32[((seg0 + 4 * h) * 8 + n * 4 + c4) * 2 + c0] = *reinterpret_cast<const uint32_t*>(&b2);
                  }
              }
            } else {
#pragma unroll
              for (int n = 0; n < NT; ++n) {
                if constexpr (CH >= 16) {
                  if (((RC <= 2048) ? (n > 0) : true) && n * 8 >= m) continue;
                }
                __nv_bfloat16 vals[4];
#pragma unroll
                for (int b = 0; b < (CH == 1 ? 1 : 2); ++b) {
                  const int tok = n * 8 + 2 * c4 + b;
                  const float s = (L::HAS_R && p.rstat) ? (gs * s_r[CH == 1 ? 0 : (tok < m ? tok_by_slot[slot0 + tok] : 0)]) : gs;
#pragma unroll
                  for (int h = 0; h < 2; ++h) {
                    const int i = 2 * h + b;
                    const float gt = acc[0][0][n][i] * s, up = acc[0][1][n][i] * s;
                    vals[i] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
                  }
                }
                if constexpr (CH >= 16 && RC <= 2048) {
                  const int tok0 = n * 8 + 2 * c4;
                  __nv_bfloat16* ibase = p.inter + (long long)(NATIVE ? (ve * CH + tok0) : (slot0 + tok0)) * KDIM + unit * 16 + gid;
                  if (tok0 < m) {
                    ibase[0] = vals[0];
                    ibase[8] = vals[2];
                  }
                  if (tok0 + 1 < m) {
                    ibase[KDIM] = vals[1];
                    ibase[KDIM + 8] = vals[3];
                  }
                } else {
#pragma unroll
                  for (int i = 0; i < (CH == 1 ? 3 : 4); i += (CH == 1 ? 2 : 1)) {
                    const int tok = n * 8 + 2 * c4 + (i & 1);
                    const int col = unit * 16 + gid + ((i >> 1) << 3);
                    if (tok < m) {
                      if constexpr (NATIVE) {
                        p.inter[(long long)ve * CH * KDIM + tok*KDIM+col] = vals[i];
                      } else {
                        p.inter[(long long)(slot0 + (CH == 1 ? 0 : tok)) * KDIM + col] = vals[i];
                      }
                    }
                  }
                }
              }
            }
            if constexpr (CH == 1) {
              if (unit == 0 && lane == 0) p.ss[slot0] = 0.f;
            } else if constexpr (RC >= 512) {
              if (unit == 0 && lane < m) p.ss[slot0 + lane] = 0.f;
            } else {
              if (unit == 0)
                for (int r = lane; r < m; r += 32) p.ss[slot0 + r] = 0.f;
            }
            if (NATIVE && m > 8) {
              // The final consumed weight stage remains owned by consumers
              // until this cross-warp transpose and vector copy have finished.
              bar_sync(2, NW * 32);
              const uint32_t* in0 = reinterpret_cast<const uint32_t*>(stages + epi_slot * STAGE + 0 * WST);
              const uint32_t* in1 = reinterpret_cast<const uint32_t*>(stages + epi_slot * STAGE + 1 * WST);
              const uint32_t* in2 = reinterpret_cast<const uint32_t*>(stages + epi_slot * STAGE + 2 * WST);
              const uint32_t* in3 = reinterpret_cast<const uint32_t*>(stages + epi_slot * STAGE + 3 * WST);
              const int b_ch = (m + 7) & ~7;
              if ((int)threadIdx.x < 4 * b_ch) {
                uint4* out = reinterpret_cast<uint4*>(p.inter + (long long)ve * (CH * KDIM) + ug * (b_ch * 64)) + 2 * (int)threadIdx.x;
                const int off_e = 2 * (int)threadIdx.x, off_o = off_e + 1;
                const uint32_t e0 = in0[off_e], o0 = in0[off_o];
                const uint32_t e1 = in1[off_e], o1 = in1[off_o];
                const uint32_t e2 = in2[off_e], o2 = in2[off_o];
                const uint32_t e3 = in3[off_e], o3 = in3[off_o];
                out[0] = make_uint4(prmt(e0, o0, 0x5410u), prmt(e1, o1, 0x5410u), prmt(e2, o2, 0x5410u), prmt(e3, o3, 0x5410u));
                out[1] = make_uint4(prmt(e0, o0, 0x7632u), prmt(e1, o1, 0x7632u), prmt(e2, o2, 0x7632u), prmt(e3, o3, 0x7632u));
              }
              // Carry every writer's stores through the CTA barrier to one
              // GPU release, publishing all four adjacent GEMM1 units at once.
              bar_sync(2, NW * 32);
              if (lane == 0) mbar_arrive_a(sm_empty + epi_slot * 8);
              if (warp == 0 && lane == 0) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                red_release_add(done1 + ve * S + (int)((unsigned)(ug * NWN) / UPG), NWN);
              }
            } else if constexpr (NWN == 4 && NWK == 1) {
              // Carry all four warps' global stores through one GPU release.
              bar_sync(2, NW * 32);
              if (warp == 0 && lane == 0) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                red_release_add(done1 + ve * S + (int)((unsigned)(ug * NWN) / UPG), NWN);
              }
            } else {
            __syncwarp();
            if (lane == 0) {
              asm volatile("fence.proxy.async.global;" ::: "memory");
              if constexpr (REL) {
                static_assert(NWN == 1, "REL single epilogue warp");
                const int i = rq_i++;
                while (i - rq_h >= RQ) {
                  rq_h = ld_acquire_cta(rq_head);
                  if (i - rq_h >= RQ) __nanosleep(32);
                }
                st_release_cta(rq + (i & (RQ - 1)), (ve * S + (int)((unsigned)unit / UPG)) | ((((int)((unsigned)i / RQ)) + 1) << 16));
              } else {
                red_release_add(done1 + ve * S + (int)((unsigned)unit / UPG), 1);
              }
            }
            }
          } else {
            const float gs = gsv;
            float my_sq = 0.f;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
              if constexpr (CH >= 16) {
                if (((RC <= 2048) ? (n > 0) : true) && n * 8 >= m) continue;
              }
              float sq0 = 0.f, sq1 = 0.f;
              if constexpr (CH >= 16 && RC <= 2048) {
                __nv_bfloat16 yb[2][4];
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                  for (int i = 0; i < 4; ++i) {
                    const float yw = (acc[0][t][n][i] * gs) * nwv[t][i >> 1];
                    if (i & 1) sq1 += yw * yw; else sq0 += yw * yw;
                    yb[t][i] = __float2bfloat16(yw);
                  }
                const int tok0 = n * 8 + 2 * c4;
                __nv_bfloat16* ybase = p.y + (long long)(slot0 + tok0) * KDIM + unit * 32 + gid;
                if (tok0 < m) {
                  ybase[0] = yb[0][0]; ybase[8] = yb[0][2];
                  ybase[16] = yb[1][0]; ybase[24] = yb[1][2];
                }
                if (tok0 + 1 < m) {
                  ybase[KDIM + 0] = yb[0][1]; ybase[KDIM + 8] = yb[0][3];
                  ybase[KDIM + 16] = yb[1][1]; ybase[KDIM + 24] = yb[1][3];
                }
              } else {
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                  for (int i = 0; i < (CH == 1 ? 3 : 4); i += (CH == 1 ? 2 : 1)) {
                    const int tok = n * 8 + 2 * c4 + (i & 1);
                    const int row = unit * 32 + t * 16 + gid + ((i >> 1) << 3);
                    const float yv = acc[0][t][n][i] * gs;
                    const float yw = yv * nwv[t][i >> 1];
                    if (i & 1) sq1 += yw * yw; else sq0 += yw * yw;
                    if (tok < m) p.y[(long long)(slot0 + (CH == 1 ? 0 : tok)) * KDIM + row] = __float2bfloat16(yw);
                  }
              }
              if constexpr (CH == 1) {
                sq0 += __shfl_xor_sync(0xffffffffu, sq0, 4);
                sq0 += __shfl_xor_sync(0xffffffffu, sq0, 8);
                sq0 += __shfl_xor_sync(0xffffffffu, sq0, 16);
                if (lane == 0) red_add_f32(&p.ss[slot0], sq0);
              } else if constexpr (NATIVE) {
                float sq = ((gid & 1) ? sq1 : sq0) + __shfl_xor_sync(0xffffffffu, (gid & 1) ? sq0 : sq1, 4);
                sq += __shfl_xor_sync(0xffffffffu, sq, 8);
                sq += __shfl_xor_sync(0xffffffffu, sq, 16);
                if (n == 0) my_sq = sq;
                else if ((gid >> 1) == n) my_sq = sq;
              } else {
                float sq = ((gid & 1) ? sq1 : sq0) + __shfl_xor_sync(0xffffffffu, (gid & 1) ? sq0 : sq1, 4);
                sq += __shfl_xor_sync(0xffffffffu, sq, 8);
                sq += __shfl_xor_sync(0xffffffffu, sq, 16);
                if (gid < 2) {
                  const int tok = n * 8 + 2 * c4 + gid;
                  if (tok < m) red_add_f32(&p.ss[slot0 + tok], sq);
                }
              }
            }
            if constexpr (NATIVE) {
              const int my_tok = ((gid & 6) << 2) | (c4 << 1) | (gid & 1);
              if (my_tok < m) red_add_f32(&p.ss[slot0 + my_tok], my_sq);
            }
          }
        }
#pragma unroll
        for (int i = 0; i < NACC; ++i) accp[i] = 0.f;
#ifdef MOE_TIMING
        if (warp == 0 && lane == 0 && n_items < 12) {
          tim[8 + 2 * n_items] = (long long)ve | ((long long)gph << 16) | ((long long)ug << 20);
          tim[9 + 2 * n_items] = gtime();
          ++n_items;
        }
#endif
      }
    }
  }

}

template <int NWN, int NWK, int KBS, int NST, int CH, int NA, int RC>
void launch_fused(const FusedParams& p, cudaStream_t stream) {
  constexpr int NW = NWN * NWK;
  constexpr int SMEM = FusedLayout<NWN, NWK, KBS, NST, CH, RC>::SMEM;
  TORCH_CHECK(p.n_pairs <= RC, "too many pairs for this variant");
  auto kern = moe_fused_kernel<NWN, NWK, KBS, NST, CH, NA, RC>;
  static int grid = 0;
  if (grid == 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    int per_sm = 0, sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, FusedLayout<NWN, NWK, KBS, NST, CH, RC>::NWARPS * 32, SMEM);
    grid = sms * (per_sm > 0 ? per_sm : 1);
    if (getenv("MOE_DEBUG"))
      fprintf(stderr, "fused<%d,%d,%d,%d,%d,%d,%d> smem %d blocks/SM %d\n", NWN, NWK, KBS, NST, CH, NA, RC, SMEM, per_sm);
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(FusedLayout<NWN, NWK, KBS, NST, CH, RC>::NWARPS * 32);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, p);
}

// out[t] = sum_k w * rmsnorm(y * nw). Also resets the fused kernel's workspace (queue position and
// gemm1 counters) for the next call. All of a token's loads are issued together: slots, then the
// slots' scales and y rows.
template <int BTHREADS, bool U32_UNPACK = false>
__global__ void __launch_bounds__(BTHREADS) moe_finalize_kernel(
    const int* __restrict__ tok_slot, const float* __restrict__ tw, const float* __restrict__ ss,
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ nw, __nv_bfloat16* __restrict__ out, float eps,
    int* ws, int ws_n) {
  const int t = blockIdx.x;
  const int tid = BTHREADS < 512 ? ((int)blockIdx.y * BTHREADS + (int)threadIdx.x) : (int)threadIdx.x;
  const int n0 = tid * 8;
  // ws[0] (int4 entries used, written by every fused call) is read here and never cleared
  const int used = t == 0 ? ws[0] : 0;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  if constexpr (U32_UNPACK) {
    const int lane = (int)threadIdx.x & 31;
    int my_sl = lane < 8 ? __ldg(tok_slot + t * 8 + lane) : -1;
    float my_tw = lane < 8 ? __ldg(tw + t * 8 + lane) : 0.f;
    asm volatile("griddepcontrol.wait;" : "+l"(ss), "+l"(y), "+r"(my_sl), "+f"(my_tw) : "r"(used) : "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const float my_ss = my_sl >= 0 ? ss[my_sl] : 0.f;
    uint4 raw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int sl_k = __shfl_sync(0xffffffffu, my_sl, k);
      raw[k] = sl_k >= 0 ? *reinterpret_cast<const uint4*>(y + (long long)sl_k * KDIM + n0) : make_uint4(0, 0, 0, 0);
    }
    const float my_sc = my_sl >= 0 ? my_tw * rsqrtf(my_ss * (1.f / KDIM) + eps) : 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float sc_k = __shfl_sync(0xffffffffu, my_sc, k);
      const uint32_t w[4] = {raw[k].x, raw[k].y, raw[k].z, raw[k].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[2 * i] += sc_k * __uint_as_float(w[i] << 16);
        acc[2 * i + 1] += sc_k * __uint_as_float(w[i] & 0xffff0000u);
      }
    }
  } else {
    const int4 sa = *reinterpret_cast<const int4*>(tok_slot + t * 8);
    const int4 sb = *reinterpret_cast<const int4*>(tok_slot + t * 8 + 4);
    const int sl[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
    const float4 ta = *reinterpret_cast<const float4*>(tw + t * 8);
    const float4 tb = *reinterpret_cast<const float4*>(tw + t * 8 + 4);
    const float twv[8] = {ta.x, ta.y, ta.z, ta.w, tb.x, tb.y, tb.z, tb.w};
    if (gridDim.x <= 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("griddepcontrol.wait;" : "+l"(ss), "+l"(y) : "r"(sa.x), "r"(sb.x), "f"(ta.x), "f"(tb.x), "r"(used) : "memory");
    if (gridDim.x > 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    float sc[8];
    uint4 raw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      sc[k] = 0.f;
      raw[k] = make_uint4(0, 0, 0, 0);
      if (sl[k] >= 0) {
        sc[k] = twv[k] * rsqrtf(ss[sl[k]] * (1.f / KDIM) + eps);
        raw[k] = *reinterpret_cast<const uint4*>(y + (long long)sl[k] * KDIM + n0);
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw[k]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        acc[2 * i] += sc[k] * f.x;
        acc[2 * i + 1] += sc[k] * f.y;
      }
    }
  }
  uint4 o;
  __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) oh[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  *reinterpret_cast<uint4*>(out + (long long)t * KDIM + n0) = o;
  int4* ws4 = reinterpret_cast<int4*>(ws + 4);
  if (tid < used) {
    ws4[tid] = make_int4(0, 0, 0, 0);
    if constexpr (U32_UNPACK) {
#pragma unroll 1
      for (int i = tid + 512; i < used; i += 512) ws4[i] = make_int4(0, 0, 0, 0);
    }
  }
}

}  // namespace mw14

void mw14_fused(int64_t variant, torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2,
               torch::Tensor x, torch::Tensor xp, torch::Tensor ids, torch::Tensor tw, torch::Tensor inter, torch::Tensor y,
               torch::Tensor nw, torch::Tensor ss, torch::Tensor tok_slot, torch::Tensor ws,
               torch::Tensor ls, int64_t lc, torch::Tensor rstat, int64_t skc,
               torch::Tensor x_in, torch::Tensor pre_w, torch::Tensor ks, int64_t ks_thr) {
  mw14::FusedParams p;
  p.ks_part = ks.numel() ? ks.data_ptr<float>() : nullptr;
  p.ks_thr = ks.numel() ? (int)ks_thr : 0;
  p.rstat = rstat.numel() ? rstat.data_ptr<float>() : nullptr;
  p.rblk = rstat.numel() ? (int)rstat.size(0) : 0;
  p.x_in = x_in.numel() ? reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr()) : nullptr;
  p.pre_w = pre_w.numel() ? pre_w.data_ptr<float>() : nullptr;
  p.skc = (uint32_t)skc;
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.xp = reinterpret_cast<__nv_bfloat16*>(xp.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.nw = nw.data_ptr<float>();
  p.ss = ss.data_ptr<float>();
  p.tok_slot = tok_slot.data_ptr<int>();
  p.ws = ws.data_ptr<int>() + 4;
  p.n_pairs = (int)ids.numel();
  p.ls_p = ls.data_ptr<int>();
  p.lc = (int)lc;
  p.M = (int)x.size(0);
  TORCH_CHECK(lc <= 32, "at most 32 local experts");
  auto stream = c10::cuda::getCurrentCUDAStream();
  switch (variant) {
    // <NWN, NWK, KBS, NST, CH, NA, RC>
    case 102: mw14::launch_fused<1, 8, 16, 4, 1, 1, 64>(p, stream); break;
    case 110: mw14::launch_fused<1, 4, 16, 2, 8, 1, 128>(p, stream); break;
    case 116: mw14::launch_fused<4, 1, 4, 2, 16, 1, 128>(p, stream); break;
    case 119: mw14::launch_fused<4, 1, 4, 2, 32, 1, 256>(p, stream); break;
    case 120: mw14::launch_fused<4, 1, 4, 2, 32, 1, 512>(p, stream); break;
    case 129: mw14::launch_fused<4, 1, 4, 2, 32, 1, 1024>(p, stream); break;
    case 130: mw14::launch_fused<4, 1, 4, 2, 32, 1, 2048>(p, stream); break;
    case 140: mw14::launch_fused<4, 1, 4, 2, 32, 1, 8192>(p, stream); break;
    default: TORCH_CHECK(false, "bad variant");
  }
}

void mw14_finalize(torch::Tensor tok_slot, torch::Tensor tw, torch::Tensor ss, torch::Tensor y, torch::Tensor nw,
                  torch::Tensor out, double eps, torch::Tensor ws) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int m = (int)out.size(0);
  const int* ts = tok_slot.data_ptr<int>();
  const float* twp = tw.data_ptr<float>();
  const float* ssp = ss.data_ptr<float>();
  const __nv_bfloat16* yp = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr());
  const float* nwp = nw.data_ptr<float>();
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  int* wsp = ws.data_ptr<int>();
  const int wsn = (int)ws.numel();
  const float epsf = (float)eps;
  cudaLaunchConfig_t cfg = {};
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (m <= 99) {
    cfg.gridDim = dim3(m, 4);
    cfg.blockDim = dim3(128);
    cudaLaunchKernelEx(&cfg, mw14::moe_finalize_kernel<128, false>, ts, twp, ssp, yp, nwp, op, epsf, wsp, wsn);
  } else {
    cfg.gridDim = dim3(m, 2);
    cfg.blockDim = dim3(256);
    cudaLaunchKernelEx(&cfg, mw14::moe_finalize_kernel<256, true>, ts, twp, ssp, yp, nwp, op, epsf, wsp, wsn);
  }
}

// p [T, 4096] -> rmsnorm(p) * w (eps 1e-5), bf16: the pre-expert norm. Grid T, 256 threads.
__global__ void __launch_bounds__(256) prenorm_kernel(const __nv_bfloat16* __restrict__ p, const float* __restrict__ w,
                                                      __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float red[8];
    float4 w0[2], w1[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int u = tid + 256 * k;
        w0[k] = gv::ldg_nc_f4_pdl(w + u * 8);
        w1[k] = gv::ldg_nc_f4_pdl(w + u * 8 + 4);
    }
    gv::pdl_wait();
    gv::pdl_launch();
    uint4 v[2];
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        v[k] = *reinterpret_cast<const uint4*>(p + (size_t)t * 4096 + (tid + 256 * k) * 8);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __bfloat1622float2(h[j]); ss += f.x * f.x + f.y * f.y; }
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float rs = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int u = tid + 256 * k;
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
        const float wv[8] = {w0[k].x, w0[k].y, w0[k].z, w0[k].w, w1[k].x, w1[k].y, w1[k].z, w1[k].w};
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(h[j]);
            __nv_bfloat162 b = __floats2bfloat162_rn(f.x * rs * wv[2 * j], f.y * rs * wv[2 * j + 1]);
            ow[j] = *reinterpret_cast<uint32_t*>(&b);
        }
        *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + u * 8) = o;
    }
}

void prenorm(torch::Tensor p, torch::Tensor w, torch::Tensor out) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    gv::launch_t(prenorm_kernel, (int)p.size(0), 256, 1, 0, true, stream,
        reinterpret_cast<const __nv_bfloat16*>(p.data_ptr()), w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

// MoE through the wgmma kernels. ints: offsets[32] cnts[32] order[32] meta[48] tok_route[T*8]; route_w [ralloc];
// xw13, xw2: bf16 [64, ralloc, 64]; y: fp32 [ralloc, 4096]
void moe_wg_forward(torch::Tensor p, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor local_start,
                    torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor pen,
                    torch::Tensor pre_w, torch::Tensor ints, torch::Tensor route_w, torch::Tensor xw13, torch::Tensor xw2,
                    torch::Tensor y, torch::Tensor out, int64_t nmax, int64_t ctas_per_sm, bool exact, int64_t ksplit2) {
    const int T = p.size(0);
    const int R = T * 8;
    const int ralloc = xw13.size(1);
    int* ip = ints.data_ptr<int>();
    int *offsets = ip, *cnts = ip + 32, *order = ip + 64, *meta = ip + 96, *tok_route = ip + 144;
    const int slot_bytes = wgm::WB_PAD + 2 * (int)nmax * 128;
    int per_sm = ctas_per_sm;
    int depth = (226 * 1024 / per_sm - 2048) / slot_bytes;
    while (depth < 3 && per_sm > 1) { --per_sm; depth = (226 * 1024 / per_sm - 2048) / slot_bytes; }
    if (depth > 16) depth = 16;
    const int smem = depth * slot_bytes + 1024;
    const int grid = 132 * per_sm;
    auto stream = c10::cuda::getCurrentCUDAStream();
    wgm::prep_kernel<<<1, 512, 0, stream>>>(topk_ids.data_ptr<int>(), topk_w.data_ptr<float>(), local_start.data_ptr<int>(),
        T, (int)nmax, offsets, cnts, route_w.data_ptr<float>(), tok_route, order, meta);
    auto bp = [](torch::Tensor x) { return reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); };
    wgm::gather_kernel<<<R, 256, 0, stream>>>(bp(p), pre_w.data_ptr<float>(), tok_route, ralloc,
                                              reinterpret_cast<__nv_bfloat16*>(xw13.data_ptr()),
                                              ksplit2 > 1 ? y.data_ptr<float>() : nullptr);
    const uint8_t* w13p = reinterpret_cast<const uint8_t*>(w13.data_ptr());
    const uint8_t* w2p = reinterpret_cast<const uint8_t*>(w2.data_ptr());
#define WG_LAUNCH(EX) \
    wgm::launch<0, EX>(grid, smem, stream, w13p, gs13.data_ptr<float>(), bp(xw13), ralloc, (int)nmax, depth, 1, offsets, \
                       cnts, order, meta, xw2.data_ptr()); \
    wgm::launch<1, EX>(grid, smem, stream, w2p, gs2.data_ptr<float>(), bp(xw2), ralloc, (int)nmax, depth, (int)ksplit2, \
                       offsets, cnts, order, meta, y.data_ptr());
    if (exact) { WG_LAUNCH(true) } else { WG_LAUNCH(false) }
#undef WG_LAUNCH
    moe::finalize_kernel<<<T, 512, 0, stream>>>(y.data_ptr<float>(), tok_route, route_w.data_ptr<float>(),
        pen.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

#define GV_NT_SWITCH(NT, CALL) \
    switch (NT) { case 1: CALL(1); break; case 2: CALL(2); break; case 3: CALL(3); break; case 4: CALL(4); break; \
                  case 5: CALL(5); break; case 6: CALL(6); break; case 7: CALL(7); break; default: CALL(8); break; }

// y[T, N] bf16 = x[T, K] @ W^T with W repacked (T <= 64)
// pw/st non-empty: y = (x W^T) * pw and per-64-column-block sums of (x W^T)^2 into st [N/64][T]
void gemv(torch::Tensor x, torch::Tensor wp, torch::Tensor y, int64_t N, int64_t K, int64_t S, int64_t ctas_per_sm,
          torch::Tensor pw, torch::Tensor st, int64_t kw) {
    const int T = x.size(0), NT = (T + 7) / 8;
    const int depth = gv::ring_depth(NT, ctas_per_sm);
    const int smem = depth * (gv::WST + 2 * NT * 8 * 128) + 1024;
    const CUtensorMap xmap = gv::make_map(x.data_ptr(), T, K, x.stride(0), NT * 8);
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    auto w = reinterpret_cast<const uint8_t*>(wp.data_ptr());
    gv::Epi ep = {};
    ep.y = yp;
    ep.y_stride = (int)y.stride(0);
    if (st.numel()) {
        ep.pw = pw.data_ptr<float>();
        ep.st = st.data_ptr<float>();
#define GV_CALL(NTV) gv::launch_gemv<NTV, 3>((int)kw, (int)(N / 64 * S), (int)S, smem, true, stream, w, xmap, T, \
        (int)(K / 128), (int)S, depth, ep)
        GV_NT_SWITCH(NT, GV_CALL)
#undef GV_CALL
        return;
    }
#define GV_CALL(NTV) gv::launch_gemv<NTV, 0>((int)kw, (int)(N / 64 * S), (int)S, smem, true, stream, w, xmap, T, \
        (int)(K / 128), (int)S, depth, ep)
    GV_NT_SWITCH(NT, GV_CALL)
#undef GV_CALL
}

// Losslessly compressed sibling of gemv; identical graph-safe epilogues and cluster reduction.
void gemv12(torch::Tensor x, torch::Tensor wp, torch::Tensor esc, torch::Tensor y,
            int64_t N, int64_t K, int64_t S, int64_t ctas_per_sm,
            torch::Tensor pw, torch::Tensor st, int64_t kw) {
    const int T = x.size(0), NT = (T + 7) / 8;
    const int slot = 12288 + 2 * NT * 8 * 128;
    const int depth = std::min(16, (226 * 1024 / (int)ctas_per_sm - 4096) / slot);
    // The ring is reused for the KW partial tiles after the mainloop.
    const int smem = std::max(depth * slot, (int)kw * NT * 8 * 64 * 4) + 1024;
    const CUtensorMap xmap = gv::make_map(x.data_ptr(), T, K, x.stride(0), NT * 8);
    auto stream = c10::cuda::getCurrentCUDAStream();
    const auto w = wp.data_ptr<uint8_t>();
    gv::Epi ep = {};
    ep.y = y.data_ptr(); ep.y_stride = (int)y.stride(0);
    ep.xg = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    ep.esc = esc.data_ptr<int>();
    if (st.numel()) {
        ep.pw = pw.data_ptr<float>(); ep.st = st.data_ptr<float>();
#define GV_CALL(NTV) gv::launch_gemv<NTV, 3, true>((int)kw, (int)(N / 64 * S), (int)S, smem, true, stream, w, xmap, T, \
        (int)(K / 128), (int)S, depth, ep)
        GV_NT_SWITCH(NT, GV_CALL)
#undef GV_CALL
    } else {
#define GV_CALL(NTV) gv::launch_gemv<NTV, 0, true>((int)kw, (int)(N / 64 * S), (int)S, smem, true, stream, w, xmap, T, \
        (int)(K / 128), (int)S, depth, ep)
        GV_NT_SWITCH(NT, GV_CALL)
#undef GV_CALL
    }
}

// fp32 y[T, N] = x @ W^T (EPI 2: times pw) with the residual boundary's row sums accumulated into st (T <= 64)
void gemv_stats(torch::Tensor x, torch::Tensor wp, torch::Tensor y, int64_t N, int64_t K, int64_t S, int64_t ctas_per_sm,
                int64_t epi, torch::Tensor s, torch::Tensor al, torch::Tensor be, torch::Tensor pw, torch::Tensor st,
                bool pdl, int64_t kw) {
    const int T = x.size(0), NT = (T + 7) / 8;
    const int depth = gv::ring_depth(NT, ctas_per_sm);
    const int smem = depth * (gv::WST + 2 * NT * 8 * 128) + 1024;
    const CUtensorMap xmap = gv::make_map(x.data_ptr(), T, K, x.stride(0), NT * 8);
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto w = reinterpret_cast<const uint8_t*>(wp.data_ptr());
    gv::Epi ep = {};
    ep.y = y.data_ptr();
    ep.y_stride = (int)y.stride(0);
    ep.s = s.data_ptr<float>();
    ep.al = al.data_ptr<float>();
    ep.be = be.data_ptr<float>();
    ep.pw = pw.data_ptr<float>();
    ep.st = st.data_ptr<float>();
    if (epi == 1) {
#define GV_CALL(NTV) gv::launch_gemv<NTV, 1>((int)kw, (int)(N / 64 * S), (int)S, smem, pdl, stream, w, xmap, T, \
        (int)(K / 128), (int)S, depth, ep)
        GV_NT_SWITCH(NT, GV_CALL)
#undef GV_CALL
    } else {
#define GV_CALL(NTV) gv::launch_gemv<NTV, 2>((int)kw, (int)(N / 64 * S), (int)S, smem, pdl, stream, w, xmap, T, \
        (int)(K / 128), (int)S, depth, ep)
        GV_NT_SWITCH(NT, GV_CALL)
#undef GV_CALL
    }
}

// elementwise residual boundary from the branch's row sums (mode 0: attention, 1: FFN)
void boundary(int64_t mode, torch::Tensor s, torch::Tensor b, torch::Tensor st, torch::Tensor al, torch::Tensor be,
              torch::Tensor w, torch::Tensor al2, torch::Tensor s_out, torch::Tensor out, torch::Tensor out32,
              torch::Tensor c2) {
    const int T = s.size(0);
    const int nblk = st.size(0);
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto bf = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    float* o32 = out32.numel() ? out32.data_ptr<float>() : nullptr;
    if (mode == 0)
        gv::launch_t(gv::boundary_kernel<0>, T * 8, 256, 1, 0, true, stream, s.data_ptr<float>(), b.data_ptr<float>(),
                     (int)b.size(1), st.data_ptr<float>(), nblk, al.data_ptr<float>(), be.data_ptr<float>(),
                     w.data_ptr<float>(), al2.data_ptr<float>(), s_out.data_ptr<float>(), bf, o32, c2.data_ptr<float>());
    else
        gv::launch_t(gv::boundary_kernel<1>, T * 8, 256, 1, 0, true, stream, s.data_ptr<float>(), b.data_ptr<float>(),
                     (int)b.size(1), st.data_ptr<float>(), nblk, al.data_ptr<float>(), be.data_ptr<float>(),
                     w.data_ptr<float>(), al2.data_ptr<float>(), s_out.data_ptr<float>(), bf, o32, c2.data_ptr<float>());
}

// fused qkv projection, QK-norm, RoPE, FP8 cache store (T <= 64)
void qkv_fused(torch::Tensor x, torch::Tensor wp, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,
               torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
               torch::Tensor q8, torch::Tensor gate, bool rope, int64_t S, int64_t ctas_per_sm) {
    const int T = x.size(0), NT = (T + 7) / 8;
    const int depth = gv::ring_depth(NT, ctas_per_sm);
    const int smem = depth * (gv::WST + 2 * NT * 8 * 128) + 1024;
    const CUtensorMap xmap = gv::make_map(x.data_ptr(), T, 8192, x.stride(0), NT * 8);
    auto stream = c10::cuda::getCurrentCUDAStream();
#define GV_CALL(NTV) gv::launch(gv::qkv_kernel<NTV>, (int)(36 * S), (int)S, smem, true, stream, \
        reinterpret_cast<const uint8_t*>(wp.data_ptr()), xmap, T, (int)S, depth, (int)rope, \
        positions.data_ptr<int64_t>(), cos_sin.data_ptr<float>(), cache_loc.data_ptr<int64_t>(), \
        reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()), \
        k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), reinterpret_cast<uint8_t*>(q8.data_ptr()), \
        reinterpret_cast<__nv_bfloat16*>(gate.data_ptr()))
    GV_NT_SWITCH(NT, GV_CALL)
#undef GV_CALL
}

// top-8 routing from router logits [T, 256], or [T, 512] = hi | lo partial logits (summed here)
void route(torch::Tensor logits, torch::Tensor bias, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor ws) {
    const int T = logits.size(0), ld = logits.size(1);
    moe::route_kernel<<<(T + 7) / 8, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        logits.data_ptr<float>(), ld, ld == 512 ? 256 : 0, bias.data_ptr<float>(), 0.1767766952966369f, T,
        topk_ids.data_ptr<int>(), topk_w.data_ptr<float>(), ws.numel() ? ws.data_ptr<int>() : nullptr,
        (int)ws.numel());
}

// router logits [T, 256] fp32: T <= 8 from fp32 h and fp32 W on CUDA cores; else bf16 x and repacked hi/lo W (mma)
void router_logits(torch::Tensor h32, torch::Tensor w32, torch::Tensor x, torch::Tensor whl, torch::Tensor logits,
                   int64_t S, int64_t ctas_per_sm) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (h32.defined() && h32.numel() > 0) {
        const int T = h32.size(0);
        gv::launch_t(gv::router_f32_kernel, 128, 256, 8, 0, true, stream, w32.data_ptr<float>(), h32.data_ptr<float>(), T,
                     logits.data_ptr<float>());
        return;
    }
    const int T = x.size(0), NT = (T + 7) / 8;
    const int depth = gv::ring_depth(NT, ctas_per_sm);
    const int smem = depth * (gv::WST + 2 * NT * 8 * 128) + 1024;
    const CUtensorMap xmap = gv::make_map(x.data_ptr(), T, 8192, x.stride(0), NT * 8);
#define GV_CALL(NTV) gv::launch(gv::router_mma_kernel<NTV>, (int)(8 * S), (int)S, smem, true, stream, \
        reinterpret_cast<const uint8_t*>(whl.data_ptr()), xmap, T, (int)S, depth, logits.data_ptr<float>())
    GV_NT_SWITCH(NT, GV_CALL)
#undef GV_CALL
}

// variant: 0 = 2 warps x 4 stages, 1 = 3 warps x 3 stages, 2 = 4 warps x 3 stages, 3 = 2 warps x 3 stages
void attn_decode(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                 torch::Tensor seqlens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor gate,
                 torch::Tensor o_part, torch::Tensor ml_part, torch::Tensor out, int64_t window, int64_t page_size,
                 double sm_scale, int64_t num_splits, int64_t variant) {
    const int B = q.size(0);
    auto stream = c10::cuda::getCurrentCUDAStream();
    const int shift = __builtin_ctzll(page_size);
    auto qp = reinterpret_cast<const uint8_t*>(q.data_ptr());
    auto kp = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
    auto vp = reinterpret_cast<const uint8_t*>(v_cache.data_ptr());
    int warps = 2;
#define ATTN_ARGS num_splits, B, stream, qp, q.stride(0), kp, vp, page_table.data_ptr<int>(), page_table.stride(0), shift, \
        seqlens.data_ptr<int>(), window, k_scale.data_ptr<float>(), (float)sm_scale, o_part.data_ptr<float>(), \
        ml_part.data_ptr<float>()
    if (variant == 0) { attn::launch_decode<2, 4>(ATTN_ARGS); warps = 2; }
    else if (variant == 1) { attn::launch_decode<3, 3>(ATTN_ARGS); warps = 3; }
    else if (variant == 2) { attn::launch_decode<4, 3>(ATTN_ARGS); warps = 4; }
    else { attn::launch_decode<2, 3>(ATTN_ARGS); warps = 2; }
#undef ATTN_ARGS
    attn::combine_kernel<<<dim3(B, 16), 256, 0, stream>>>(o_part.data_ptr<float>(), ml_part.data_ptr<float>(),
        num_splits, reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), gate.stride(0),
        v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

// bufs: offsets[33] route_tok[R] route_w[R] tok_route[R] order[32] meta[48] ss[R] (int32/float, R = T*8);
// xs13, xs2: bf16 [16, R, 256]; y: fp32 [R, 4096]
void moe_forward(torch::Tensor p, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor local_start,
                 torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor pen, torch::Tensor pre_w,
                 torch::Tensor offsets, torch::Tensor route_tok, torch::Tensor route_w, torch::Tensor tok_route,
                 torch::Tensor order, torch::Tensor meta, torch::Tensor ss, torch::Tensor xs13, torch::Tensor xs2,
                 torch::Tensor y, torch::Tensor out, int64_t ctas_per_sm, bool exact, int64_t ksplit2, int64_t xr_small) {
    const int T = p.size(0);
    const int R = T * 8;
    // small batches: passes of <= 8 routes, 256-k slots; larger: passes of <= 32 routes, 128-k slots
    const int halves = T <= 32 ? 2 : 1;
    const int xr = halves == 2 ? (T < (int)xr_small ? T : (int)xr_small) : (T < 32 ? T : 32);
    const int stage_bytes = halves * (moe::WBYTES + xr * 256);
    int sms = 132;
    int per_sm = ctas_per_sm;
    int depth = (226 * 1024 / per_sm - 2048) / stage_bytes;
    if (depth > 16) depth = 16;
    while (depth < 3 && per_sm > 1) { --per_sm; depth = (226 * 1024 / per_sm - 2048) / stage_bytes; }
    if (depth > 16) depth = 16;
    const int smem = depth * stage_bytes;
    const int grid = sms * per_sm;
    auto stream = c10::cuda::getCurrentCUDAStream();
    moe::prep_kernel<<<1, 512, 0, stream>>>(topk_ids.data_ptr<int>(), topk_w.data_ptr<float>(), local_start.data_ptr<int>(),
        T, xr, offsets.data_ptr<int>(), route_tok.data_ptr<int>(), route_w.data_ptr<float>(), tok_route.data_ptr<int>(),
        order.data_ptr<int>(), meta.data_ptr<int>(), ss.data_ptr<float>());
    auto bp = [](torch::Tensor x) { return reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); };
    moe::gather_kernel<<<R, 256, 0, stream>>>(bp(p), pre_w.data_ptr<float>(), tok_route.data_ptr<int>(), R,
                                              reinterpret_cast<__nv_bfloat16*>(xs13.data_ptr()),
                                              ksplit2 > 1 ? y.data_ptr<float>() : nullptr);
    const uint8_t* w13p = reinterpret_cast<const uint8_t*>(w13.data_ptr());
    const uint8_t* w2p = reinterpret_cast<const uint8_t*>(w2.data_ptr());
#define MOE_LAUNCH(EX, HV) \
    moe::launch_gemm<0, EX, HV>(grid, smem, stream, w13p, gs13.data_ptr<float>(), bp(xs13), R, xr, depth, 1, \
        offsets.data_ptr<int>(), order.data_ptr<int>(), meta.data_ptr<int>(), xs2.data_ptr()); \
    moe::launch_gemm<1, EX, HV>(grid, smem, stream, w2p, gs2.data_ptr<float>(), bp(xs2), R, xr, depth, (int)ksplit2, \
        offsets.data_ptr<int>(), order.data_ptr<int>(), meta.data_ptr<int>(), y.data_ptr());
    if (halves == 2) { if (exact) { MOE_LAUNCH(true, 2) } else { MOE_LAUNCH(false, 2) } }
    else { if (exact) { MOE_LAUNCH(true, 1) } else { MOE_LAUNCH(false, 1) } }
#undef MOE_LAUNCH
    moe::finalize_kernel<<<T, 512, 0, stream>>>(y.data_ptr<float>(), tok_route.data_ptr<int>(), route_w.data_ptr<float>(),
        pen.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}
"""

CPP_SRC = """
void mw_prep(torch::Tensor ids, torch::Tensor tw, torch::Tensor ls, int64_t lc, int64_t ch, int64_t max_ve,
             torch::Tensor meta, torch::Tensor ve_expert, torch::Tensor ve_slot0, torch::Tensor ve_cnt,
             torch::Tensor ve_tok, torch::Tensor tok_slot, torch::Tensor route_w, torch::Tensor ss,
             torch::Tensor done1, torch::Tensor x, torch::Tensor logits, torch::Tensor bias);
void mw_fused(int64_t variant, torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2,
              torch::Tensor x, torch::Tensor inter, torch::Tensor y, torch::Tensor nw, torch::Tensor ss,
              torch::Tensor meta, torch::Tensor done1, torch::Tensor ve_expert, torch::Tensor ve_slot0,
              torch::Tensor ve_cnt, torch::Tensor ve_tok);
void mw_finalize(torch::Tensor tok_slot, torch::Tensor route_w, torch::Tensor ss, torch::Tensor y, torch::Tensor nw,
                 torch::Tensor out, double eps);
void prenorm(torch::Tensor p, torch::Tensor w, torch::Tensor out);
void moe_wg_forward(torch::Tensor p, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor local_start,
                    torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor pen,
                    torch::Tensor pre_w, torch::Tensor ints, torch::Tensor route_w, torch::Tensor xw13, torch::Tensor xw2,
                    torch::Tensor y, torch::Tensor out, int64_t nmax, int64_t ctas_per_sm, bool exact, int64_t ksplit2);
void route(torch::Tensor logits, torch::Tensor bias, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor ws);
void mw14_fused(int64_t variant, torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2,
                torch::Tensor x, torch::Tensor xp, torch::Tensor ids, torch::Tensor tw, torch::Tensor inter, torch::Tensor y,
                torch::Tensor nw, torch::Tensor ss, torch::Tensor tok_slot, torch::Tensor ws,
                torch::Tensor ls, int64_t lc, torch::Tensor rstat, int64_t skc,
                torch::Tensor x_in, torch::Tensor pre_w, torch::Tensor ks, int64_t ks_thr);
void mw14_finalize(torch::Tensor tok_slot, torch::Tensor tw, torch::Tensor ss, torch::Tensor y, torch::Tensor nw,
                   torch::Tensor out, double eps, torch::Tensor ws);
void moe_forward(torch::Tensor p, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor local_start,
                 torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor pen, torch::Tensor pre_w,
                 torch::Tensor offsets, torch::Tensor route_tok, torch::Tensor route_w, torch::Tensor tok_route,
                 torch::Tensor order, torch::Tensor meta, torch::Tensor ss, torch::Tensor xs13, torch::Tensor xs2,
                 torch::Tensor y, torch::Tensor out, int64_t ctas_per_sm, bool exact, int64_t ksplit2, int64_t xr_small);
void attn_decode(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                 torch::Tensor seqlens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor gate,
                 torch::Tensor o_part, torch::Tensor ml_part, torch::Tensor out, int64_t window, int64_t page_size,
                 double sm_scale, int64_t num_splits, int64_t variant);
void gemv12(torch::Tensor x, torch::Tensor wp, torch::Tensor esc, torch::Tensor y,
            int64_t N, int64_t K, int64_t S, int64_t ctas_per_sm,
            torch::Tensor pw, torch::Tensor st, int64_t kw);
void gemv(torch::Tensor x, torch::Tensor wp, torch::Tensor y, int64_t N, int64_t K, int64_t S, int64_t ctas_per_sm,
          torch::Tensor pw, torch::Tensor st, int64_t kw);
void router_logits(torch::Tensor h32, torch::Tensor w32, torch::Tensor x, torch::Tensor whl, torch::Tensor logits,
                   int64_t S, int64_t ctas_per_sm);
void qkv_fused(torch::Tensor x, torch::Tensor wp, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,
               torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
               torch::Tensor q8, torch::Tensor gate, bool rope, int64_t S, int64_t ctas_per_sm);
void gemv_stats(torch::Tensor x, torch::Tensor wp, torch::Tensor y, int64_t N, int64_t K, int64_t S, int64_t ctas_per_sm,
                int64_t epi, torch::Tensor s, torch::Tensor al, torch::Tensor be, torch::Tensor pw, torch::Tensor st,
                bool pdl, int64_t kw);
void boundary(int64_t mode, torch::Tensor s, torch::Tensor b, torch::Tensor st, torch::Tensor al, torch::Tensor be,
              torch::Tensor w, torch::Tensor al2, torch::Tensor s_out, torch::Tensor out, torch::Tensor out32,
              torch::Tensor c2);
"""



# Gated attention over the paged FP8 cache (shared from muse_attention_decode v11): from the bf16 qkv projection, the
# QK-norm (+RoPE) of the queries to E4M3, the new keys / values normalized, roped and stored into the cache, stream-K
# FP8 flash attention (decode: mma.sync split over the tokens; verify: warp-specialized wgmma kernels), then the
# combine with the per-head RMSNorm x sigmoid(gate). Compiled with NVRTC.
ATTN_SRC = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;

#define NT 128
#define TILE 64
#define STAGE_BYTES (TILE * 128)
#define INFINITY __int_as_float(0x7f800000)
#define PA 8      // page-table entries are fetched this many tiles ahead of their K/V
#define RING 16   // tiles of page-table entries kept in shared memory

__device__ __forceinline__ int swz(int r) { return ((r & 1) << 2) ^ (r & 6); }
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }

__device__ __forceinline__ const void* mad_ptr(const u8* base, int prow, u32 rowb) {
  unsigned long long r;
  asm("mad.wide.u32 %0, %1, %2, %3;\n" : "=l"(r) : "r"(prow), "r"(rowb), "l"(base));
  return (const void*)r;
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async4(u32 dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async4_z(u32 dst, const void* src, int ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp_async4_p(u32 dst, const void* src, int ok) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p cp.async.ca.shared.global [%0], [%1], 4;\n}\n"
               :: "r"(dst), "l"(src), "r"(ok));
}
__device__ __forceinline__ int ld_shared_i32(u32 a) {
  int v;
  asm volatile("ld.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ int ldg_i32_p(const int* p, int pred) {
  int v = 0;
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q ld.global.nc.s32 %0, [%1];\n}\n" : "=r"(v) : "l"(p), "r"(pred));
  return v;
}
__device__ __forceinline__ uint4 ld_shared_v4(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 ld_shared_u64(u32 a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_shared_v4(u32 a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma_f16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two e4m3 bytes (low byte first) -> f16x2
__device__ __forceinline__ u32 f8x2_f16x2(u32 x) {
  u32 r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((u16)x));
  return r;
}
__device__ __forceinline__ u32 f8x2_f16x2_hi(u32 x) {
  u32 r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((u16)(x >> 16)));
  return r;
}
// four floats -> four e4m3 bytes, x0 in the lowest byte
__device__ __forceinline__ u32 pack_e4m3(float x0, float x1, float x2, float x3) {
  u16 lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
  return (u32)lo | ((u32)hi << 16);
}
// sin / cos of an fp32 angle of any size: reduced modulo 2 pi in fp64 (error ~1e-10 at 1e6 rad), then the fast
// intrinsic (abs error ~4e-7 on [-pi, pi]); sincosf would take its slow Payne-Hanek path above ~1e5
__device__ __forceinline__ void fast_sincosf(float a, float* sn, float* cs) {
  const float k = rintf(a * 0.15915494309189535f);
  const float r = fmaf(-k, 6.28318548f, fmaf(-k, -1.74845553e-7f, a));
  asm("sin.approx.ftz.f32 %0, %2;\ncos.approx.ftz.f32 %1, %2;\n" : "=f"(*sn), "=f"(*cs) : "f"(r));
}
__device__ __forceinline__ void sincos_big(float a, float& sn, float& cs) {
  const double ad = (double)a;
  const double k = rint(ad * 0.15915494309189535);
  __sincosf((float)fma(-k, 6.283185307179586, ad), &sn, &cs);
}
__device__ __forceinline__ float2 e4m3x2_f2(u16 x) {  // two e4m3 bytes (low byte first) -> floats
  u32 h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h) : "h"(x));
  float2 r;
  asm("{\n.reg .f16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.f32.f16 %0, lo;\ncvt.f32.f16 %1, hi;\n}\n" : "=f"(r.x), "=f"(r.y) : "r"(h));
  return r;
}
__device__ __forceinline__ u32 pack_f16(float lo, float hi) {
  u32 r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ u32 pack_bf16(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rcp_f32(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rsqrt_f32(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float sigm(float x) {
  return rcp_f32(1.f + ex2(x * -1.4426950408889634f));
}
__device__ __forceinline__ float f16_lo(u32 w) { float f; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\ncvt.f32.f16 %0, a;\n}\n" : "=f"(f) : "r"(w)); return f; }
__device__ __forceinline__ float f16_hi(u32 w) { float f; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\ncvt.f32.f16 %0, b;\n}\n" : "=f"(f) : "r"(w)); return f; }
__device__ __forceinline__ float bf_lo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ void unpack8(uint4 r, float* x) {
  x[0] = bf_lo(r.x); x[1] = bf_hi(r.x); x[2] = bf_lo(r.y); x[3] = bf_hi(r.y);
  x[4] = bf_lo(r.z); x[5] = bf_hi(r.z); x[6] = bf_lo(r.w); x[7] = bf_hi(r.w);
}
__device__ __forceinline__ int scs_off(int f) {
  return ((f & ~3) ^ (24 * (f & 2))) + 2 * (f & 1);
}
__device__ __forceinline__ void rope8_cs(float* x, const float* cs_row, int cc) {
  const float4 f0 = ((const float4*)cs_row)[cc];
  const float4 f1 = ((const float4*)cs_row)[8 + (cc ^ 4)];
  float a0 = x[0], b0 = x[1], a1 = x[2], b1 = x[3];
  float a2 = x[4], b2 = x[5], a3 = x[6], b3 = x[7];
  x[0] = a0 * f0.x - b0 * f0.y; x[1] = a0 * f0.y + b0 * f0.x;
  x[2] = a1 * f0.z - b1 * f0.w; x[3] = a1 * f0.w + b1 * f0.z;
  x[4] = a2 * f1.x - b2 * f1.y; x[5] = a2 * f1.y + b2 * f1.x;
  x[6] = a3 * f1.z - b3 * f1.w; x[7] = a3 * f1.w + b3 * f1.z;
}


// ---------------- Hopper wgmma helpers (verify kernel) ----------------
// K-major / MN-major canonical layouts with 128-byte swizzle: rows of 128 B, 8-row groups 1024 B apart.
__device__ __forceinline__ unsigned long long gdesc(u32 addr) {
  return (unsigned long long)((addr & 0x3FFFF) >> 4) | (1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) |
         (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void fence_acc(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
// make every P fragment exist (in its own registers) before the PV wgmma chain is issued
__device__ __forceinline__ void fence_frag16(u32 (&r)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(r[i][j])::"memory");
}
__device__ __forceinline__ void fence_frag8(u32 (&r)[2][4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(r[i][j])::"memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
// S[64x64] (+)= Q[64x32] K[64x32]^T, both e4m3 K-major in shared memory
__device__ __forceinline__ void wgmma_qk(float* d, unsigned long long da, unsigned long long db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(da), "l"(db), "r"(acc));
}
// the same two wgmmas with the descriptors given as (lo, hi) 32-bit halves (only lo changes between tiles)
__device__ __forceinline__ void wgmma_qk_lh(float* d, u32 alo, u32 ahi, u32 blo, u32 bhi, int acc) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 da, db;\nsetp.ne.b32 p, %36, 0;\nmov.b64 da, {%32, %33};\nmov.b64 db, {%34, %35};\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "r"(acc));
}
__device__ __forceinline__ void wgmma_pv72_lh(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 blo, u32 bhi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, 1, 0;\nmov.b64 db, {%40, %41};\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, db, p, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(blo), "r"(bhi));
}
// O[64x72] += P[64x32] (e4m3 registers, FA3 key order) [V | 1]^T[72x32] (e4m3, K-major, 64B swizzle in shared memory)
__device__ __forceinline__ void wgmma_pv72_e4m3(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 blo, u32 bhi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, 1, 0;\nmov.b64 db, {%40, %41};\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, db, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void ldsm_x4_t(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 a, u32 r0, u32 r1, u32 r2, u32 r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
  u32 r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
// O[64x64] += P[64x16] (f16 registers) V[16x64] (f16, MN-major in shared memory)
__device__ __forceinline__ void wgmma_pv(float* d, u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}


// O[64x72] += P[64x16] (f16 registers) [V | 1][16x72] (f16, MN-major in shared memory; column 64 = ones)
__device__ __forceinline__ void wgmma_pv72(float* d, u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
// four e4m3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi)
__device__ __forceinline__ void f8x4_f16x4(u32 x, u32& lo, u32& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}


// ---------------- cluster / shared helpers ----------------
__device__ __forceinline__ u32 cluster_ctarank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ u32 cluster_nctarank() { u32 r; asm volatile("mov.u32 %0, %%cluster_nctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ u32 fast_udiv(u32 num, u32 den) {
  u32 q = (u32)((float)num * rcp_f32((float)den));
  q -= (q * den > num);
  q += ((q + 1u) * den <= num);
  return q;
}
__device__ __forceinline__ u32 div_ncl_magic(int ncl) {
  return (u32)(rcp_f32((float)ncl) * 1048576.f + 0.9375f);
}
__device__ __forceinline__ int div_ncl(int x, u32 mncl) {
  return (int)(((u32)x * mncl) >> 20);
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ u32 mapa_shared(u32 a, u32 rank) {
  u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ float ld_dsmem(u32 a) { float v; asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a)); return v; }
__device__ __forceinline__ void st_dsmem2(u32 a, float x, float y) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n" :: "r"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ float2 ld_dsmem2(u32 a) {
  float2 v; asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a)); return v;
}

#define KARGS const u16* __restrict__ qkv, const i64* __restrict__ positions, const i64* __restrict__ cache_loc, \
    const int* __restrict__ seq_lens, const int* __restrict__ page_table, u8* __restrict__ k_cache, \
    u8* __restrict__ v_cache, const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p, \
    const float* __restrict__ inv_freq, float* __restrict__ part_o, float* __restrict__ part_ml, \
    int* __restrict__ meta, u16* __restrict__ out, int B, int Hkv, int qkv_stride, int maxp, int log2P, \
    int window, int rope, float qk_scale, float eps
#define KPASS qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale_p, v_scale_p, inv_freq, \
    part_o, part_ml, meta, out, B, Hkv, qkv_stride, maxp, log2P, window, rope, qk_scale, eps

// exclusive offsets of each request's attended range in the flattened token space -> sOff[0..B]
template <int NTH>
__device__ __forceinline__ void scan_offsets(const int* __restrict__ seq_lens, int* sOff, int* sW, int B, int L,
                                             int window, int hp = -1, int* meta = nullptr) {
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int kseg = (hp >= 0 && B > 1) ? (L == 8 ? 9 : 3) : 0;
  const int G = (int)gridDim.x;
  if (B <= 32) {
    if (warp == 0) {
      int n = 0, nr = 0;
      if (lane < B) {
        const int s = seq_lens[lane];
        nr = s + L - (window ? max(0, s - window + 1) : 0);
        if (hp >= 0) nr = (nr + TILE - 1) & ~(TILE - 1);
        n = nr + ((lane + 1 < B && (i64)s * B >= (i64)G * 1024) ? kseg * TILE : 0);
      }
      int x = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (lane < B) sOff[lane + 1] = x;
      if (lane == 0) sOff[0] = 0;
      if (hp >= 0) {
        const int total = __shfl_sync(0xffffffffu, x, B - 1);
        const int ttot = total >> 6, cta = (int)blockIdx.x;
        const int quo = (int)fast_udiv((u32)ttot, (u32)G), rem = ttot - quo * G;
        const int tc0 = cta * quo + min(cta, rem);
        const int tc1 = tc0 + quo + (cta < rem ? 1 : 0);
        const int s0 = x - n;
        const int c0 = tc0 << 6, c1 = tc1 << 6;
        const u32 m_hi = __ballot_sync(0xffffffffu, lane < B && s0 + nr > c0);
        const u32 m_lo = __ballot_sync(0xffffffffu, lane < B && s0 < c1);
        if (lane == 0) {
          sW[0] = c0;
          sW[1] = c1;
          sW[2] = __ffs(m_hi) - 1;
          sW[3] = 31 - __clz(m_lo);
        }
      }
    }
    __syncthreads();
    return;
  }
  int carry = 0;
  for (int base = 0; base < B; base += NTH) {
    int bb = base + tid, n = 0;
    if (bb < B) {
      int s = seq_lens[bb];
      int st = window ? max(0, s - window + 1) : 0;
      n = s + L - st;
      if (hp >= 0) {
        n = (n + TILE - 1) & ~(TILE - 1);
        if (bb + 1 < B && (i64)s * B >= (i64)G * 1024) n += kseg * TILE;
      }
    }
    int x = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    if (lane == 31) sW[tid >> 5] = x;
    __syncthreads();
    int add = carry;
    for (int w = 0; w < (tid >> 5); ++w) add += sW[w];
    if (bb < B) sOff[bb + 1] = x + add;
#pragma unroll
    for (int w = 0; w < NTH / 32; ++w) carry += sW[w];
    __syncthreads();
  }
  if (tid == 0) sOff[0] = 0;
  __syncthreads();
  if (hp >= 0) {
    if (tid == 0) {
      const int total = sOff[B];
      const int ttot = total >> 6, cta = (int)blockIdx.x;
      const int quo = (int)fast_udiv((u32)ttot, (u32)G), rem = ttot - quo * G;
      const int tc0 = cta * quo + min(cta, rem);
      const int tc1 = tc0 + quo + (cta < rem ? 1 : 0);
      const int c0 = tc0 << 6, c1 = tc1 << 6;
      sW[0] = c0;
      sW[1] = c1;
      if (c0 < c1) {
        int blo = 0;
        while (blo + 1 < B) {
          const int s = seq_lens[blo], nr = (s + L + TILE - 1) & ~(TILE - 1);
          if (sOff[blo] + nr > c0) break;
          ++blo;
        }
        int bla = blo;
        while (bla + 1 < B && sOff[bla + 1] < c1) ++bla;
        sW[2] = blo;
        sW[3] = bla;
      }
    }
    __syncthreads();
  }
}

// rows of sRed ([ROWS][68]: O[64], max, sum) -> the partial of slot
template <int ROWS, int NTH>
__device__ __forceinline__ void write_partials(const float* sRed, float* __restrict__ part_o,
                                               float* __restrict__ part_ml, int slot, int npairs, int hp) {
  float* po = part_o + (size_t)(slot * npairs + hp) * ROWS * 64;
  float* pml = part_ml + (size_t)(slot * npairs + hp) * ROWS * 2;
  for (int i = threadIdx.x; i < ROWS * 16; i += NTH) {
    const int row = i >> 4, q = i & 15;
    *(float4*)(po + row * 64 + q * 4) = *(const float4*)(sRed + row * 68 + q * 4);
  }
  for (int row = threadIdx.x; row < ROWS; row += NTH)
    *(float2*)(pml + row * 2) = make_float2(sRed[row * 68 + 64], sRed[row * 68 + 65]);
}

// cluster of CL CTAs (one request): merge the CTAs' sRed rows over DSMEM, rmsnorm, sigmoid(gate), bf16 out
template <int L, int CL, int NTH>
__device__ __forceinline__ void cluster_out(const float* sRed, int b, int hp, int Hq, int Hkv,
                                            const u16* __restrict__ qkv, int qkv_stride, u16* __restrict__ out,
                                            float vscale, float eps) {
  constexpr int ROWS = 16 * L;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rank = (int)cluster_ctarank();
  for (int i = warp; i < ROWS / CL; i += NTH / 32) {
    const int row = rank + CL * i;
    const int kh = row / (8 * L), r = row % (8 * L), j = r >> 3, gq = r & 7;
    const int h = hp * 16 + kh * 8 + gq;
    const size_t tok = (size_t)b * L + j;
    const u32 gw = *(const u32*)(qkv + tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + 2 * lane);
    const u32 base = smem_u32(sRed + row * 68);
    float mm[CL], ll[CL];
    float2 oo[CL];
#pragma unroll
    for (int c = 0; c < CL; ++c) {
      const u32 a = mapa_shared(base, c);
      mm[c] = ld_dsmem(a + 256);
      ll[c] = ld_dsmem(a + 260);
      oo[c] = ld_dsmem2(a + 8 * lane);
    }
    float M = mm[0];
#pragma unroll
    for (int c = 1; c < CL; ++c) M = fmaxf(M, mm[c]);
    const float Mu = (M == -INFINITY) ? 0.f : M;
    float lsum = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int c = 0; c < CL; ++c) {
      const float w = ex2(mm[c] - Mu);
      lsum += w * ll[c];
      o0 += w * oo[c].x;
      o1 += w * oo[c].y;
    }
    const float inv = vscale * rcp_f32(lsum);
    o0 *= inv;
    o1 *= inv;
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
    const float y0 = o0 * rs * sigm(bf_lo(gw));
    const float y1 = o1 * rs * sigm(bf_hi(gw));
    *(u32*)(out + (tok * Hq + h) * 64 + 2 * lane) = pack_bf16(y0, y1);
  }
}

// new key/value rows of the block (norm, rope, quantize): row (kind, kh) of token j, 8 threads x 8 dims each
__device__ __forceinline__ void new_kv_row(uint4 raw, int kind, int jj, int cc, const float* sCS, int rope, float eps,
                                           float kscale, float vscale, uint2& packed) {
  float x[8];
  unpack8(raw, x);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  if (kind == 0) {
    const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= r;
    if (rope) rope8_cs(x, sCS + jj * 64, cc);
  }
  const float inv = rcp_f32(kind ? vscale : kscale);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= inv;
  packed.x = pack_e4m3(x[0], x[1], x[2], x[3]);
  packed.y = pack_e4m3(x[4], x[5], x[6], x[7]);
}

// ======================= verify (8 query tokens): wgmma, 2 warpgroups = 2 kv heads =======================
template <int STAGES, bool P1, int CL>
__device__ __forceinline__ void ver_body(KARGS) {
  constexpr int L = 8;
  constexpr int ROWS = 128;
  constexpr int NTV = 256;
  extern __shared__ u8 smem_raw[];
  u8* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  u8* sK = smem;                         // [STAGES][64 tok][128 B] e4m3, 128B swizzle
  u8* sV = sK + STAGES * STAGE_BYTES;
  u8* sQ = sV + STAGES * STAGE_BYTES;    // [64 rows][128 B] e4m3 (head kh at byte 64*kh), 128B swizzle
  u8* sVh = sQ + 8192;                   // [2][64 tok][64] f16, 128B swizzle
  u8* sOnes = sVh + 16384;               // ones column of [V | 1]
  float* sCS = (float*)(sOnes + 2048);   // [8][32][2]
  int* sPg = (int*)(sCS + L * 64);       // [RING][64]
  u8* sNew = (u8*)(sPg + RING * 64);     // [2][8][128] the block's new K and V rows
  int* sOff = (int*)(sNew + 2048);
  float* sRed = (float*)smem;            // after the loop: [128][68]
  __shared__ int sW[8];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int kh = tid >> 7, wtid = tid & 127, w4 = warp & 3;
  const int hp = blockIdx.y, npairs = gridDim.y;
  const int Hq = 8 * Hkv;
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  const float csc = qk_scale * kscale * 1.4426950408889634f;

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int ci = tid + 256 * i;
    const int r = (ci >> 3) & 7, phys = ci & 7;
    *(uint4*)(sOnes + ci * 16) = ((phys ^ r) == 0) ? make_uint4(0x3C00u, 0u, 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
  }

  const size_t row_bytes = (size_t)Hkv * 64;
  const u32 rowb = (u32)Hkv * 64u;
  const int cc = tid & 7, crow = tid >> 3;  // copy mapping: chunk, rows crow and crow + 32
  const u8* kg = k_cache + hp * 128 + cc * 16;
  const u8* vg = v_cache + hp * 128 + cc * 16;
  const int cp_off = crow * 128 + ((cc ^ (crow & 7)) << 4);
  const int vtok = wtid >> 1, vhalf = wtid & 1;
  const int vrd0 = vtok * 128 + (((4 * kh + 2 * vhalf) ^ (vtok & 7)) << 4);
  const int vrd1 = vtok * 128 + (((4 * kh + 2 * vhalf + 1) ^ (vtok & 7)) << 4);
  u8* vwr = sVh + kh * 8192 + vtok * 128;
  const int vw0 = ((4 * vhalf + 0) ^ (vtok & 7)) << 4, vw1 = ((4 * vhalf + 1) ^ (vtok & 7)) << 4;
  const int vw2 = ((4 * vhalf + 2) ^ (vtok & 7)) << 4, vw3 = ((4 * vhalf + 3) ^ (vtok & 7)) << 4;
  const unsigned long long dQ = gdesc(smem_u32(sQ) + 64 * kh);
  const unsigned long long dK = gdesc(smem_u32(sK) + 64 * kh);
  const u32 vh_addr = smem_u32(sVh + kh * 8192);
  const unsigned long long dV = gdesc(vh_addr) - (1ull << 16) +
                                ((unsigned long long)((smem_u32(sOnes) - vh_addr) >> 4) << 16);

  auto segment = [&](int b, int seq, int p0, int p1) {
    const int* pt = page_table + (size_t)b * maxp;
    const int ntiles = (p1 - p0 + TILE - 1) >> 6;
    auto issue_pages = [&](int k) {
      if (k < ntiles) {
        const int tp = p0 + k * TILE;
        if (P1) {
          if (tid < min(TILE, p1 - tp)) cp_async4(smem_u32(sPg + (k & (RING - 1)) * 64 + tid), pt + tp + tid);
        } else {
          const int fp = tp >> log2P, n = ((min(tp + TILE, p1) - 1) >> log2P) - fp + 1;
          if (tid < n) cp_async4(smem_u32(sPg + (k & (RING - 1)) * 64 + tid), pt + fp + tid);
        }
      }
    };
    auto issue = [&](int k, int sidx) {
      const int tp = p0 + k * TILE;
      const int* pg = sPg + (k & (RING - 1)) * 64;
      u8* dk = sK + sidx * STAGE_BYTES + cp_off;
      const u32 dst = smem_u32(dk);
      if (P1 && tp + TILE <= min(p1, seq)) {  // interior tile: every row is a cached row
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const size_t src = (size_t)(u32)pg[crow + 32 * i] * rowb;
          cp_async16(dst + i * 4096, kg + src, 16);
          cp_async16(dst + i * 4096 + STAGES * STAGE_BYTES, vg + src, 16);
        }
        return;
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int row = crow + 32 * i;
        const int p = tp + row;
        if (p >= seq && p < p1) {
          const int jn = p - seq;
          *(uint4*)(dk + i * 4096) = *(const uint4*)(sNew + jn * 128 + cc * 16);
          *(uint4*)(dk + i * 4096 + STAGES * STAGE_BYTES) = *(const uint4*)(sNew + 1024 + jn * 128 + cc * 16);
        } else {
          const bool ok = p < p1;
          int prow = 0;
          if (ok) prow = P1 ? pg[row] : (pg[(p >> log2P) - (tp >> log2P)] << log2P) + (p & ((1 << log2P) - 1));
          const size_t src = (size_t)(u32)prow * rowb;
          cp_async16(dst + i * 4096, kg + src, ok ? 16 : 0);
          cp_async16(dst + i * 4096 + STAGES * STAGE_BYTES, vg + src, ok ? 16 : 0);
        }
      }
    };

#pragma unroll 1
    for (int k = 0; k < PA; ++k) issue_pages(k);
    cp_commit();
    // raw loads first: queries (4 rows per thread), the new rows owned by this slice
    uint4 qraw[4];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int rid = pass * 32 + crow;
      const int qkh = rid >> 6, r = rid & 63, j = r >> 3, gq = r & 7;
      qraw[pass] = *(const uint4*)(qkv + (size_t)(b * L + j) * qkv_stride + (hp * 16 + qkh * 8 + gq) * 64 + cc * 8);
    }
    const int njj = crow >> 2, nkind = crow & 1, nkh = (crow >> 1) & 1;
    const bool nact = (seq + njj >= p0) && (seq + njj < p1);
    uint4 nraw = make_uint4(0, 0, 0, 0);
    if (nact) nraw = *(const uint4*)(qkv + (size_t)(b * L + njj) * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + cc * 8);
    if (rope) {
      {
        const int j = tid >> 5, f = tid & 31;
        float a = (float)positions[b * L + j] * inv_freq[f];
        float sn, cs;
        fast_sincosf(a, &sn, &cs);
        *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
      }
      __syncthreads();
    }
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int rid = pass * 32 + crow;
      const int qkh = rid >> 6, r = rid & 63, j = r >> 3;
      float x[8];
      unpack8(qraw[pass], x);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= rs;
      if (rope) rope8_cs(x, sCS + j * 64, cc);
      uint2 wv;
      wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
      wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
      *(uint2*)(sQ + r * 128 + (((4 * qkh + (cc >> 1)) ^ (r & 7)) << 4) + (cc & 1) * 8) = wv;
    }
    {
      uint2 wv;
      new_kv_row(nraw, nkind, njj, cc, sCS, rope, eps, kscale, vscale, wv);
      if (nact) {
        *(uint2*)(sNew + nkind * 1024 + njj * 128 + nkh * 64 + cc * 8) = wv;
        u8* dst = (nkind ? v_cache : k_cache) + (size_t)cache_loc[b * L + njj] * row_bytes + (hp * 2 + nkh) * 64 + cc * 8;
        *(uint2*)dst = wv;
      }
    }
    cp_wait<0>();
    fence_async_smem();
    __syncthreads();
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {
      if (k < ntiles) issue(k, k);
      cp_commit();
    }

    int qlo[2], qhi[2];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int jq = 2 * w4 + hf;
      qhi[hf] = seq + jq;
      qlo[hf] = window ? seq + jq - window + 1 : 0;
    }
    float m_run[2] = {-INFINITY, -INFINITY};
    float o[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;

    int sidx = 0;
#pragma unroll 1
    for (int k = 0; k < ntiles; ++k) {
      cp_wait<STAGES - 2>();
      fence_async_smem();
      __syncthreads();
      issue_pages(k + PA);
      if (k + STAGES - 1 < ntiles) issue(k + STAGES - 1, sidx == 0 ? STAGES - 1 : sidx - 1);
      cp_commit();
      {
        const u8* vst = sV + sidx * STAGE_BYTES;
        const uint4 v0 = *(const uint4*)(vst + vrd0);
        const uint4 v1 = *(const uint4*)(vst + vrd1);
        wg_wait<0>();  // the previous tile's PV has finished reading sVh
        fence_acc<36>(o);
        uint4 h;
        f8x4_f16x4(v0.x, h.x, h.y); f8x4_f16x4(v0.y, h.z, h.w); *(uint4*)(vwr + vw0) = h;
        f8x4_f16x4(v0.z, h.x, h.y); f8x4_f16x4(v0.w, h.z, h.w); *(uint4*)(vwr + vw1) = h;
        f8x4_f16x4(v1.x, h.x, h.y); f8x4_f16x4(v1.y, h.z, h.w); *(uint4*)(vwr + vw2) = h;
        f8x4_f16x4(v1.z, h.x, h.y); f8x4_f16x4(v1.w, h.z, h.w); *(uint4*)(vwr + vw3) = h;
      }
      float s[32];
      const unsigned long long dKs = dK + (unsigned long long)((sidx * STAGE_BYTES) >> 4);
      fence_acc<32>(s);
      wg_fence();
      wgmma_qk(s, dQ, dKs, 0);
      wgmma_qk(s, dQ + 2, dKs + 2, 1);
      wg_commit();
      fence_acc<32>(s);
      fence_async_smem();
      bar_named(1 + kh, 128);
      wg_wait<0>();
      fence_acc<32>(s);

      const int tpos0 = p0 + k * TILE;
      if ((tpos0 + TILE > p1) || (tpos0 + TILE > seq + 1) || (window && tpos0 < seq + L - window)) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int pos = tpos0 + 8 * j + 2 * t + (e & 1);
            const int hf = e >> 1;
            const bool ok = pos < p1 && pos >= qlo[hf] && pos <= qhi[hf];
            if (!ok) s[4 * j + e] = -INFINITY;
          }
      }
      float m_new[2];
      bool grow = false;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        float t8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) t8[j] = fmaxf(s[4 * j + 2 * hf], s[4 * j + 2 * hf + 1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) t8[j] = fmaxf(t8[j], t8[j + 4]);
        float mx = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        m_new[hf] = fmaxf(m_run[hf], mx * csc);
        grow |= m_new[hf] > m_run[hf];
      }
      if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const float mu = (m_new[hf] == -INFINITY) ? 0.f : m_new[hf];
          const float corr = ex2(m_run[hf] - mu);
          m_run[hf] = m_new[hf];
#pragma unroll
          for (int nt = 0; nt < 9; ++nt) {
            o[4 * nt + 2 * hf] *= corr;
            o[4 * nt + 2 * hf + 1] *= corr;
          }
        }
      }
      const float bias0 = 8.f - ((m_run[0] == -INFINITY) ? 0.f : m_run[0]);
      const float bias1 = 8.f - ((m_run[1] == -INFINITY) ? 0.f : m_run[1]);
      u32 pa[4][4];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        pa[j >> 1][2 * (j & 1)] = pack_f16(ex2(fmaf(s[4 * j], csc, bias0)), ex2(fmaf(s[4 * j + 1], csc, bias0)));
        pa[j >> 1][2 * (j & 1) + 1] =
            pack_f16(ex2(fmaf(s[4 * j + 2], csc, bias1)), ex2(fmaf(s[4 * j + 3], csc, bias1)));
      }
      fence_acc<36>(o);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        wgmma_pv72(o, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], dV + (unsigned long long)(kk * (2048 >> 4)));
      wg_commit();
      fence_acc<36>(o);
      sidx = (sidx == STAGES - 1) ? 0 : sidx + 1;
    }
    wg_wait<0>();
    fence_acc<36>(o);
    cp_wait<0>();
    __syncthreads();  // stages are free: sRed aliases them
    const float l0 = __shfl_sync(0xffffffffu, o[32], lane & ~3);
    const float l1 = __shfl_sync(0xffffffffu, o[34], lane & ~3);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int row = kh * 64 + 16 * w4 + 8 * hf + g;
      float* d = sRed + row * 68;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) *(float2*)(d + 8 * nt + 2 * t) = make_float2(o[4 * nt + 2 * hf], o[4 * nt + 2 * hf + 1]);
      if (t == 0) { d[64] = m_run[hf]; d[65] = hf ? l1 : l0; }
    }
    __syncthreads();
  };

  if constexpr (CL > 1) {
    const int b = blockIdx.x / CL, rank = blockIdx.x % CL;
    const int seq = seq_lens[b];
    const int st = window ? max(0, seq - window + 1) : 0;
    const int n = seq + L - st;
    const int chunk = (((n + CL - 1) >> 4) + 15) & ~15;
    segment(b, seq, st + min(n, rank * chunk), st + min(n, rank * chunk + chunk));
    cluster_sync();
    cluster_out<L, CL, NTV>(sRed, b, hp, Hq, Hkv, qkv, qkv_stride, out, vscale, eps);
    cluster_sync();
  } else {
    scan_offsets<NTV>(seq_lens, sOff, sW, B, L, window);
    const int total = sOff[B];
    int tpc = (total + gridDim.x - 1) / gridDim.x;
    tpc = (tpc + TILE - 1) / TILE * TILE;
    if (blockIdx.x == 0 && hp == 0) {
      for (int bb = tid; bb < B; bb += NTV) {
        int f = sOff[bb] / tpc, l2 = (sOff[bb + 1] - 1) / tpc;
        meta[2 * bb] = f + bb;
        meta[2 * bb + 1] = l2 - f + 1;
      }
    }
    const int c0 = blockIdx.x * tpc, c1 = min(c0 + tpc, total);
    if (c0 >= c1) return;
    int blo = 0, bhi = B - 1;
    while (blo < bhi) {
      int mid = (blo + bhi + 1) >> 1;
      if (sOff[mid] <= c0) blo = mid; else bhi = mid - 1;
    }
    for (int b = blo; b < B && sOff[b] < c1; ++b) {
      const int seq = seq_lens[b];
      const int st = window ? max(0, seq - window + 1) : 0;
      segment(b, seq, st + max(c0, sOff[b]) - sOff[b], st + min(c1, sOff[b + 1]) - sOff[b]);
      write_partials<ROWS, NTV>(sRed, part_o, part_ml, blockIdx.x + b, npairs, hp);
      __syncthreads();
    }
  }
}
template <bool P1> __global__ void __launch_bounds__(256, 2) attn_ver(KARGS) { ver_body<4, P1, 1>(KPASS); }
template <bool P1> __global__ void __launch_bounds__(256, 2) __cluster_dims__(8, 1, 1) attn_ver_cl(KARGS) {
  ver_body<4, P1, 8>(KPASS);
}

// ============ verify, warp-specialized: 4 consumer warpgroups (2 per kv head, alternating tiles) + 1 producer ====
// The producer warpgroup gathers each tile's K/V rows with cp.async into a VP_ST-stage ring and signals full[stage] as
// its copies land. Consumer warpgroup (kh, par) takes the tiles of parity par: converts its head's V to f16
// (MN-major B of the PV wgmma), runs QK / online softmax / PV, and releases the stage. The two warpgroups of a
// head merge their partials through shared memory at the end of each slice.
#define VP_ST 8     // K/V stages (even: stage parity = tile parity)
#define VP_ST_HS 6  // head-split cluster mode: smaller receive buffer leaves room for more stages
#define HS_DIRECT_MAX 4  // HS clusters up to this size push per-warpgroup records (no in-CTA merge)
#define VP_THREADS 640
#define VP_PA 8     // page entries are fetched this many tiles ahead of their rows
#define VP_RING 16
__device__ __forceinline__ void mbar_init(u32 a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n)); }
template <int OFF> __device__ __forceinline__ void mbar_arrive_one(u32 a) {
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\n@p mbarrier.arrive.shared::cta.b64 _, [%0 + %1];\n}\n"
               :: "r"(a), "n"(OFF) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 a, int parity) {
  u32 ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void rope8_pos(float* x, float pos, const float* __restrict__ inv_freq, int cc) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float sn, cs;
    sincosf(pos * inv_freq[cc * 4 + i], &sn, &cs);
    const float a = x[2 * i], b = x[2 * i + 1];
    x[2 * i] = a * cs - b * sn;
    x[2 * i + 1] = a * sn + b * cs;
  }
}

// CLU: one request per thread-block cluster (sliding windows; cluster size chosen at launch): the cluster's CTAs
// split the window, merge over DSMEM and write the gated output. Otherwise stream-K slices + attn_combine.
// HS (with CLU): the two kv heads of a pair go to separate clusters (blockIdx.y = 2 * pair + head); the four consumer
// warpgroups then all serve one head and take tiles of four parities (small batches: one tile each).
// ONE (one request on a full layer, stream-K grid): CTA c takes tiles c, c + G, c + 2G, ... of [0, seq + L), so its
// first page entries are requested while seq_lens is in flight (the table width only bounds those early requests)
// e4m3 P of attn_vp: P = 2^(s - m + VP_PB) with the reference max m moved only when a score exceeds it by VP_PT
// (log2), so P <= 2^8.8 < 448; FA3 uses offset 8 with an exact max (P <= 256)
#define VP_PB 5.f
#define VP_PT 3.8f
template <bool P1, bool CLU, bool HS, bool ONE = false> __global__ void __launch_bounds__(VP_THREADS, 1) attn_vp(KARGS) {
  constexpr int L = 8;
  const int TSTR = ONE ? (int)gridDim.x * TILE : TILE;  // distance between this CTA's consecutive tiles
  constexpr int ST = CLU ? (HS ? VP_ST_HS : 4) : VP_ST;   // K/V stages
  extern __shared__ u8 smem_raw[];
  u8* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  u8* sK = smem;                           // [ST][64 tok][128 B] e4m3, 128B swizzle (both heads)
  u8* sV8 = sK + ST * STAGE_BYTES;         // [ST][64 tok][128 B] e4m3, same layout
  u8* sVh = sV8 + ST * STAGE_BYTES;        // [4 warpgroups][64 tok][64] f16, 128B swizzle (MN-major B of PV)
  float* sMrg_early = (float*)(sVh + (ONE ? 2 : 4) * 8192);
  u8* sOnes = ONE ? (u8*)(sMrg_early + 2 * 64 * 68) : (sVh + 4 * 8192);  // ones column of [V | 1]
  u8* sQ = sOnes + ((CLU || ONE) ? 2048 : 8192);    // [64 rows][128 B] e4m3 (head kh at byte 64*kh), 128B swizzle
  int* sPg = (int*)(sQ + 8192);                      // [RING][64] page entries
  float* sMrg = ONE ? sMrg_early : (float*)(sPg + VP_RING * 64);        // [2 heads][64 rows][68]: partials of the par = 1 warpgroups
  float* sRecv = (float*)(sPg + VP_RING * 64) + (ONE ? 0 : 2 * 64 * 68);  // CLU: [ncl][rpc] 144-byte records pushed by the cluster's CTAs
  // HS with small clusters: every warpgroup pushes its own records into [sMrg, sGate) (<= 4 * 4 * 16 records)
  constexpr bool direct = HS;
  u16* sGate = (u16*)((u8*)sRecv + (CLU ? (HS ? 42 : 144) * 144 : 0));  // CLU: [rpc][64] gate logits of own rows
  float* sCS = (float*)(sGate + (CLU ? 64 * 64 : 0));  // CLU: [8 tokens][32 freqs] (cos, sin) of the RoPE angles
  const u32 bar0 = smem_u32(sCS + (CLU ? 512 : 0));    // full[ST], ekv[ST], newr, gate, cs: 8 B each
  int* sOff = (int*)(sCS + (CLU ? 512 : 0) + 2 * (2 * ST + 3));
  __shared__ int sW[VP_THREADS / 32];
  auto full = [&](int s) { return bar0 + 8 * s; };
  auto ekv = [&](int s) { return bar0 + 8 * (ST + s); };
  const u32 newr = bar0 + 8 * (2 * ST), gbar = bar0 + 8 * (2 * ST + 1), csb = bar0 + 8 * (2 * ST + 2);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int NPAR = HS ? 4 : 2;   // tile parities: consumer warpgroups per head
  constexpr int NR = HS ? 64 : 128;  // query rows of this CTA (HS: one kv head)
  const int hp = HS ? blockIdx.y >> 1 : blockIdx.y, npairs = HS ? gridDim.y >> 1 : gridDim.y;
  const int khc = HS ? (int)(blockIdx.y & 1) : 0;
  const int Hq = 8 * Hkv;
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  const u32 rowb = (u32)Hkv * 64u;
  const size_t row_bytes = (size_t)Hkv * 64;

  int b_first = 0, b_last = 0, c0 = 0, c1 = 0, rank = 0, ncl = 1;
  u32 mncl = 0;
  if constexpr (CLU) {
    rank = (int)cluster_ctarank();
    ncl = (int)cluster_nctarank();
    mncl = div_ncl_magic(ncl);
    b_first = b_last = div_ncl((int)blockIdx.x, mncl);
  }
  // CLU or ONE: the slice's request is known up front, so the consumers load their raw queries / new rows before setup
  uint4 pre_q[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)}, pre_n = make_uint4(0, 0, 0, 0);
  int pre_seq = 0;
  if constexpr (CLU || ONE) {
    const int bq = CLU ? b_first : 0;
    if constexpr (ONE) {
      if (warp >= 16) {
        const int wtid = tid & 127, wlen = maxp << log2P;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int e = wtid + 128 * i, kt = e >> 6, r = e & 63, tp = blockIdx.x * TILE + kt * TSTR;
          int* dst = sPg + kt * 64 + r;
          if (P1) {
            cp_async4_p(smem_u32(dst), page_table + tp + r, tp + r < wlen);
          } else if (tp < wlen) {
            const int fp = tp >> log2P, np = ((min(tp + TILE, wlen) - 1) >> log2P) - fp + 1;
            cp_async4_p(smem_u32(dst), page_table + fp + r, r < np);
          }
          cp_commit(); cp_commit();
        }
      }
    }
    pre_seq = seq_lens[bq];
    if constexpr (CLU) {
      if (warp >= 16) {
        const int wtid = tid & 127;
        const int st = window ? max(0, pre_seq - window + 1) : 0, n = pre_seq + L - st;
        const int chunk = (div_ncl(n + ncl - 1, mncl) + TILE - 1) & ~(TILE - 1);
        const int p0 = st + min(n, rank * chunk), p1 = st + min(n, rank * chunk + chunk);
        const int* pt = page_table + (size_t)b_first * maxp;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int e = wtid + 128 * i, kt = e >> 6, r = e & 63, tp = p0 + kt * TILE;
          int* dst = sPg + kt * 64 + r;
          if (P1) {
            cp_async4_p(smem_u32(dst), pt + tp + r, tp + r < p1);
          } else if (tp < p1) {
            const int fp = tp >> log2P, np = ((min(tp + TILE, p1) - 1) >> log2P) - fp + 1;
            cp_async4_p(smem_u32(dst), pt + fp + r, r < np);
          }
          cp_commit(); cp_commit();
        }
      }
    }
    if (warp < 16) {
      asm volatile("griddepcontrol.wait;\n" : "+l"(qkv) :: "memory");
      const int cw = warp >> 2, kh = HS ? khc : cw & 1, par = HS ? cw : cw >> 1, wtid = tid & 127, cc = wtid & 7;
      const int rr = CLU ? (((wtid >> 3) & ~7) | (((wtid >> 3) & 1) << 2) | ((wtid >> 4) & 3)) : (wtid >> 3);
#pragma unroll
      for (int pass = 0; pass < (HS ? 1 : 2); ++pass) {
        const int r = (HS ? 16 : 32) * par + pass * 16 + rr;
        pre_q[pass] = *(const uint4*)(qkv + (size_t)(bq * L + (r >> 3)) * qkv_stride + (hp * 16 + kh * 8 + (r & 7)) * 64 + cc * 8);
      }
      const int nr = HS ? wtid >> 3 : (kh * 128 + wtid) >> 3;
      const int njj = HS ? nr >> 1 : nr >> 2, nkind = HS ? nr & 1 : (nr >> 1) & 1, nkh = HS ? khc : nr & 1;
      if (par == 0)
        pre_n = *(const uint4*)(qkv + (size_t)(bq * L + njj) * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + cc * 8);
    }
  }



  if constexpr (CLU || ONE) {
    if (tid < 128) {
      const int r = (tid >> 3) & 7, phys = tid & 7;
      *(uint4*)(sOnes + tid * 16) = ((phys ^ r) == 0) ? make_uint4(0x3C00u, 0u, 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
    }
  } else {
    for (int ci = tid; ci < 512; ci += VP_THREADS) {
      const int r = (ci >> 3) & 7, phys = ci & 7;
      *(uint4*)(sOnes + ci * 16) = ((phys ^ r) == 0) ? make_uint4(0x3C00u, 0u, 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(full(s), 128); mbar_init(ekv(s), HS ? 4 : 8); }
    mbar_init(newr, 512);
    mbar_init(gbar, 128);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // this CTA's slices: requests b_first..b_last, request b covering positions range(b) = [p0, p1)
  if constexpr (CLU) {
    __syncthreads();
  } else if constexpr (ONE) {
    __syncthreads();  // mbarrier/ones initialization before producer and consumer use
  } else {
    scan_offsets<VP_THREADS>(seq_lens, sOff, sW, B, L, 0, hp, meta);
    c0 = sW[0];
    c1 = sW[1];
    if (c0 >= c1) return;
    b_first = sW[2];
    b_last = sW[3];
  }
  auto range = [&](int b, int seq, int& p0, int& p1) {
    if constexpr (CLU) {
      const int st = window ? max(0, seq - window + 1) : 0;
      const int n = seq + L - st, chunk = (div_ncl(n + ncl - 1, mncl) + TILE - 1) & ~(TILE - 1);
      p0 = st + min(n, rank * chunk);
      p1 = st + min(n, rank * chunk + chunk);
    } else if constexpr (ONE) {
      p0 = blockIdx.x * TILE;
      p1 = seq + L;
    } else {
      p0 = max(c0, sOff[b]) - sOff[b];
      p1 = min(min(c1, sOff[b + 1]) - sOff[b], seq + L);
    }
  };
  // tiles of [p0, p1) at p0, p0 + TSTR, ...
  auto count_tiles = [&](int p0, int p1) { return ONE ? max(0, (p1 - p0 + TSTR - 1) / TSTR) : (p1 - p0 + TILE - 1) / TILE; };

  if (warp >= 16) {
    // ---------------- producer warpgroup: chunk cc of rows rp, rp + 16, rp + 32, rp + 48 of every tile ----------------
    // (8 threads per 128-byte row: each cp.async instruction covers four whole rows). Page entries go through a
    // shared ring, VP_PA tiles ahead of their rows.
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    constexpr bool WPG = !CLU && !ONE && P1;
    const int wtid = tid & 127, pw = wtid >> 5, l16 = lane & 15, cc = wtid & 7, rp = wtid >> 3;
    const int pg_r = 64 * (lane >> 4) + 4 * pw + (l16 & 3) + 16 * (l16 >> 2);
    const int cc_kv = HS ? (4 * khc + (wtid & 3)) : cc, rp_kv = HS ? (wtid >> 2) : rp;
    constexpr int KVP = HS ? 2 : 4, RSTR = HS ? 32 : 16;
    const u32 off0 = rp_kv * 128 + ((cc_kv ^ (rp_kv & 7)) << 4);
    const u32 spg_rp = smem_u32(sPg + rp_kv), spg_wt = smem_u32(sPg + (WPG ? pg_r : wtid));
    const u8* kg = k_cache + hp * 128 + cc_kv * 16;
    const u8* vg = v_cache + hp * 128 + cc_kv * 16;

    int it = 0, seg = 0;
    for (int b = b_first; b <= b_last; ++b, ++seg) {
      const int seq = (CLU || ONE) ? pre_seq : seq_lens[b];
      int p0, p1;
      range(b, seq, p0, p1);
      const int ntiles = count_tiles(p0, p1);
      const int* pt = page_table + (size_t)b * maxp;
      auto issue_pages = [&](int k) {
        if constexpr (WPG) {
          if (((k & 1) == 0) && k < ntiles) {
            const int tp = p0 + k * TSTR;
            const u32 dst = spg_wt + ((k & (VP_RING - 1)) << 8);
            cp_async4_z(dst, pt + tp + pg_r, tp + pg_r < p1);
          }
        } else if (k < ntiles) {
          const int tp = p0 + k * TSTR;
          const u32 dst = spg_wt + ((k & (VP_RING - 1)) << 8);
          if (P1) {
            cp_async4_p(dst, pt + tp + wtid, wtid < 64 && tp + wtid < p1);
          } else {
            const int fp = tp >> log2P, n = ((min(tp + TILE, p1) - 1) >> log2P) - fp + 1;
            cp_async4_p(dst, pt + fp + wtid, wtid < n);
          }
        }
      };
      if constexpr (!CLU && !ONE) {
        if (!WPG && b > b_first) bar_named(7, 128);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int e = wtid + 128 * i, kt = WPG ? (2 * i) : (e >> 6), r = WPG ? pg_r : (e & 63);
          const int tp = p0 + kt * TILE;
          int* dst = sPg + kt * 64 + r;
          if (P1) {
            cp_async4_p(smem_u32(dst), pt + tp + r, tp + r < p1);
          } else if (tp < p1) {
            const int fp = tp >> log2P, np = ((min(tp + TILE, p1) - 1) >> log2P) - fp + 1;
            cp_async4_p(smem_u32(dst), pt + fp + r, r < np);
          }
          cp_commit(); cp_commit();
        }
      }
    if constexpr (CLU) {  // gate logits of the output rows this CTA owns: rows rank + ncl * i
      asm volatile("griddepcontrol.wait;\n" : "+l"(qkv) :: "memory");
      for (int i = rp; rank + ncl * i < NR; i += 16) {
        const int R = rank + ncl * i, r = R & 63;
        const u16* src = qkv + (size_t)(b_first * L + (r >> 3)) * qkv_stride + (Hq + 2 * Hkv) * 64 +
                         (hp * 16 + (HS ? khc : R >> 6) * 8 + (r & 7)) * 64 + cc * 8;
        cp_async16(smem_u32(sGate + i * 64 + cc * 8), src, 16);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(gbar) : "memory");
    }
      bool waited = false;
      const int k_wait = max(0, (seq - p0) >> 6);
#pragma unroll 1
      for (int k = 0; k < ntiles; ++k) {
        const int gk = it + k, s = (u32)gk % ST, tp = p0 + k * TSTR;
        cp_wait<VP_PA - 1>();
        if constexpr (WPG) __syncwarp();
        else bar_named(7, 128);  // every producer thread's page entries of tile k have landed
        const u32 pga = spg_rp + ((k & (VP_RING - 1)) << 8);
        const int* pg = sPg + (k & (VP_RING - 1)) * 64;
        int prow[KVP];
        if (P1 && tp + TILE <= p1) {
#pragma unroll
          for (int i = 0; i < KVP; ++i) prow[i] = ld_shared_i32(pga + 4 * RSTR * i);
        }
        mbar_wait(ekv(s), (((u32)gk / ST) & 1) ^ 1);
        if constexpr (ONE) {
          if (!waited && tp + TILE > seq) { mbar_wait(newr, seg & 1); waited = true; }
        } else {
          if (k == k_wait) mbar_wait(newr, seg & 1);
        }
        const u32 dko = smem_u32(sK + s * STAGE_BYTES) + off0;
        if (P1 && tp + TILE <= p1) {
          if constexpr (HS) {
            const size_t s0 = (size_t)(u32)prow[0] * rowb, s1 = (size_t)(u32)prow[1] * rowb;
            cp_async16(dko, kg + s0, 16);
            cp_async16(dko + 128 * RSTR, kg + s1, 16);
            cp_async16(dko + ST * STAGE_BYTES, vg + s0, 16);
            cp_async16(dko + ST * STAGE_BYTES + 128 * RSTR, vg + s1, 16);
          } else {
#pragma unroll
            for (int i = 0; i < KVP; ++i) {
              cp_async16(dko + i * (128 * RSTR), mad_ptr(kg, prow[i], rowb), 16);
              cp_async16(dko + ST * STAGE_BYTES + i * (128 * RSTR), mad_ptr(vg, prow[i], rowb), 16);
            }
          }
        } else {
          int prow[KVP];
#pragma unroll
          for (int i = 0; i < KVP; ++i) {
            const int r = rp_kv + RSTR * i, p = tp + r;
            prow[i] = 0;
            if (p < p1) prow[i] = P1 ? ld_shared_i32(pga + 4 * RSTR * i) : (pg[(p >> log2P) - (tp >> log2P)] << log2P) + (p & ((1 << log2P) - 1));
          }
#pragma unroll
          for (int i = 0; i < KVP; ++i) {
            const int r = rp_kv + RSTR * i;
            const bool ok = tp + r < p1;
            const size_t src = (size_t)(u32)prow[i] * rowb;
            cp_async16(dko + i * (128 * RSTR), kg + src, ok ? 16 : 0);
            cp_async16(dko + ST * STAGE_BYTES + i * (128 * RSTR), vg + src, ok ? 16 : 0);
          }
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(full(s)) : "memory");
        issue_pages(k + VP_PA);
        cp_commit();
        if constexpr (ONE) { if (k == max(0, ntiles - 6)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
      }
      if constexpr (ONE) { if (ntiles == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
      it += ntiles;
    }
    if constexpr (!ONE) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    cp_wait<0>();
    return;
  }

  // ---------------- consumers: warpgroup cw = 2 * par + kh ----------------
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int cw = __shfl_sync(0xffffffffu, warp >> 2, 0), kh = HS ? khc : cw & 1, par = HS ? cw : cw >> 1;
  const int wtid = tid & 127, w4 = warp & 3, g = lane >> 2, t = lane & 3;
  u32 fbar0 = full(0);
  const float csc = qk_scale * kscale * 1.4426950408889634f, icsc = rcp_f32(csc);
  // wgmma descriptors as 32-bit halves: hi is the 1024-byte group stride and 128B swizzle, lo the address and LBO
  const u32 dhi = (u32)(gdesc(0) >> 32);
  u32 dq_lo = (u32)gdesc(smem_u32(sQ) + 64 * kh), dk_lo = (u32)gdesc(smem_u32(sK) + 64 * kh);
  const u32 vh_addr = (ONE && cw >= 2) ? smem_u32(sMrg + kh * 1024 * 4) : smem_u32(sVh + cw * 8192);
  // V^T for this warpgroup: [72 rows][64 B] e4m3, K-major B of the FP8 PV (64B swizzle: 16-byte chunk c of row n at
  // chunk c ^ ((n >> 1) & 3)); rows 0..63 = head dims, row 64 = ones (the tensor core sums P), rows 65..71 = 0.
  // Keys are in FA3's order (logical 4u + i of a 16-key block = physical 2u + (i & 1) + 8 (i >> 1)), so that the
  // QK accumulator registers are directly the e4m3 A fragments of the PV.
  const u32 dvt_lo = ((vh_addr & 0x3FFFF) >> 4) | (1u << 16), dvt_hi = 32u | (2u << 30);
  asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(vh_addr + 4096 + 4 * wtid), "r"(wtid < 16 ? 0x38383838u : 0u) : "memory");
  // transpose: warp w4 takes dims 16 w4 .. + 15 (chunk 4 kh + w4 of the V rows). ldmatrix.trans gives thread (g, t)
  // keys 2t, 2t+1 (+8, +9) x dims 2g, 2g+1; two byte permutes make the words of dims 2g / 2g+1 x logical keys
  // 4t..4t+3; stmatrix rows: matrix type 0 = dims 2r (r < 4) / 2r+1 (r >= 4), type 1 the others (conflict-free).
  u32 vrd = smem_u32(sV8) + lane * 128 + (((4 * kh + w4) ^ (lane & 7)) << 4);
  const int vmi = lane >> 3, vrr = lane & 7, vn = 16 * w4 + 2 * vrr + (((vrr >= 4) ? 1 : 0) ^ (vmi & 1));
  u32 vwr = vh_addr + vn * 64 + ((((vmi >> 1) ^ (vn >> 1)) & 3) << 4);
  const u32 vsel0 = (g < 4) ? 0x6420u : 0x7531u, vsel1 = vsel0 ^ 0x1111u;
  // queries: warpgroup (kh, par) normalizes rows 32 * par .. + 31 of head kh, 8 threads per row
  const int cc = wtid & 7, rr = CLU ? (((wtid >> 3) & ~7) | (((wtid >> 3) & 1) << 2) | ((wtid >> 4) & 3)) : (wtid >> 3);
  // new key/value rows: the par = 0 warpgroups, 8 threads per row
  const int nr = HS ? wtid >> 3 : (kh * 128 + wtid) >> 3, ncc = wtid & 7;
  const int njj = HS ? nr >> 1 : nr >> 2, nkind = HS ? nr & 1 : (nr >> 1) & 1, nkh = HS ? khc : nr & 1;
  if constexpr (!CLU && !ONE) asm volatile("griddepcontrol.wait;\n" : "+l"(qkv) :: "memory");
  int it = 0;
  for (int b = b_first; b <= b_last; ++b) {
    const int seq = (CLU || ONE) ? pre_seq : seq_lens[b];
    int p0, p1;
    range(b, seq, p0, p1);
    const int ntiles = count_tiles(p0, p1);
    {
      const bool has_new = ONE || (p1 > seq);
      uint4 qraw[2] = {pre_q[0], pre_q[1]}, nraw = pre_n;
      if constexpr (!CLU && !ONE) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int r = 32 * par + pass * 16 + rr, j = r >> 3, gq = r & 7;
          qraw[pass] = *(const uint4*)(qkv + (size_t)(b * L + j) * qkv_stride + (hp * 16 + kh * 8 + gq) * 64 + cc * 8);
        }
        if (par == 0 && has_new)
          nraw = *(const uint4*)(qkv + (size_t)(b * L + njj) * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + ncc * 8);
      }
      const bool nact = par == 0 && has_new && (seq + njj >= p0) && (seq + njj < p1) && (!ONE || (seq + njj - p0) % TSTR < TILE);
      if constexpr (CLU && HS) {
        if (rope && (w4 & 1) == 0) {
          const int pos_j = 2 * par + (w4 >> 1);
          float sn, cs;
          fast_sincosf((float)(seq + pos_j) * inv_freq[lane], &sn, &cs);
          *(float2*)(sCS + pos_j * 64 + scs_off(lane)) = make_float2(cs, sn);
        }
        const int r = 16 * par + rr, j = r >> 3;
        float x[8];
        unpack8(qraw[0], x);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] *= rs;
        if (rope) {
          if (has_new) bar_named(8, 512);
          else bar_named(1 + par, 128);
          rope8_cs(x, sCS + j * 64, cc);
        }
        uint2 wv;
        wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
        wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
        *(uint2*)(sQ + r * 128 + (((4 * kh + (cc >> 1)) ^ (r & 7)) << 4) + (cc & 1) * 8) = wv;
      } else {
        if (CLU && rope) {
          if (tid < 256) {
            float sn, cs;
            fast_sincosf((float)(seq + (tid >> 5)) * inv_freq[tid & 31], &sn, &cs);
            *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
          }
          bar_named(8, 512);
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int r = 32 * par + pass * 16 + rr, j = r >> 3;
          float x[8];
          unpack8(qraw[pass], x);
          float ss = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
          ss += __shfl_xor_sync(0xffffffffu, ss, 1);
          ss += __shfl_xor_sync(0xffffffffu, ss, 2);
          ss += __shfl_xor_sync(0xffffffffu, ss, 4);
          const float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
          for (int i = 0; i < 8; ++i) x[i] *= rs;
          if (CLU && rope) rope8_cs(x, sCS + j * 64, cc);
          uint2 wv;
          wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
          wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
          *(uint2*)(sQ + r * 128 + (((4 * kh + (cc >> 1)) ^ (r & 7)) << 4) + (cc & 1) * 8) = wv;
        }
      }
      fence_async_smem();  // the query rows, before the cache stores below (the fence would wait for them)
      if (par == 0 && has_new) {  // the block's new key/value rows inside this slice -> the cache (the producer gathers them)
        float x[8];
        unpack8(nraw, x);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (nkind == 0) {
          const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
          for (int i = 0; i < 8; ++i) x[i] *= r;
          if (CLU && rope && nact) rope8_cs(x, sCS + njj * 64, ncc);
        }
        const float inv = rcp_f32(nkind ? vscale : kscale);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] *= inv;
        if (nact) {
          uint2 wv;
          wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
          wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
          u8* dst = (nkind ? v_cache : k_cache) + (size_t)cache_loc[b * L + njj] * row_bytes + (hp * 2 + nkh) * 64 + ncc * 8;
          *(uint2*)dst = wv;
        }
      }
      mbar_arrive(newr);
      if constexpr (HS) bar_named(9, 512);  // the four warpgroups have written the head's query rows
      else bar_named(5 + kh, 256);          // both warpgroups of head kh have written their query rows
    }

    const int jq0 = 2 * w4;
    const int qhi0 = seq + jq0, qhi1 = seq + jq0 + 1;
    const int qlo0 = (CLU && window) ? qhi0 - window + 1 : 0;
    float m_run[2] = {-INFINITY, -INFINITY};
    float bias[2] = {VP_PB, VP_PB};
    float thr[2] = {-INFINITY, -INFINITY};  // raw scores above (m_run + VP_PT) / csc trigger a rescale
    float o[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;
    // tiles [gk_lo, gk_hi) need no mask: past the window start and wholly before min(p1, seq + 1)
    const int gk_hi = ONE ? it + (min(p1, seq + 1) - TILE - p0 >= 0 ? (min(p1, seq + 1) - TILE - p0) / TSTR + 1 : 0)
                          : it + max(0, min(p1, seq + 1) - p0) / TILE;
    const int gk_lo = (CLU && window) ? it + (max(0, seq + L - window - p0 + TILE - 1) >> 6) : it;
#pragma unroll 1
    for (int gk = it + ((par - it) & (NPAR - 1)); gk < it + ntiles; gk += NPAR) {
      const int s = (u32)gk % ST;
      const u32 fb = fbar0 + 8 * s;
      asm volatile("" : "+r"(vrd), "+r"(vwr));
      if constexpr (ONE) { if (gk + 3 * NPAR >= it + ntiles) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
      mbar_wait(fb, ((u32)gk / ST) & 1);
      const u32 ra = vrd + s * STAGE_BYTES;
      u32 d0, d1, d2, d3, e0, e1, e2, e3;
      ldsm_x4_t(ra, d0, d1, d2, d3);
      ldsm_x4_t(ra + 32 * 128, e0, e1, e2, e3);
      wg_wait<0>();  // this warpgroup's previous PV has finished reading V^T
      fence_acc<36>(o);
      stsm_x4(vwr, prmt(d0, d1, vsel0), prmt(d0, d1, vsel1), prmt(d2, d3, vsel0), prmt(d2, d3, vsel1));
      stsm_x4(vwr ^ 32u, prmt(e0, e1, vsel0), prmt(e0, e1, vsel1), prmt(e2, e3, vsel0), prmt(e2, e3, vsel1));
      float sc[32];
      const u32 dks = dk_lo + s * (STAGE_BYTES >> 4);
      fence_acc<32>(sc);
      wg_fence();
      wgmma_qk_lh(sc, dq_lo, dhi, dks, dhi, 0);
      wgmma_qk_lh(sc, dq_lo + 2, dhi, dks + 2, dhi, 1);
      wg_commit();
      fence_acc<32>(sc);
      wg_wait<0>();
      fence_acc<32>(sc);
      mbar_arrive_one<8 * ST>(fb);  // K read by the QK, V read by the conversion: the stage is free

      if (gk >= gk_hi || (CLU && gk < gk_lo)) {
        const int tpos0 = p0 + (gk - it) * TSTR;
        if constexpr (CLU) {
          const int tpos = tpos0 + 2 * t;
          const int rem0 = min(p1 - 1, qhi0) - tpos, rem1 = min(p1 - 1, qhi1) - tpos;
          const int rlo0 = qlo0 - tpos;
#pragma unroll
          for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int c = 8 * j + (e & 1);
              if (!(((e >> 1) ? (c <= rem1) : (c <= rem0)) && (c - (e >> 1) >= rlo0))) sc[4 * j + e] = -INFINITY;
            }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int pos = tpos0 + 8 * j + 2 * t + (e & 1);
              const bool ok = pos < p1 && (pos <= ((e >> 1) ? qhi1 : qhi0));
              if (!ok) sc[4 * j + e] = -INFINITY;
            }
        }
      }
      // lazy rescale: P stays <= 2^14 in f16 until a row's max grows by 6; each thread checks its own scores
      // against the row threshold, and only a growing warp reduces the row maxima across the quad
      float tmx[2];
      bool grow = false;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        float t8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) t8[j] = fmaxf(sc[4 * j + 2 * hf], sc[4 * j + 2 * hf + 1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) t8[j] = fmaxf(t8[j], t8[j + 4]);
        tmx[hf] = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
        grow |= tmx[hf] > thr[hf];
      }
      if ((CLU || ONE) && gk < it + NPAR) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          float mx = tmx[hf];
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float m_new = mx * csc;
          m_run[hf] = m_new;
          bias[hf] = VP_PB - ((m_new == -INFINITY) ? 0.f : m_new);
          thr[hf] = (m_new + VP_PT) * icsc;
        }
      } else if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          float mx = tmx[hf];
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float m_new = fmaxf(m_run[hf], mx * csc);
          const float mu = (m_new == -INFINITY) ? 0.f : m_new;
          const float corr = ex2(m_run[hf] - mu);
          m_run[hf] = m_new;
          bias[hf] = VP_PB - mu;
          thr[hf] = (m_new + VP_PT) * icsc;
#pragma unroll
          for (int nt = 0; nt < 9; ++nt) {
            o[4 * nt + 2 * hf] *= corr;
            o[4 * nt + 2 * hf + 1] *= corr;
          }
        }
      }
      const float bias0 = bias[0], bias1 = bias[1];
      // P = 2^(s csc - m + VP_PB) <= 2^(VP_PB + VP_PT) = 2^8.8 < 448, rounded to e4m3 as FA3 does
      u32 pa[2][4];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sc[4 * j] = ex2(fmaf(sc[4 * j], csc, bias0));
        sc[4 * j + 1] = ex2(fmaf(sc[4 * j + 1], csc, bias0));
        sc[4 * j + 2] = ex2(fmaf(sc[4 * j + 2], csc, bias1));
        sc[4 * j + 3] = ex2(fmaf(sc[4 * j + 3], csc, bias1));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j0 = 4 * h;
        pa[h][0] = pack_e4m3(sc[4 * j0], sc[4 * j0 + 1], sc[4 * j0 + 4], sc[4 * j0 + 5]);
        pa[h][1] = pack_e4m3(sc[4 * j0 + 2], sc[4 * j0 + 3], sc[4 * j0 + 6], sc[4 * j0 + 7]);
        pa[h][2] = pack_e4m3(sc[4 * j0 + 8], sc[4 * j0 + 9], sc[4 * j0 + 12], sc[4 * j0 + 13]);
        pa[h][3] = pack_e4m3(sc[4 * j0 + 10], sc[4 * j0 + 11], sc[4 * j0 + 14], sc[4 * j0 + 15]);
      }
      fence_async_smem();
      fence_acc<36>(o);
      wg_fence();
#pragma unroll
      for (int h = 0; h < 2; ++h) wgmma_pv72_e4m3(o, pa[h][0], pa[h][1], pa[h][2], pa[h][3], dvt_lo + 2 * h, dvt_hi);
      wg_commit();
      fence_acc<36>(o);
    }
    if constexpr (!CLU) { if (b == b_last && (!ONE || ntiles < 3 * NPAR)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
    u32 d_dst[2];
    int d_sidx = 0;
    if constexpr (direct) {
      const int rpc = div_ncl(NR + ncl - 1, mncl);
      d_sidx = cw * ncl + rank;
      const u32 rbase = smem_u32(sMrg) + d_sidx * (rpc * 144 + 16);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        int R = 16 * w4 + 8 * hf + g;
        asm volatile("" : "+r"(R));
        const int qR = div_ncl(R, mncl), rR = R - qR * ncl;
        d_dst[hf] = mapa_shared(rbase + qR * 144, rR);
      }
      asm volatile("" : "+r"(d_dst[0]), "+r"(d_dst[1]));
    }
    wg_wait<0>();
    fence_acc<36>(o);
    if (direct) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        u32 pk[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) pk[nt] = pack_bf16(o[4 * nt + 2 * hf], o[4 * nt + 2 * hf + 1]);
        const u32 dst = d_dst[hf];
        asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst + 32 * t), "r"(pk[0]), "r"(pk[1]),
                     "r"(pk[2]), "r"(pk[3]) : "memory");
        asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst + 32 * t + 16), "r"(pk[4]),
                     "r"(pk[5]), "r"(pk[6]), "r"(pk[7]) : "memory");
        if (t == 0)
          asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n" :: "r"(dst + 128 + 8 * ((d_sidx >> 3) & 1)), "f"(m_run[hf]), "f"(o[32 + 2 * hf]) : "memory");
      }
    } else if constexpr (HS) {
      // four warpgroups, one head: WG1 -> A, WG3 -> B; WG0 += A, WG2 += B; WG2 -> A; WG0 += A, normalized
      auto put_rows = [&](float* base) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          float* d = base + (16 * w4 + 8 * hf + g) * 68;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) *(float2*)(d + 8 * nt + 2 * t) = make_float2(o[4 * nt + 2 * hf], o[4 * nt + 2 * hf + 1]);
          if (t == 0) *(float2*)(d + 64) = make_float2(m_run[hf], o[32 + 2 * hf]);
        }
      };
      auto add_rows = [&](const float* base) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const float* sr = base + (16 * w4 + 8 * hf + g) * 68;
          const float m1 = sr[64], l1 = sr[65];
          const float m = fmaxf(m_run[hf], m1);
          const float mu = (m == -INFINITY) ? 0.f : m;
          const float a0 = ex2(m_run[hf] - mu), a1 = ex2(m1 - mu);
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const float2 v1 = *(const float2*)(sr + 8 * nt + 2 * t);
            o[4 * nt + 2 * hf] = o[4 * nt + 2 * hf] * a0 + v1.x * a1;
            o[4 * nt + 2 * hf + 1] = o[4 * nt + 2 * hf + 1] * a0 + v1.y * a1;
          }
          o[32 + 2 * hf] = o[32 + 2 * hf] * a0 + l1 * a1;
          m_run[hf] = m;
        }
      };
      float* rA = sMrg;
      float* rB = sMrg + 64 * 68;
      if (cw == 1) put_rows(rA);
      if (cw == 3) put_rows(rB);
      bar_named(9, 512);
      if (cw == 0) add_rows(rA);
      if (cw == 2) add_rows(rB);
      bar_named(9, 512);
      if (cw == 2) put_rows(rA);
      bar_named(9, 512);
      if (cw == 0) {
        add_rows(rA);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {  // normalize by the row sum (held by the quad's t == 0 lane)
          const float inv = o[32 + 2 * hf] > 0.f ? rcp_f32(o[32 + 2 * hf]) : 0.f;
          const float invq = __shfl_sync(0xffffffffu, inv, lane & ~3);
          const float lq = __shfl_sync(0xffffffffu, o[32 + 2 * hf], lane & ~3);
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) { o[4 * nt + 2 * hf] *= invq; o[4 * nt + 2 * hf + 1] *= invq; }
          o[32 + 2 * hf] = lq;
        }
      }
    } else if constexpr (ONE) {
    // merge the two warpgroups of head kh, write the slice's partial (O, max, sum)
    const int ewt = 32 * w4 + 4 * g + t;
    float4* sm_o = (float4*)sMrg + kh * 1024 + ewt;
    float4* sm_ml = (float4*)sMrg + 2048 + kh * 32 + 8 * w4 + g;
    if (par == 1) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
        sm_o[nt * 128] = make_float4(o[4 * nt], o[4 * nt + 1], o[4 * nt + 2], o[4 * nt + 3]);
      if (t == 0) *sm_ml = make_float4(m_run[0], o[32], m_run[1], o[34]);
    }
    bar_named(5 + kh, 256);
    if (par == 0) {
      const float4 ml1 = *sm_ml;
      const float m0 = fmaxf(m_run[0], ml1.x), mu0 = (m0 == -INFINITY) ? 0.f : m0;
      const float a0_0 = ex2(m_run[0] - mu0), a1_0 = ex2(ml1.x - mu0);
      const float m1 = fmaxf(m_run[1], ml1.z), mu1 = (m1 == -INFINITY) ? 0.f : m1;
      const float a0_1 = ex2(m_run[1] - mu1), a1_1 = ex2(ml1.z - mu1);
      const int prow0 = kh * 64 + 16 * w4 + g;
      const int slot = blockIdx.x + b;
      u32* po = (u32*)part_o + (size_t)(slot * npairs + hp) * 128 * 32 + prow0 * 32 + 4 * t;
      float* pml = part_ml + (size_t)(slot * npairs + hp) * 128 * 2 + prow0 * 2;
#pragma unroll
      for (int g2 = 0; g2 < 2; ++g2) {
        const float4 v0 = sm_o[(4 * g2 + 0) * 128];
        const float4 v1 = sm_o[(4 * g2 + 1) * 128];
        const float4 v2 = sm_o[(4 * g2 + 2) * 128];
        const float4 v3 = sm_o[(4 * g2 + 3) * 128];
        const int b0 = 16 * g2;
        *(uint4*)(po + 16 * g2) = make_uint4(
            pack_bf16(o[b0 + 0] * a0_0 + v0.x * a1_0, o[b0 + 1] * a0_0 + v0.y * a1_0),
            pack_bf16(o[b0 + 4] * a0_0 + v1.x * a1_0, o[b0 + 5] * a0_0 + v1.y * a1_0),
            pack_bf16(o[b0 + 8] * a0_0 + v2.x * a1_0, o[b0 + 9] * a0_0 + v2.y * a1_0),
            pack_bf16(o[b0 + 12] * a0_0 + v3.x * a1_0, o[b0 + 13] * a0_0 + v3.y * a1_0));
        *(uint4*)(po + 8 * 32 + 16 * g2) = make_uint4(
            pack_bf16(o[b0 + 2] * a0_1 + v0.z * a1_1, o[b0 + 3] * a0_1 + v0.w * a1_1),
            pack_bf16(o[b0 + 6] * a0_1 + v1.z * a1_1, o[b0 + 7] * a0_1 + v1.w * a1_1),
            pack_bf16(o[b0 + 10] * a0_1 + v2.z * a1_1, o[b0 + 11] * a0_1 + v2.w * a1_1),
            pack_bf16(o[b0 + 14] * a0_1 + v3.z * a1_1, o[b0 + 15] * a0_1 + v3.w * a1_1));
      }
      if (t == 0) {
        *(float2*)pml = make_float2(m0, o[32] * a0_0 + ml1.y * a1_0);
        *(float2*)(pml + 16) = make_float2(m1, o[34] * a0_1 + ml1.w * a1_1);
      }
    }
    } else {
    // merge the two warpgroups of head kh, write the slice's partial (O, max, sum)
    float* mrow[2];
    const int sc_swz = 8 * (t ^ ((g & 1) << 1));
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) mrow[hf] = sMrg + (kh * 64 + 16 * w4 + 8 * hf + g) * 68;
    if (par == 1) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        float* d = mrow[hf] + sc_swz;
        *(float4*)d = make_float4(o[0 + 2 * hf], o[1 + 2 * hf], o[4 + 2 * hf], o[5 + 2 * hf]);
        *(float4*)(d + 4) = make_float4(o[8 + 2 * hf], o[9 + 2 * hf], o[12 + 2 * hf], o[13 + 2 * hf]);
        *(float4*)(d + 32) = make_float4(o[16 + 2 * hf], o[17 + 2 * hf], o[20 + 2 * hf], o[21 + 2 * hf]);
        *(float4*)(d + 36) = make_float4(o[24 + 2 * hf], o[25 + 2 * hf], o[28 + 2 * hf], o[29 + 2 * hf]);
        if (t == 0) *(float2*)(mrow[hf] + 64) = make_float2(m_run[hf], o[32 + 2 * hf]);  // column 64: the row sum
      }
    }
    bar_named(5 + kh, 256);
    if (par == 0) {
      const int slot = blockIdx.x + b;
      u32* po = (u32*)part_o + (size_t)(slot * npairs + hp) * 128 * 32;
      float* pml = part_ml + (size_t)(slot * npairs + hp) * 128 * 2;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float2 ml1 = *(const float2*)(mrow[hf] + 64);
        const float m1 = ml1.x, l1 = ml1.y;
        const float m = fmaxf(m_run[hf], m1);
        const float mu = (m == -INFINITY) ? 0.f : m;
        const float a0 = ex2(m_run[hf] - mu), a1 = ex2(m1 - mu);
        const int prow = kh * 64 + 16 * w4 + 8 * hf + g;
        if constexpr (CLU) {  // merged row kept in o (normalized by its sum), max / sum in m_run / o[32 + 2 hf]
          const float lsum = o[32 + 2 * hf] * a0 + l1 * a1;
          const float inv = lsum > 0.f ? rcp_f32(lsum) : 0.f;
          const float invq = __shfl_sync(0xffffffffu, inv, lane & ~3);
#pragma unroll
          for (int g4 = 0; g4 < 4; ++g4) {
            const float4 v1 = *(const float4*)(mrow[hf] + sc_swz + 32 * (g4 >> 1) + 4 * (g4 & 1));
            const int b0 = 8 * g4 + 2 * hf;
            o[b0] = (o[b0] * a0 + v1.x * a1) * invq;
            o[b0 + 1] = (o[b0 + 1] * a0 + v1.y * a1) * invq;
            o[b0 + 4] = (o[b0 + 4] * a0 + v1.z * a1) * invq;
            o[b0 + 5] = (o[b0 + 5] * a0 + v1.w * a1) * invq;
          }
          m_run[hf] = m;
          o[32 + 2 * hf] = lsum;
        } else {
#pragma unroll
          for (int g2 = 0; g2 < 2; ++g2) {
            const float4 v0 = *(const float4*)(mrow[hf] + sc_swz + 32 * g2);
            const float4 v1 = *(const float4*)(mrow[hf] + sc_swz + 32 * g2 + 4);
            const int b0 = 16 * g2 + 2 * hf;
            *(uint4*)(po + prow * 32 + 16 * g2 + 4 * t) = make_uint4(
                pack_bf16(o[b0] * a0 + v0.x * a1, o[b0 + 1] * a0 + v0.y * a1),
                pack_bf16(o[b0 + 4] * a0 + v0.z * a1, o[b0 + 5] * a0 + v0.w * a1),
                pack_bf16(o[b0 + 8] * a0 + v1.x * a1, o[b0 + 9] * a0 + v1.y * a1),
                pack_bf16(o[b0 + 12] * a0 + v1.z * a1, o[b0 + 13] * a0 + v1.w * a1));
          }
          if (t == 0) *(float2*)(pml + prow * 2) = make_float2(m, o[32 + 2 * hf] * a0 + l1 * a1);
        }
      }
    }
    if constexpr (!CLU && !ONE) { if (b < b_last) bar_named(5 + kh, 256); }  // the merge rows are free again
    }
    if (CLU && !direct) {  // 144-byte records f16 O / l [64] | m | l of the merged rows
      bar_named(9, 512);  // every warp has read the par = 1 rows: the staging area is free
      if (HS ? cw == 0 : par == 0) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          u8* rec = (u8*)(sMrg + 32 * 68) + ((HS ? 0 : kh * 64) + 16 * w4 + 8 * hf + g) * 144;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) *(u32*)(rec + 2 * (8 * nt + 2 * t)) = pack_f16(o[4 * nt + 2 * hf], o[4 * nt + 2 * hf + 1]);
          if (t == 0) *(float2*)(rec + 128) = make_float2(m_run[hf], o[32 + 2 * hf]);
        }
      }
      bar_named(9, 512);
    }
    it += ntiles;
  }
  if constexpr (CLU) {
    // push each 144-byte record to its owner CTA (row R -> CTA R % ncl, slot rank, index R / ncl)
    const int bq = b_first, rpc = div_ncl(NR + ncl - 1, mncl);
    if (!direct) {
      const u8* recs = (const u8*)(sMrg + 32 * 68);
      const u32 rbase = smem_u32(sRecv);
      for (int e = tid; e < NR * 9; e += 512) {
        const int R = e / 9, c16 = e % 9, qR = div_ncl(R, mncl), rR = R - qR * ncl;
        const uint4 v = *(const uint4*)(recs + R * 144 + c16 * 16);
        const u32 dst = mapa_shared(rbase + (rank * rpc + qR) * 144 + c16 * 16, rR);
        asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
    }
    // every CTA of the cluster has pushed its rows: merge the rows this CTA owns (rank + ncl * i), one per warp
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    mbar_wait(gbar, 0);
    const int uw = __shfl_sync(0xffffffffu, warp, 0);
    float sg0 = 0.f, sg1 = 0.f;
    const float vs2 = vscale * vscale * (1.f / 64.f);
    if (rank + ncl * uw < NR) {
      const u32 gw = *(const u32*)(sGate + uw * 64 + 2 * lane);
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      asm volatile("" : "+f"(sg0), "+f"(sg1));
    }
    cluster_sync();
    #pragma unroll 1
    for (int i = uw; rank + ncl * i < NR; i += 16) {
      const int R = rank + ncl * i, rkh = HS ? khc : R >> 6, r = R & 63, j = r >> 3, gq = r & 7;
      const int h = hp * 16 + rkh * 8 + gq;
      const size_t tok = (size_t)bq * L + j;
      u32 gw_i = 0;
      if (i > uw) gw_i = *(const u32*)(sGate + i * 64 + 2 * lane);
      const u8* rb = (const u8*)(direct ? sMrg : sRecv);
      const int nrec = direct ? 4 * ncl : ncl;  // direct: one record per (warpgroup, CTA), columns by lane
      const int ocol = direct ? 4 * ((lane & 3) * 8 + (lane >> 2)) : 4 * lane;
      const u8* r0 = rb + i * 144;
      const int cst = direct ? rpc * 144 + 16 : rpc * 144;
      // lane c < nrec <= 32 holds record c's max and sum; the warp reduces them, then sums the records' columns
      float mc = -INFINITY, lc = 0.f;
      if (lane < nrec) {
        const float2 ml = *(const float2*)(r0 + lane * cst + 128 + 8 * (direct ? ((lane >> 3) & 1) : 0));
        mc = ml.x;
        lc = ml.y;
      }
      const u8* rc0 = r0 + ocol;
      u32 ov0 = 0, ov1 = 0, ov2 = 0, ov3 = 0;
      if constexpr (direct) {
        ov0 = *(const u32*)rc0;
        ov1 = *(const u32*)(rc0 + cst);
        ov2 = *(const u32*)(rc0 + 2 * cst);
        ov3 = *(const u32*)(rc0 + 3 * cst);
      }
      float M = mc;
#pragma unroll
      for (int sh = 16; sh; sh >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
      const float Mu = (M == -INFINITY) ? 0.f : M;
      const float ac = lane < nrec ? ex2(mc - Mu) : 0.f;
      const float wc = ac * lc;
      float lsum = wc;
#pragma unroll
      for (int sh = 16; sh; sh >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
      float o0 = 0.f, o1 = 0.f, p0 = 0.f, p1 = 0.f;  // two independent sums over the records
      if constexpr (direct) {
        {
          const float w0 = __shfl_sync(0xffffffffu, ac, 0), w1 = __shfl_sync(0xffffffffu, ac, 1);
          const float w2 = __shfl_sync(0xffffffffu, ac, 2), w3 = __shfl_sync(0xffffffffu, ac, 3);
          o0 = w0 * bf_lo(ov0) + w2 * bf_lo(ov2);
          o1 = w0 * bf_hi(ov0) + w2 * bf_hi(ov2);
          p0 = w1 * bf_lo(ov1) + w3 * bf_lo(ov3);
          p1 = w1 * bf_hi(ov1) + w3 * bf_hi(ov3);
        }
#pragma unroll 1
        for (int c = 4; c < 4 * ncl; c += 4) {
          const u8* rc = rc0 + c * cst;
          const u32 v0 = *(const u32*)rc, v1 = *(const u32*)(rc + cst);
          const u32 v2 = *(const u32*)(rc + 2 * cst), v3 = *(const u32*)(rc + 3 * cst);
          const float w0 = __shfl_sync(0xffffffffu, ac, c), w1 = __shfl_sync(0xffffffffu, ac, c + 1);
          const float w2 = __shfl_sync(0xffffffffu, ac, c + 2), w3 = __shfl_sync(0xffffffffu, ac, c + 3);
          o0 += w0 * bf_lo(v0) + w2 * bf_lo(v2);
          o1 += w0 * bf_hi(v0) + w2 * bf_hi(v2);
          p0 += w1 * bf_lo(v1) + w3 * bf_lo(v3);
          p1 += w1 * bf_hi(v1) + w3 * bf_hi(v3);
        }
      } else {
#pragma unroll 4
        for (int c = 0; c < nrec; ++c) {
          const float w = __shfl_sync(0xffffffffu, wc, c);
          const u32 ov = *(const u32*)(r0 + c * cst + ocol);
          if (c & 1) { p0 += w * f16_lo(ov); p1 += w * f16_hi(ov); }
          else { o0 += w * f16_lo(ov); o1 += w * f16_hi(ov); }
        }
      }
      o0 += p0;
      o1 += p1;
      if (i > uw) {
        sg0 = vscale * sigm(bf_lo(gw_i));
        sg1 = vscale * sigm(bf_hi(gw_i));
      }
      // rmsnorm(o * inv) = o * inv * rsqrt(inv^2 mean(o^2) + eps): the square sum does not wait for the division
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int sh = 16; sh; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
      const float sc2 = rsqrt_f32(ss * vs2 + eps * lsum * lsum);
      *(u32*)(out + (tok * Hq + h) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  }
}

// ======================= decode (1 query token): mma.sync f16, 4 warps = 2 kv heads x 2 token halves ==========
template <int STAGES, bool P1, int CL, bool ONE = false>
__device__ __forceinline__ void dec_body(KARGS) {
  constexpr int L = 1;
  constexpr int ROWS = 16;
  constexpr int NTD = 128;
  extern __shared__ __align__(128) u8 smem[];
  u8* sK = smem;
  u8* sV = smem + STAGES * STAGE_BYTES;
  float* sMrg = (float*)smem;                        // after the loop: [2][8][68]
  float* sRed = (float*)(smem + 8192);               // after the loop: [16][68]
  float* sCS = (float*)(sV + STAGES * STAGE_BYTES);  // [32][2]
  int* sPg = (int*)(sCS + (CL > 1 ? 64 : 0));        // [RING][64]
  u8* sNew = (u8*)(sPg + RING * 64);                 // [2][128] new K and V rows
  u8* sQ = ONE ? (sNew + 2048) : (sV + (STAGES - 1) * STAGE_BYTES);
  int* sOff = (int*)(sNew + (ONE ? 6144 : 256));
  __shared__ int sW[4];

  const int tid = threadIdx.x, lane = tid & 31, warp = ONE ? (tid >> 5) : __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, t = lane & 3;
  const int hp = blockIdx.y, npairs = gridDim.y;
  const int Hq = 8 * Hkv;
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  const int kh = warp & 1, tb = (warp >> 1) * 32;  // kv head, token half of each tile
  const size_t row_bytes = (size_t)Hkv * 64;
  const u32 rowb = (u32)Hkv * 64u;
  const int cc = tid & 7, crow = tid >> 3;
  const u8* kg = k_cache + hp * 128 + cc * 16;
  const u8* vg = v_cache + hp * 128 + cc * 16;
  const int cp_off = crow * 128 + ((cc ^ swz(crow)) << 4);
  const int k_off = (tb + g) * 128 + (((4 * kh + t) ^ swz(g)) << 4);
  const int cb = 4 * kh + (g >> 1), bo = (g & 1) * 8;
  const int va_off = tb * 128 + (2 * t) * 128 + ((cb ^ swz(2 * t)) << 4) + bo;
  const int vb_off = tb * 128 + (2 * t + 1) * 128 + ((cb ^ swz(2 * t + 1)) << 4) + bo;

  // tiles at p0, p0 + TSTR, ... below p1 (ONE: TSTR = G tiles, CTA c takes tiles c, c + G, ...; otherwise one
  // contiguous slice); p1pg >= p1 bounds the page entries fetched ahead (it may be known before seq_lens lands)
  const int TSTR = ONE ? (int)gridDim.x * TILE : TILE;
  const u32 spg_cr = smem_u32(sPg + crow), spg_tid = smem_u32(sPg + tid);
  auto segment = [&](int b, int seq, int p0, int p1, int p1pg, bool is_last = true) {
    const int* pt = page_table + (size_t)b * maxp;
    const int ntiles_pg = (P1 && !ONE) ? 0 : (ONE ? (p1pg > p0 ? (int)fast_udiv((u32)(p1pg - p0 + TSTR - 1), (u32)TSTR) : 0) : ((p1pg - p0 + TILE - 1) >> 6));
    int ntiles = ONE ? 0 : ((p1 - p0 + TILE - 1) >> 6);
    const int k_int = (min(p1, seq) - p0) >> 6;
    auto issue_pages = [&](int k) {
      if constexpr (P1 && !ONE) {
        if ((k & 1) == 0) {
          const int tp = p0 + k * TILE;
          cp_async4_z(spg_tid + ((k & (RING - 1)) << 8), pt + tp + tid, tp + tid < p1pg);
        }
      } else if (tid < 64 && k < ntiles_pg) {
        const int tp = p0 + k * TSTR;
        const u32 dst = spg_tid + ((k & (RING - 1)) << 8);
        if (P1) {
          cp_async4_p(dst, pt + tp + tid, tp + tid < p1pg);
        } else {
          const int fp = tp >> log2P, n = ((min(tp + TILE, p1pg) - 1) >> log2P) - fp + 1;
          cp_async4_p(dst, pt + fp + tid, tid < n);
        }
      }
    };
    auto issue = [&](int k, int sidx) {
      const int tp = p0 + k * TSTR;
      const u32 pga = spg_cr + ((k & (RING - 1)) << 8);
      const int* pg = sPg + (k & (RING - 1)) * 64;
      u8* dk = sK + sidx * STAGE_BYTES + cp_off;
      const u32 dst = smem_u32(dk);
      if (P1 && (ONE ? (tp + TILE <= min(p1, seq)) : (k < k_int))) {  // interior tile: every row is a cached row
        int prow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) prow[i] = ld_shared_i32(pga + 64 * i);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          cp_async16(dst + i * 2048, mad_ptr(kg, prow[i], rowb), 16);
          cp_async16(dst + i * 2048 + STAGES * STAGE_BYTES, mad_ptr(vg, prow[i], rowb), 16);
        }
        return;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = crow + 16 * i;
        const int p = tp + row;
        if (p >= seq && p < p1) {
          *(uint4*)(dk + i * 2048) = *(const uint4*)(sNew + cc * 16);
          *(uint4*)(dk + i * 2048 + STAGES * STAGE_BYTES) = *(const uint4*)(sNew + 128 + cc * 16);
        } else {
          const bool ok = p < p1;
          int prow = 0;
          if (ok) prow = P1 ? ld_shared_i32(pga + 64 * i) : (pg[(p >> log2P) - (tp >> log2P)] << log2P) + (p & ((1 << log2P) - 1));
          const size_t src = (size_t)(u32)prow * rowb;
          cp_async16(dst + i * 2048, kg + src, ok ? 16 : 0);
          cp_async16(dst + i * 2048 + STAGES * STAGE_BYTES, vg + src, ok ? 16 : 0);
        }
      }
    };

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = tid + 128 * i, kt = e >> 6, r = e & 63, tp = p0 + kt * TSTR;
      const u32 dst = smem_u32(sPg + kt * 64 + r);
      if (P1) {
        if constexpr (!ONE) cp_async4_z(dst, pt + tp + r, tp + r < p1pg);
        else cp_async4_p(dst, pt + tp + r, kt < ntiles_pg && tp + r < p1pg);
      } else if (kt < ntiles_pg) {
        const int fp = tp >> log2P, n = ((min(tp + TILE, p1pg) - 1) >> log2P) - fp + 1;
        cp_async4_p(dst, pt + fp + r, r < n);
      }
    }
    cp_commit();
    if (ONE) ntiles = p1 > p0 ? (int)fast_udiv((u32)(p1 - p0 + TSTR - 1), (u32)TSTR) : 0;  // after the early page requests: may wait for seq_lens
    asm volatile("griddepcontrol.wait;\n" : "+l"(qkv) :: "memory");
    if constexpr (ONE) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    const int qkh = tid >> 6, gq = (tid >> 3) & 7;
    const uint4 qraw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (hp * 16 + qkh * 8 + gq) * 64 + cc * 8);
    const bool own_new = seq >= p0 && seq < p1 && (!ONE || (seq - p0 - (ntiles - 1) * TSTR < TILE));
    const int nkind = (tid >> 3) & 1, nkh = (tid >> 4) & 1;
    uint4 nraw = make_uint4(0, 0, 0, 0);
    if (own_new && warp == 0)
      nraw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + cc * 8);
    if (CL > 1 && rope) {
      if (warp == 0) {
        float a = (float)positions[b] * inv_freq[tid];
        float sn, cs;
        fast_sincosf(a, &sn, &cs);
        *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
      }
      __syncthreads();
    }
    if (own_new && warp == 0) {  // the new token's rows first: a tile holding them copies them from sNew
      uint2 wv;
      new_kv_row(nraw, nkind, 0, cc, sCS, CL > 1 ? rope : 0, eps, kscale, vscale, wv);
      *(uint2*)(sNew + nkind * 128 + nkh * 64 + cc * 8) = wv;
      u8* dst = (nkind ? v_cache : k_cache) + (size_t)cache_loc[b] * row_bytes + (hp * 2 + nkh) * 64 + cc * 8;
      *(uint2*)dst = wv;
    }
    cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {  // the first K/V tiles go out before the queries are prepared
      if (k < ntiles) issue(k, k);
      cp_commit();
    }
    {
      float x[8];
      unpack8(qraw, x);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (CL > 1 && rope) rope8_cs(x, sCS, cc);
      uint4 w;
      w.x = pack_f16(x[0], x[1]);
      w.y = pack_f16(x[2], x[3]);
      w.z = pack_f16(x[4], x[5]);
      w.w = pack_f16(x[6], x[7]);
      const int qsw = 4 * ((cc & 1) ^ (gq & 1)) + (cc >> 1);
      *(uint4*)(sQ + qkh * 2048 + (gq * 16 + qsw) * 16) = make_uint4(w.x, 0u, w.y, 0u);
      *(uint4*)(sQ + qkh * 2048 + (gq * 16 + qsw + 8) * 16) = make_uint4(w.z, 0u, w.w, 0u);
    }
    __syncthreads();
    u32 qa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint4 q = ld_shared_v4(smem_u32(sQ + kh * 2048 + (g * 16 + 8 * (ks & 1) + 4 * ((ks >> 1) ^ (g & 1)) + t) * 16));
      qa[ks][0] = q.x; qa[ks][1] = q.y; qa[ks][2] = q.z; qa[ks][3] = q.w;
    }

    const float icsc = rcp_f32(csc);
    float m_run = -INFINITY, thr = -INFINITY, bias = 8.f, l_run = 0.f, o[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][e] = 0.f;

    const int k_pdl = (CL == 1 && !ONE && is_last) ? max(0, ntiles - 6) : -1;
    if constexpr (CL == 1 && !ONE) { if (ntiles == 0 && k_pdl == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
    int sidx = 0;
#pragma unroll 1
    for (int k = 0; k < ntiles; ++k) {
      if constexpr (CL == 1 && !ONE) { if (k == k_pdl) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
      cp_wait<STAGES - 2>();
      __syncthreads();
      const u8* Kst = sK + sidx * STAGE_BYTES;
      const u8* Vst = sV + sidx * STAGE_BYTES;
      float s[4][4];
      u32 kr[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 kw = ld_shared_v4(smem_u32(Kst + k_off + j * 1024));
        kr[j][0] = kw.x; kr[j][1] = kw.y; kr[j][2] = kw.z; kr[j][3] = kw.w;
        s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
      }
      issue_pages(k + PA);
      if (k + STAGES - 1 < ntiles) issue(k + STAGES - 1, sidx == 0 ? STAGES - 1 : sidx - 1);
      cp_commit();
      const int tpos0 = p0 + k * TSTR;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          u32 k0, k1;
          f8x4_f16x4(kr[j][ks], k0, k1);
          mma_f16(s[j], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], k0, k1);
        }
      const u32 vst_a = smem_u32(Vst) + va_off, vst_b = smem_u32(Vst) + vb_off;
      uint2 va, vbb, vc, vd;
      if constexpr (!ONE) {
        va = ld_shared_u64(vst_a); vbb = ld_shared_u64(vst_b);
        vc = ld_shared_u64(vst_a + 1024); vd = ld_shared_u64(vst_b + 1024);
      }
      if (tpos0 + TILE > p1) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (tpos0 + tb + 8 * j + 2 * t + e >= p1) s[j][e] = -INFINITY;
      }
      float mx = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                       fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
      // lazy rescale: the reference max moves only once a score exceeds it by more than 7.5 (P <= 2^15.5 fits f16)
      if (__any_sync(0xffffffffu, mx > thr)) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_run, mx * csc);
        const float mu = (m_new == -INFINITY) ? 0.f : m_new;
        if (__any_sync(0xffffffffu, m_new > m_run)) {
          const float corr = ex2(m_run - mu);
          l_run *= corr;
          const float c0 = __shfl_sync(0xffffffffu, corr, 8 * t);
          const float c1 = __shfl_sync(0xffffffffu, corr, 8 * t + 4);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            o[i][0] *= c0; o[i][1] *= c1;
            o[i][2] *= c0; o[i][3] *= c1;
          }
        }
        m_run = m_new;
        bias = 8.f - mu;
        thr = (m_new + 7.5f) * icsc;
      }
      if constexpr (ONE) {
        va = ld_shared_u64(vst_a); vbb = ld_shared_u64(vst_b);
        vc = ld_shared_u64(vst_a + 1024); vd = ld_shared_u64(vst_b + 1024);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          s[j][e] = ex2(fmaf(s[j][e], csc, bias));
      l_run += ((s[0][0] + s[0][1]) + (s[1][0] + s[1][1])) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const u32 pa0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
        const u32 pa2 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
        uint2 nva, nvbb, nvc, nvd;
        if (kk == 0) {
          nva = ld_shared_u64(vst_a + 2048); nvbb = ld_shared_u64(vst_b + 2048);
          nvc = ld_shared_u64(vst_a + 3072); nvd = ld_shared_u64(vst_b + 3072);
        }
        u32 xa[4], xb[4];
        xa[0] = __byte_perm(va.x, vbb.x, 0x5140); xa[1] = __byte_perm(va.x, vbb.x, 0x7362);
        xa[2] = __byte_perm(va.y, vbb.y, 0x5140); xa[3] = __byte_perm(va.y, vbb.y, 0x7362);
        xb[0] = __byte_perm(vc.x, vd.x, 0x5140); xb[1] = __byte_perm(vc.x, vd.x, 0x7362);
        xb[2] = __byte_perm(vc.y, vd.y, 0x5140); xb[3] = __byte_perm(vc.y, vd.y, 0x7362);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          u32 a0, a1, a2, a3;
          f8x4_f16x4(xa[i], a0, a1);
          f8x4_f16x4(xb[i], a2, a3);
          mma_f16(o[i], a0, a1, a2, a3, pa0, pa2);
        }
        if (kk == 0) { va = nva; vbb = nvbb; vc = nvc; vd = nvd; }
      }
      sidx = (sidx == STAGES - 1) ? 0 : sidx + 1;
    }
    cp_wait<0>();
    __syncthreads();  // stages are free: sMrg / sRed alias them
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);
    float4* sm_lane = (float4*)sMrg + kh * 136 + lane;
    float2* sml_g = (float2*)((float4*)sMrg + kh * 136 + 128) + g;
    u32* d0 = nullptr;
    float2* pml = nullptr;
    if (warp >= 2) {
      sm_lane[0] = make_float4(o[0][0], o[0][1], o[0][2], o[0][3]);
      sm_lane[32] = make_float4(o[1][0], o[1][1], o[1][2], o[1][3]);
      sm_lane[64] = make_float4(o[2][0], o[2][1], o[2][2], o[2][3]);
      sm_lane[96] = make_float4(o[3][0], o[3][1], o[3][2], o[3][3]);
      if (t == 0) *sml_g = make_float2(m_run, l_run);
    } else {
      const int slot = ONE ? (int)blockIdx.x : (int)blockIdx.x + b;
      const size_t sbase = (size_t)(slot * npairs + hp) * ROWS + kh * 8;
      d0 = (u32*)part_o + (sbase + 2 * t) * 32 + 4 * g;
      pml = (CL > 1) ? (float2*)(sRed + (kh * 8 + g) * 68 + 64) : (float2*)(part_ml + (sbase + g) * 2);
      asm volatile("" : "+l"(d0), "+l"(pml));
    }
    bar_named(1 + kh, 64);
    if (warp < 2) {
      const float2 ml1 = *sml_g;
      const float4 s0 = sm_lane[0], s1 = sm_lane[32], s2 = sm_lane[64], s3 = sm_lane[96];
      const float m = fmaxf(m_run, ml1.x);
      const float mu = (m == -INFINITY) ? 0.f : m;
      const float a0_g = ex2(m_run - mu), a1_g = ex2(ml1.x - mu);
      const float a0_0 = __shfl_sync(0xffffffffu, a0_g, 8 * t);
      const float a1_0 = __shfl_sync(0xffffffffu, a1_g, 8 * t);
      const float a0_1 = __shfl_sync(0xffffffffu, a0_g, 8 * t + 4);
      const float a1_1 = __shfl_sync(0xffffffffu, a1_g, 8 * t + 4);
      *(uint4*)d0 = make_uint4(
          pack_bf16(o[0][0] * a0_0 + s0.x * a1_0, o[0][2] * a0_0 + s0.z * a1_0),
          pack_bf16(o[1][0] * a0_0 + s1.x * a1_0, o[1][2] * a0_0 + s1.z * a1_0),
          pack_bf16(o[2][0] * a0_0 + s2.x * a1_0, o[2][2] * a0_0 + s2.z * a1_0),
          pack_bf16(o[3][0] * a0_0 + s3.x * a1_0, o[3][2] * a0_0 + s3.z * a1_0));
      *(uint4*)(d0 + 32) = make_uint4(
          pack_bf16(o[0][1] * a0_1 + s0.y * a1_1, o[0][3] * a0_1 + s0.w * a1_1),
          pack_bf16(o[1][1] * a0_1 + s1.y * a1_1, o[1][3] * a0_1 + s1.w * a1_1),
          pack_bf16(o[2][1] * a0_1 + s2.y * a1_1, o[2][3] * a0_1 + s2.w * a1_1),
          pack_bf16(o[3][1] * a0_1 + s3.y * a1_1, o[3][3] * a0_1 + s3.w * a1_1));
      if (t == 0) *pml = make_float2(m, l_run * a0_g + ml1.y * a1_g);
    }
    if constexpr (!ONE && CL == 1) { if (!is_last) __syncthreads(); }
  };

  if constexpr (ONE) {
    // one request on a full layer: CTA c takes tiles c, c + G, c + 2G, ... of [0, seq + L). Their positions do not
    // depend on seq, so the first page entries go out while seq_lens is in flight (the table width only bounds
    // those early requests); every CTA writes its slot (no tile: max = -inf)
    segment(0, seq_lens[0], blockIdx.x * TILE, seq_lens[0] + L, maxp << log2P);
  } else if constexpr (CL > 1) {
    const int b = blockIdx.x / CL, rank = blockIdx.x % CL;
    const int seq = seq_lens[b];
    const int st = window ? max(0, seq - window + 1) : 0;
    const int n = seq + L - st;
    const int chunk = (((n + CL - 1) >> 4) + 15) & ~15;
    segment(b, seq, st + min(n, rank * chunk), st + min(n, rank * chunk + chunk), st + min(n, rank * chunk + chunk));
    cluster_sync();
    cluster_out<L, CL, NTD>(sRed, b, hp, Hq, Hkv, qkv, qkv_stride, out, vscale, eps);
    cluster_sync();
  } else {
    scan_offsets<NTD>(seq_lens, sOff, sW, B, L, 0, hp, meta);
    const int c0 = sW[0], c1 = sW[1];
    if (c0 >= c1) return;
    const int b_first = sW[2], b_last = sW[3];
    for (int b = b_first; b <= b_last; ++b) {
      const int seq = seq_lens[b];
      const int p1 = min(min(c1, sOff[b + 1]) - sOff[b], seq + L);
      segment(b, seq, max(c0, sOff[b]) - sOff[b], p1, p1, b == b_last);
    }
  }
}
// decode on sliding windows: one request per thread-block cluster of any size (chosen at launch). The first tiles
// are gathered as soon as the page entries land (queries have their own buffer), and each CTA pushes its merged rows
// into the owning CTA's shared memory, so a single cluster barrier precedes the gated output.
// ---------------- branch B: DSMEM / mbarrier helpers ----------------
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void st_dsmem4(u32 a, float x, float y, float z, float w) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w)
               : "memory");
}
__device__ __forceinline__ void st_async2_u32(u32 a, u32 x, u32 y, u32 mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];\n"
               :: "r"(a), "r"(x), "r"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async1_u32(u32 a, u32 x, u32 mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];\n"
               :: "r"(a), "r"(x), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async4_u32(u32 a, u32 x, u32 y, u32 z, u32 w, u32 mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async4(u32 a, float x, float y, float z, float w, u32 mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async2(u32 a, float x, float y, u32 mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(a), "f"(x), "f"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ void bulk_s2s(u32 dst_cluster, u32 src, u32 bytes, u32 mbar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst_cluster), "r"(src), "r"(bytes), "r"(mbar_cluster) : "memory");
}
__device__ __forceinline__ void bulk_commit_wait_read() {
  asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(u32 a, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(u32 a, u32 parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
template <bool P1> __global__ void __launch_bounds__(128, 3) attn_dcl(KARGS) {
  constexpr int STAGES = 4;
  constexpr int L = 1;
  constexpr int ROWS = 16;
  constexpr int NTD = 128;
  extern __shared__ __align__(128) u8 smem[];
  u8* sK = smem;
  u8* sV = smem + STAGES * STAGE_BYTES;
  float* sMrg = (float*)smem;                        // after the loop: [2][8][68]
  float* sRed = (float*)(smem + 8192);               // after the loop: [16][68]
  float* sCS = (float*)(sV + STAGES * STAGE_BYTES);  // [32][2]
  int* sPg = (int*)(sCS + 64);                       // [RING][64]
  u8* sNew = (u8*)(sPg + RING * 64);                 // [2][128] new K and V rows
  u8* sQ = sNew + 256;                               // [2][16][64] f16
  float* sRecv = (float*)(sQ + 4096);                // [ncl][rpc][36] rows pushed by the cluster's CTAs (<= 32)
  u16* sGate = (u16*)(sRecv + 32 * 36);              // [rpc][64] gate logits of the rows this CTA writes (<= 8)
  unsigned long long* sMbar = (unsigned long long*)(sGate + 8 * 64);

  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, t = lane & 3;
  const int hp = blockIdx.y, npairs = gridDim.y;
  const int Hq = 8 * Hkv;
  const int rank = (int)cluster_ctarank(), ncl = (int)cluster_nctarank();
  const u32 mncl = div_ncl_magic(ncl);
  const int b = div_ncl((int)blockIdx.x, mncl);
  if (tid == 0) {
    const int nown = rank < ROWS ? div_ncl(ROWS - rank + ncl - 1, mncl) : 0;
    mbar_init(smem_u32(sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(sMbar), (u32)(nown * ncl * 136));
  }
  cluster_arrive_relaxed();
  const int seq = seq_lens[b];
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  const int kh = warp & 1, tb = (warp >> 1) * 32;  // kv head, token half of each tile
  const size_t row_bytes = (size_t)Hkv * 64;
  const u32 rowb = (u32)Hkv * 64u;
  const int cc = tid & 7, crow = tid >> 3;
  const u8* kg = k_cache + hp * 128 + cc * 16;
  const u8* vg = v_cache + hp * 128 + cc * 16;
  const int cp_off = crow * 128 + ((cc ^ swz(crow)) << 4);
  const int k_off = (tb + g) * 128 + (((4 * kh + t) ^ swz(g)) << 4);
  const int cb = 4 * kh + (g >> 1), bo = (g & 1) * 8;
  const int va_off = tb * 128 + (2 * t) * 128 + ((cb ^ swz(2 * t)) << 4) + bo;
  const int vb_off = tb * 128 + (2 * t + 1) * 128 + ((cb ^ swz(2 * t + 1)) << 4) + bo;

  {
    const int st = window ? max(0, seq - window + 1) : 0;
    const int n = seq + L - st;
    const int chunk = (div_ncl(n + ncl - 1, mncl) + TILE - 1) & ~(TILE - 1);
    const int p0 = st + min(n, rank * chunk), p1 = st + min(n, rank * chunk + chunk);
    const int* pt = page_table + (size_t)b * maxp;
    const int ntiles = (p1 - p0 + TILE - 1) >> 6, k_int = (min(p1, seq) - p0) >> 6;
    const u32 spg_cr = smem_u32(sPg + crow), spg_tid = smem_u32(sPg + tid);
    auto issue_pages = [&](int k) {
      if (k < ntiles) {
        const int tp = p0 + k * TILE;
        const u32 dst = spg_tid + ((k & (RING - 1)) << 8);
        if (P1) {
          cp_async4_p(dst, pt + tp + tid, tid < 64 && tp + tid < p1);
        } else {
          const int fp = tp >> log2P, n = ((min(tp + TILE, p1) - 1) >> log2P) - fp + 1;
          cp_async4_p(dst, pt + fp + tid, tid < n);
        }
      }
    };
    auto issue = [&](int k, int sidx) {
      const int tp = p0 + k * TILE;
      const u32 pga = spg_cr + ((k & (RING - 1)) << 8);
      const int* pg = sPg + (k & (RING - 1)) * 64;
      u8* dk = sK + sidx * STAGE_BYTES + cp_off;
      const u32 dst = smem_u32(dk);
      if (P1 && k < k_int) {  // interior tile: every row is a cached row
        int prow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) prow[i] = ld_shared_i32(pga + 64 * i);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          cp_async16(dst + i * 2048, mad_ptr(kg, prow[i], rowb), 16);
          cp_async16(dst + i * 2048 + STAGES * STAGE_BYTES, mad_ptr(vg, prow[i], rowb), 16);
        }
        return;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = crow + 16 * i;
        const int p = tp + row;
        if (p >= seq && p < p1) {
          *(uint4*)(dk + i * 2048) = *(const uint4*)(sNew + cc * 16);
          *(uint4*)(dk + i * 2048 + STAGES * STAGE_BYTES) = *(const uint4*)(sNew + 128 + cc * 16);
        } else {
          const bool ok = p < p1;
          int prow = 0;
          if (ok) prow = P1 ? ld_shared_i32(pga + 64 * i) : (pg[(p >> log2P) - (tp >> log2P)] << log2P) + (p & ((1 << log2P) - 1));
          const size_t src = (size_t)(u32)prow * rowb;
          cp_async16(dst + i * 2048, kg + src, ok ? 16 : 0);
          cp_async16(dst + i * 2048 + STAGES * STAGE_BYTES, vg + src, ok ? 16 : 0);
        }
      }
    };

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = tid + 128 * i, kt = e >> 6, r = e & 63, tp = p0 + kt * TILE;
      const u32 dst = smem_u32(sPg + kt * 64 + r);
      if (P1) {
        cp_async4_p(dst, pt + tp + r, tp + r < p1);
      } else if (tp < p1) {
        const int fp = tp >> log2P, np = ((min(tp + TILE, p1) - 1) >> log2P) - fp + 1;
        cp_async4_p(dst, pt + fp + r, r < np);
      }
    }
    asm volatile("griddepcontrol.wait;\n" : "+l"(qkv) :: "memory");
    const int qkh = tid >> 6, gq = (tid >> 3) & 7;
    const uint4 qraw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (hp * 16 + qkh * 8 + gq) * 64 + cc * 8);
    const bool own_new = seq >= p0 && seq < p1;
    const int nkind = (tid >> 3) & 1, nkh = (tid >> 4) & 1;
    uint4 nraw = make_uint4(0, 0, 0, 0);
    if (own_new && warp == 0)
      nraw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + cc * 8);
    if (rank + ncl * crow < ROWS) {  // gate logits of the rows this CTA owns
      const int R = rank + ncl * crow;
      cp_async16(smem_u32(sGate + crow * 64 + cc * 8),
                 qkv + (size_t)b * qkv_stride + (Hq + 2 * Hkv) * 64 + (hp * 16 + R) * 64 + cc * 8, 16);
    }
    cp_commit();
    if (rope && warp == 0) {  // RoPE of the new token (position seq): the warp that also writes the new rows
      float sn, cs;
      fast_sincosf((float)seq * inv_freq[tid], &sn, &cs);
      *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
      __syncwarp();
    }
    if (own_new && warp == 0) {
      uint2 wv;
      new_kv_row(nraw, nkind, 0, cc, sCS, rope, eps, kscale, vscale, wv);
      *(uint2*)(sNew + nkind * 128 + nkh * 64 + cc * 8) = wv;
      u8* dst = (nkind ? v_cache : k_cache) + (size_t)cache_loc[b] * row_bytes + (hp * 2 + nkh) * 64 + cc * 8;
      *(uint2*)dst = wv;
    }
    float qx[8];
    {
      unpack8(qraw, qx);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += qx[i] * qx[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) qx[i] *= r;
    }
    cp_wait<0>();
    __syncthreads();  // page entries, gate, RoPE table and new rows are in place
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {
      if (k < ntiles) issue(k, k);
      cp_commit();
    }
    {
      if (rope) rope8_cs(qx, sCS, cc);
      uint4 w;
      w.x = pack_f16(qx[0], qx[1]);
      w.y = pack_f16(qx[2], qx[3]);
      w.z = pack_f16(qx[4], qx[5]);
      w.w = pack_f16(qx[6], qx[7]);
      const int qsw = 4 * ((cc & 1) ^ (gq & 1)) + (cc >> 1);
      *(uint4*)(sQ + qkh * 2048 + (gq * 16 + qsw) * 16) = make_uint4(w.x, 0u, w.y, 0u);
      *(uint4*)(sQ + qkh * 2048 + (gq * 16 + qsw + 8) * 16) = make_uint4(w.z, 0u, w.w, 0u);
    }
    __syncthreads();
    u32 qa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint4 q = ld_shared_v4(smem_u32(sQ + kh * 2048 + (g * 16 + 8 * (ks & 1) + 4 * ((ks >> 1) ^ (g & 1)) + t) * 16));
      qa[ks][0] = q.x; qa[ks][1] = q.y; qa[ks][2] = q.z; qa[ks][3] = q.w;
    }

    const float icsc = rcp_f32(csc);
    float m_run = -INFINITY, thr = -INFINITY, bias = 8.f, l_run = 0.f, o[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][e] = 0.f;

    int sidx = 0;
#pragma unroll 1
    for (int k = 0; k < ntiles; ++k) {
      cp_wait<STAGES - 2>();
      __syncthreads();
      const u8* Kst = sK + sidx * STAGE_BYTES;
      const u8* Vst = sV + sidx * STAGE_BYTES;
      float s[4][4];
      u32 kr[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 kw = ld_shared_v4(smem_u32(Kst + k_off + j * 1024));
        kr[j][0] = kw.x; kr[j][1] = kw.y; kr[j][2] = kw.z; kr[j][3] = kw.w;
        s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
      }
      issue_pages(k + PA);
      if (k + STAGES - 1 < ntiles) issue(k + STAGES - 1, sidx == 0 ? STAGES - 1 : sidx - 1);
      cp_commit();
      const int tpos0 = p0 + k * TILE;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          u32 k0, k1;
          f8x4_f16x4(kr[j][ks], k0, k1);
          mma_f16(s[j], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], k0, k1);
        }
      if (tpos0 + TILE > p1) {
        const int rem = p1 - (tpos0 + tb + 2 * t);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (8 * j + e >= rem) s[j][e] = -INFINITY;
      }
      float mx = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                       fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
      // lazy rescale: the reference max moves only once a score exceeds it by more than 7.5 (P <= 2^15.5 fits f16)
      if (__any_sync(0xffffffffu, mx > thr)) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_run, mx * csc);
        const float mu = (m_new == -INFINITY) ? 0.f : m_new;
        if (__any_sync(0xffffffffu, m_new > m_run)) {
          const float corr = ex2(m_run - mu);
          l_run *= corr;
          const float c0 = __shfl_sync(0xffffffffu, corr, 8 * t);
          const float c1 = __shfl_sync(0xffffffffu, corr, 8 * t + 4);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            o[i][0] *= c0; o[i][1] *= c1;
            o[i][2] *= c0; o[i][3] *= c1;
          }
        }
        m_run = m_new;
        bias = 8.f - mu;
        thr = (m_new + 7.5f) * icsc;
      }
      const u32 vst_a = smem_u32(Vst) + va_off, vst_b = smem_u32(Vst) + vb_off;
      uint2 va = ld_shared_u64(vst_a), vbb = ld_shared_u64(vst_b);
      uint2 vc = ld_shared_u64(vst_a + 1024), vd = ld_shared_u64(vst_b + 1024);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          s[j][e] = ex2(fmaf(s[j][e], csc, bias));
      l_run += ((s[0][0] + s[0][1]) + (s[1][0] + s[1][1])) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const u32 pa0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
        const u32 pa2 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
        uint2 nva, nvbb, nvc, nvd;
        if (kk == 0) {
          nva = ld_shared_u64(vst_a + 2048); nvbb = ld_shared_u64(vst_b + 2048);
          nvc = ld_shared_u64(vst_a + 3072); nvd = ld_shared_u64(vst_b + 3072);
        }
        u32 xa[4], xb[4];
        xa[0] = __byte_perm(va.x, vbb.x, 0x5140); xa[1] = __byte_perm(va.x, vbb.x, 0x7362);
        xa[2] = __byte_perm(va.y, vbb.y, 0x5140); xa[3] = __byte_perm(va.y, vbb.y, 0x7362);
        xb[0] = __byte_perm(vc.x, vd.x, 0x5140); xb[1] = __byte_perm(vc.x, vd.x, 0x7362);
        xb[2] = __byte_perm(vc.y, vd.y, 0x5140); xb[3] = __byte_perm(vc.y, vd.y, 0x7362);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          u32 a0, a1, a2, a3;
          f8x4_f16x4(xa[i], a0, a1);
          f8x4_f16x4(xb[i], a2, a3);
          mma_f16(o[i], a0, a1, a2, a3, pa0, pa2);
        }
        if (kk == 0) { va = nva; vbb = nvbb; vc = nvc; vd = nvd; }
      }
      sidx = (sidx == STAGES - 1) ? 0 : sidx + 1;
    }
    cp_wait<0>();
    __syncthreads();  // stages are free: sMrg / sRed alias them
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);
    float4* sm_lane = (float4*)sMrg + kh * 136 + lane;
    float2* sml_g = (float2*)((float4*)sMrg + kh * 136 + 128) + g;
    const int rpc = div_ncl(ROWS + ncl - 1, mncl);
    u32 dst_ml = 0, mb_ml = 0, dst0 = 0, mb0 = 0, dst1 = 0, mb1 = 0;
    if (warp >= 2) {
      sm_lane[0] = make_float4(o[0][0], o[0][1], o[0][2], o[0][3]);
      sm_lane[32] = make_float4(o[1][0], o[1][1], o[1][2], o[1][3]);
      sm_lane[64] = make_float4(o[2][0], o[2][1], o[2][2], o[2][3]);
      sm_lane[96] = make_float4(o[3][0], o[3][1], o[3][2], o[3][3]);
      if (t == 0) *sml_g = make_float2(m_run, l_run);
    } else {
      const u32 rbase = smem_u32(sRecv + rank * rpc * 36), mbase = smem_u32(sMbar);
      if (t == 0) {
        const int R = kh * 8 + g, li = div_ncl(R, mncl), owner = R - li * ncl;
        dst_ml = mapa_shared(rbase + li * 144 + 128, owner);
        mb_ml = mapa_shared(mbase, owner);
      }
      const int R0 = kh * 8 + 2 * t, li0 = div_ncl(R0, mncl), owner0 = R0 - li0 * ncl;
      dst0 = mapa_shared(rbase + li0 * 144 + 16 * g, owner0);
      mb0 = mapa_shared(mbase, owner0);
      const int R1 = R0 + 1, li1 = div_ncl(R1, mncl), owner1 = R1 - li1 * ncl;
      dst1 = mapa_shared(rbase + li1 * 144 + 16 * g, owner1);
      mb1 = mapa_shared(mbase, owner1);
      asm volatile("" : "+r"(dst_ml), "+r"(mb_ml), "+r"(dst0), "+r"(mb0), "+r"(dst1), "+r"(mb1));
    }
    bar_named(1 + kh, 64);
    cluster_wait();
    if (warp < 2) {
      const float2 ml1 = *sml_g;
      const float4 s0 = sm_lane[0], s1 = sm_lane[32], s2 = sm_lane[64], s3 = sm_lane[96];
      const float m = fmaxf(m_run, ml1.x);
      const float mu = (m == -INFINITY) ? 0.f : m;
      const float a0_g = ex2(m_run - mu), a1_g = ex2(ml1.x - mu);
      const float a0_0 = __shfl_sync(0xffffffffu, a0_g, 8 * t);
      const float a1_0 = __shfl_sync(0xffffffffu, a1_g, 8 * t);
      const float a0_1 = __shfl_sync(0xffffffffu, a0_g, 8 * t + 4);
      const float a1_1 = __shfl_sync(0xffffffffu, a1_g, 8 * t + 4);
      st_async4_u32(dst0,
                    pack_bf16(o[0][0] * a0_0 + s0.x * a1_0, o[0][2] * a0_0 + s0.z * a1_0),
                    pack_bf16(o[1][0] * a0_0 + s1.x * a1_0, o[1][2] * a0_0 + s1.z * a1_0),
                    pack_bf16(o[2][0] * a0_0 + s2.x * a1_0, o[2][2] * a0_0 + s2.z * a1_0),
                    pack_bf16(o[3][0] * a0_0 + s3.x * a1_0, o[3][2] * a0_0 + s3.z * a1_0), mb0);
      st_async4_u32(dst1,
                    pack_bf16(o[0][1] * a0_1 + s0.y * a1_1, o[0][3] * a0_1 + s0.w * a1_1),
                    pack_bf16(o[1][1] * a0_1 + s1.y * a1_1, o[1][3] * a0_1 + s1.w * a1_1),
                    pack_bf16(o[2][1] * a0_1 + s2.y * a1_1, o[2][3] * a0_1 + s2.w * a1_1),
                    pack_bf16(o[3][1] * a0_1 + s3.y * a1_1, o[3][3] * a0_1 + s3.w * a1_1), mb1);
      if (t == 0) st_async2(dst_ml, m, l_run * a0_g + ml1.y * a1_g, mb_ml);
    }
  }
  {
    const int rpc = div_ncl(ROWS + ncl - 1, mncl);
    float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
    if (rank + ncl * warp < ROWS) {
      const u32 gw = *(const u32*)(sGate + warp * 64 + 2 * lane);
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      vs2 = vscale * vscale * (1.f / 64.f);
      asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
    }
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    if (rank < ROWS) mbar_wait_cluster(smem_u32(sMbar), 0);
    if (rank + ncl * warp < ROWS) {
      const int i = warp, R = rank + ncl * i, h = hp * 16 + R;
      const int cst = rpc * 36;
      const u32* rc0 = (const u32*)(sRecv + i * 36) + lane;
      float mA = -INFINITY, lA = 0.f;
      if (lane < ncl) {
        const float2 ml = *(const float2*)(sRecv + (lane * rpc + i) * 36 + 32);
        mA = ml.x;
        lA = ml.y;
      }
      const u32 ov0 = rc0[0], ov1 = rc0[cst], ov2 = rc0[2 * cst], ov3 = rc0[3 * cst];
      float M = mA;
#pragma unroll
      for (int sh = 8; sh; sh >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
      const float Mu = (M == -INFINITY) ? 0.f : M;
      const float wA = lane < ncl ? ex2(mA - Mu) : 0.f;
      float lsum = wA * lA;
#pragma unroll
      for (int sh = 8; sh; sh >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
      const float w0 = __shfl_sync(0xffffffffu, wA, 0), w1 = __shfl_sync(0xffffffffu, wA, 1);
      const float w2 = __shfl_sync(0xffffffffu, wA, 2), w3 = __shfl_sync(0xffffffffu, wA, 3);
      float o0 = w0 * bf_lo(ov0) + w2 * bf_lo(ov2), o1 = w0 * bf_hi(ov0) + w2 * bf_hi(ov2);
      float p0 = w1 * bf_lo(ov1) + w3 * bf_lo(ov3), p1 = w1 * bf_hi(ov1) + w3 * bf_hi(ov3);
      for (int c = 4; c < ncl; c += 2) {
        const u32 ovA = rc0[c * cst];
        const u32 ovB = (c + 1 < ncl) ? rc0[(c + 1) * cst] : 0u;
        const float wA_c = __shfl_sync(0xffffffffu, wA, c);
        const float wB_c = __shfl_sync(0xffffffffu, wA, c + 1);
        o0 += wA_c * bf_lo(ovA);
        o1 += wA_c * bf_hi(ovA);
        p0 += wB_c * bf_lo(ovB);
        p1 += wB_c * bf_hi(ovB);
      }
      o0 += p0;
      o1 += p1;
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int sh = 16; sh; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
      const float sc2 = rsqrt_f32(ss * vs2 + eps * lsum * lsum);
      *(u32*)(out + ((size_t)b * Hq + h) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  }
}

template <bool P1> __global__ void __launch_bounds__(128, 3) attn_dec(KARGS) { dec_body<3, P1, 1>(KPASS); }
template <bool P1> __global__ void __launch_bounds__(128, 3) attn_dec1(KARGS) { dec_body<3, P1, 1, true>(KPASS); }
template <bool P1> __global__ void __launch_bounds__(128, 3) __cluster_dims__(8, 1, 1) attn_dec_cl(KARGS) {
  dec_body<4, P1, 8>(KPASS);
}

// one CTA per output row (token, q head), 16 lanes per group, blockDim.x / 16 groups: each group merges a strided
// subset of the row's partials online (four loads in flight), then the groups are merged; rmsnorm, sigmoid gate


__device__ __forceinline__ void cp_wait_dyn(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    default: cp_wait<7>(); break;
  }
}

// ======================= decode, sliding window: one cluster of CL CTAs per (request, kv-head pair) ===========
// Every K/V row of the CTA's slice is requested at once (page entries first, then one cp.async group); the new
// token's row is written into shared memory from registers. 8 warps = 2 kv heads x 4 groups of 32 tokens per pass
// of 128 tokens. The 4 warps of a kv head are merged in shared memory, then each CTA pushes one partial per output
// row into the shared memory of the CTA owning that row (DSMEM); one cluster barrier, then each CTA writes its rows.
template <int CL, int NTILE, bool P1>
__global__ void __launch_bounds__(256, 3) __cluster_dims__(CL, 1, 1) attn_dec_sl(KARGS) {
  constexpr int OWN = (16 + CL - 1) / CL, NPASS = NTILE / 2;
  extern __shared__ __align__(128) u8 smem[];
  u8* sK = smem;                                  // [NTILE][64][128] e4m3, swizzled 16-byte chunks
  u8* sV = sK + NTILE * STAGE_BYTES;
  u8* sQ = sV + NTILE * STAGE_BYTES;              // [2][16][64] f16 (rows 8..15 of each head unused)
  float* sCS = (float*)(sQ + 4096);               // [32][2]
  u32* sGate = (u32*)(sCS + 64);                  // [OWN][32]
  float* sRecv = (float*)(sGate + OWN * 32);      // [OWN][CL][36]: the cluster's 136B bf16x2 partials of this CTA's rows
  unsigned long long* sMbar = (unsigned long long*)(sRecv + OWN * CL * 36);
  // [4 token quarters][16 rows][68] per-warp partials: over the stages when they are large (one more barrier)
  constexpr bool ALIAS = NTILE >= 4;
  float* sPart = ALIAS ? (float*)smem : (float*)(sMbar + 2);

  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, t = lane & 3;
  const int hp = blockIdx.y;
  const int Hq = 8 * Hkv;
  const int b = blockIdx.x >> 4, rank = (int)cluster_ctarank();
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  if (tid == 0) {
    const int nown = (16 - rank + CL - 1) >> 4;  // rows r < 16 with r % CL == rank
    mbar_init(smem_u32(sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(sMbar), (u32)(nown * CL * 136));
  }
  cluster_arrive_relaxed();  // every CTA is running and its mbarrier initialized before anyone stores into it

  if constexpr (CL == 16) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // ---- independent loads first
  const int seq = seq_lens[b];
  const int cc = tid & 7, crow = tid >> 3;
  const int nkind = (tid >> 3) & 1, nkh = (tid >> 4) & 1;
  i64 cloc = 0;
  if (warp == 4) cloc = cache_loc[b];
  if (rope && warp == 5) {
    float sn, cs;
    fast_sincosf((float)positions[b] * inv_freq[lane], &sn, &cs);
    *(float2*)(sCS + scs_off(lane)) = make_float2(cs, sn);
  }

  // ---- this CTA's slice [c0, c1) of the window [st, seq]; position seq is the new token
  const int st = window ? max(0, seq - window + 1) : 0;
  const int n = seq + 1 - st;
  const int chunk = (((n + CL - 1) >> 4) + 15) & ~15;
  const int c0 = st + min(n, rank * chunk), c1 = st + min(n, rank * chunk + chunk);
  const int cend = min(c1, seq);  // cached rows end
  float x[8];
  {
    const int* pt = page_table + (size_t)b * maxp;
    int prow[NTILE][2];
#pragma unroll
    for (int k = 0; k < NTILE; ++k)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int p = c0 + k * TILE + crow + 32 * i;
        prow[k][i] = P1 ? ldg_i32_p(pt + p, p < cend)
                        : ((ldg_i32_p(pt + (p >> log2P), p < cend) << log2P) + (p & ((1 << log2P) - 1)));
      }
    const u32 rowb = (u32)Hkv * 64u;
    const u8* kg = k_cache + hp * 128 + cc * 16;
    const u8* vg = v_cache + hp * 128 + cc * 16;
#pragma unroll
    for (int k = 0; k < NTILE; ++k)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int row = crow + 32 * i, p = c0 + k * TILE + row;
        const size_t src = (size_t)(u32)prow[k][i] * rowb;
        const u32 dst = smem_u32(sK + k * STAGE_BYTES + row * 128 + ((cc ^ swz(row)) << 4));
        if (p != seq) {
          cp_async16(dst, kg + src, p < cend ? 16 : 0);
          cp_async16(dst + NTILE * STAGE_BYTES, vg + src, p < cend ? 16 : 0);
        }
      }
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;\n" : "+l"(qkv) :: "memory");
  if (warp < OWN && rank + CL * warp < 16) {
    const int row = rank + CL * warp, h = hp * 16 + row;
    cp_async4(smem_u32(sGate + warp * 32 + lane),
              qkv + (size_t)b * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + 2 * lane);
  }
  cp_commit();
  uint4 raw = make_uint4(0, 0, 0, 0);
  if (warp < 4) {
    const int qkh = warp >> 1, gq = (tid >> 3) & 7;
    raw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (hp * 16 + qkh * 8 + gq) * 64 + cc * 8);
  } else if (warp == 4) {
    raw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + cc * 8);
  }
  if (warp < 4) {
    unpack8(raw, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= r;
  }
  __syncthreads();
  if (warp < 4) {  // queries: rmsnorm (+rope) -> f16
    const int qkh = warp >> 1, gq = (tid >> 3) & 7;
    if (rope) rope8_cs(x, sCS, cc);
    uint4 w;
    w.x = pack_f16(x[0], x[1]);
    w.y = pack_f16(x[2], x[3]);
    w.z = pack_f16(x[4], x[5]);
    w.w = pack_f16(x[6], x[7]);
    const int qsw = 4 * ((cc & 1) ^ (gq & 1)) + (cc >> 1);
    *(uint4*)(sQ + qkh * 2048 + (gq * 16 + qsw) * 16) = make_uint4(w.x, 0u, w.y, 0u);
    *(uint4*)(sQ + qkh * 2048 + (gq * 16 + qsw + 8) * 16) = make_uint4(w.z, 0u, w.w, 0u);
  } else if (warp == 4) {  // the new token's key/value rows, by the CTA whose slice holds position seq
    if (seq >= c0 && seq < c1) {
      uint2 wv;
      new_kv_row(raw, nkind, 0, cc, sCS, rope, eps, kscale, vscale, wv);
      const int rr = seq - c0, k = rr >> 6, row = rr & 63;
      *(uint2*)((nkind ? sV : sK) + k * STAGE_BYTES + row * 128 + (((nkh * 4 + (cc >> 1)) ^ swz(row)) << 4) +
                (cc & 1) * 8) = wv;
      *(uint2*)((nkind ? v_cache : k_cache) + (size_t)cloc * ((size_t)Hkv * 64) + (hp * 2 + nkh) * 64 + cc * 8) = wv;
    }
  }
  cp_wait<0>();
  __syncthreads();

  const int kh = warp & 1, qq = warp >> 1, tb = 32 * (qq & 1);
  u32 qa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint4 q = ld_shared_v4(smem_u32(sQ + kh * 2048 + (g * 16 + 8 * (ks & 1) + 4 * ((ks >> 1) ^ (g & 1)) + t) * 16));
    qa[ks][0] = q.x; qa[ks][1] = q.y; qa[ks][2] = q.z; qa[ks][3] = q.w;
  }
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  const int k_off = (tb + g) * 128 + (((4 * kh + t) ^ swz(g)) << 4);
  const int cb = 4 * kh + (g >> 1), bo = (g & 1) * 8;
  const int va_off = tb * 128 + (2 * t) * 128 + ((cb ^ swz(2 * t)) << 4) + bo;
  const int vb_off = tb * 128 + (2 * t + 1) * 128 + ((cb ^ swz(2 * t + 1)) << 4) + bo;
  float m_run = -INFINITY, l_run = 0.f, o[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[i][e] = 0.f;

#pragma unroll
  for (int ps = 0; ps < NPASS; ++ps) {
    const int ti = 2 * ps + (qq >> 1);
    const int tpos0 = c0 + ti * TILE + tb;
    if (tpos0 >= c1) break;
    const u8* Kst = sK + ti * STAGE_BYTES;
    const u8* Vst = sV + ti * STAGE_BYTES;
    float s[4][4];
    u32 kr[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 kw = ld_shared_v4(smem_u32(Kst + k_off + j * 1024));
      kr[j][0] = kw.x; kr[j][1] = kw.y; kr[j][2] = kw.z; kr[j][3] = kw.w;
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
    }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        u32 k0, k1;
        f8x4_f16x4(kr[j][ks], k0, k1);
        mma_f16(s[j], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], k0, k1);
      }
    if (tpos0 + 32 > c1) {
      const int rem = c1 - (tpos0 + 2 * t);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (8 * j + e >= rem) s[j][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fmaxf(s[j][0], s[j][1]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (ps == 0) {
      m_run = mx * csc;
    } else {
      const float m_new = fmaxf(m_run, mx * csc);
      if (m_new > m_run) {
        const float mu = (m_new == -INFINITY) ? 0.f : m_new;
        const float corr = ex2(m_run - mu);
        l_run *= corr;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { o[nt][0] *= corr; o[nt][1] *= corr; }
        m_run = m_new;
      }
    }
    const float bias = 8.f - ((m_run == -INFINITY) ? 0.f : m_run);
    const u32 vst_a = smem_u32(Vst) + va_off, vst_b = smem_u32(Vst) + vb_off;
    uint2 va = ld_shared_u64(vst_a), vbb = ld_shared_u64(vst_b);
    uint2 vc = ld_shared_u64(vst_a + 1024), vd = ld_shared_u64(vst_b + 1024);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        s[j][e] = ex2(fmaf(s[j][e], csc, bias));
    l_run += ((s[0][0] + s[0][1]) + (s[1][0] + s[1][1])) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const u32 pa0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
      const u32 pa2 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      uint2 nva, nvbb, nvc, nvd;
      if (kk == 0) {
        nva = ld_shared_u64(vst_a + 2048); nvbb = ld_shared_u64(vst_b + 2048);
        nvc = ld_shared_u64(vst_a + 3072); nvd = ld_shared_u64(vst_b + 3072);
      }
      u32 xa[4], xb[4];
      xa[0] = __byte_perm(va.x, vbb.x, 0x5140); xa[1] = __byte_perm(va.x, vbb.x, 0x7362);
      xa[2] = __byte_perm(va.y, vbb.y, 0x5140); xa[3] = __byte_perm(va.y, vbb.y, 0x7362);
      xb[0] = __byte_perm(vc.x, vd.x, 0x5140); xb[1] = __byte_perm(vc.x, vd.x, 0x7362);
      xb[2] = __byte_perm(vc.y, vd.y, 0x5140); xb[3] = __byte_perm(vc.y, vd.y, 0x7362);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        u32 a0, a1, a2, a3;
        f8x4_f16x4(xa[i], a0, a1);
        f8x4_f16x4(xb[i], a2, a3);
        mma_f16(o[i], a0, a1, a2, a3, pa0, pa2);
      }
      if (kk == 0) { va = nva; vbb = nvbb; vc = nvc; vd = nvd; }
    }
  }
  l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
  l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);

  // ---- per-warp partials -> shared memory; o[nt][e] holds output dim 16 t + 8 e + nt (the V fragments' order)
  if (ALIAS) __syncthreads();
  {
    float* d0 = sPart + (qq * 16 + kh * 8 + 2 * t) * 68 + 4 * g;
    *(float4*)d0 = make_float4(o[0][0], o[0][2], o[1][0], o[1][2]);
    *(float4*)(d0 + 32) = make_float4(o[2][0], o[2][2], o[3][0], o[3][2]);
    float* d1 = sPart + (qq * 16 + kh * 8 + 2 * t + 1) * 68 + 4 * g;
    *(float4*)d1 = make_float4(o[0][1], o[0][3], o[1][1], o[1][3]);
    *(float4*)(d1 + 32) = make_float4(o[2][1], o[2][3], o[3][1], o[3][3]);
    if (t == 0) *(float2*)(sPart + (qq * 16 + kh * 8 + g) * 68 + 64) = make_float2(m_run, l_run);
  }
  __syncthreads();
  // ---- merge the 4 warps of each row; push the CTA's partial into the row's owner: thread = (row, 4 dims)
  {
    const int row = tid >> 4, q4 = tid & 15, q4s = (q4 + 2 * (row & 1)) & 15, qoff = 4 * q4s;
    const float* sp = sPart + row * 68;  // quarter k of this row at sp + k * 16 * 68
    const float2 ml0 = *(const float2*)(sp + 64), ml1 = *(const float2*)(sp + 1088 + 64);
    const float2 ml2 = *(const float2*)(sp + 2176 + 64), ml3 = *(const float2*)(sp + 3264 + 64);
    const float M = fmaxf(fmaxf(ml0.x, ml1.x), fmaxf(ml2.x, ml3.x));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w0 = ex2(ml0.x - Mu), w1 = ex2(ml1.x - Mu), w2 = ex2(ml2.x - Mu), w3 = ex2(ml3.x - Mu);
    const float4 a = *(const float4*)(sp + qoff), b4 = *(const float4*)(sp + 1088 + qoff);
    const float4 c = *(const float4*)(sp + 2176 + qoff), d4 = *(const float4*)(sp + 3264 + qoff);
    const float4 v = make_float4(w0 * a.x + w1 * b4.x + w2 * c.x + w3 * d4.x, w0 * a.y + w1 * b4.y + w2 * c.y + w3 * d4.y,
                                 w0 * a.z + w1 * b4.z + w2 * c.z + w3 * d4.z, w0 * a.w + w1 * b4.w + w2 * c.w + w3 * d4.w);
    const int owner = row & (CL - 1), li = (u32)row / CL;
    const int qcol = ((q4s & 7) << 1) | (q4s >> 3);
    u32 dst = mapa_shared(smem_u32(sRecv + (li * CL + rank) * 36), owner);
    u32 mb = mapa_shared(smem_u32(sMbar), owner);
    u32 pv0 = pack_bf16(v.x, v.y), pv1 = pack_bf16(v.z, v.w);
    float lsum = w0 * ml0.y + w1 * ml1.y + w2 * ml2.y + w3 * ml3.y;
    asm volatile("" : "+r"(dst), "+r"(mb), "+r"(pv0), "+r"(pv1), "+f"(lsum));
    cluster_wait();
    st_async2_u32(dst + 8 * qcol, pv0, pv1, mb);
    if (q4 == 0) st_async2(dst + 128, M, lsum, mb);
  }

  // ---- merge this CTA's rows over the cluster
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if constexpr (OWN == 1 && CL == 16) {  // one row per CTA: 4 warps fold 4 partials each, warp 0 finishes
    if (warp >= 4) return;
    float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
    if (warp == 0) {
      const u32 gw = sGate[lane];
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      vs2 = vscale * vscale * (1.f / 64.f);
      asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
    }
    mbar_wait_cluster(smem_u32(sMbar), 0);
    float* sFin = sPart;
    const float* rp = sRecv;
    float M = rp[(lane & 15) * 36 + 32];
    u32 rv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) rv[k] = ((const u32*)(rp + (4 * warp + k) * 36))[lane];
#pragma unroll
    for (int o2 = 8; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    float o0 = 0.f, o1 = 0.f, ls = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float* pc = rp + (4 * warp + k) * 36;
      const float2 mlk = *(const float2*)(pc + 32);
      const float w = ex2(mlk.x - Mu);
      o0 += w * bf_lo(rv[k]);
      o1 += w * bf_hi(rv[k]);
      ls += w * mlk.y;
    }
    if (warp > 0) {
      *(float2*)(sFin + warp * 68 + 2 * lane) = make_float2(o0, o1);
      if (lane == 0) sFin[warp * 68 + 64] = ls;
    }
    bar_named(1, 128);
    if (warp == 0) {
#pragma unroll
      for (int w8 = 1; w8 < 4; ++w8) {
        const float2 v = *(const float2*)(sFin + w8 * 68 + 2 * lane);
        o0 += v.x;
        o1 += v.y;
        ls += sFin[w8 * 68 + 64];
      }
      // rmsnorm(o * inv) = o * inv * rsqrt(inv^2 mean(o^2) + eps): the square sum does not wait for the division
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      const float sc2 = rsqrt_f32(ss * vs2 + eps * ls * ls);
      *(u32*)(out + ((size_t)b * Hq + hp * 16 + rank) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  } else if (warp < OWN && rank + CL * warp < 16) {
    mbar_wait_cluster(smem_u32(sMbar), 0);
    const int row = rank + CL * warp;
    const float* rp = sRecv + warp * CL * 36;
    float mA = -INFINITY, lA = 0.f;
    if (lane < CL) { mA = rp[lane * 36 + 32]; lA = rp[lane * 36 + 33]; }
    float M = mA;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wA = ex2(mA - Mu);
    float ls = wA * lA;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o2);
    float o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int c = 0; c < CL; ++c) {
      const float w = __shfl_sync(0xffffffffu, wA, c);
      const u32 v = ((const u32*)(rp + c * 36))[lane];
      o0 += w * bf_lo(v);
      o1 += w * bf_hi(v);
    }
    const float inv = vscale / ls;
    o0 *= inv;
    o1 *= inv;
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
    const u32 gw = sGate[warp * 32 + lane];
    const float y0 = o0 * rs / (1.f + __expf(-bf_lo(gw)));
    const float y1 = o1 * rs / (1.f + __expf(-bf_hi(gw)));
    *(u32*)(out + ((size_t)b * Hq + hp * 16 + row) * 64 + 2 * lane) = pack_bf16(y0, y1);
  }
}

// Decode sliding: a cluster per KV head, four warps per CTA, one 32-token quarter per warp.
// Two 64-token halves occupy the two 64-byte halves of each shared row. Query and output math are unchanged;
// splitting the heads doubles the available SM parallelism and halves the warps and shared memory per CTA.
template <int CL, int NTILE, bool P1>
__global__ void __launch_bounds__(128, 6) __cluster_dims__(CL, 1, 1) attn_dec_hs(KARGS) {
  constexpr int OWN = (8 + CL - 1) / CL, NPASS = NTILE / 2;
  extern __shared__ __align__(128) u8 smem[];
  u8* sK = smem;                                  // [NPASS][64][128], two 64-token halves packed into each row
  u8* sV = sK + NPASS * STAGE_BYTES;
  u8* sQ = sV + NPASS * STAGE_BYTES;              // eight queries, zero-padded HMMA fragments, XOR-swizzled 16-byte vectors
  float* sCS = (float*)(sQ + 2048);               // [32][2]
  u32* sGate = (u32*)(sCS + 64);                  // [OWN][32]
  float* sRecv = (float*)(sGate + OWN * 32);      // [OWN][CL][36]: the cluster's 136B bf16x2 partials of this CTA's rows
  unsigned long long* sMbar = (unsigned long long*)(sRecv + OWN * CL * 36);
  // [4 token quarters][8 rows][68] per-warp partials: over the stages when they are large (one more barrier)
  constexpr bool ALIAS = NTILE >= 4;
  float* sPart = ALIAS ? (float*)smem : (float*)(sMbar + 2);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int hp = blockIdx.y;
  const int Hq = 8 * Hkv;
  const int b = blockIdx.x >> 4, rank = (int)cluster_ctarank();
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  if (tid == 0) {
    const int nown = (8 - rank + CL - 1) >> 4;  // rows r < 8 with r % CL == rank
    mbar_init(smem_u32(sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(sMbar), (u32)(nown * CL * 136));
  }
  cluster_arrive_relaxed();  // every CTA is running and its mbarrier initialized before anyone stores into it

  if constexpr (CL == 16) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // ---- independent loads first
  const int seq = seq_lens[b];
  const int cc = tid & 7;
  const int nkind = (tid >> 3) & 1;
  i64 cloc = 0;
  if (tid >= 64 && tid < 80) cloc = cache_loc[b];
  if (rope && tid >= 96) {
    float sn, cs;
    fast_sincosf((float)positions[b] * inv_freq[tid - 96], &sn, &cs);
    *(float2*)(sCS + scs_off(tid - 96)) = make_float2(cs, sn);
  }

  // ---- this CTA's slice [c0, c1) of the window [st, seq]; position seq is the new token
  const int st = window ? max(0, seq - window + 1) : 0;
  const int n = seq + 1 - st;
  const int chunk = (((n + CL - 1) >> 4) + 15) & ~15;
  const int c0 = st + min(n, rank * chunk), c1 = st + min(n, rank * chunk + chunk);
  const int cend = min(c1, seq);  // cached rows end
  {
    const int* pt = page_table + (size_t)b * maxp;
    const int rc = tid >> 2, dc = tid & 3;
    int prow[NPASS][4];
#pragma unroll
    for (int k = 0; k < NPASS; ++k)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int p = c0 + k * 128 + rc + 32 * i;
        prow[k][i] = P1 ? ldg_i32_p(pt + p, p < cend)
                        : ((ldg_i32_p(pt + (p >> log2P), p < cend) << log2P) + (p & ((1 << log2P) - 1)));
      }
    const u32 rowb = (u32)Hkv * 64u;
    const u8* kg = k_cache + hp * 64 + dc * 16;
    const u8* vg = v_cache + hp * 64 + dc * 16;
#pragma unroll
    for (int k = 0; k < NPASS; ++k)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tok = rc + 32 * i, row = tok & 63, half = tok >> 6;
        const int p = c0 + k * 128 + tok;
        const size_t src = (size_t)(u32)prow[k][i] * rowb;
        const u32 dst = smem_u32(sK + k * STAGE_BYTES + row * 128 + (((4 * half + dc) ^ swz(row)) << 4));
        if (p != seq) {
          cp_async16(dst, kg + src, p < cend ? 16 : 0);
          cp_async16(dst + NPASS * STAGE_BYTES, vg + src, p < cend ? 16 : 0);
        }
      }
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;\n" : "+l"(qkv) :: "memory");
  if (warp < OWN && rank + CL * warp < 8) {
    const int row = rank + CL * warp, h = hp * 8 + row;
    cp_async4(smem_u32(sGate + warp * 32 + lane),
              qkv + (size_t)b * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + 2 * lane);
  }
  cp_commit();
  uint4 raw = make_uint4(0, 0, 0, 0);
  if (tid < 64) {
    const int gq = tid >> 3;
    raw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (hp * 8 + gq) * 64 + cc * 8);
  } else if (tid < 80) {
    raw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (Hq + nkind * Hkv + hp) * 64 + cc * 8);
  }

  __syncthreads();
  if (tid < 64) {  // queries: rmsnorm (+rope) -> f16
    const int gq = tid >> 3;
    float x[8];
    unpack8(raw, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= r;
    if (rope) rope8_cs(x, sCS, cc);
    uint4 w;
    w.x = pack_f16(x[0], x[1]);
    w.y = pack_f16(x[2], x[3]);
    w.z = pack_f16(x[4], x[5]);
    w.w = pack_f16(x[6], x[7]);
    // Materialize complete HMMA A fragments, including the zero dummy query rows. The XOR spreads the
    // 16-byte fragments over shared-memory banks; LDS.128 supplies contiguous registers directly.
    const int qsw = 4 * ((cc & 1) ^ (gq & 1)) + (cc >> 1);
    *(uint4*)(sQ + (gq * 16 + qsw) * 16) = make_uint4(w.x, 0u, w.y, 0u);
    *(uint4*)(sQ + (gq * 16 + qsw + 8) * 16) = make_uint4(w.z, 0u, w.w, 0u);
  } else if (tid < 96) {  // all lanes of warp 2 take part in the new-row norm; lanes 16..31 are unused
    if (seq >= c0 && seq < c1) {
      uint2 wv;
      new_kv_row(raw, nkind, 0, cc, sCS, rope, eps, kscale, vscale, wv);
      if (tid < 80) {
        const int rr = seq - c0, k = rr >> 7, row = rr & 63, half = (rr >> 6) & 1;
        *(uint2*)((nkind ? sV : sK) + k * STAGE_BYTES + row * 128 + (((half * 4 + (cc >> 1)) ^ swz(row)) << 4) +
                  (cc & 1) * 8) = wv;
        *(uint2*)((nkind ? v_cache : k_cache) + (size_t)cloc * ((size_t)Hkv * 64) + hp * 64 + cc * 8) = wv;
      }
    }
  }

  cp_wait<0>();
  __syncthreads();

  const int kh = __shfl_sync(0xffffffffu, warp >> 1, 0), qq = __shfl_sync(0xffffffffu, warp, 0), tb = 32 * (qq & 1);
  u32 qa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint4 q = ld_shared_v4(smem_u32(sQ + (g * 16 + 8 * (ks & 1) + 4 * ((ks >> 1) ^ (g & 1)) + t) * 16));
    qa[ks][0] = q.x; qa[ks][1] = q.y; qa[ks][2] = q.z; qa[ks][3] = q.w;
  }
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  const int k_off = (tb + g) * 128 + (((4 * kh + t) ^ swz(g)) << 4);
  const int cb = 4 * kh + (g >> 1), bo = (g & 1) * 8;
  const int va_off = tb * 128 + (2 * t) * 128 + ((cb ^ swz(2 * t)) << 4) + bo;
  const int vb_off = tb * 128 + (2 * t + 1) * 128 + ((cb ^ swz(2 * t + 1)) << 4) + bo;
  float m_run = -INFINITY, l_run = 0.f, o[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[i][e] = 0.f;

#pragma unroll
  for (int ps = 0; ps < NPASS; ++ps) {
    const int ti = 2 * ps + (qq >> 1);
    const int tpos0 = c0 + ti * TILE + tb;
    if (tpos0 >= c1) break;
    const u8* Kst = sK + ps * STAGE_BYTES;
    const u8* Vst = sV + ps * STAGE_BYTES;
    float s[4][4];
    u32 kr[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 kw = ld_shared_v4(smem_u32(Kst + k_off + j * 1024));
      kr[j][0] = kw.x; kr[j][1] = kw.y; kr[j][2] = kw.z; kr[j][3] = kw.w;
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
    }
    // Reuse Q's fragment while four independent dot products cover the HMMA dependency latency.
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        u32 k0, k1;
        f8x4_f16x4(kr[j][ks], k0, k1);
        mma_f16(s[j], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], k0, k1);
      }
    if (tpos0 + 32 > c1) {
      const int rem = c1 - (tpos0 + 2 * t);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (8 * j + e >= rem) s[j][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fmaxf(s[j][0], s[j][1]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (ps == 0) {
      m_run = mx * csc;
    } else {
      const float m_new = fmaxf(m_run, mx * csc);
      if (m_new > m_run) {
        const float mu = (m_new == -INFINITY) ? 0.f : m_new;
        const float corr = ex2(m_run - mu);
        l_run *= corr;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { o[nt][0] *= corr; o[nt][1] *= corr; }
        m_run = m_new;
      }
    }
    const float bias = 8.f - ((m_run == -INFINITY) ? 0.f : m_run);
    const u32 vst_a = smem_u32(Vst) + va_off, vst_b = smem_u32(Vst) + vb_off;
    uint2 va = ld_shared_u64(vst_a), vbb = ld_shared_u64(vst_b);
    uint2 vc = ld_shared_u64(vst_a + 1024), vd = ld_shared_u64(vst_b + 1024);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        s[j][e] = ex2(fmaf(s[j][e], csc, bias));
    l_run += ((s[0][0] + s[0][1]) + (s[1][0] + s[1][1])) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const u32 pa0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
      const u32 pa2 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      uint2 nva, nvbb, nvc, nvd;
      if (kk == 0) {
        nva = ld_shared_u64(vst_a + 2048); nvbb = ld_shared_u64(vst_b + 2048);
        nvc = ld_shared_u64(vst_a + 3072); nvd = ld_shared_u64(vst_b + 3072);
      }
      u32 xa[4], xb[4];
      xa[0] = __byte_perm(va.x, vbb.x, 0x5140); xa[1] = __byte_perm(va.x, vbb.x, 0x7362);
      xa[2] = __byte_perm(va.y, vbb.y, 0x5140); xa[3] = __byte_perm(va.y, vbb.y, 0x7362);
      xb[0] = __byte_perm(vc.x, vd.x, 0x5140); xb[1] = __byte_perm(vc.x, vd.x, 0x7362);
      xb[2] = __byte_perm(vc.y, vd.y, 0x5140); xb[3] = __byte_perm(vc.y, vd.y, 0x7362);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        u32 a0, a1, a2, a3;
        f8x4_f16x4(xa[i], a0, a1);
        f8x4_f16x4(xb[i], a2, a3);
        mma_f16(o[i], a0, a1, a2, a3, pa0, pa2);
      }
      if (kk == 0) { va = nva; vbb = nvbb; vc = nvc; vd = nvd; }
    }
  }
  l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
  l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);

  // ---- per-warp partials -> shared memory; o[nt][e] holds output dim 16 t + 8 e + nt (the V fragments' order)
  if (ALIAS) __syncthreads();
  {
    float* d0 = sPart + (qq * 8 + 2 * t) * 68 + 4 * g;
    *(float4*)d0 = make_float4(o[0][0], o[0][2], o[1][0], o[1][2]);
    *(float4*)(d0 + 32) = make_float4(o[2][0], o[2][2], o[3][0], o[3][2]);
    float* d1 = sPart + (qq * 8 + 2 * t + 1) * 68 + 4 * g;
    *(float4*)d1 = make_float4(o[0][1], o[0][3], o[1][1], o[1][3]);
    *(float4*)(d1 + 32) = make_float4(o[2][1], o[2][3], o[3][1], o[3][3]);
    if (t == 0) *(float2*)(sPart + (qq * 8 + g) * 68 + 64) = make_float2(m_run, l_run);
  }
  __syncthreads();
  // ---- merge the 4 warps of each row; push the CTA's partial into the row's owner: thread = (row, 4 dims)
  {
    const int row = tid >> 4, q4 = tid & 15;
    const float* sp = sPart + row * 68;  // quarter k of this row at sp + k * 8 * 68
    const float2 ml0 = *(const float2*)(sp + 64), ml1 = *(const float2*)(sp + 544 + 64);
    const float2 ml2 = *(const float2*)(sp + 1088 + 64), ml3 = *(const float2*)(sp + 1632 + 64);
    const float M = fmaxf(fmaxf(ml0.x, ml1.x), fmaxf(ml2.x, ml3.x));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w0 = ex2(ml0.x - Mu), w1 = ex2(ml1.x - Mu), w2 = ex2(ml2.x - Mu), w3 = ex2(ml3.x - Mu);
    const float4 a = *(const float4*)(sp + 4 * q4), b4 = *(const float4*)(sp + 544 + 4 * q4);
    const float4 c = *(const float4*)(sp + 1088 + 4 * q4), d4 = *(const float4*)(sp + 1632 + 4 * q4);
    const float4 v = make_float4(w0 * a.x + w1 * b4.x + w2 * c.x + w3 * d4.x, w0 * a.y + w1 * b4.y + w2 * c.y + w3 * d4.y,
                                 w0 * a.z + w1 * b4.z + w2 * c.z + w3 * d4.z, w0 * a.w + w1 * b4.w + w2 * c.w + w3 * d4.w);
    const int owner = row & (CL - 1), li = (u32)row / CL;
    const int qcol = ((q4 & 7) << 1) | (q4 >> 3);
    u32 dst = mapa_shared(smem_u32(sRecv + (li * CL + rank) * 36), owner);
    u32 mb = mapa_shared(smem_u32(sMbar), owner);
    u32 pv0 = pack_bf16(v.x, v.y), pv1 = pack_bf16(v.z, v.w);
    float lsum = w0 * ml0.y + w1 * ml1.y + w2 * ml2.y + w3 * ml3.y;
    asm volatile("" : "+r"(dst), "+r"(mb), "+r"(pv0), "+r"(pv1), "+f"(lsum));
    cluster_wait();
    st_async2_u32(dst + 8 * qcol, pv0, pv1, mb);
    if (q4 == 0) st_async2(dst + 128, M, lsum, mb);
  }

  // ---- merge this CTA's rows over the cluster
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if constexpr (OWN == 1 && CL == 16) {
    if (rank >= 8) return;  // one row per owner CTA: warp w folds four partials, warp 0 finishes
    float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;  // sigmoid of the gate logits, while the peers' partials arrive
    if (qq == 0) {
      const u32 gw = sGate[lane];
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      vs2 = vscale * vscale * (1.f / 64.f);
      asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
    }
    mbar_wait_cluster(smem_u32(sMbar), 0);
    float* sFin = sPart;  // [4 warps][68]: the pre-merge rows are consumed
    const float* rp = sRecv;
    float M = rp[(lane & 15) * 36 + 32];
    u32 rv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) rv[k] = ((const u32*)(rp + (4 * qq + k) * 36))[lane];
#pragma unroll
    for (int o2 = 8; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    float o0 = 0.f, o1 = 0.f, ls = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float* pc = rp + (4 * qq + k) * 36;
      const float2 mlk = *(const float2*)(pc + 32);
      const float w = ex2(mlk.x - Mu);
      o0 += w * bf_lo(rv[k]);
      o1 += w * bf_hi(rv[k]);
      ls += w * mlk.y;
    }
    if (qq > 0) {
      *(float2*)(sFin + qq * 68 + 2 * lane) = make_float2(o0, o1);
      if (lane == 0) sFin[qq * 68 + 64] = ls;
    }
    __syncthreads();
    if (qq == 0) {
#pragma unroll
      for (int w8 = 1; w8 < 4; ++w8) {
        const float2 v = *(const float2*)(sFin + w8 * 68 + 2 * lane);
        o0 += v.x;
        o1 += v.y;
        ls += sFin[w8 * 68 + 64];
      }
      // rmsnorm(o * inv) = o * inv * rsqrt(inv^2 mean(o^2) + eps): the square sum does not wait for the division
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      const float sc2 = rsqrt_f32(ss * vs2 + eps * ls * ls);
      *(u32*)(out + ((size_t)b * Hq + hp * 8 + rank) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  } else if (warp < OWN && rank + CL * warp < 8) {
    mbar_wait_cluster(smem_u32(sMbar), 0);
    const int row = rank + CL * warp;
    const float* rp = sRecv + warp * CL * 36;
    float mA = -INFINITY, lA = 0.f;
    if (lane < CL) { mA = rp[lane * 36 + 32]; lA = rp[lane * 36 + 33]; }
    float M = mA;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wA = ex2(mA - Mu);
    float ls = wA * lA;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o2);
    float o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int c = 0; c < CL; ++c) {
      const float w = __shfl_sync(0xffffffffu, wA, c);
      const u32 v = ((const u32*)(rp + c * 36))[lane];
      o0 += w * bf_lo(v);
      o1 += w * bf_hi(v);
    }
    const float inv = vscale / ls;
    o0 *= inv;
    o1 *= inv;
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
    const u32 gw = sGate[warp * 32 + lane];
    const float y0 = o0 * rs / (1.f + __expf(-bf_lo(gw)));
    const float y1 = o1 * rs / (1.f + __expf(-bf_hi(gw)));
    *(u32*)(out + ((size_t)b * Hq + hp * 8 + row) * 64 + 2 * lane) = pack_bf16(y0, y1);
  }
}

// ======================= verify, sliding window: one cluster of CL CTAs per (request, kv head) ================
// CTA = a slice of the window for ONE kv head; a stage holds 128 tokens' 64-byte K (and V) rows, two tokens per
// 128-byte shared-memory row (token r and 64 + r), so the 128B-swizzle wgmma layouts of the two-head kernel apply
// with the warpgroup index in place of the head index: warpgroup w takes tokens [64 w, 64 w + 64) of every stage.
// All stages are requested at once (processed last-first: the block's new tokens sit in the last stage of the last
// CTA and are ready early). Warpgroups are merged in shared memory, then each CTA pushes one partial per output row
// into the shared memory of the CTA owning it (st.async, counted on the owner's mbarrier).
template <int CL, int NSTG, bool P1>
__global__ void __launch_bounds__(256, 1) __cluster_dims__(CL, 1, 1) attn_ver_sl(KARGS) {
  constexpr int L = 8, OWN = 64 / CL;
  static_assert(CL == 16, "the final merge assumes 4 rows per CTA");
  extern __shared__ u8 smem_raw[];
  u8* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  u8* sK = smem;                         // [NSTG][64][128 B] e4m3, 128B swizzle
  u8* sV = sK + NSTG * STAGE_BYTES;
  u8* sQ = sV + NSTG * STAGE_BYTES;      // [64 rows][128 B] e4m3 (bytes 0..63), 128B swizzle
  u8* sVh = sQ + 8192;                   // [2][64 tok][64] f16, 128B swizzle
  u8* sOnes = sVh + 16384;               // ones column of [V | 1]
  float* sCS = (float*)(sOnes + 2048);   // [8][32][2]
  u32* sGate = (u32*)(sCS + L * 64);     // [OWN][32]
  float* sRecv = (float*)(sGate + OWN * 32);  // [CL source CTAs][OWN][68]
  unsigned long long* sMbar = (unsigned long long*)(sRecv + OWN * CL * 68);
  u8* sNew = (u8*)(sMbar + 2);           // [2 kinds][8 tokens][64] e4m3: the block's new key / value rows
  float* sPart = (float*)(sNew + 1024);  // [64][68] warpgroup 1 partials (own buffer: no pre-write barrier)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wg = tid >> 7, wtid = tid & 127, w4 = warp & 3;
  const int kvh = blockIdx.y;
  const int Hq = 8 * Hkv;
  const int b = blockIdx.x >> 4, rank = (int)cluster_ctarank();
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  if (tid == 0) {
    mbar_init(smem_u32(sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(sMbar), (u32)(OWN * CL * 136));
  }
  cluster_arrive_relaxed();

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // ---- independent loads first
  const int seq = seq_lens[b];
  const int cc = tid & 7, crow = tid >> 3;
  const int njj = crow & 7, nkind = crow >> 3;
  i64 cloc = 0;
  if (tid < 128 && rank == CL - 1) cloc = cache_loc[b * L + njj];
  const float rpos = rope ? (float)positions[b * L + (tid >> 5)] : 0.f;
  const float rfreq = rope ? inv_freq[tid & 31] : 0.f;
  const int st = window ? max(0, seq - window + 1) : 0;
  const int chunk = (((seq - st + CL - 1) >> 4) + 15) & ~15;
  const int c0 = min(st + rank * chunk, seq);
  const int c1 = (rank == CL - 1) ? seq : min(st + (rank + 1) * chunk, seq);
  const int cend = c1;
  const int nstg = (c1 - c0 + 127) >> 7;
  {
    const int ct = tid & 3, ctok = tid >> 2;
    const int* pt = page_table + (size_t)b * maxp;
    int prow[NSTG][2];
#pragma unroll
    for (int s = 0; s < NSTG; ++s)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int p = c0 + s * 128 + ctok + 64 * i;
        prow[s][i] = P1 ? ldg_i32_p(pt + p, p < cend)
                        : ((ldg_i32_p(pt + (p >> log2P), p < cend) << log2P) + (p & ((1 << log2P) - 1)));
      }
    const u32 rowb = (u32)Hkv * 64u;
    const u8* kg = k_cache + kvh * 64 + ct * 16;
    const u8* vg = v_cache + kvh * 64 + ct * 16;
#pragma unroll
    for (int s = 0; s < NSTG; ++s)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int p = c0 + s * 128 + ctok + 64 * i;
        const size_t src = (size_t)(u32)prow[s][i] * rowb;
        u8* dk = sK + s * STAGE_BYTES + ctok * 128 + (((4 * i + ct) ^ (ctok & 7)) << 4);
        if (p < cend) {
          cp_async16(smem_u32(dk), kg + src, 16);
          cp_async16(smem_u32(dk + NSTG * STAGE_BYTES), vg + src, 16);
        } else if (p >= c1 && s < nstg) {
          *(uint4*)dk = make_uint4(0, 0, 0, 0);
          *(uint4*)(dk + NSTG * STAGE_BYTES) = make_uint4(0, 0, 0, 0);
        }
      }
    cp_commit();
  }
  if (rope) {
    float sn, cs;
    fast_sincosf(rpos * rfreq, &sn, &cs);
    *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
  }
  if (tid >= 128) {
    const int ci = tid & 127, r = (ci >> 3) & 7, phys = ci & 7;
    *(uint4*)(sOnes + ci * 16) = ((phys ^ r) == 0) ? make_uint4(0x3C00u, 0u, 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
  }
  asm volatile("griddepcontrol.wait;\n" : "+l"(qkv) :: "memory");
  for (int i = warp; i < OWN; i += 8) {
    const int row = rank + CL * i, j = row >> 3, gq = row & 7;
    cp_async4(smem_u32(sGate + i * 32 + lane),
              qkv + (size_t)(b * L + j) * qkv_stride + (Hq + 2 * Hkv) * 64 + (kvh * 8 + gq) * 64 + 2 * lane);
  }
  cp_commit();
  uint4 qraw[2];
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int r = pass * 32 + crow, j = r >> 3, gq = r & 7;
    qraw[pass] = *(const uint4*)(qkv + (size_t)(b * L + j) * qkv_stride + (kvh * 8 + gq) * 64 + cc * 8);
  }
  uint4 nraw = make_uint4(0, 0, 0, 0);
  if (tid < 128) {
    nraw = *(const uint4*)(qkv + (size_t)(b * L + njj) * qkv_stride + (Hq + nkind * Hkv + kvh) * 64 + cc * 8);
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {  // queries: rmsnorm (+rope) -> e4m3
    const int r = pass * 32 + crow, j = r >> 3;
    float x[8];
    unpack8(qraw[pass], x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= rs;
    if (rope) rope8_cs(x, sCS + j * 64, cc);
    uint2 wv;
    wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
    wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
    *(uint2*)(sQ + r * 128 + (((cc >> 1) ^ (r & 7)) << 4) + (cc & 1) * 8) = wv;
  }
  if (tid < 128) {  // the block's new key / value rows of this kv head
    float x[8];
    unpack8(nraw, x);
    if (nkind == 0) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) rope8_cs(x, sCS + njj * 64, cc);
    }
    const float inv = rcp_f32(nkind ? vscale : kscale);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv;
    uint2 wv;
    wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
    wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
    *(uint2*)(sNew + nkind * 512 + njj * 64 + cc * 8) = wv;
    if (rank == CL - 1)
      *(uint2*)((nkind ? v_cache : k_cache) + (size_t)cloc * ((size_t)Hkv * 64) + kvh * 64 + cc * 8) = wv;
  }
  fence_async_smem();
  __syncthreads();

  // ---- per warpgroup: tokens [64 wg, 64 wg + 64) of each stage, last stage first
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  // V^T of this warpgroup's 64 tokens: [72 rows][64 B] e4m3, K-major B of the FP8 PV (64B swizzle), row 64 = ones;
  // transposed with ldmatrix.trans + byte permutes + stmatrix exactly as in attn_vp (dims 16 w4.. of chunk 4 wg + w4)
  const u32 vh_addr = smem_u32(sVh + wg * 8192);
  const u32 dvt_lo = ((vh_addr & 0x3FFFF) >> 4) | (1u << 16), dvt_hi = 32u | (2u << 30);
  const u32 vrd = lane * 128 + (((4 * wg + w4) ^ (lane & 7)) << 4);
  const int vmi = lane >> 3, vrr = lane & 7, vn = 16 * w4 + 2 * vrr + (((vrr >= 4) ? 1 : 0) ^ (vmi & 1));
  const u32 vwr = vh_addr + vn * 64 + ((((vmi >> 1) ^ (vn >> 1)) & 3) << 4);
  const u32 vsel0 = (g < 4) ? 0x6420u : 0x7531u, vsel1 = vsel0 ^ 0x1111u;
  asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(vh_addr + 4096 + 4 * wtid), "r"(wtid < 16 ? 0x38383838u : 0u) : "memory");
  const unsigned long long dQ = gdesc(smem_u32(sQ));
  const unsigned long long dK = gdesc(smem_u32(sK) + 64 * wg);
  int qlo[2], qhi[2];
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int jq = 2 * w4 + hf;
    qhi[hf] = min(c1 - 1, seq + jq);
    qlo[hf] = window ? seq + jq - window + 1 : 0;
  }
  float m_run[2] = {-INFINITY, -INFINITY};
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  // the final merge's half-1 warp of row rank + CL * (warp & 3) keeps the row's query dims 2 lane, 2 lane + 1 (sQ is
  // overwritten by the merge buffers)
  u16 qnew = 0;
  if (warp >= 4) {
    const int row = rank + CL * (warp & 3), qc = lane >> 2;
    qnew = *(const u16*)(sQ + row * 128 + (((qc >> 1) ^ (row & 7)) << 4) + (qc & 1) * 8 + 2 * (lane & 3));
  }
  cp_wait<0>();
  fence_async_smem();
  __syncthreads();
#pragma unroll 1
  for (int it = 0; it < nstg; ++it) {
    const int s = nstg - 1 - it;
    const int tpos0 = c0 + s * 128 + 64 * wg;
    if (tpos0 >= c1) continue;
    {
      const u32 ra = smem_u32(sV + s * STAGE_BYTES) + vrd;
      u32 d0, d1, d2, d3, e0, e1, e2, e3;
      ldsm_x4_t(ra, d0, d1, d2, d3);
      ldsm_x4_t(ra + 32 * 128, e0, e1, e2, e3);
      stsm_x4(vwr, prmt(d0, d1, vsel0), prmt(d0, d1, vsel1), prmt(d2, d3, vsel0), prmt(d2, d3, vsel1));
      stsm_x4(vwr ^ 32u, prmt(e0, e1, vsel0), prmt(e0, e1, vsel1), prmt(e2, e3, vsel0), prmt(e2, e3, vsel1));
    }
    float sc[32];
    const unsigned long long dKs = dK + (unsigned long long)((s * STAGE_BYTES) >> 4);
    int need_mask = (tpos0 + TILE > c1) || (tpos0 + TILE > seq + 1) || (window && tpos0 < seq + L - window);
    asm volatile("" : "+r"(need_mask));  // decided before the wgmmas (nothing scheduled between them)
    fence_acc<32>(sc);  // pin the accumulators: no compiler waits between the chained wgmmas
    wg_fence();
    wgmma_qk_lh(sc, (u32)dQ, (u32)(dQ >> 32), (u32)dKs, (u32)(dKs >> 32), 0);
    wgmma_qk_lh(sc, (u32)dQ + 2, (u32)(dQ >> 32), (u32)dKs + 2, (u32)(dKs >> 32), 1);
    wg_commit();
    fence_acc<32>(sc);
    wg_wait<0>();
    fence_acc<32>(sc);
    if (need_mask) {
      const int tpos = tpos0 + 2 * t;
      const int rem0 = qhi[0] - tpos, rem1 = qhi[1] - tpos;
      const int rlo0 = qlo[0] - tpos, rlo1 = qlo[1] - tpos;
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c = 8 * j + (e & 1);
          const bool ok = (e >> 1) ? (c >= rlo1 && c <= rem1) : (c >= rlo0 && c <= rem0);
          if (!ok) sc[4 * j + e] = -INFINITY;
        }
    }
    float m_new[2];
    bool grow = false;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fmaxf(sc[4 * j + 2 * hf], sc[4 * j + 2 * hf + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      m_new[hf] = fmaxf(m_run[hf], mx * csc);
      grow |= m_new[hf] > m_run[hf];
    }
    if (it == 0) {
      m_run[0] = m_new[0];
      m_run[1] = m_new[1];
    } else if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float mu = (m_new[hf] == -INFINITY) ? 0.f : m_new[hf];
        const float corr = ex2(m_run[hf] - mu);
        m_run[hf] = m_new[hf];
#pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
          o[4 * nt + 2 * hf] *= corr;
          o[4 * nt + 2 * hf + 1] *= corr;
        }
      }
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float bias = 8.f - ((m_run[hf] == -INFINITY) ? 0.f : m_run[hf]);
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) sc[4 * j + 2 * hf + e] = ex2(fmaf(sc[4 * j + 2 * hf + e], csc, bias));
    }
    u32 pa[2][4];  // e4m3 P (FA3 key order, P <= 256: the max is exact here)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j0 = 4 * h;
      pa[h][0] = pack_e4m3(sc[4 * j0], sc[4 * j0 + 1], sc[4 * j0 + 4], sc[4 * j0 + 5]);
      pa[h][1] = pack_e4m3(sc[4 * j0 + 2], sc[4 * j0 + 3], sc[4 * j0 + 6], sc[4 * j0 + 7]);
      pa[h][2] = pack_e4m3(sc[4 * j0 + 8], sc[4 * j0 + 9], sc[4 * j0 + 12], sc[4 * j0 + 13]);
      pa[h][3] = pack_e4m3(sc[4 * j0 + 10], sc[4 * j0 + 11], sc[4 * j0 + 14], sc[4 * j0 + 15]);
    }
    fence_async_smem();
    fence_frag8(pa);
    fence_acc<36>(o);
    wg_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h) wgmma_pv72_e4m3(o, pa[h][0], pa[h][1], pa[h][2], pa[h][3], dvt_lo + 2 * h, dvt_hi);
    wg_commit();
    fence_acc<36>(o);
    wg_wait<0>();
    fence_acc<36>(o);
    if (NSTG > 1 && it + 1 < nstg) bar_named(1 + wg, 128);  // sVh is rewritten by the next stage
  }
  {
    float4* sm_wt = (float4*)sPart + wtid;
    float2* sml_base = (float2*)((float4*)sPart + 1024);
    u32 dst[2], mb[2];
    if (wg == 1) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * w4 + 8 * hf + g;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
          const int nt0 = 2 * g4, nt1 = 2 * g4 + 1;
          sm_wt[128 * (4 * hf + g4)] = make_float4(o[4 * nt0 + 2 * hf], o[4 * nt0 + 2 * hf + 1], o[4 * nt1 + 2 * hf], o[4 * nt1 + 2 * hf + 1]);
        }
        if (t == 0) sml_base[row] = make_float2(m_run[hf], o[32 + 2 * hf]);
      }
    } else {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * w4 + 8 * hf + g;
        const int owner = row & (CL - 1), li = row >> 4;
        dst[hf] = mapa_shared(smem_u32(sRecv + (rank * OWN + li) * 36), owner);
        mb[hf] = mapa_shared(smem_u32(sMbar), owner);
      }
      asm volatile("" : "+r"(dst[0]), "+r"(dst[1]), "+r"(mb[0]), "+r"(mb[1]));
    }
    __syncthreads();
    cluster_wait();  // every peer is running with its mbarrier initialized
    if (wg == 0) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * w4 + 8 * hf + g;
        float4 s4[4];
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) s4[g4] = sm_wt[128 * (4 * hf + g4)];
        const float2 ml1 = sml_base[row];
        const float M = fmaxf(m_run[hf], ml1.x);
        const float Mu = (M == -INFINITY) ? 0.f : M;
        const float a0 = ex2(m_run[hf] - Mu), a1 = ex2(ml1.x - Mu);
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const int b0 = 16 * g2 + 2 * hf;
          const float4 va = s4[2 * g2], vb = s4[2 * g2 + 1];
          st_async4_u32(dst[hf] + 64 * g2 + 16 * t,
                        pack_bf16(o[b0] * a0 + va.x * a1, o[b0 + 1] * a0 + va.y * a1),
                        pack_bf16(o[b0 + 4] * a0 + va.z * a1, o[b0 + 5] * a0 + va.w * a1),
                        pack_bf16(o[b0 + 8] * a0 + vb.x * a1, o[b0 + 9] * a0 + vb.y * a1),
                        pack_bf16(o[b0 + 12] * a0 + vb.z * a1, o[b0 + 13] * a0 + vb.w * a1), mb[hf]);
        }
        if (t == 0) st_async2(dst[hf] + 128, M, o[32 + 2 * hf] * a0 + ml1.y * a1, mb[hf]);
      }
    }
  }
  // ---- merge this CTA's rows over the cluster: warps (row i, half hf8) fold 8 partials each; half 1 first attends
  // the row to the block's new rows (causal: query token j sees new rows 0..j) while the peers' partials arrive
  {
    float* sFin = sPart;  // [4 rows][2 halves][68]: the warpgroup handover rows are consumed
    const int uw = __shfl_sync(0xffffffffu, warp, 0), i = uw & 3, hf8 = uw >> 2;
    const int row = rank + CL * i, j = row >> 3, gq = row & 7;
    float mN = -INFINITY, oN0 = 0.f, oN1 = 0.f, lN = 0.f;
    float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;  // gate sigmoids of the half-0 warp's row, while the peers' partials arrive
    if (hf8 == 0) {
      const u32 gw = sGate[i * 32 + lane];
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      vs2 = vscale * vscale * (1.f / 64.f);
      asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
    }
    if (hf8 == 1) {
      const float2 qf = e4m3x2_f2(qnew);
      float sN[L];
#pragma unroll
      for (int tk = 0; tk < L; ++tk) {
        const float2 kf = e4m3x2_f2(*(const u16*)(sNew + tk * 64 + 2 * lane));
        float d = qf.x * kf.x + qf.y * kf.y;
#pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o2);
        sN[tk] = d * csc;
        if (tk <= j) mN = fmaxf(mN, sN[tk]);
      }
#pragma unroll
      for (int tk = 0; tk < L; ++tk) {
        const float p = (tk <= j) ? ex2(sN[tk] + 8.f - mN) : 0.f;
        const float2 vf = e4m3x2_f2(*(const u16*)(sNew + 512 + tk * 64 + 2 * lane));
        oN0 += p * vf.x;
        oN1 += p * vf.y;
        lN += p;
      }
    }
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    mbar_wait_cluster(smem_u32(sMbar), 0);
    const float* rp = sRecv + i * 36;
    const int lcol = (lane & 16) | ((lane & 3) << 2) | ((lane >> 2) & 3);
    float M = rp[(8 * hf8 + (lane & 7)) * OWN * 36 + 32];
#pragma unroll
    for (int o2 = 4; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    M = fmaxf(M, mN);
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wN = ex2(mN - Mu);
    float o0 = oN0 * wN, o1 = oN1 * wN, ls = lN * wN;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float* pc = rp + (8 * hf8 + k) * OWN * 36;
      const float2 mlk = *(const float2*)(pc + 32);
      const float w = ex2(mlk.x - Mu);
      const u32 v = ((const u32*)pc)[lcol];
      o0 += w * bf_lo(v);
      o1 += w * bf_hi(v);
      ls += w * mlk.y;
    }
    if (hf8 == 1) {
      *(float2*)(sFin + i * 68 + 2 * lane) = make_float2(o0, o1);
      if (lane == 0) *(float2*)(sFin + i * 68 + 64) = make_float2(ls, M);
    }
    bar_named(1 + i, 64);
    if (hf8 == 0) {
      const float2 ml1 = *(const float2*)(sFin + i * 68 + 64);
      const float M1 = ml1.y, Mt = fmaxf(M, M1);
      const float Mtu = (Mt == -INFINITY) ? 0.f : Mt;
      const float a0 = ex2(M - Mtu), a1 = ex2(M1 - Mtu);
      const float2 v = *(const float2*)(sFin + i * 68 + 2 * lane);
      o0 = o0 * a0 + v.x * a1;
      o1 = o1 * a0 + v.y * a1;
      ls = ls * a0 + ml1.x * a1;
      // rmsnorm(o * inv) = o * inv * rsqrt(inv^2 mean(o^2) + eps): the square sum does not wait for the division
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      const float sc2 = rsqrt_f32(ss * vs2 + eps * ls * ls);
      *(u32*)(out + ((size_t)(b * L + j) * Hq + kvh * 8 + gq) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  }
}

// Verify sliding, low batch: two query-token groups per KV head, four real tokens per cluster.
// Tensor cores still use m64, but only 32 rows run softmax and enter the merge. Every cached/new key is attended.
template <int CL, int NSTG, bool P1>
__global__ void __launch_bounds__(256, 1) __cluster_dims__(CL, 1, 1) attn_ver_qs(KARGS) {
  constexpr int L = 8, OWN = 32 / CL;
  static_assert(CL == 16, "the final merge assumes 2 rows per CTA");
  extern __shared__ u8 smem_raw[];
  u8* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  u8* sK = smem;                         // [NSTG][64][128 B] e4m3, 128B swizzle
  u8* sV = sK + NSTG * STAGE_BYTES;
  u8* sQ = sV + NSTG * STAGE_BYTES;      // [64 rows][128 B] e4m3 (bytes 0..63), 128B swizzle
  u8* sVh = sQ + 8192;                   // [2][64 tok][64] f16, 128B swizzle
  u8* sOnes = sVh + 16384;               // ones column of [V | 1]
  float* sCS = (float*)(sOnes + 2048);   // [8][32][2]
  u32* sGate = (u32*)(sCS + L * 64);     // [OWN][32]
  float* sRecv = (float*)(sGate + OWN * 32);  // [CL source CTAs][OWN][68]
  unsigned long long* sMbar = (unsigned long long*)(sRecv + OWN * CL * 68);
  u8* sNew = (u8*)(sMbar + 2);           // [2 kinds][8 tokens][64] e4m3: the block's new key / value rows
  float* sPart = (float*)(sNew + 1024);  // [32][68] warpgroup 1 partials (own buffer: no pre-write barrier)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wg = tid >> 7, wtid = tid & 127, w4 = warp & 3;
  const int kvh = blockIdx.y >> 1, qbase = (blockIdx.y & 1) * 4;
  const int Hq = 8 * Hkv;
  const int b = blockIdx.x >> 4, rank = (int)cluster_ctarank();
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  if (tid == 0) {
    mbar_init(smem_u32(sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(sMbar), (u32)(OWN * CL * 136));
  }
  cluster_arrive_relaxed();

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // ---- independent loads first
  const int seq = seq_lens[b];
  const int cc = tid & 7, crow = tid >> 3;
  const int qrow = crow ^ ((((tid >> 4) ^ (tid >> 5)) & 1) * 6);
  const int njj = crow & 7, nkind = crow >> 3;
  i64 cloc = 0;
  if (tid < 128 && rank == CL - 1 && qbase == 0) cloc = cache_loc[b * L + njj];
  const float rpos = rope ? (float)positions[b * L + (tid >> 5)] : 0.f;
  const float rfreq = rope ? inv_freq[tid & 31] : 0.f;
  const int st = window ? max(0, seq - window + 1) : 0;
  const int chunk = (((seq - st + CL - 1) >> 4) + 15) & ~15;
  const int c0 = min(st + rank * chunk, seq);
  const int c1 = (rank == CL - 1) ? seq : min(st + (rank + 1) * chunk, seq);
  const int cend = c1;
  const int nstg = (c1 - c0 + 127) >> 7;
  {
    const int ct = tid & 3, ctok = tid >> 2;
    const int* pt = page_table + (size_t)b * maxp;
    int prow[NSTG][2];
#pragma unroll
    for (int s = 0; s < NSTG; ++s)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int p = c0 + s * 128 + ctok + 64 * i;
        prow[s][i] = P1 ? ldg_i32_p(pt + p, p < cend)
                        : ((ldg_i32_p(pt + (p >> log2P), p < cend) << log2P) + (p & ((1 << log2P) - 1)));
      }
    const u32 rowb = (u32)Hkv * 64u;
    const u8* kg = k_cache + kvh * 64 + ct * 16;
    const u8* vg = v_cache + kvh * 64 + ct * 16;
#pragma unroll
    for (int s = 0; s < NSTG; ++s)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int p = c0 + s * 128 + ctok + 64 * i;
        const size_t src = (size_t)(u32)prow[s][i] * rowb;
        u8* dk = sK + s * STAGE_BYTES + ctok * 128 + (((4 * i + ct) ^ (ctok & 7)) << 4);
        if (p < cend) {
          cp_async16(smem_u32(dk), kg + src, 16);
          cp_async16(smem_u32(dk + NSTG * STAGE_BYTES), vg + src, 16);
        } else if (p >= c1 && s < nstg) {
          *(uint4*)dk = make_uint4(0, 0, 0, 0);
          *(uint4*)(dk + NSTG * STAGE_BYTES) = make_uint4(0, 0, 0, 0);
        }
      }
    cp_commit();
  }
  if (rope) {
    float sn, cs;
    fast_sincosf(rpos * rfreq, &sn, &cs);
    *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
  }
  if (tid >= 128) {
    const int ci = tid & 127, r = (ci >> 3) & 7, phys = ci & 7;
    *(uint4*)(sOnes + ci * 16) = ((phys ^ r) == 0) ? make_uint4(0x3C00u, 0u, 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
  }
  asm volatile("griddepcontrol.wait;\n" : "+l"(qkv) :: "memory");
  if (warp < OWN) {
    const int row = rank + CL * warp, j = qbase + (row >> 3), gq = row & 7;
    cp_async4(smem_u32(sGate + warp * 32 + lane),
              qkv + (size_t)(b * L + j) * qkv_stride + (Hq + 2 * Hkv) * 64 + (kvh * 8 + gq) * 64 + 2 * lane);
  }
  cp_commit();
  uint4 qraw[2];
#pragma unroll
  for (int pass = 0; pass < 1; ++pass) {
    const int r = pass * 32 + qrow, j = qbase + (r >> 3), gq = r & 7;
    qraw[pass] = *(const uint4*)(qkv + (size_t)(b * L + j) * qkv_stride + (kvh * 8 + gq) * 64 + cc * 8);
  }
  uint4 nraw = make_uint4(0, 0, 0, 0);
  if (tid < 128) {
    nraw = *(const uint4*)(qkv + (size_t)(b * L + njj) * qkv_stride + (Hq + nkind * Hkv + kvh) * 64 + cc * 8);
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < 1; ++pass) {  // queries: rmsnorm (+rope) -> e4m3
    const int r = pass * 32 + qrow, j = qbase + (r >> 3);
    float x[8];
    unpack8(qraw[pass], x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= rs;
    if (rope) rope8_cs(x, sCS + j * 64, cc);
    uint2 wv;
    wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
    wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
    const int qr = 16 * (r >> 3) + (r & 7);  // one real 8-head query row group in every warp
    *(uint2*)(sQ + qr * 128 + (((cc >> 1) ^ (qr & 7)) << 4) + (cc & 1) * 8) = wv;
  }
  if (tid >= 128) {  // the other 32 WGMMA rows are dummy queries, filled explicitly with zero by wg 1
    const int wt = tid & 127;
    const int r0 = (wt >> 2) ^ ((((wt >> 2) ^ (wt >> 4)) & 1) * 5), r = 16 * (r0 >> 3) + (r0 & 7) + 8, c = wt & 3;
    *(uint4*)(sQ + r * 128 + ((c ^ (r & 7)) << 4)) = make_uint4(0, 0, 0, 0);
  }
  if (tid < 128) {  // the block's new key / value rows of this kv head
    float x[8];
    unpack8(nraw, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (nkind == 0) {
      const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) rope8_cs(x, sCS + njj * 64, cc);
    }
    const float inv = rcp_f32(nkind ? vscale : kscale);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv;
    uint2 wv;
    wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
    wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
    *(uint2*)(sNew + nkind * 512 + njj * 64 + cc * 8) = wv;
    if (rank == CL - 1 && qbase == 0)
      *(uint2*)((nkind ? v_cache : k_cache) + (size_t)cloc * ((size_t)Hkv * 64) + kvh * 64 + cc * 8) = wv;
  }
  fence_async_smem();
  __syncthreads();

  // ---- per warpgroup: tokens [64 wg, 64 wg + 64) of each stage, last stage first
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  // V^T of this warpgroup's 64 tokens: [72 rows][64 B] e4m3, K-major B of the FP8 PV (64B swizzle), row 64 = ones;
  // transposed with ldmatrix.trans + byte permutes + stmatrix exactly as in attn_vp (dims 16 w4.. of chunk 4 wg + w4)
  const u32 vh_addr = smem_u32(sVh + wg * 8192);
  const u32 dvt_lo = ((vh_addr & 0x3FFFF) >> 4) | (1u << 16), dvt_hi = 32u | (2u << 30);
  const u32 vrd = lane * 128 + (((4 * wg + w4) ^ (lane & 7)) << 4);
  const int vmi = lane >> 3, vrr = lane & 7, vn = 16 * w4 + 2 * vrr + (((vrr >= 4) ? 1 : 0) ^ (vmi & 1));
  const u32 vwr = vh_addr + vn * 64 + ((((vmi >> 1) ^ (vn >> 1)) & 3) << 4);
  const u32 vsel0 = (g < 4) ? 0x6420u : 0x7531u, vsel1 = vsel0 ^ 0x1111u;
  asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(vh_addr + 4096 + 4 * wtid), "r"(wtid < 16 ? 0x38383838u : 0u) : "memory");
  const unsigned long long dQ = gdesc(smem_u32(sQ));
  const unsigned long long dK = gdesc(smem_u32(sK) + 64 * wg);
  int qlo[2], qhi[2];
#pragma unroll
  for (int hf = 0; hf < 1; ++hf) {
    const int jq = qbase + w4;
    qhi[hf] = min(c1 - 1, seq + jq);
    qlo[hf] = window ? seq + jq - window + 1 : 0;
  }
  float m_run[2] = {-INFINITY, -INFINITY};
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  // the final merge's half-1 warp of row rank + CL * (warp & 3) keeps the row's query dims 2 lane, 2 lane + 1 (sQ is
  // overwritten by the merge buffers)
  u16 qnew = 0;
  if (warp >= 6) {
    const int row = rank + CL * (warp & 1), qr = 16 * (row >> 3) + (row & 7), qc = lane >> 2;
    qnew = *(const u16*)(sQ + qr * 128 + (((qc >> 1) ^ (qr & 7)) << 4) + (qc & 1) * 8 + 2 * (lane & 3));
  }
  cp_wait<0>();
  fence_async_smem();
  __syncthreads();
  for (int it = 0; it < (NSTG == 1 ? 1 : nstg); ++it) {
    const int s = (NSTG == 1) ? 0 : (nstg - 1 - it);
    const int tpos0 = c0 + s * 128 + 64 * wg;
    if (tpos0 >= c1) continue;
    {
      const u32 ra = smem_u32(sV + s * STAGE_BYTES) + vrd;
      u32 d0, d1, d2, d3, e0, e1, e2, e3;
      ldsm_x4_t(ra, d0, d1, d2, d3);
      ldsm_x4_t(ra + 32 * 128, e0, e1, e2, e3);
      stsm_x4(vwr, prmt(d0, d1, vsel0), prmt(d0, d1, vsel1), prmt(d2, d3, vsel0), prmt(d2, d3, vsel1));
      stsm_x4(vwr ^ 32u, prmt(e0, e1, vsel0), prmt(e0, e1, vsel1), prmt(e2, e3, vsel0), prmt(e2, e3, vsel1));
    }
    float sc[32];
    const unsigned long long dKs = dK + (unsigned long long)((s * STAGE_BYTES) >> 4);
    int need_mask = (tpos0 + TILE > c1) || (tpos0 + TILE > seq + 1) || (window && tpos0 < seq + L - window);
    asm volatile("" : "+r"(need_mask));  // decided before the wgmmas (nothing scheduled between them)
    fence_acc<32>(sc);  // pin the accumulators: no compiler waits between the chained wgmmas
    wg_fence();
    wgmma_qk_lh(sc, (u32)dQ, (u32)(dQ >> 32), (u32)dKs, (u32)(dKs >> 32), 0);
    wgmma_qk_lh(sc, (u32)dQ + 2, (u32)(dQ >> 32), (u32)dKs + 2, (u32)(dKs >> 32), 1);
    wg_commit();
    fence_acc<32>(sc);
    wg_wait<0>();
    fence_acc<32>(sc);
    if (need_mask) {
      const int tpos = tpos0 + 2 * t;
      const int rem0 = qhi[0] - tpos, rlo0 = qlo[0] - tpos;
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int c = 8 * j + e;
          if (c < rlo0 || c > rem0) sc[4 * j + e] = -INFINITY;
        }
    }
    u32 pa[2][4] = {};
    {  // one real row group per warp: softmax work is spread over all four SM subpartitions
    float m_new[2];
    bool grow = false;
#pragma unroll
    for (int hf = 0; hf < 1; ++hf) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fmaxf(sc[4 * j + 2 * hf], sc[4 * j + 2 * hf + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      m_new[hf] = fmaxf(m_run[hf], mx * csc);
      grow |= m_new[hf] > m_run[hf];
    }
    if (it == 0) {
      m_run[0] = m_new[0];
    } else if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
      for (int hf = 0; hf < 1; ++hf) {
        const float mu = (m_new[hf] == -INFINITY) ? 0.f : m_new[hf];
        const float corr = ex2(m_run[hf] - mu);
        m_run[hf] = m_new[hf];
#pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
          o[4 * nt + 2 * hf] *= corr;
          o[4 * nt + 2 * hf + 1] *= corr;
        }
      }
    }
#pragma unroll
    for (int hf = 0; hf < 1; ++hf) {
      const float bias = 8.f - ((m_run[hf] == -INFINITY) ? 0.f : m_run[hf]);
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) sc[4 * j + 2 * hf + e] = ex2(fmaf(sc[4 * j + 2 * hf + e], csc, bias));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j0 = 4 * h;
      pa[h][0] = pack_e4m3(sc[4 * j0], sc[4 * j0 + 1], sc[4 * j0 + 4], sc[4 * j0 + 5]);
      pa[h][1] = 0u;
      pa[h][2] = pack_e4m3(sc[4 * j0 + 8], sc[4 * j0 + 9], sc[4 * j0 + 12], sc[4 * j0 + 13]);
      pa[h][3] = 0u;
    }
    }
    fence_async_smem();
    fence_frag8(pa);
    fence_acc<36>(o);
    wg_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h) wgmma_pv72_e4m3(o, pa[h][0], pa[h][1], pa[h][2], pa[h][3], dvt_lo + 2 * h, dvt_hi);
    wg_commit();
    fence_acc<36>(o);
    wg_wait<0>();
    fence_acc<36>(o);
    if (NSTG > 1 && it + 1 < nstg) bar_named(1 + wg, 128);  // sVh is rewritten by the next stage
  }
  {
    const int row = 8 * w4 + g;
    float4* sm_wt = (float4*)sPart + wtid;
    float2* sml_r = (float2*)((float4*)sPart + 512) + row;
    u32 dst = 0, mb = 0;
    if (wg == 1) {
#pragma unroll
      for (int g4 = 0; g4 < 4; ++g4) {
        const int nt0 = 2 * g4, nt1 = 2 * g4 + 1;
        sm_wt[128 * g4] = make_float4(o[4 * nt0], o[4 * nt0 + 1], o[4 * nt1], o[4 * nt1 + 1]);
      }
      if (t == 0) *sml_r = make_float2(m_run[0], o[32]);
    } else {
      const int owner = row & (CL - 1), li = row >> 4;
      dst = mapa_shared(smem_u32(sRecv + (rank * OWN + li) * 36), owner);
      mb = mapa_shared(smem_u32(sMbar), owner);
      asm volatile("" : "+r"(dst), "+r"(mb));
    }
    __syncthreads();
    cluster_wait();  // every peer is running with its mbarrier initialized
    if (wg == 0) {
      float4 s4[4];
#pragma unroll
      for (int g4 = 0; g4 < 4; ++g4) s4[g4] = sm_wt[128 * g4];
      const float2 ml1 = *sml_r;
      const float M = fmaxf(m_run[0], ml1.x);
      const float Mu = (M == -INFINITY) ? 0.f : M;
      const float a0 = ex2(m_run[0] - Mu), a1 = ex2(ml1.x - Mu);
#pragma unroll
      for (int g2 = 0; g2 < 2; ++g2) {
        const int b0 = 16 * g2;
        const float4 va = s4[2 * g2], vb = s4[2 * g2 + 1];
        st_async4_u32(dst + 64 * g2 + 16 * t,
                      pack_bf16(o[b0] * a0 + va.x * a1, o[b0 + 1] * a0 + va.y * a1),
                      pack_bf16(o[b0 + 4] * a0 + va.z * a1, o[b0 + 5] * a0 + va.w * a1),
                      pack_bf16(o[b0 + 8] * a0 + vb.x * a1, o[b0 + 9] * a0 + vb.y * a1),
                      pack_bf16(o[b0 + 12] * a0 + vb.z * a1, o[b0 + 13] * a0 + vb.w * a1), mb);
      }
      if (t == 0) st_async2(dst + 128, M, o[32] * a0 + ml1.y * a1, mb);
    }
  }
  // ---- four warps per output row: each folds four peers; the last warp also handles the new tokens
  {
    float* sFin = sPart;  // [2 rows][4 groups][68]
    const int uw = __shfl_sync(0xffffffffu, warp, 0), i = uw & 1, grp = uw >> 1;
    const int row = rank + CL * i, j = qbase + (row >> 3), gq = row & 7;
    float mN = -INFINITY, oN0 = 0.f, oN1 = 0.f, lN = 0.f;
    float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
    if (grp == 0) {
      const u32 gw = sGate[i * 32 + lane];
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      vs2 = vscale * vscale * (1.f / 64.f);
      asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
    }
    if (grp == 3) {
      const float2 qf = e4m3x2_f2(qnew);
      float sN[L];
#pragma unroll
      for (int tk = 0; tk < L; ++tk) {
        const float2 kf = e4m3x2_f2(*(const u16*)(sNew + tk * 64 + 2 * lane));
        float d = qf.x * kf.x + qf.y * kf.y;
#pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o2);
        sN[tk] = d * csc;
        if (tk <= j) mN = fmaxf(mN, sN[tk]);
      }
#pragma unroll
      for (int tk = 0; tk < L; ++tk) {
        const float p = (tk <= j) ? ex2(sN[tk] + 8.f - mN) : 0.f;
        const float2 vf = e4m3x2_f2(*(const u16*)(sNew + 512 + tk * 64 + 2 * lane));
        oN0 += p * vf.x;
        oN1 += p * vf.y;
        lN += p;
      }
    }
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    mbar_wait_cluster(smem_u32(sMbar), 0);
    const float* rp = sRecv + i * 36;
    const int lcol = (lane & 16) | ((lane & 3) << 2) | ((lane >> 2) & 3);
    float M = rp[(4 * grp + (lane & 3)) * OWN * 36 + 32];
    u32 rv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) rv[k] = ((const u32*)(rp + (4 * grp + k) * OWN * 36))[lcol];
#pragma unroll
    for (int sh = 2; sh; sh >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
    M = fmaxf(M, mN);
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wN = ex2(mN - Mu);
    float o0 = oN0 * wN, o1 = oN1 * wN, ls = lN * wN;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float* pc = rp + (4 * grp + k) * OWN * 36;
      const float2 mlk = *(const float2*)(pc + 32);
      const float w = ex2(mlk.x - Mu);
      o0 += w * bf_lo(rv[k]);
      o1 += w * bf_hi(rv[k]);
      ls += w * mlk.y;
    }
    if (grp > 0) {
      float* fin = sFin + (i * 4 + grp) * 68;
      *(float2*)(fin + 2 * lane) = make_float2(o0, o1);
      if (lane == 0) *(float2*)(fin + 64) = make_float2(ls, M);
    }
    bar_named(1 + i, 128);
    if (grp == 0) {
      const float* rowFin = sFin + i * 4 * 68;
      float2 mlc[3];
      float Mt = M;
#pragma unroll
      for (int c = 1; c < 4; ++c) {
        mlc[c - 1] = *(const float2*)(rowFin + c * 68 + 64);
        Mt = fmaxf(Mt, mlc[c - 1].y);
      }
      const float Mtu = (Mt == -INFINITY) ? 0.f : Mt;
      const float w0 = ex2(M - Mtu);
      o0 *= w0; o1 *= w0; ls *= w0;
#pragma unroll
      for (int c = 1; c < 4; ++c) {
        const float w = ex2(mlc[c - 1].y - Mtu);
        const float2 v = *(const float2*)(rowFin + c * 68 + 2 * lane);
        o0 += w * v.x;
        o1 += w * v.y;
        ls += w * mlc[c - 1].x;
      }
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int sh = 16; sh; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
      // Cancel the positive softmax denominator inside RMS normalization, retaining eps * L^2.
      const float sc2 = rsqrt_f32(ss * vs2 + eps * ls * ls);
      *(u32*)(out + ((size_t)(b * L + j) * Hq + kvh * 8 + gq) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  }
}

// slots [fs, fs + ns) of request b, from the inputs alone (the attention grids cut their slices the same way)
__device__ __forceinline__ void slice_range(const int* __restrict__ seq_lens, int B, int L, int window, int G, int b,
                                            int& fs, int& ns) {
  const int lane = threadIdx.x & 31;
  const int kseg = (B > 1) ? (L == 8 ? 9 : 3) : 0;
  int tot = 0, before = 0, nb = 0;
  if (B <= 32) {
    const int s = ldg_i32_p(seq_lens + lane, lane < B);
    const int nr = (lane < B) ? ((s + L + TILE - 1) >> 6) : 0;
    const int n = nr + ((lane + 1 < B && (u32)s * (u32)B >= (u32)(G << 10)) ? kseg : 0);
    nb = __shfl_sync(0xffffffffu, nr, b);
    int x = n, y = lane < b ? n : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      x += __shfl_xor_sync(0xffffffffu, x, o);
      y += __shfl_xor_sync(0xffffffffu, y, o);
    }
    tot = x;
    before = y;
  } else {
#pragma unroll 1
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int bb = b0 + lane;
      const int s = ldg_i32_p(seq_lens + bb, bb < B);
      const int n = (bb < B) ? (((s + L + TILE - 1) >> 6) + ((bb + 1 < B && (u32)s * (u32)B >= (u32)(G << 10)) ? kseg : 0)) : 0;
      int x = n, y = bb < b ? n : 0;
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, o);
        y += __shfl_xor_sync(0xffffffffu, y, o);
      }
      tot += x;
      before += y;
    }
    nb = (seq_lens[b] + L + TILE - 1) >> 6;
  }
  const u32 quo = fast_udiv((u32)tot, (u32)G), rem = (u32)tot - quo * (u32)G, split = rem * (quo + 1u), q1 = max(quo, 1u);
  const bool bf_lt = (u32)before < split;
  const int f = (int)((bf_lt ? 0u : rem) + fast_udiv(bf_lt ? (u32)before : (u32)before - split, bf_lt ? quo + 1u : q1));
  const u32 last_t = (u32)(before + nb - 1);
  const bool lt_lt = last_t < split;
  const int l2 = (int)((lt_lt ? 0u : rem) + fast_udiv(lt_lt ? last_t : last_t - split, lt_lt ? quo + 1u : q1));
  fs = f + b;
  ns = l2 - f + 1;

}

__device__ __forceinline__ u32 ld_global_u32(const void* p) { u32 v; asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int po_col_off(int L, int q4) {
  return (L == 8) ? (((q4 & 8) << 1) | ((q4 & 3) << 2) | ((q4 >> 1) & 2)) : (q4 * 2);
}
__device__ __forceinline__ uint2 ld_global_u2_p(const u32* p, int ok) {
  uint2 v;
  asm volatile("{\n.reg .pred q;\nmov.b64 {%0, %1}, 0;\nsetp.ne.b32 q, %3, 0;\n@q ld.global.nc.v2.u32 {%0, %1}, [%2];\n}\n"
               : "=r"(v.x), "=r"(v.y) : "l"(p), "r"(ok));
  return v;
}
__device__ __forceinline__ float4 unpack_bf16x4(uint2 w) {
  return make_float4(bf_lo(w.x), bf_hi(w.x), bf_lo(w.y), bf_hi(w.y));
}
__device__ __forceinline__ float4 unpack_bf16x4_after(uint2 w, float dep) {
  asm volatile("" : "+r"(w.x), "+r"(w.y) : "f"(dep));
  return make_float4(bf_lo(w.x), bf_hi(w.x), bf_lo(w.y), bf_hi(w.y));
}
__device__ __forceinline__ float2 ld_global_f2_p(const float* p, int ok) {
  float2 v;
  asm volatile("{\n.reg .pred q;\nmov.f32 %0, 0fFF800000;\nmov.f32 %1, 0f00000000;\nsetp.ne.b32 q, %3, 0;\n@q ld.global.nc.v2.f32 {%0, %1}, [%2];\n}\n"
               : "=f"(v.x), "=f"(v.y) : "l"(p), "r"(ok));
  return v;
}
__device__ __forceinline__ float4 ld_global_f4_p(const float* p, int ok) {
  float4 v;
  asm volatile("{\n.reg .pred q;\nmov.b64 {%0, %1}, 0;\nmov.b64 {%2, %3}, 0;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];\n}\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "r"(ok));
  return v;
}


__device__ __forceinline__ void st_shared_f2(u32 a, float x, float y) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ float2 ld_shared_f2(u32 a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
  return v;
}

template <int PER>
__global__ void __launch_bounds__(128) __cluster_dims__(8, 1, 1) attn_combine_cl(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L_arg, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  constexpr int NG = 8, ncl = 8, L = 1;
  __shared__ float sacc[NG][64];
  __shared__ float2 sml[NG];
  __shared__ __align__(16) float sRecv[8][68];
  __shared__ unsigned long long sMbar;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), grp = tid >> 4, q4 = tid & 15;
  const int rank = (int)cluster_ctarank();
  const int row = (int)(blockIdx.x >> 3);
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), j = (L == 8) ? (tok & 7) : 0;
  if (rank == 0 && tid == 0) {
    mbar_init(smem_u32(&sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(&sMbar), (u32)(ncl * 264));
  }
  cluster_arrive_relaxed();
  const int ns = min(G, ((int)ld_global_u32(seq_lens) + L + TILE - 1) >> 6);
  u32 gw = 0;
  float vscale = 0.f;
  if (rank == 0 && warp == 0) {
    gw = ld_global_u32(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + 2 * lane);
    vscale = *v_scale_p;
  }
  float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
  if (rank == 0 && warp == 0) {
    sg0 = vscale * sigm(bf_lo(gw));
    sg1 = vscale * sigm(bf_hi(gw));
    vs2 = vscale * vscale * (1.f / 64.f);
  }
  asm volatile("{\n.reg .pred p;\nsetp.ge.s32 p, %3, 0;\n@p griddepcontrol.wait;\n}\n" : "+f"(sg0), "+f"(sg1), "+f"(vs2) : "r"(ns) : "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  float2 ml[PER];
  uint2 rv[PER];
  const int s_base = rank + ncl * grp;
  const size_t b0 = (size_t)(s_base * npairs + hp) * ROWS + prow;
  const size_t bstr = (size_t)(ncl * NG * npairs) * ROWS;
#pragma unroll
  for (int u = 0; u < PER; ++u) {
    const int ok = (s_base + u * ncl * NG) < ns;
    const size_t base = b0 + u * bstr;
    ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
    rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
  }
  float m = ml[0].x;
#pragma unroll
  for (int u = 1; u < PER; ++u) m = fmaxf(m, ml[u].x);
  const float mu = (m == -INFINITY) ? 0.f : m;
  float l = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int u = 0; u < PER; ++u) {
    const float c = ex2(ml[u].x - mu);
    l += ml[u].y * c;
    const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
  }
  *(float4*)&sacc[grp][q4 * 4] = acc;
  if (q4 == 0) sml[grp] = make_float2(m, l);
  u32 dst = 0, mb = 0;
  if (warp == 0) {
    dst = mapa_shared(smem_u32(&sRecv[rank][0]), 0);
    mb = mapa_shared(smem_u32(&sMbar), 0);
    asm volatile("" : "+r"(dst), "+r"(mb));
  }
  __syncthreads();
  cluster_wait();
  if (warp == 0) {
    float M = -INFINITY;
#pragma unroll
    for (int i = 0; i < NG; ++i) M = fmaxf(M, sml[i].x);
    const float Mu = (M == -INFINITY) ? 0.f : M;
    float lt = 0.f, o0 = 0.f, o1 = 0.f, p0 = 0.f, p1 = 0.f;
#pragma unroll
    for (int i = 0; i < NG; ++i) {
      const float2 ml0 = sml[i];
      const float w = ex2(ml0.x - Mu);
      const float2 x = *(const float2*)&sacc[i][2 * lane];
      lt += w * ml0.y;
      if (i & 1) { p0 += w * x.x; p1 += w * x.y; }
      else { o0 += w * x.x; o1 += w * x.y; }
    }
    o0 += p0;
    o1 += p1;
    st_async2(dst + 8 * lane, o0, o1, mb);
    if (lane == 0) st_async2(dst + 256, M, lt, mb);
  }
  if (rank == 0 && warp == 0) {
    mbar_wait_cluster(smem_u32(&sMbar), 0);
    float mA = -INFINITY, lA = 0.f;
    if (lane < ncl) {
      const float2 mlc = *(const float2*)&sRecv[lane][64];
      mA = mlc.x;
      lA = mlc.y;
    }
    const float2 x0 = *(const float2*)&sRecv[0][2 * lane], x1 = *(const float2*)&sRecv[1][2 * lane];
    const float2 x2 = *(const float2*)&sRecv[2][2 * lane], x3 = *(const float2*)&sRecv[3][2 * lane];
    float M = mA;
#pragma unroll
    for (int sh = 4; sh; sh >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wA = lane < ncl ? ex2(mA - Mu) : 0.f;
    float lt = wA * lA;
#pragma unroll
    for (int sh = 4; sh; sh >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, sh);
    const float2 x4 = *(const float2*)&sRecv[4][2 * lane], x5 = *(const float2*)&sRecv[5][2 * lane];
    const float2 x6 = *(const float2*)&sRecv[6][2 * lane], x7 = *(const float2*)&sRecv[7][2 * lane];
    const float w0 = __shfl_sync(0xffffffffu, wA, 0), w1 = __shfl_sync(0xffffffffu, wA, 1);
    const float w2 = __shfl_sync(0xffffffffu, wA, 2), w3 = __shfl_sync(0xffffffffu, wA, 3);
    const float w4 = __shfl_sync(0xffffffffu, wA, 4), w5 = __shfl_sync(0xffffffffu, wA, 5);
    const float w6 = __shfl_sync(0xffffffffu, wA, 6), w7 = __shfl_sync(0xffffffffu, wA, 7);
    float o0 = w0 * x0.x + w2 * x2.x + w4 * x4.x + w6 * x6.x;
    float o1 = w0 * x0.y + w2 * x2.y + w4 * x4.y + w6 * x6.y;
    float p0 = w1 * x1.x + w3 * x3.x + w5 * x5.x + w7 * x7.x;
    float p1 = w1 * x1.y + w3 * x3.y + w5 * x5.y + w7 * x7.y;
    o0 += p0;
    o1 += p1;
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float sc2 = rsqrt_f32(ss * vs2 + eps * lt * lt);
    *(u32*)(out + (size_t)row * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
  }
}

// subset of the row's partials online (NLD loads in flight), then the groups are merged; rmsnorm, sigmoid gate
template <int NLD, bool IL> __global__ void __launch_bounds__(512) attn_combine2n(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L_arg, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  __shared__ float sacc[32][64];
  __shared__ float2 sml[32];
  const int L = IL ? 8 : L_arg;
  const int row = blockIdx.x;
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), b = (L == 8) ? (tok >> 3) : tok, j = (L == 8) ? (tok & 7) : 0;
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  const int tid = threadIdx.x, grp = tid >> 4, q4 = tid & 15, ngrp = 32;  // launched with 512 threads
  const int half_c = (tid & 31) >> 4, col_c = (L == 8) ? (((q4 & ~3) << 2) + (half_c << 3) + ((q4 & 3) << 1)) : (2 * (tid & 31));
  int fs, ns;
  if constexpr (IL) {  // one request, full layer: CTA c holds tiles c, c + G, ...
    fs = 0;
    ns = min(G, ((int)ld_global_u32(seq_lens) + L + TILE - 1) >> 6);
  }
  u32 gw = 0;
  float vscale = 0.f;
  if (tid < 32) {
    gw = ld_global_u32(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + col_c);
    vscale = *v_scale_p;
  }
  if constexpr (!IL) {
    slice_range(seq_lens, B, L, window, G, b, fs, ns);
    fs = __shfl_sync(0xffffffffu, fs, 0);
    ns = __shfl_sync(0xffffffffu, ns, 0);
  }
  float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;  // gate sigmoids, before the wait
  if (tid < 32) {
    sg0 = vscale * sigm(bf_lo(gw));
    sg1 = vscale * sigm(bf_hi(gw));
    vs2 = vscale * vscale * (1.f / 64.f);
  }
  asm volatile("{\n.reg .pred p;\nsetp.ge.s32 p, %3, 0;\n@p griddepcontrol.wait;\n}\n" : "+f"(sg0), "+f"(sg1), "+f"(vs2) : "r"(fs ^ ns) : "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  float m = -INFINITY, l = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ns <= NLD * ngrp) {
    float2 ml[NLD];
    uint2 rv[NLD];
    const size_t b0 = (size_t)((fs + grp) * npairs + hp) * ROWS + prow;
    const size_t bstr = (size_t)(ngrp * npairs) * ROWS;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const size_t base = b0 + u * bstr;
      const int ok = (grp + u * ngrp) < ns;
      ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
      rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
    }
    m = ml[0].x;
#pragma unroll
    for (int u = 1; u < NLD; ++u) m = fmaxf(m, ml[u].x);
    const float mu = (m == -INFINITY) ? 0.f : m;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const float c = ex2(ml[u].x - mu);
      l += ml[u].y * c;
      const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
    }
  } else {
    for (int s0 = 0; s0 < ns; s0 += NLD * ngrp) {
      float2 ml[NLD];
      uint2 rv[NLD];
      const size_t b0 = (size_t)((fs + s0 + grp) * npairs + hp) * ROWS + prow;
      const size_t bstr = (size_t)(ngrp * npairs) * ROWS;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const int ok = (s0 + grp + u * ngrp) < ns;
        const size_t base = b0 + u * bstr;
        ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
        rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
      }
      float mn = ml[0].x;
#pragma unroll
      for (int u = 1; u < NLD; ++u) mn = fmaxf(mn, ml[u].x);
      if (s0 > 0) {
        mn = fmaxf(m, mn);
        const float mu = (mn == -INFINITY) ? 0.f : mn;
        const float a = ex2(m - mu);
        l *= a;
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
      }
      const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const float c = ex2(ml[u].x - mu);
        l += ml[u].y * c;
        const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
      }
      m = mn;
    }
  }
  if (L == 8) {
    *(float2*)&sacc[grp][2 * q4] = make_float2(acc.x, acc.y);
    *(float2*)&sacc[grp][32 + 2 * q4] = make_float2(acc.z, acc.w);
  } else {
    *(float4*)&sacc[grp][q4 * 4] = acc;
  }
  if (q4 == 0) sml[grp] = make_float2(m, l);
  __syncthreads();
  if (tid < 32) {  // lane g merges group g's (m, l); the 32 group vectors are summed with the lanes' weights
    const int lane = tid, scol = 2 * lane;
    const float2 ml0 = sml[lane];
    const float2 x0 = *(const float2*)&sacc[0][scol], x1 = *(const float2*)&sacc[1][scol];
    const float2 x2 = *(const float2*)&sacc[2][scol], x3 = *(const float2*)&sacc[3][scol];
    float M = ml0.x;
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w = ex2(ml0.x - Mu);
    float lt = w * ml0.y;
#pragma unroll
    for (int o = 16; o; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
    const float w0 = __shfl_sync(0xffffffffu, w, 0), w1 = __shfl_sync(0xffffffffu, w, 1);
    const float w2 = __shfl_sync(0xffffffffu, w, 2), w3 = __shfl_sync(0xffffffffu, w, 3);
    float2 oa[4] = {make_float2(w0 * x0.x, w0 * x0.y), make_float2(w1 * x1.x, w1 * x1.y),
                    make_float2(w2 * x2.x, w2 * x2.y), make_float2(w3 * x3.x, w3 * x3.y)};
#pragma unroll
    for (int g2 = 4; g2 < 32; ++g2) {  // four independent sums: no 32-long dependent chain
      const float wg = __shfl_sync(0xffffffffu, w, g2);
      const float2 x = *(const float2*)&sacc[g2][scol];
      oa[g2 & 3].x += wg * x.x;
      oa[g2 & 3].y += wg * x.y;
    }
    const float o0 = (oa[0].x + oa[1].x) + (oa[2].x + oa[3].x), o1 = (oa[0].y + oa[1].y) + (oa[2].y + oa[3].y);
    // rmsnorm(o * inv) = o * inv * rsqrt(inv^2 mean(o^2) + eps): the square sum does not wait for the division
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float sc2 = rsqrt_f32(ss * vs2 + eps * lt * lt);
    *(u32*)(out + (size_t)row * 64 + col_c) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
  }
}


// 4 output rows per 128-thread CTA (1 warp per row, 2 half-warps of 16 lanes per warp): zero shared memory!
template <int NLD, int L> __global__ void __launch_bounds__(128) attn_combine_w(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L_arg, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int half = lane >> 4, q4 = lane & 15, col = (L == 8) ? (((q4 & ~3) << 2) + (half << 3) + ((q4 & 3) << 1)) : (4 * q4 + 2 * half);
  const int row = 4 * (int)blockIdx.x + warp;
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), b = (L == 8) ? (tok >> 3) : tok, j = (L == 8) ? (tok & 7) : 0;
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  u32 gw = ld_global_u32(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + col);
  const float vscale = *v_scale_p;
  int fs, ns;
  slice_range(seq_lens, B, L, window, G, b, fs, ns);
  fs = __shfl_sync(0xffffffffu, fs, 0);
  ns = __shfl_sync(0xffffffffu, ns, 0);
  float sg0 = vscale * sigm(bf_lo(gw)), sg1 = vscale * sigm(bf_hi(gw)), vs2 = vscale * vscale * (1.f / 64.f);
  asm volatile("{\n.reg .pred p;\nsetp.ge.s32 p, %3, 0;\n@p griddepcontrol.wait;\n}\n" : "+f"(sg0), "+f"(sg1), "+f"(vs2) : "r"(fs ^ ns) : "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  float m = -INFINITY, ls = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ns <= 2 * NLD) {
    float2 ml[NLD];
    uint2 rv[NLD];
    const size_t b0 = (size_t)((fs + half) * npairs + hp) * ROWS + prow;
    const size_t bstr = (size_t)(2 * npairs) * ROWS;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const int ok = (half + 2 * u) < ns;
      const size_t base = b0 + u * bstr;
      ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
      rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
    }
    float mn = ml[0].x;
#pragma unroll
    for (int u = 1; u < NLD; ++u) mn = fmaxf(mn, ml[u].x);
    mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
    const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const float c = ex2(ml[u].x - mu);
      ls += ml[u].y * c;
      const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
    }
  } else {
    constexpr int MLD = NLD > 3 ? 3 : NLD;
    for (int s0 = 0; s0 < ns; s0 += 2 * MLD) {
      float2 ml[MLD];
      uint2 rv[MLD];
      const size_t b0 = (size_t)((fs + s0 + half) * npairs + hp) * ROWS + prow;
      const size_t bstr = (size_t)(2 * npairs) * ROWS;
#pragma unroll
      for (int u = 0; u < MLD; ++u) {
        const int ok = (s0 + half + 2 * u) < ns;
        const size_t base = b0 + u * bstr;
        ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
        rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
      }
      float mn = ml[0].x;
#pragma unroll
      for (int u = 1; u < MLD; ++u) mn = fmaxf(mn, ml[u].x);
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
      if (s0 > 0) {
        mn = fmaxf(m, mn);
        const float mu = (mn == -INFINITY) ? 0.f : mn;
        const float a = ex2(m - mu);
        ls *= a;
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
      }
      const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
      for (int u = 0; u < MLD; ++u) {
        const float c = ex2(ml[u].x - mu);
        ls += ml[u].y * c;
        const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
      }
      m = mn;
    }
  }
  const float lsum = ls + __shfl_xor_sync(0xffffffffu, ls, 16);
  const float sx = __shfl_xor_sync(0xffffffffu, half ? acc.x : acc.z, 16);
  const float sy = __shfl_xor_sync(0xffffffffu, half ? acc.y : acc.w, 16);
  const float o0 = (half ? acc.z : acc.x) + sx;
  const float o1 = (half ? acc.w : acc.y) + sy;
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float sc2 = rsqrt_f32(ss * vs2 + eps * lsum * lsum);
  *(u32*)(out + (size_t)row * 64 + col) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
}


// 2 output rows per 256-thread CTA (4 warps = 8 half-warps of 16 lanes per row): 1 wave (128 CTAs) on decode 16 full!
template <int NLD, int L> __global__ void __launch_bounds__(256) attn_combine_2r4w(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L_arg, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  __shared__ float sacc[2][3][64];
  __shared__ float2 sml[2][3];
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int ri = warp >> 2, wi = warp & 3, half = lane >> 4, sg = 2 * wi + half, q4 = lane & 15, col = (L == 8) ? (((q4 & ~3) << 2) + (half << 3) + ((q4 & 3) << 1)) : (4 * q4 + 2 * half);
  const int row = 2 * (int)blockIdx.x + ri;
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), b = (L == 8) ? (tok >> 3) : tok, j = (L == 8) ? (tok & 7) : 0;
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  u32 gw = 0;
  float vscale = 0.f;
  if (wi == 0) {
    gw = ld_global_u32(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + col);
    vscale = *v_scale_p;
  }
  int fs, ns;
  slice_range(seq_lens, B, L, window, G, b, fs, ns);
  fs = __shfl_sync(0xffffffffu, fs, 0);
  ns = __shfl_sync(0xffffffffu, ns, 0);
  float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
  if (wi == 0) {
    sg0 = vscale * sigm(bf_lo(gw));
    sg1 = vscale * sigm(bf_hi(gw));
    vs2 = vscale * vscale * (1.f / 64.f);
    asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
  }
  asm volatile("{\n.reg .pred p;\nsetp.ge.s32 p, %0, 0;\n@p griddepcontrol.wait;\n}\n" :: "r"(fs ^ ns) : "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  float m = -INFINITY, ls = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ns <= 8 * NLD) {
    float2 ml[NLD];
    uint2 rv[NLD];
    const size_t b0 = (size_t)((fs + sg) * npairs + hp) * ROWS + prow;
    const size_t bstr = (size_t)(8 * npairs) * ROWS;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const int ok = (sg + 8 * u) < ns;
      const size_t base = b0 + u * bstr;
      ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
      rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
    }
    m = ml[0].x;
#pragma unroll
    for (int u = 1; u < NLD; ++u) m = fmaxf(m, ml[u].x);
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
    const float mu = (m == -INFINITY) ? 0.f : m;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const float c = ex2(ml[u].x - mu);
      ls += ml[u].y * c;
      const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
    }
  } else {
    for (int s0 = 0; s0 < ns; s0 += 8 * NLD) {
      float2 ml[NLD];
      uint2 rv[NLD];
      const size_t b0 = (size_t)((fs + s0 + sg) * npairs + hp) * ROWS + prow;
      const size_t bstr = (size_t)(8 * npairs) * ROWS;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const int ok = (s0 + sg + 8 * u) < ns;
        const size_t base = b0 + u * bstr;
        ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
        rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
      }
      float mn = ml[0].x;
#pragma unroll
      for (int u = 1; u < NLD; ++u) mn = fmaxf(mn, ml[u].x);
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
      if (s0 > 0) {
        mn = fmaxf(m, mn);
        const float mu = (mn == -INFINITY) ? 0.f : mn;
        const float a = ex2(m - mu);
        ls *= a;
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
      }
      const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const float c = ex2(ml[u].x - mu);
        ls += ml[u].y * c;
        const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
      }
      m = mn;
    }
  }
  ls += __shfl_xor_sync(0xffffffffu, ls, 16);
  const float sx = __shfl_xor_sync(0xffffffffu, half ? acc.x : acc.z, 16);
  const float sy = __shfl_xor_sync(0xffffffffu, half ? acc.y : acc.w, 16);
  float o0 = (half ? acc.z : acc.x) + sx;
  float o1 = (half ? acc.w : acc.y) + sy;
  u32 sa = 0, sm = 0;
  u32* out_p = nullptr;
  if (wi > 0) {
    st_shared_f2(smem_u32(&sacc[ri][wi - 1][2 * lane]), o0, o1);
    if (lane == 0) st_shared_f2(smem_u32(&sml[ri][wi - 1]), m, ls);
  } else {
    sa = smem_u32(&sacc[ri][0][2 * lane]);
    sm = smem_u32(&sml[ri][0]);
    out_p = (u32*)(out + (size_t)row * 64 + col);
    asm volatile("" : "+r"(sa), "+r"(sm), "+l"(out_p));
  }
  bar_named(1 + ri, 128);
  if (wi == 0) {
    const float2 ml1 = ld_shared_f2(sm), ml2 = ld_shared_f2(sm + 8), ml3 = ld_shared_f2(sm + 16);
    const float2 v1 = ld_shared_f2(sa), v2 = ld_shared_f2(sa + 256), v3 = ld_shared_f2(sa + 512);
    const float M = fmaxf(fmaxf(m, ml1.x), fmaxf(ml2.x, ml3.x));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w0 = ex2(m - Mu), w1 = ex2(ml1.x - Mu), w2 = ex2(ml2.x - Mu), w3 = ex2(ml3.x - Mu);
    o0 = (o0 * w0 + v1.x * w1) + (v2.x * w2 + v3.x * w3);
    o1 = (o1 * w0 + v1.y * w1) + (v2.y * w2 + v3.y * w3);
    const float lsum = (ls * w0 + ml1.y * w1) + (ml2.y * w2 + ml3.y * w3);
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float sc2 = rsqrt_f32(ss * vs2 + eps * lsum * lsum);
    *out_p = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
  }
}

// 2 output rows per 128-thread CTA (2 warps = 4 half-warps of 16 lanes per row): 1-warp shared handover + bar_named(64)
template <int NLD, int L> __global__ void __launch_bounds__(128) attn_combine_2w(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L_arg, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  __shared__ float sacc[2][64];
  __shared__ float2 sml[2];
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int ri = warp >> 1, wi = warp & 1, half = lane >> 4, sg = 2 * wi + half, q4 = lane & 15, col = (L == 8) ? (((q4 & ~3) << 2) + (half << 3) + ((q4 & 3) << 1)) : (4 * q4 + 2 * half);
  const int row = 2 * (int)blockIdx.x + ri;
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), b = (L == 8) ? (tok >> 3) : tok, j = (L == 8) ? (tok & 7) : 0;
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  u32 gw = 0;
  float vscale = 0.f;
  if (wi == 0) {
    gw = ld_global_u32(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + col);
    vscale = *v_scale_p;
  }
  int fs, ns;
  slice_range(seq_lens, B, L, window, G, b, fs, ns);
  fs = __shfl_sync(0xffffffffu, fs, 0);
  ns = __shfl_sync(0xffffffffu, ns, 0);
  float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
  if (wi == 0) {
    sg0 = vscale * sigm(bf_lo(gw));
    sg1 = vscale * sigm(bf_hi(gw));
    vs2 = vscale * vscale * (1.f / 64.f);
    asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
  }
  asm volatile("{\n.reg .pred p;\nsetp.ge.s32 p, %0, 0;\n@p griddepcontrol.wait;\n}\n" :: "r"(fs ^ ns) : "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  float m = -INFINITY, ls = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ns <= 4 * NLD) {
    float2 ml[NLD];
    uint2 rv[NLD];
    const size_t b0 = (size_t)((fs + sg) * npairs + hp) * ROWS + prow;
    const size_t bstr = (size_t)(4 * npairs) * ROWS;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const int ok = (sg + 4 * u) < ns;
      const size_t base = b0 + u * bstr;
      ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
      rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
    }
    m = ml[0].x;
#pragma unroll
    for (int u = 1; u < NLD; ++u) m = fmaxf(m, ml[u].x);
    if constexpr (NLD <= 4) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
    const float mu = (m == -INFINITY) ? 0.f : m;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const float c = ex2(ml[u].x - mu);
      ls += ml[u].y * c;
      const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
    }
  } else {
    for (int s0 = 0; s0 < ns; s0 += 4 * NLD) {
      float2 ml[NLD];
      uint2 rv[NLD];
      const size_t b0 = (size_t)((fs + s0 + sg) * npairs + hp) * ROWS + prow;
      const size_t bstr = (size_t)(4 * npairs) * ROWS;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const int ok = (s0 + sg + 4 * u) < ns;
        const size_t base = b0 + u * bstr;
        ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
        rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
      }
      float mn = ml[0].x;
#pragma unroll
      for (int u = 1; u < NLD; ++u) mn = fmaxf(mn, ml[u].x);
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
      if (s0 > 0) {
        mn = fmaxf(m, mn);
        const float mu = (mn == -INFINITY) ? 0.f : mn;
        const float a = ex2(m - mu);
        ls *= a;
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
      }
      const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const float c = ex2(ml[u].x - mu);
        ls += ml[u].y * c;
        const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
      }
      m = mn;
    }
  }
  float o0, o1;
  if constexpr (NLD <= 4) {
    ls += __shfl_xor_sync(0xffffffffu, ls, 16);
    const float sx = __shfl_xor_sync(0xffffffffu, half ? acc.x : acc.z, 16);
    const float sy = __shfl_xor_sync(0xffffffffu, half ? acc.y : acc.w, 16);
    o0 = (half ? acc.z : acc.x) + sx;
    o1 = (half ? acc.w : acc.y) + sy;
  } else {
    const float m_ot = __shfl_xor_sync(0xffffffffu, m, 16);
    const float l_ot = __shfl_xor_sync(0xffffffffu, ls, 16);
    const float Mw = fmaxf(m, m_ot);
    const float Muw = (Mw == -INFINITY) ? 0.f : Mw;
    const float w_me = ex2(m - Muw), w_ot = ex2(m_ot - Muw);
    ls = ls * w_me + l_ot * w_ot;
    m = Mw;
    const float sx = __shfl_xor_sync(0xffffffffu, half ? acc.x : acc.z, 16);
    const float sy = __shfl_xor_sync(0xffffffffu, half ? acc.y : acc.w, 16);
    o0 = (half ? acc.z : acc.x) * w_me + sx * w_ot;
    o1 = (half ? acc.w : acc.y) * w_me + sy * w_ot;
  }
  if (wi == 1) {
    *(float2*)&sacc[ri][2 * lane] = make_float2(o0, o1);
    if (lane == 0) sml[ri] = make_float2(m, ls);
  }
  bar_named(1 + ri, 64);
  if (wi == 0) {
    const float2 ml1 = sml[ri];
    const float M = fmaxf(m, ml1.x);
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w0 = ex2(m - Mu), w1 = ex2(ml1.x - Mu);
    const float2 x = *(const float2*)&sacc[ri][2 * lane];
    const float l = ls * w0 + ml1.y * w1;
    o0 = o0 * w0 + x.x * w1;
    o1 = o1 * w0 + x.y * w1;
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float sc2 = rsqrt_f32(ss * vs2 + eps * l * l);
    *(u32*)(out + (size_t)row * 64 + col) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
  }
}

// one CTA per output row (token, q head): merge partials, rmsnorm, sigmoid gate
template <int NLD> __global__ void __launch_bounds__(128) attn_combine_sn(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  __shared__ float sacc[3][64];
  __shared__ float2 sml[3];
  const int row = blockIdx.x;
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), b = (L == 8) ? (tok >> 3) : tok, j = (L == 8) ? (tok & 7) : 0;
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int sg = tid >> 4, half = lane >> 4, q4 = lane & 15, col = (L == 8) ? (((q4 & ~3) << 2) + (half << 3) + ((q4 & 3) << 1)) : (4 * q4 + 2 * half);
  int fs, ns;
  slice_range(seq_lens, B, L, window, G, b, fs, ns);
  float sg0 = 0.f, sg1 = 0.f;
  if (warp == 0) {
    const u32 gw = *(const u32*)(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + col);
    sg0 = sigm(bf_lo(gw));
    sg1 = sigm(bf_hi(gw));
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // launched dependent on the attention grid
  float m = -INFINITY, ls = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ns <= 8 * NLD) {
    float2 ml[NLD];
    uint2 rv[NLD];
    const size_t b0 = (size_t)((fs + sg) * npairs + hp) * ROWS + prow;
    const size_t bstr = (size_t)(8 * npairs) * ROWS;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const int ok = (sg + 8 * u) < ns;
      const size_t base = b0 + u * bstr;
      ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
      rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
    }
    m = ml[0].x;
#pragma unroll
    for (int u = 1; u < NLD; ++u) m = fmaxf(m, ml[u].x);
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
    const float mu = (m == -INFINITY) ? 0.f : m;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const float c = ex2(ml[u].x - mu);
      ls += ml[u].y * c;
      const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
    }
  } else {
    for (int s0 = 0; s0 < ns; s0 += 8 * NLD) {
      float2 ml[NLD];
      uint2 rv[NLD];
      const size_t b0 = (size_t)((fs + s0 + sg) * npairs + hp) * ROWS + prow;
      const size_t bstr = (size_t)(8 * npairs) * ROWS;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const int ok = (s0 + sg + 8 * u) < ns;
        const size_t base = b0 + u * bstr;
        ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
        rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
      }
      float mn = ml[0].x;
#pragma unroll
      for (int u = 1; u < NLD; ++u) mn = fmaxf(mn, ml[u].x);
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
      if (s0 > 0) {
        mn = fmaxf(m, mn);
        const float mu = (mn == -INFINITY) ? 0.f : mn;
        const float a = ex2(m - mu);
        ls *= a;
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
      }
      const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const float c = ex2(ml[u].x - mu);
        ls += ml[u].y * c;
        const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
      }
      m = mn;
    }
  }
  ls += __shfl_xor_sync(0xffffffffu, ls, 16);
  const float sx = __shfl_xor_sync(0xffffffffu, half ? acc.x : acc.z, 16);
  const float sy = __shfl_xor_sync(0xffffffffu, half ? acc.y : acc.w, 16);
  float o0 = (half ? acc.z : acc.x) + sx;
  float o1 = (half ? acc.w : acc.y) + sy;
  if (warp > 0) {
    *(float2*)&sacc[warp - 1][2 * lane] = make_float2(o0, o1);
    if (lane == 0) sml[warp - 1] = make_float2(m, ls);
  }
  __syncthreads();
  if (warp == 0) {
    float2 mlw[3];
    float M = m;
#pragma unroll
    for (int w = 0; w < 3; ++w) {
      mlw[w] = sml[w];
      M = fmaxf(M, mlw[w].x);
    }
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w0 = ex2(m - Mu);
    float l = ls * w0;
    o0 *= w0; o1 *= w0;
#pragma unroll
    for (int w = 0; w < 3; ++w) {
      const float ww = ex2(mlw[w].x - Mu);
      const float2 x = *(const float2*)&sacc[w][2 * lane];
      l += ww * mlw[w].y;
      o0 += ww * x.x;
      o1 += ww * x.y;
    }
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float vscale = *v_scale_p;
    const float sc2 = vscale * rsqrt_f32(ss * (vscale * vscale * (1.f / 64.f)) + eps * l * l);
    *(u32*)(out + (size_t)row * 64 + col) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
  }
}

"""

_ATTN = {}


def _attn_module():
    mod = _ATTN.get("mod")
    if mod is None:
        import cupy as cp
        names = tuple(f"attn_dec<{p}>" for p in ("true", "false"))
        names += tuple(f"attn_vp<{p}, {c}>" for p in ("true", "false")
                       for c in ("true, false", "false, false", "true, true", "false, false, true"))
        names += tuple(f"attn_dcl<{p}>" for p in ("true", "false"))
        names += tuple(f"attn_dec1<{p}>" for p in ("true", "false"))
        names += tuple(f"attn_dec_sl<{cl}, {nt}, {p}>" for cl, nt in DEC_SL for p in ("true", "false"))
        names += tuple(f"attn_dec_hs<{cl}, {nt}, {p}>" for cl, nt in DEC_HS for p in ("true", "false"))
        names += tuple(f"attn_combine_w<{n}, {l}>" for n in (2, 3, 5) for l in (1, 8))
        names += tuple(f"attn_combine_2w<4, {l}>" for l in (1, 8))
        names += tuple(f"attn_combine_2r4w<4, {l}>" for l in (1, 8))
        names += ("attn_combine_cl<5>",)
        names += tuple(f"attn_combine2n<{n}, false>" for n in (4, 8))
        names += tuple(f"attn_combine2n<{n}, true>" for n in range(5, 10))
        names += tuple(f"attn_ver_sl<{cl}, {ns}, {p}>" for cl, ns in VER_SL for p in ("true", "false"))
        names += tuple(f"attn_ver_qs<{cl}, {ns}, {p}>" for cl, ns in VER_QS for p in ("true", "false"))
        mod = cp.RawModule(code=ATTN_SRC, options=("-std=c++17", "-arch=sm_90a"), name_expressions=names)
        _ATTN["mod"] = mod
    return mod


def _attn_stream():
    import cupy as cp
    ptr = torch.cuda.current_stream().cuda_stream
    s = _ATTN.get(("stream", ptr))
    if s is None:
        s = _ATTN[("stream", ptr)] = cp.cuda.ExternalStream(ptr)
    return s


class _LaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("val", ctypes.c_uint * 16)]


class _LaunchConfig(ctypes.Structure):
    _fields_ = [("gx", ctypes.c_uint), ("gy", ctypes.c_uint), ("gz", ctypes.c_uint),
                ("bx", ctypes.c_uint), ("by", ctypes.c_uint), ("bz", ctypes.c_uint),
                ("smem", ctypes.c_uint), ("stream", ctypes.c_void_p),
                ("attrs", ctypes.POINTER(_LaunchAttr)), ("nattrs", ctypes.c_uint)]


_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
_CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14


def _libcuda():
    lib = _ATTN.get("libcuda")
    if lib is None:
        lib = _ATTN["libcuda"] = ctypes.CDLL("libcuda.so.1")
    return lib


def _cluster_config(fn, grid, block, smem, stream, cluster, pdl=False):
    attrs = (_LaunchAttr * 2)()
    n = 0
    if cluster > 1:
        attrs[n].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attrs[n].val[0], attrs[n].val[1], attrs[n].val[2] = cluster, 1, 1
        n += 1
    if pdl:
        attrs[n].id = _CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attrs[n].val[0] = 1
        n += 1
    cfg = _LaunchConfig(grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, ctypes.c_void_p(stream),
                        ctypes.cast(attrs, ctypes.POINTER(_LaunchAttr)), n)
    return cfg, attrs


def _launch_cluster(fn, grid, block, smem, args, cluster, pdl=False):
    vals = [ctypes.c_int32(int(a)) if isinstance(a, np.int32) else ctypes.c_float(float(a))
            if isinstance(a, np.float32) else ctypes.c_uint64(int(a)) for a in args]
    ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
    cfg, attrs = _cluster_config(fn, grid, block, smem, torch.cuda.current_stream().cuda_stream, cluster, pdl)
    err = _libcuda().cuLaunchKernelEx(ctypes.byref(cfg), ctypes.c_void_p(fn.kernel.ptr), ptrs, None)
    if err:
        raise RuntimeError(f"cuLaunchKernelEx failed ({err})")


def _cluster_size(fn, smem, threads, batch, npairs, max_cluster=16):
    key = ("cluster", fn.kernel.ptr, smem, batch, npairs, max_cluster)
    if key not in _ATTN:
        _libcuda().cuFuncSetAttribute(ctypes.c_void_p(fn.kernel.ptr), _CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
        best = 1
        for c in range(2, max_cluster + 1):
            cfg, attr = _cluster_config(fn, (c * batch, npairs, 1), (threads, 1, 1), smem, None, c)
            n = ctypes.c_int(0)
            if _libcuda().cuOccupancyMaxActiveClusters(ctypes.byref(n), ctypes.c_void_p(fn.kernel.ptr),
                                                       ctypes.byref(cfg)) == 0 and n.value >= batch * npairs:
                best = c
        _ATTN[key] = best
    return _ATTN[key]


def _attn_grid(batch, length, window, max_tokens, npairs, occ):
    per_req = (window + length - 1) if window else max_tokens
    total = batch * per_req
    cap = max(1, 132 * occ // npairs)
    if batch == 1 and length == 1 and not window:
        cap = max(1, 132 * 2 // npairs)
    target = max(256, total // cap)
    return max(1, min(cap, (total + target - 1) // target))


DEC_HS = ((16, 2),)
DEC_HS_MAX_BATCH = 3
DEC_SL = ((16, 2),)
VER_QS = ((16, 1), (16, 2))
VER_QS_MAX_BATCH = 2
VER_SL = ((16, 2),)
HEAD_SPLIT_MAX_BATCH = 1 << 20
VP_ST_HS = 6
DEC_SL_MAX_BATCH = 15
VER_SL_MAX_BATCH = 4


def _sl_config(batch, window, length):
    if length == 1 and batch <= DEC_HS_MAX_BATCH:
        cl = 16
        nt = 2 * (-(-((-(-window // cl) + 15) // 16 * 16) // 128))
        if (cl, nt) in DEC_HS:
            own = -(-8 // cl)
            return "attn_dec_hs", cl, nt, nt * 8192 + 2048 + 256 + own * 128 + own * cl * 36 * 4 + 16 + (
                0 if nt >= 4 else 8 * 4 * 68 * 4)
    if length == 1 and batch <= DEC_SL_MAX_BATCH:
        cl = 16
        chunk = (-(-window // cl) + 15) // 16 * 16
        nt = -(-chunk // 64)
        if (cl, nt) in DEC_SL:
            own = -(-16 // cl)
            return "attn_dec_sl", cl, nt, nt * 2 * 8192 + 4096 + 256 + own * 128 + own * cl * 36 * 4 + 16 + (
                0 if nt >= 4 else 16 * 4 * 68 * 4)
    if length == 8 and window >= length and batch <= VER_QS_MAX_BATCH:
        cl = 16
        chunk = (-(-(window - 1) // cl) + 15) // 16 * 16
        ns = -(-chunk // 128)
        if (cl, ns) in VER_QS:
            own = 32 // cl
            return "attn_ver_qs", cl, ns, (1024 + ns * 2 * 8192 + 8192 + 16384 + 2048 + 2048 + own * 128 +
                                          own * cl * 68 * 4 + 16 + 1024 + 32 * 68 * 4)
    if length == 8 and batch <= VER_SL_MAX_BATCH:
        cl = 16
        chunk = (-(-(window - 1) // cl) + 15) // 16 * 16
        ns = -(-(chunk + length) // 128)
        if (cl, ns) in VER_SL:
            own = 64 // cl
            return "attn_ver_sl", cl, ns, (1024 + ns * 2 * 8192 + 8192 + 16384 + 2048 + 2048 + own * 128 +
                                           own * cl * 68 * 4 + 16 + 1024 + 64 * 68 * 4)
    return None


def _attn_supported(cfg):
    d, hq, hkv, page = cfg["head_dim"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    return d == 64 and hq == 8 * hkv and hkv % 2 == 0 and cfg["q_len"] in (1, 8) and page & (page - 1) == 0


def _attn_shared(qkv, data, cfg, state):
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    device = qkv.device
    window = cfg["window"]
    page_table = data["page_table"]
    maxp = page_table.shape[1]
    npairs = hkv // 2
    out = torch.empty((batch * length, hq * 64), dtype=torch.bfloat16, device=device)
    inv_freq = state["inv_freq"] if cfg["rope_theta"] else state["inv_freq0"]
    mod = _attn_module()
    p1 = "true" if page == 1 else "false"
    cluster = bool(window)
    args = lambda part_o, part_ml, meta: (  # noqa: E731
        qkv.data_ptr(), data["positions"].data_ptr(), data["cache_loc"].data_ptr(),
        data["seq_lens"].data_ptr(), page_table.data_ptr(), data["k_cache"].data_ptr(),
        data["v_cache"].data_ptr(), data["k_scale"].data_ptr(), data["v_scale"].data_ptr(),
        inv_freq.data_ptr(), part_o.data_ptr(), part_ml.data_ptr(), meta.data_ptr(), out.data_ptr(),
        np.int32(batch), np.int32(hkv), np.int32(qkv.shape[-1]), np.int32(maxp),
        np.int32(page.bit_length() - 1), np.int32(window), np.int32(1 if cfg["rope_theta"] else 0),
        np.float32(cfg["sm_scale"] * cfg["qk_scale_factor"]), np.float32(RMS_EPS))
    sl = _sl_config(batch, window, length) if cluster else None
    if sl is not None:
        kname, cl, nt, smem = sl
        fwd = mod.get_function(f"{kname}<{cl}, {nt}, {p1}>")
        key = ("smem_sl", kname, cl, nt, p1)
        if _ATTN.get(key, 0) < smem:
            fwd.max_dynamic_shared_size_bytes = smem
            if cl > 8:
                _libcuda().cuFuncSetAttribute(ctypes.c_void_p(fwd.kernel.ptr),
                                              _CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
            _ATTN[key] = smem
        grid_y = npairs if kname == "attn_dec_sl" else hkv * (2 if kname == "attn_ver_qs" else 1)
        _launch_cluster(fwd, (batch * cl, grid_y, 1), (128 if kname == "attn_dec_hs" else 256, 1, 1), smem, args(out, out, out), 1, pdl=True)
        return out
    hsplit = False
    if length == 1 and cluster:
        name, threads, occ = f"attn_dcl<{p1}>", 128, 3
        smem = 2 * 4 * 64 * 128 + 64 * 4 + 16 * 64 * 4 + 256 + 4096 + 32 * 36 * 4 + 8 * 64 * 2 + 16
    elif length == 1:
        name, threads, occ = f"attn_dec{'1' if batch == 1 and not window else ''}<{p1}>", 128, 3
        smem = 2 * 3 * 64 * 128 + 16 * 64 * 4 + (6400 if batch == 1 and not window else 256) + (batch + 1) * 4
    else:
        hsplit = cluster and batch <= HEAD_SPLIT_MAX_BATCH
        one = "" if cluster or batch != 1 or window else ", true"
        name, threads, occ = f"attn_vp<{p1}, {'true' if cluster else 'false'}, {'true' if hsplit else 'false'}{one}>", 640, 1
        stages = (VP_ST_HS if hsplit else 4) if cluster else 8
        smem = (1024 + 2 * stages * 64 * 128 + (2 if one else 4) * 8192 + (2048 if (cluster or one) else 8192) + 8192 + 2 * 64 * 68 * 4 + 16 * 64 * 4 +
                (((42 if hsplit else 144) * 144 + 64 * 64 * 2 + 512 * 4) if cluster else 0) + 8 * (2 * stages + 3) +
                (batch + 1) * 4)
    fwd = mod.get_function(name)
    key = ("smem", name)
    if _ATTN.get(key, 0) < smem:
        fwd.max_dynamic_shared_size_bytes = smem
        _ATTN[key] = smem
    if cluster:
        ny = npairs * (2 if length == 8 and hsplit else 1)
        ncl = _cluster_size(fwd, smem, threads, batch, ny, 8 if hsplit else 16)
        _launch_cluster(fwd, (batch * ncl, ny, 1), (threads, 1, 1), smem, args(out, out, out), ncl, pdl=True)
        return out
    G = _attn_grid(batch, length, window, maxp * page, npairs, occ)
    rows = 16 * length
    part_o = torch.empty((G + batch, npairs, rows, 32), dtype=torch.float32, device=device)
    part_ml = torch.empty((G + batch, npairs, rows, 2), dtype=torch.float32, device=device)
    meta = out
    _launch_cluster(fwd, (G, npairs, 1), (threads, 1, 1), smem, args(part_o, part_ml, meta), 1, pdl=True)
    per_r = G // batch
    if batch == 1 and length == 1 and not window:
        _launch_cluster(mod.get_function("attn_combine_cl<5>"),
                        (batch * length * hq * 8, 1, 1), (128, 1, 1), 0, (
            part_o.data_ptr(), part_ml.data_ptr(), data["seq_lens"].data_ptr(), qkv.data_ptr(), out.data_ptr(),
            data["v_scale"].data_ptr(), np.int32(length), np.int32(hq), np.int32(hkv), np.int32(qkv.shape[-1]),
            np.float32(RMS_EPS), np.int32(batch), np.int32(G), np.int32(window)), 8, pdl=True)
        return out
    if batch == 1 and not window:
        comb = f"attn_combine2n<{min(9, max(5, (per_r + 31) // 32))}, true>"
    else:
        comb = f"attn_combine_w<2, {length}>" if per_r <= 2 else f"attn_combine_w<3, {length}>" if per_r <= 4 else f"attn_combine_w<5, {length}>" if per_r <= 8 else f"attn_combine_2w<4, {length}>" if per_r <= 13 else f"attn_combine_2r4w<4, {length}>" if per_r <= 27 else "attn_combine2n<8, false>" if per_r > 128 else "attn_combine2n<4, false>"
    cgrid = (batch * length * hq) // 4 if comb.startswith("attn_combine_w") else (batch * length * hq) // 2 if comb.startswith(("attn_combine_2w", "attn_combine_2r4w")) else (batch * length * hq)
    _launch_cluster(mod.get_function(comb),
                    (cgrid, 1, 1), (256 if comb.startswith("attn_combine_2r4w") else 128 if comb.startswith(("attn_combine_sn", "attn_combine_w", "attn_combine_2w")) else 512, 1, 1), 0, (
        part_o.data_ptr(), part_ml.data_ptr(), data["seq_lens"].data_ptr(), qkv.data_ptr(), out.data_ptr(),
        data["v_scale"].data_ptr(), np.int32(length), np.int32(hq), np.int32(hkv), np.int32(qkv.shape[-1]),
        np.float32(RMS_EPS), np.int32(batch), np.int32(G), np.int32(window)), 1, pdl=True)
    return out

def _wgmma_defs(ns):
    """wgmma m64nNk16 (bf16 in, fp32 accumulate, A from registers, K-major B descriptor) for each N, as
    wgmma_rs<N>(acc, a, desc), always accumulating."""
    out = []
    for n in ns:
        k = n // 2
        regs = ", ".join(f"%{i}" for i in range(k))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(k))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_rs<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
            f'    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'        "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{k}, %{k + 1}, %{k + 2}, %{k + 3}}}, '
            f'%{k + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f'        : {cons} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}}\n')
    return "template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);\n" + "".join(out)


CUDA_SRC = CUDA_SRC.replace("WGMMA_DEFS", _wgmma_defs(range(8, 72, 8)))

HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 0
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
# MuseSpark1xFp4Experts' candidates, smallest first.
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def _ext():
    global _EXT
    if _EXT is None:
        import hashlib
        h = hashlib.sha256((CUDA_SRC + CPP_SRC).encode()).hexdigest()[:12]
        _EXT = load_inline("muse_decode_layer_ext_" + h, CPP_SRC, cuda_sources=CUDA_SRC, functions=["moe_forward", "attn_decode", "gemv", "gemv12", "qkv_fused", "router_logits", "route", "gemv_stats", "boundary", "moe_wg_forward", "mw_prep", "mw_fused", "mw_finalize", "prenorm", "mw14_fused", "mw14_finalize"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + _EXTRA_FLAGS)
    return _EXT


_EXT = None
_EXTRA_FLAGS = []


def _repack_bf16(w):
    """bf16 [N, K] -> uint8 [N/64, K/128, 16384]: per 64-row block and 128-k stage, 4 warp tiles of 16 rows x
    8 k16 steps x 32 lanes x 16 B in mma.m16n8k16 A-fragment order (a0: row g, k 2t; a1: row g+8; a2: k 2t+8;
    a3: row g+8, k 2t+8). A permutation of the BF16 values."""
    N, K = w.shape
    v = w.contiguous().view(N // 64, 4, 2, 8, K // 128, 8, 2, 4, 2)  # rb, w, h, g, kst, j, kk, t, p
    v = v.permute(0, 4, 1, 5, 3, 7, 6, 2, 8).contiguous()  # rb, kst, w, j, g, t, kk, h, p
    return v.view(torch.uint8).view(N // 64, K // 128, 16384)


def _compress_bf16_gv(w):
    """Exact 12-bit BF16 stream plus per-tile original-value escape lists; None when lists are too long."""
    n, k = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ehi = (u >> 8) & 127
    hist = torch.zeros((n // 64, 128), dtype=torch.float32, device=w.device)
    ev = ehi.view(n // 64, -1)
    hist.scatter_add_(1, ev.long(), torch.ones_like(ev, dtype=torch.float32))
    wins = F.conv1d(hist[:, None, :], torch.ones((1, 1, 8), device=w.device))[:, 0, :]
    eb = wins.argmax(1).to(torch.int32)
    delta = ehi - eb.repeat_interleave(64)[:, None]
    ok = (delta >= 0) & (delta < 8)
    ei = (~ok).nonzero()
    tiles = ei[:, 0] // 64
    if ei.shape[0] and int(torch.bincount(tiles, minlength=n // 64).max()) > 125:
        return None
    low = torch.where(ok, u & 255, 0)
    codes = torch.where(ok, ((u >> 15) << 3) | delta, 0)
    def fragments(v):
        return v.view(n // 64, 4, 2, 8, k // 128, 8, 2, 4, 2).permute(0, 4, 1, 5, 3, 7, 6, 2, 8).reshape(n // 64, k // 128, 4, 8, 32, 8)
    lv, cv = fragments(low), fragments(codes)
    nb = cv[..., :4] | (cv[..., 4:] << 4)
    packed = torch.cat((lv.reshape(n // 64, k // 128, 4, 2048),
                        nb.reshape(n // 64, k // 128, 4, 1024)), -1).to(torch.uint8).contiguous()
    blk = torch.zeros((n // 64, 320), dtype=torch.int32, device=w.device)
    blk[:, 33] = eb
    if ei.shape[0]:
        rows, cols = ei[:, 0], ei[:, 1]
        pair = (rows & 63) >> 1
        order = torch.argsort((tiles * 32 + pair) * k + cols)
        rows, cols, tiles, pair = rows[order], cols[order], tiles[order], pair[order]
        counts = torch.bincount(tiles * 32 + pair, minlength=(n // 64) * 32).view(n // 64, 32)
        ends = counts.cumsum(1)
        blk[:, 1:33] = ends.to(torch.int32)
        starts = torch.cat((torch.zeros(1, dtype=torch.int64, device=w.device), ends[:-1, -1].cumsum(0)))
        pos = torch.arange(len(rows), device=w.device) - starts[tiles]
        blk[tiles, 36 + 2 * pos] = ((cols << 1) | (rows & 1)).to(torch.int32)
        blk[tiles, 37 + 2 * pos] = u[rows, cols]
    return packed.view(n // 64, k // 128, 12288), blk


def _pooler_gemv(x, state, y, pw, st, kw):
    if x.shape[0] <= CG_MAX_T and state["pooler_cg"] is not None:
        _cg_launch(x, state["pooler_cg"], y, pw if pw.numel() else None, st if st.numel() else None)
        return
    if x.shape[0] <= WG_MAX_T and state["pooler_wg"] is not None:
        _wg_launch(x, state["pooler_wg"], y, pw if pw.numel() else None, st if st.numel() else None)
        return
    c = state['pooler_c']
    if c is None or x.shape[0] > 8:
        _ext().gemv(x, state['pooler_p'], y, D_EXPERT, HIDDEN, POOLER_SPLIT, GEMV_CPS, pw, st, kw)
    else:
        _ext().gemv12(x, c[0], c[1], y, D_EXPERT, HIDDEN, 4, 4, pw, st, kw)


def _repack_experts(w, sf, interleave):
    """-> uint8 [E, N/64, 32, 4608]: per 64-row block and 128-k stage, 4 KB of E2M1 codes in mma-fragment order
    (per warp tile, 64-k chunk, lane: 16 B = row g then row g+8; each word's 8 codes re-laid out for the shift
    dequant), then 512 B of E4M3 scales (per warp tile, lane: row g's 2 chunk scales, then row g+8's).
    A lossless permutation of the NVFP4 bits."""
    E, N, KH = w.shape
    K = KH * 2
    if interleave:  # 16-row tiles: 8 gate rows then the matching 8 up rows
        idx = torch.arange(N, device=w.device).view(2, N // 16, 8).permute(1, 0, 2).reshape(-1)
        w, sf = w[:, idx], sf[:, idx]
    NRB, NSTG = N // 64, K // 128
    wq = w.view(E, NRB, 4, 2, 8, NSTG, 2, 4, 8).permute(0, 1, 5, 2, 6, 4, 7, 3, 8).contiguous()
    b = wq.view(-1, 4).to(torch.int32)
    lo, hi = b & 0xF, b >> 4
    word = torch.zeros_like(b[:, 0])
    for p, mshift in enumerate((6, 9, 3, 0)):
        word |= (((lo[:, p] >> 3) & 1) << (15 - p)) | (((hi[:, p] >> 3) & 1) << (31 - p))
        word |= ((lo[:, p] & 7) << mshift) | ((hi[:, p] & 7) << (mshift + 16))
    codes = word.view(torch.uint8).view(E, NRB, NSTG, 4096)
    sc = sf.view(torch.uint8).view(E, NRB, 4, 2, 8, NSTG, 2, 4).permute(0, 1, 5, 2, 4, 7, 3, 6).contiguous()
    return torch.cat([codes, sc.view(E, NRB, NSTG, 512)], dim=-1).contiguous()


# Weight packing of the fused MoE (shared from muse_moe_w4a16 v11): same E2M1 codes, E4M3 scales re-encoded
# exactly as unsigned E5M3 bytes, per-lane fragment order with one 16-element scale group per lane and row.
def _mw_bit_positions():
    """For each of the 16 elements of a lane's scale group: (word, [bit of M, E0, E1, S])."""
    pos = []
    for j in range(16):
        word, jj = divmod(j, 8)
        q, h = divmod(jj, 2)
        if q < 3:
            t = (0, -3, -6)[q]
            bits = [6 + t, 7 + t, 8 + t, 15 + t]
        else:
            bits = [14, 10, 11, 13]
        pos.append((word, [b + 16 * h for b in bits]))
    return pos


def _mw_pack_groups(codes):
    """uint8 codes [..., 16] -> uint8 [..., 8] in the extraction bit layout."""
    c = codes.to(torch.int64)
    words = [torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device) for _ in range(2)]
    for j, (word, bits) in enumerate(_mw_bit_positions()):
        cj = c[..., j]
        for k, b in enumerate(bits):
            words[word] |= ((cj >> k) & 1) << b
    out = []
    for w in words:
        for k in range(4):
            out.append(((w >> (8 * k)) & 0xFF).to(torch.uint8))
    return torch.stack(out, -1)


def _mw_encode_scales(sf):
    """Positive E4M3 scales (float32) -> unsigned E5M3 byte of sf * 2^119 as bf16 (exponent - 224)."""
    s = (sf * (2.0 ** 119)).to(torch.bfloat16)
    if not torch.equal(s.float(), sf * (2.0 ** 119)):
        raise ValueError("scale not exactly representable")
    bits = s.view(torch.int16).to(torch.int32) & 0xFFFF
    if (bits & 0x800F).any():
        raise ValueError("unexpected scale bits")
    f = bits >> 7
    if (f < 225).any() or (f > 254).any():
        raise ValueError("scale out of range")
    return (((f - 224) << 3) | ((bits >> 4) & 7)).to(torch.uint8)


def _mw_pack_matrix(packed, sf, rows_of_tile):
    """packed uint8 [R, K/2], sf e4m3 [R, K/16] -> uint8 [units, 64, 1152].

    A unit is two tiles of 16 consecutive rows; rows_of_tile(t) gives the first row of tile t of
    every unit as a [U] tensor."""
    R, half_k = packed.shape
    K = half_k * 2
    codes = torch.stack((packed & 0xF, packed >> 4), -1).reshape(R, K)
    sff = sf.float()
    if torch.isnan(sff).any():
        raise ValueError("NaN scale")
    g = codes.view(R, K // 16, 16)
    neg = sff < 0
    zero = sff == 0
    g = torch.where(neg.unsqueeze(-1), g ^ 8, g)
    g = torch.where(zero.unsqueeze(-1), torch.zeros_like(g), g)
    sff = torch.where(zero, torch.ones_like(sff), sff.abs())
    sb = _mw_encode_scales(sff)                      # [R, K/16]
    words = _mw_pack_groups(g)                       # [R, K/16, 8]
    U = R // 32
    nkb = K // 64
    # rows: (unit, tile, h, gid); K groups: (kb, c)
    row_idx = torch.stack([rows_of_tile(t) for t in range(2)], 1)  # [U, 2]
    row_idx = row_idx[:, :, None, None] + torch.arange(2, device=packed.device)[None, None, :, None] * 8 \
        + torch.arange(8, device=packed.device)[None, None, None, :]           # [U, 2, 2, 8]
    wsel = words[row_idx.reshape(-1)].view(U, 2, 2, 8, nkb, 4, 8)   # (u, t, h, gid, kb, c, byte)
    wsel = wsel.permute(0, 4, 1, 3, 5, 2, 6).reshape(U, nkb, 2 * 512)  # (u, kb, t, gid, c, h, byte)
    ssel = sb[row_idx.reshape(-1)].view(U, 2, 2, 8, nkb, 4)            # (u, t, h, gid, kb, c)
    ssel = ssel.permute(0, 4, 3, 5, 1, 2).reshape(U, nkb, 2 * 64)     # (u, kb, gid, c, t, h)
    out = torch.cat((wsel, ssel), -1)
    return out.view(U // 4, 4, 16, 4, 1152).permute(0, 2, 1, 3, 4).reshape(U, nkb, 1152).contiguous()


def _mw_scale6(W, base):
    shape = W.shape
    flat = W.view(-1, 1152)
    out = torch.empty((flat.shape[0], 1120), dtype=torch.uint8, device=W.device)
    step = 1 << 20
    for i in range(0, flat.shape[0], step):
        f = flat[i:i + step]
        n = f.shape[0]
        c = f[:, 1024:].view(n, 32, 4).to(torch.int32) - base
        v = c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18)
        out[i:i + n, :1024] = f[:, :1024]
        out[i:i + n, 1024:1088] = torch.stack((v & 255, (v >> 8) & 255), -1).reshape(n, 64).to(torch.uint8)
        out[i:i + n, 1088:] = ((v >> 16) & 255).to(torch.uint8)
    return out.view(*shape[:-1], 1120).contiguous()


def _mw_bank(weights):
    """The local experts packed for the fused persistent MoE kernel, or None if a scale is not representable."""
    w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
    E, I = w13.shape[0], w13.shape[1] // 2
    dev = w13.device
    u1 = torch.arange(I // 16, device=dev) * 16
    u2 = torch.arange(D_EXPERT // 32, device=dev) * 32
    W1 = torch.empty((E, I // 16, D_EXPERT // 64, 1152), dtype=torch.uint8, device=dev)
    W2 = torch.empty((E, D_EXPERT // 32, I // 64, 1152), dtype=torch.uint8, device=dev)
    try:
        for e in range(E):
            W1[e] = _mw_pack_matrix(w13[e], w13_sf[e], lambda t: u1 + t * I)
            W2[e] = _mw_pack_matrix(w2[e], w2_sf[e], lambda t: u2 + t * 16)
    except ValueError:
        return None
    sb1, sb2 = W1.view(-1, 1152)[:, 1024:], W2.view(-1, 1152)[:, 1024:]
    lo = min(int(sb1.min()), int(sb2.min()))
    hi = max(int(sb1.max()), int(sb2.max()))
    if hi - lo >= 64:
        return None
    skc = 0x70007000 + lo * 0x00100010
    return {"w1": W1, "w2": W2,
            "w1_6": _mw_scale6(W1, lo), "w2_6": _mw_scale6(W2, lo),
            "skc": skc,
            "gs1": (weights["w13_gs"].float() * 128.0).contiguous(),
            "gs2": (weights["w2_gs"].float() * 128.0).contiguous()}


def _mw_variant(tokens):
    """(kernel variant, tokens per virtual expert) of the fused MoE."""
    if tokens == 1:
        return 102, 1
    if tokens <= 8:
        return 111, 8
    if tokens <= 16:
        return 120, 32
    if tokens <= 64:
        return 123, 32
    return 130, 64


def _moe_bank(weights):
    sf = torch.cat([weights["w13_sf"].reshape(-1), weights["w2_sf"].reshape(-1)]).view(torch.uint8)
    bank = {
        "w13": None,
        "w2": None,
        # the dequantized codes carry 2^-126 and the scales 2^100
        "gs13": (weights["w13_gs"].float() * 2.0 ** 26).contiguous(),
        "gs2": (weights["w2_gs"].float() * 2.0 ** 26).contiguous(),
        "pen": (1.0 + weights["post_expert_norm"].float()).contiguous(),
        "pre_w": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        # the fast scale conversion needs positive normal E4M3 scales
        "exact": bool(((sf & 0x78) == 0).any() or ((sf & 0x80) != 0).any()),
        "mw": _mw_bank(weights),
        "empty_f32": torch.empty(0, dtype=torch.float32, device=weights["w13"].device),
        # work-queue workspace of the v14 kernel (zeroed by the routing kernel of the same call)
        "mw_ws": torch.zeros(8 + (32 + 1024 * 8 // 32 + 4) * 16, dtype=torch.int32, device=weights["w13"].device),
        # K-split partial sums of the 10..64-token variants: KS_PAIRS pairs x 4 warps x 32 floats x 32 lanes
        "mw_ks": torch.empty(KS_PAIRS * 4 * 32 * 32, dtype=torch.float32, device=weights["w13"].device),
    }
    _ext()
    return bank


def _w2_split(tokens):
    """k splits of the w2 GEMM: small batches have too few (expert, row block) items to fill the GPU."""
    return 4 if tokens <= 4 else 2 if tokens <= 8 else 1


MOE_WG_MIN_T = 10**9  # from this many tokens the experts run on the wgmma kernels (slower so far: off)
MOE_XR_SMALL = 16  # routes per pass up to 32 tokens
MOE_WG_CPS = 2


def _mw_plan(T, dev):
    """Buffers of one fused-MoE call (allocated on the main stream)."""
    variant, ch = _mw_variant(T)
    n_pairs = T * TOP_K
    max_ve = 256 + (n_pairs + ch - 1) // ch
    ibuf = torch.empty(16 + (4 + ch) * max_ve + n_pairs, dtype=torch.int32, device=dev)
    fbuf = torch.empty(2 * n_pairs, dtype=torch.float32, device=dev)
    return {
        "variant": variant, "ch": ch, "max_ve": max_ve, "meta": ibuf[:16], "ve_expert": ibuf[16:16 + max_ve],
        "ve_slot0": ibuf[16 + max_ve:16 + 2 * max_ve], "ve_cnt": ibuf[16 + 2 * max_ve:16 + 3 * max_ve],
        "done1": ibuf[16 + 3 * max_ve:16 + 4 * max_ve], "ve_tok": ibuf[16 + 4 * max_ve:16 + (4 + ch) * max_ve],
        "tok_slot": ibuf[16 + (4 + ch) * max_ve:], "route_w": fbuf[:n_pairs], "ss": fbuf[n_pairs:],
        "xn": torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev),
        "inter": torch.empty((n_pairs, D_EXPERT), dtype=torch.bfloat16, device=dev),
        "y": torch.empty((n_pairs, D_EXPERT), dtype=torch.bfloat16, device=dev),
        "out": torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev),
    }


def _mw_prep(plan, topk_ids, topk_weights, local_start, logits, bias):
    """Routing into virtual experts (runs on the side stream). With logits (non-empty) it also does the top-8 routing
    itself and writes topk_ids / topk_weights."""
    _ext().mw_prep(topk_ids, topk_weights, local_start, LOCAL_EXPERTS, plan["ch"], plan["max_ve"], plan["meta"],
                   plan["ve_expert"], plan["ve_slot0"], plan["ve_cnt"], plan["ve_tok"], plan["tok_slot"],
                   plan["route_w"], plan["ss"], plan["done1"], plan["xn"], logits, bias)


def _mw_run(plan, x, bank):
    """Pre-expert norm, the fused persistent MoE (one work queue for both GEMMs; an expert's w2 items wait on its
    w13 items), post-expert-norm weighted sum: bf16 [T, 4096]."""
    mw, ext = bank["mw"], _ext()
    ext.prenorm(x, bank["pre_w"], plan["xn"])
    ext.mw_fused(plan["variant"], mw["w1"], mw["w2"], mw["gs1"], mw["gs2"], plan["xn"], plan["inter"], plan["y"],
                 bank["pen"], plan["ss"], plan["meta"], plan["done1"], plan["ve_expert"], plan["ve_slot0"],
                 plan["ve_cnt"], plan["ve_tok"])
    ext.mw_finalize(plan["tok_slot"], plan["route_w"], plan["ss"], plan["y"], bank["pen"], plan["out"], POST_NORM_EPS)
    return plan["out"]


def _moe_mw(x, topk_ids, topk_weights, local_start, bank):
    plan = _mw_plan(x.shape[0], x.device)
    _mw_prep(plan, topk_ids, topk_weights, local_start, bank["empty_f32"], bank["pen"])
    return _mw_run(plan, x, bank)


MOE_MW = True  # the fused persistent MoE kernel (else the two-GEMM mma path)
MOE_V14 = True  # its v14 form: routing inside the fused kernel, no prep kernel
KS_THR = 700    # K-split the 10..64-token MoE items when a call has fewer queue items than this (~2 waves)
KS_PAIRS = 1536  # capacity of the K-split partial-sum buffer (pairs)
PRENORM_FOLD = True  # up to 64 tokens: pre-expert norm folded into the pooler epilogue and the experts' gemm1


MW14_CH8 = ()  # s_r sized to RC/8 floats fits in the 128B alignment padding without reducing occupancy


def _mw14_variant(tokens):
    if tokens == 1:
        return 102
    if tokens <= 9:
        return 110
    if tokens <= 16:
        return 116
    if tokens <= 32:
        return 119
    if tokens <= 64:
        return 120
    if tokens <= 128:
        return 129
    if tokens <= 256:
        return 130
    return 140


def _mw14_run(x, topk_ids, topk_weights, local_start, bank, pre_stats=None):
    """Pre-expert norm, the fused persistent MoE v14 (routing into virtual experts by every block, one work queue
    for both GEMMs), post-expert-norm weighted sum: bf16 [T, 4096]. With pre_stats, x is already times (1 + w) and
    the norm's per-token scale comes from pre_stats inside the kernel."""
    mw, ext = bank["mw"], _ext()
    T = x.shape[0]
    dev = x.device
    n_pairs = T * TOP_K
    if pre_stats is None:
        xn = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
        pre_stats = bank["empty_f32"]
        x_in = x
        pre_w = bank["pre_w"]
    else:
        xn = x
        x_in = bank["empty_f32"]
        pre_w = bank["empty_f32"]
    tok_slot = torch.empty(n_pairs, dtype=torch.int32, device=dev)
    ss = torch.empty(n_pairs, dtype=torch.float32, device=dev)
    rows = (32 + (1024 if T <= 128 else 2048 if T <= 256 else 8192) // 32 + 1) * 32 if T > 64 else n_pairs
    xp = torch.empty((rows, D_EXPERT), dtype=torch.bfloat16, device=dev) if T > 64 else xn
    inter = torch.empty((rows, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((n_pairs, D_EXPERT), dtype=torch.bfloat16, device=dev)
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    var = _mw14_variant(T)
    w1, w2 = (mw["w1_6"], mw["w2_6"]) if T <= 32 else (mw["w1"], mw["w2"])
    ext.mw14_fused(var, w1, w2, mw["gs1"], mw["gs2"], xn, xp, topk_ids, topk_weights, inter, y,
                   bank["pen"], ss, tok_slot, bank["mw_ws"], local_start, LOCAL_EXPERTS, pre_stats, mw["skc"],
                   x_in, pre_w, bank["mw_ks"], min(KS_THR, KS_PAIRS))
    ext.mw14_finalize(tok_slot, topk_weights, ss, y, bank["pen"], out, POST_NORM_EPS, bank["mw_ws"])
    return out


def _moe(x, topk_ids, topk_weights, local_start, state):
    """The local experts' weighted, post-normed outputs per token, bf16 [T, 4096]."""
    bank = state["moe"]
    T = x.shape[0]
    if MOE_MW and bank["mw"] is not None:
        return _moe_mw(x, topk_ids, topk_weights, local_start, bank)
    if T >= MOE_WG_MIN_T:
        nmax = min(64, (T + 7) // 8 * 8)
        ralloc = T * TOP_K + LOCAL_EXPERTS * 8
        dev = x.device
        ints = torch.empty(144 + T * TOP_K, dtype=torch.int32, device=dev)
        route_w = torch.empty(ralloc, dtype=torch.float32, device=dev)
        xw = torch.empty((2, 64, ralloc, 64), dtype=torch.bfloat16, device=dev)
        y = torch.empty((ralloc, D_EXPERT), dtype=torch.float32, device=dev)
        out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _ext().moe_wg_forward(x.contiguous(), topk_ids, topk_weights, local_start, bank["w13"], bank["gs13"], bank["w2"],
                              bank["gs2"], bank["pen"], bank["pre_w"], ints, route_w, xw[0], xw[1], y, out, nmax,
                              MOE_WG_CPS, bank["exact"], _w2_split(T))
        return out
    R = T * TOP_K
    dev = x.device
    ints = torch.empty(33 + 3 * R + 32 + 48, dtype=torch.int32, device=dev)
    offsets, route_tok, tok_route, order, meta = torch.split(ints, [33, R, 2 * R, 32, 48])
    tok_route = tok_route[:R]
    floats = torch.empty(2 * R, dtype=torch.float32, device=dev)
    route_w, ss = floats[:R], floats[R:]
    xs = torch.empty((2, 32, R, 128), dtype=torch.bfloat16, device=dev)
    y = torch.empty((R, D_EXPERT), dtype=torch.float32, device=dev)
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _ext().moe_forward(x.contiguous(), topk_ids, topk_weights, local_start,
                       bank["w13"], bank["gs13"], bank["w2"], bank["gs2"], bank["pen"], bank["pre_w"], offsets, route_tok, route_w,
                       tok_route, order, meta, ss, xs[0], xs[1], y, out, 4, bank["exact"], _w2_split(T), MOE_XR_SMALL)
    return out


ATTN_WARPS, ATTN_STAGES, ATTN_VARIANT = 4, 3, 2
ATTN_CTAS_PER_SM = (227 * 1024) // (ATTN_WARPS * ATTN_STAGES * 8192)


def _attn_decode(q, gate, data, cfg):
    """Split-KV FP8 decode attention fused with the per-head RMSNorm x sigmoid(gate): bf16 [B, 1024]."""
    batch, page = cfg["batch"], cfg["page_size"]
    window = cfg["window"]
    max_len = data["page_table"].shape[1] * page
    keys = min(max_len, window) if window else max_len
    splits = max(1, min(132 * ATTN_CTAS_PER_SM // batch, -(-keys // (ATTN_WARPS * 32))))
    o_part = torch.empty((batch, splits, 16, 64), dtype=torch.float32, device=q.device)
    ml_part = torch.empty((batch, splits, 32), dtype=torch.float32, device=q.device)
    out = torch.empty((batch, 1024), dtype=torch.bfloat16, device=q.device)
    _ext().attn_decode(q, data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"],
                       data["k_scale"], data["v_scale"], gate, o_part, ml_part, out, window, page,
                       cfg["sm_scale"] * cfg["qk_scale_factor"], splits, ATTN_VARIANT)
    return out


GEMV_MAX_T = 32
# early launch (PDL) of the o projection / unpooler behind the attention / MoE finalize, up to this many tokens
PDL_OPROJ_MAX_T, PDL_UNPOOL_MAX_T = 32, 64
GEMV_CPS = 3  # ring depth of the 128-CTA GEMVs (o projection, pooler, unpooler): smaller rings let them co-reside early (PDL)
OPROJ_SPLIT, UNPOOL_SPLIT = 1, 1  # k splits (cluster) of the o projection / full unpooler above 8 tokens
ATTN_SHARED = True  # the shared attention kernels (else the qkv epilogue + split-KV decode / FA3 path)
QKV_SPLIT, QKV_CPS = 8, 3
# from this many tokens a GEMV runs 8 warps per CTA (two k groups per stage): o projection, pooler, unpooler
GEMV_KW_MIN_T = {"qkv": 1 << 30, "oproj": 9, "pooler": 9, "unpool": 9}


def _gemv_kw(tokens, which):
    return 2 if tokens >= GEMV_KW_MIN_T[which] else 1
POOLER_SPLIT = 2
ROUTER_SPLIT = 8


def _front(data, state, cfg):
    """qkv projection, QK-norm, RoPE and the cache store: e4m3 queries (uint8 [T, 1024]) and the bf16 output gate."""
    tokens = cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dev = data["attn_input"].device
    if tokens <= GEMV_MAX_T:
        q8 = torch.empty((tokens, hq * d), dtype=torch.uint8, device=dev)
        gate = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=dev)
        _ext().qkv_fused(data["attn_input"], state["qkv_p"], data["positions"], state["cos_sin"], data["cache_loc"],
                         data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], q8, gate,
                         bool(cfg["rope_theta"]), QKV_SPLIT, QKV_CPS)
        return q8, gate
    qkv = _gemm(data["attn_input"], state["dense"]["qkv_gate"])
    if cfg["rope_theta"]:
        q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    else:
        q, k = state["qk_norm"](qkv)
    v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    k = k.reshape(tokens, hkv * d)
    if cfg["kv_scale"] != 1.0:
        k, v = k / data["k_scale"], v / data["v_scale"]
    # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    return q.reshape(tokens, hq * d).to(FP8).view(torch.uint8), gate


CG_SRC = r"""

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define DEV __device__ __forceinline__
struct __align__(64) TmapT { u64 opaque[16]; };

DEV uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEV u32 smem_u32(const void* p) {
  u32 r;
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
  return r;
}

DEV void cp_async16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

DEV void mbar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}

DEV void cp_async_mbar_arrive(u32 bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}

DEV void mbar_wait(u32 bar, u32 parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n }"
      :: "r"(bar), "r"(parity) : "memory");
}

DEV void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }

DEV void mbar_expect_tx(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}

DEV void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }

DEV void tma_bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
  u64 pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}

DEV uint4 lds128(const unsigned char* p) { return *(const uint4*)p; }

DEV void st_dsmem_f4(u32 addr, u32 rank, float4 v) {
  u32 remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(addr), "r"(rank));
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};"
               :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

DEV void mma16816(float* c, const uint4& a, u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

DEV void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

DEV u32 pack_bf16x2(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

template <int FP32OUT>
DEV void store_out(void* out, size_t o, float4 s) {
  if (FP32OUT) {
    *(float4*)((float*)out + o) = s;
  } else {
    uint2 pk;
    pk.x = pack_bf16x2(s.x, s.y);
    pk.y = pack_bf16x2(s.z, s.w);
    *(uint2*)((u16*)out + o) = pk;
  }
}

DEV void tma2d(u32 dst, const TmapT* tm, int c0, int c1, u32 bar) {
  u64 pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((u64)tm), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
DEV void tma2d_unused(u32 dst, const TmapT* tm, int c0, int c1, u32 bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((u64)tm), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV u64 sw128_desc(u32 addr) {
  return (u64)((addr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEV void wgmma_ss(float* d, u64 da, u64 db);
template <int N> DEV void wgmma_rs4(float* d, const u32 (&A)[4][4], u64 db0, u64 db1, u64 db2, u64 db3);
template <> DEV void wgmma_ss<8>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<16>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<24>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, %12, %13, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<32>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<40>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, %20, %21, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<48>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, %24, %25, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<56>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, %28, %29, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<64>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<72>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<80>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, %40, %41, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<88>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, %44, %45, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<96>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<104>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51}, %52, %53, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<112>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, %56, %57, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<120>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59}, %60, %61, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_ss<128>(float* d, u64 da, u64 db) {
  asm volatile("{\n wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}
template <> DEV void wgmma_rs4<8>(float* d, const u32 (&A)[4][4], u64 db0, u64 db1, u64 db2, u64 db3) {
  asm volatile("{\nwgmma.fence.sync.aligned;\n wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %20, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%8, %9, %10, %11}, %21, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%12, %13, %14, %15}, %22, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%16, %17, %18, %19}, %23, 1, 1, 1, 0;\n wgmma.commit_group.sync.aligned;\n}" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(A[0][0]), "r"(A[0][1]), "r"(A[0][2]), "r"(A[0][3]), "r"(A[1][0]), "r"(A[1][1]), "r"(A[1][2]), "r"(A[1][3]), "r"(A[2][0]), "r"(A[2][1]), "r"(A[2][2]), "r"(A[2][3]), "r"(A[3][0]), "r"(A[3][1]), "r"(A[3][2]), "r"(A[3][3]), "l"(db0), "l"(db1), "l"(db2), "l"(db3) : "memory");
}
template <> DEV void wgmma_rs4<16>(float* d, const u32 (&A)[4][4], u64 db0, u64 db1, u64 db2, u64 db3) {
  asm volatile("{\nwgmma.fence.sync.aligned;\n wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %24, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%12, %13, %14, %15}, %25, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%16, %17, %18, %19}, %26, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%20, %21, %22, %23}, %27, 1, 1, 1, 0;\n wgmma.commit_group.sync.aligned;\n}" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(A[0][0]), "r"(A[0][1]), "r"(A[0][2]), "r"(A[0][3]), "r"(A[1][0]), "r"(A[1][1]), "r"(A[1][2]), "r"(A[1][3]), "r"(A[2][0]), "r"(A[2][1]), "r"(A[2][2]), "r"(A[2][3]), "r"(A[3][0]), "r"(A[3][1]), "r"(A[3][2]), "r"(A[3][3]), "l"(db0), "l"(db1), "l"(db2), "l"(db3) : "memory");
}
template <> DEV void wgmma_rs4<24>(float* d, const u32 (&A)[4][4], u64 db0, u64 db1, u64 db2, u64 db3) {
  asm volatile("{\nwgmma.fence.sync.aligned;\n wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %28, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%16, %17, %18, %19}, %29, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%20, %21, %22, %23}, %30, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%24, %25, %26, %27}, %31, 1, 1, 1, 0;\n wgmma.commit_group.sync.aligned;\n}" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]) : "r"(A[0][0]), "r"(A[0][1]), "r"(A[0][2]), "r"(A[0][3]), "r"(A[1][0]), "r"(A[1][1]), "r"(A[1][2]), "r"(A[1][3]), "r"(A[2][0]), "r"(A[2][1]), "r"(A[2][2]), "r"(A[2][3]), "r"(A[3][0]), "r"(A[3][1]), "r"(A[3][2]), "r"(A[3][3]), "l"(db0), "l"(db1), "l"(db2), "l"(db3) : "memory");
}
template <> DEV void wgmma_rs4<32>(float* d, const u32 (&A)[4][4], u64 db0, u64 db1, u64 db2, u64 db3) {
  asm volatile("{\nwgmma.fence.sync.aligned;\n wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %32, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%20, %21, %22, %23}, %33, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%24, %25, %26, %27}, %34, 1, 1, 1, 0;\n wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%28, %29, %30, %31}, %35, 1, 1, 1, 0;\n wgmma.commit_group.sync.aligned;\n}" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(A[0][0]), "r"(A[0][1]), "r"(A[0][2]), "r"(A[0][3]), "r"(A[1][0]), "r"(A[1][1]), "r"(A[1][2]), "r"(A[1][3]), "r"(A[2][0]), "r"(A[2][1]), "r"(A[2][2]), "r"(A[2][3]), "r"(A[3][0]), "r"(A[3][1]), "r"(A[3][2]), "r"(A[3][3]), "l"(db0), "l"(db1), "l"(db2), "l"(db3) : "memory");
}

DEV void mbar_arrive_pred(u32 bar, int pred) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}"
               :: "r"(bar), "r"(pred) : "memory");
}
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
// Asynchronous store into rank `rank`'s copy of a shared-memory address, completing `bytes` on that
// rank's copy of mbarrier `bar`.
DEV void st_async_f4(u32 addr, u32 bar, u32 rank, float4 v) {
  u32 ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(rank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
}
DEV void stsm_x4_t(u32 addr, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEV void stsm_x2_t(u32 addr, u32 a, u32 b) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(addr), "r"(a), "r"(b) : "memory");
}


// ---- Losslessly compressed weights (12 bits per value) for m <= 32 -------------------------------------------
// Per 64-row tile a base eb2 is chosen so that the top 7 exponent bits e_hi of almost every value lie in
// [eb2, eb2 + 7]. A value is stored as its low byte L8 (exponent LSB + mantissa) and a 4-bit code
// (sign << 3 | e_hi - eb2); decoding is bf16 = [sign, eb2 + delta | L8]. Values outside the window (escapes,
// ~0.01% for these weights; zeros and subnormals included) are stored as code 0 / L8 0, i.e. decoded as
// v' = bf16(eb2 << 8), and listed per tile with their exact bf16 bits; the kernel adds x[tok][k] * (w - v')
// for each, so the product uses exactly the original weights. Stream per (tile, k block): 3 planes x 128
// threads x 16 B = 6144 B in register-A wgmma fragment order (L8 of values 0..15, L8 of 16..31, codes).
DEV void cp_async4(u32 dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
DEV float selp_f32(int p, float a, float b) {
  float r;
  asm("{\n .reg .pred q;\n setp.ne.s32 q, %3, 0;\n selp.f32 %0, %1, %2, q;\n}" : "=f"(r) : "f"(a), "f"(b), "r"(p));
  return r;
}
DEV uint4 lds128u(u32 addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
DEV void stg128_pred(const void* dst, uint4 v, int pred) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %5, 0;\n @p st.global.v4.u32 [%0], {%1, %2, %3, %4};\n}"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(pred) : "memory");
}
// decode the thread's 32 values of one k block into A[4][4] (bf16x2 registers). eb = eb2 * 0x01010101.
// k16 step j: L bytes lw[2j] (values 8j..8j+3), lw[2j+1] (8j+4..8j+7); nibble word nw[j]: byte i low nibble =
// code of value 8j+i, high nibble = code of value 8j+4+i; code = sign << 3 | delta; bf16 = [sign, eb2+delta | L8].
DEV void decode_kb(u32 ws, int t, u32 eb, u32 (&A)[4][4], u32 emp_bar, int emp_pred) {
  const uint4 nb = lds128u(ws + 4096 + t * 16);
  const uint4 l0 = lds128u(ws + t * 16);
  const uint4 l1 = lds128u(ws + 2048 + t * 16);
  asm volatile("wgmma.wait_group.sync.aligned 1;" :: "r"(nb.x), "r"(l0.x), "r"(l1.x) : "memory");
  mbar_arrive_pred(emp_bar, emp_pred);
  const u32 lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
  const u32 nw[4] = {nb.x, nb.y, nb.z, nb.w};
  asm("" : "+r"(eb));
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const u32 w = nw[j];
    const u32 hlo = ((w & 0x07070707u) + eb) | ((w << 4) & 0x80808080u);
    const u32 hhi = (((w >> 4) & 0x07070707u) + eb) | (w & 0x80808080u);
    A[j][0] = __byte_perm(lw[2 * j], hlo, 0x5140u);
    A[j][1] = __byte_perm(lw[2 * j], hlo, 0x7362u);
    A[j][2] = __byte_perm(lw[2 * j + 1], hhi, 0x5140u);
    A[j][3] = __byte_perm(lw[2 * j + 1], hhi, 0x7362u);
  }
}

template <int BT, int ST, int S, int EPI = 0, int HC = 0, int ROT = 0>
__global__ void __cluster_dims__(1, S, 1) __launch_bounds__(320, 1)
wgc_gemm(const unsigned char* __restrict__ wpk, const int* __restrict__ ebase, const __grid_constant__ TmapT tmX,
         u16* __restrict__ out, int m, int N, int K, const u16* __restrict__ xg, const int* __restrict__ pe_blk,
         const float* __restrict__ pre_w, float* __restrict__ pre_stats,
         const float* __restrict__ residual, const float* __restrict__ alpha, const float* __restrict__ beta) {
  if constexpr (EPI == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int WKB = 6144;
  constexpr int XKB = BT * 128;
  constexpr int XOFF = (WKB + 1023) / 1024 * 1024;  // x tile must stay 1024-aligned for the swizzle
  constexpr int STG = (XOFF + XKB + 1023) / 1024 * 1024;
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  constexpr int MAXF = (NF + S - 1) / S;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   // stays a shared pointer
  __shared__ __align__(8) u64 full[ST], empty[ST], rbar;
  constexpr int ESC_MAX = 128;
  constexpr int EBLK = 36 * 4 + ESC_MAX * 8 + 112;  // = WGC_EBLK: row-pair ranges, pad, entries, pad to 128 B
  __shared__ __align__(128) int eblk[EBLK / 4];
  __shared__ __align__(8) u64 hbar;
  int* erng = eblk;
  int2* esm = (int2*)(eblk + 36);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, split = blockIdx.y;
  const int nkb = K >> 6;
  const int rot = (ROT == 1) ? ((tile * 7) % nkb) : ((ROT == 2) ? (((tile & 7) * 8) % nkb) : 0);
  const int kb0 = split * nkb / S, kb1 = (split + 1) * nkb / S;
  const int kk0 = kb0 + rot < nkb ? kb0 + rot : kb0 + rot - nkb;
  const int nst = kb1 - kb0;
  const int f0 = split * NF / S, f1 = (split + 1) * NF / S;
  const u32 sbase = smem_u32(smem);
  const u32 rbase = sbase + ST * STG;
  constexpr int RECVB = S > 1 ? S * MAXF * 128 * 16 : 0;
  constexpr int MAXT = 8 * MAXF;
  u32* XC = (u32*)(smem + ST * STG + RECVB);
  float* DL = (float*)(XC + 128 * MAXT);
  float d[NACC];
  if (warp == 8) {
    const unsigned char* wsrc = wpk + (size_t)tile * nkb * WKB;
    auto issue = [&](int i) {
      const int s = i % ST;
      const u32 fb = smem_u32(&full[s]);
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, WKB + XKB);
      int kk = kb0 + i + rot;
      if constexpr (ROT != 0) { if (kk >= nkb) kk -= nkb; }
      tma_bulk_g2s(base, wsrc + (size_t)kk * WKB, WKB, fb);
      tma2d(base + XOFF, &tmX, kk * 64, 0, fb);
    };
    constexpr int P0 = (EPI == 2 && S == 8) ? (ST < 8 ? ST : 8) : (ST < 4 ? ST : 4);
    if constexpr (EPI == 1 || EPI == 2) {
      if (lane == 0) {
        for (int s = 0; s < ST; s++) mbar_init(smem_u32(&full[s]), 1);
        for (int s = 0; s < ST; s++) mbar_init(smem_u32(&empty[s]), 1);
        mbar_init(smem_u32(&rbar), 1);
        mbar_init_fence();
        if (S > 1) mbar_expect_tx(smem_u32(&rbar), (S - 1) * (f1 - f0) * 128 * 16);
        for (int i = 0; i < P0 && i < nst; i++) {
          int kk = kb0 + i + rot;
          if constexpr (ROT != 0) { if (kk >= nkb) kk -= nkb; }
          mbar_expect_tx(smem_u32(&full[i]), WKB + XKB);
          tma_bulk_g2s(sbase + i * STG, wsrc + (size_t)kk * WKB, WKB, smem_u32(&full[i]));
        }
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      }
      __syncwarp();
      asm volatile("bar.arrive 2, 320;" ::: "memory");
      if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      if (lane == 0) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int i = 0; i < P0 && i < nst; i++) {
          int kk = kb0 + i + rot;
          if constexpr (ROT != 0) { if (kk >= nkb) kk -= nkb; }
          tma2d(sbase + i * STG + XOFF, &tmX, kk * 64, 0, smem_u32(&full[i]));
        }
        for (int i = P0; i < nst; i++) {
          if (i >= ST) mbar_wait(smem_u32(&empty[i % ST]), ((i / ST) & 1) ^ 1);
          issue(i);
        }
      }
    } else {
      if (lane == 0) {
        for (int s = 0; s < P0; s++) mbar_init(smem_u32(&full[s]), 1);
        mbar_init_fence();
        mbar_expect_tx(smem_u32(&full[0]), WKB + XKB);
        tma_bulk_g2s(sbase, wsrc + (size_t)kk0 * WKB, WKB, smem_u32(&full[0]));
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
        tma2d(sbase + XOFF, &tmX, kk0 * 64, 0, smem_u32(&full[0]));
        for (int i = 1; i < P0 && i < nst; i++) issue(i);
        for (int s = P0; s < ST; s++) mbar_init(smem_u32(&full[s]), 1);
        for (int s = 0; s < ST; s++) mbar_init(smem_u32(&empty[s]), 1);
        mbar_init(smem_u32(&rbar), 1);
        mbar_init_fence();
        if (S > 1) mbar_expect_tx(smem_u32(&rbar), (S - 1) * (f1 - f0) * 128 * 16);
      }
      __syncwarp();
      asm volatile("bar.arrive 2, 320;" ::: "memory");
      constexpr int IFILL = (BT <= 16) ? (ST < 10 ? ST : 10) : (S == 3 ? (ST < 6 ? ST : 6) : P0);
      if (lane == 0) {
        for (int i = P0; i < IFILL && i < nst; i++) issue(i);
      }
      if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      if (lane == 0) {
        for (int i = IFILL; i < nst; i++) {
          if (i >= ST) mbar_wait(smem_u32(&empty[i % ST]), ((i / ST) & 1) ^ 1);
          issue(i);
        }
      }
    }
    __syncwarp();
    if constexpr (EPI != 0 || S == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else if (warp == 9) {
    // Escape helper: load this tile's escape list, then cp.async the x words needed for the corrections of the
    // tokens this CTA stores (x[tok][k] for every escape (row, k) of the tile) into XC, off the main loop.
    if (lane == 0) {                           // the tile's escape block, before the start barrier
      mbar_init(smem_u32(&hbar), 1);
      mbar_init_fence();
      mbar_expect_tx(smem_u32(&hbar), EBLK);
      tma_bulk_g2s(smem_u32(eblk), pe_blk + (size_t)tile * (EBLK / 4), EBLK, smem_u32(&hbar));
    }
    asm volatile("bar.sync 2, 320;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    mbar_wait(smem_u32(&hbar), 0);
    const int ne = erng[32];                   // host: ne <= WGC_ESC_MAX
    if constexpr (!HC) {
      for (int p = lane; p < 3 * MAXT; p += 32) XC[ne * MAXT + p] = 0u;
    }
    if constexpr (EPI == 1 || EPI == 2) asm volatile("griddepcontrol.wait;" : "+l"(xg) :: "memory");
    const int t0 = 8 * f0, nt = max(0, min(8 * f1, m) - t0);
    for (int p = lane; p < ne * nt; p += 32) {
      const int e = p / nt, tk = p - e * nt;
      const int kk = esm[e].x >> 2;
      cp_async4(smem_u32(XC + e * MAXT + tk), xg + (size_t)(t0 + tk) * K + (kk & ~1));
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    if constexpr (HC) {
      const int rp = lane;
      const int er0 = erng[rp], er1 = erng[rp + 1];
      const float vp = __uint_as_float((u32)ebase[tile] << 24);
      float a0[MAXT], a1[MAXT];
#pragma unroll
      for (int tk = 0; tk < MAXT; tk++) { a0[tk] = 0.f; a1[tk] = 0.f; }
      for (int e = er0; e < er1; e++) {
        const int2 E = esm[e];
        const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
        const float dv = __uint_as_float((u32)E.y << 16) - vp;
        const float d0 = hi ? 0.f : dv, d1 = hi ? dv : 0.f;
        const u32 sh = (kk & 1) ? 0u : 16u;
#pragma unroll
        for (int q = 0; q < MAXT; q += 4) {
          const uint4 w4 = *(const uint4*)(XC + e * MAXT + q);
          const u32 wv[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float xv = q + i < nt ? __uint_as_float((wv[i] << sh) & 0xFFFF0000u) : 0.f;
            a0[q + i] += xv * d0;
            a1[q + i] += xv * d1;
          }
        }
      }
      const int tb = 32 * (rp >> 3) + 4 * (rp & 7);
#pragma unroll
      for (int tk = 0; tk < MAXT; tk += 2)
        *(float4*)(DL + ((tk >> 3) * 128 + tb + ((tk & 7) >> 1)) * 4) = make_float4(a0[tk], a0[tk + 1], a1[tk], a1[tk + 1]);
    }
    asm volatile("bar.arrive 4, 160;" ::: "memory");
    if constexpr (EPI == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else {
    asm volatile("bar.sync 2, 320;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x & 127;
    const int wgi = __shfl_sync(0xffffffffu, threadIdx.x >> 7, 0);
    const u32 eb2v = (u32)ebase[tile];
    const int rpi = (t >> 5) * 8 + ((t & 31) >> 2);
    const u32 eb2 = eb2v;
    const u32 eb = eb2 * 0x01010101u;
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
#define WGC_STEP(AB, II, PREV)                                                                \
    {                                                                                           \
      const int s_ = (II) % ST;                                                                 \
      mbar_wait(smem_u32(&full[s_]), ((II) / ST) & 1);                                          \
      const u32 base_ = sbase + s_ * STG;                                                       \
      decode_kb(base_, t, eb, AB, smem_u32(&empty[((PREV) + ST) % ST]), (PREV) >= 0 && t == 0); \
      const u32 xb_ = base_ + XOFF;                                                             \
      const u64 db_ = sw128_desc(xb_);                                                          \
      wgmma_rs4<BT>(d, AB, db_, db_ + 2, db_ + 4, db_ + 6);                                     \
    }
    int i = wgi;
#pragma unroll 1
    for (; i + 2 < nst; i += 4) {
      WGC_STEP(A0, i, i - 2)
      WGC_STEP(A1, i + 2, i)
    }
    if (i < nst) { WGC_STEP(A0, i, i - 2) i += 2; }
    wgmma_wait<0>();
    if constexpr (EPI != 0 || S == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int rr = (t >> 5) * 16 + ((t & 31) >> 2);
    const int row = tile * 64 + rr;
    float w0 = 1.f, w1 = 1.f, a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
    if (wgi == 0) {
      if constexpr (EPI == 2 || EPI == 3) {
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(w0) : "l"(pre_w + row));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(w1) : "l"(pre_w + row + 8));
      }
      if constexpr (EPI == 1 || EPI == 2) {
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(a0) : "l"(alpha + row));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(a1) : "l"(alpha + row + 8));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(b0) : "l"(beta + row));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(b1) : "l"(beta + row + 8));
      }
    }
#pragma unroll
    for (int q = 0; q < NACC; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    named_bar(3, 256);                        // both consumer groups are done with the stage buffers
    if constexpr (S == 2 && (NF % 2 == 0)) {
      constexpr int F1 = NF / 2;
      if (wgi == 1) {
#pragma unroll
        for (int j = 0; j < F1; j++) {
          *(float4*)(smem + (j * 128 + t) * 16) = make_float4(
              selp_f32(split, d[4 * (F1 + j)], d[4 * j]),
              selp_f32(split, d[4 * (F1 + j) + 1], d[4 * j + 1]),
              selp_f32(split, d[4 * (F1 + j) + 2], d[4 * j + 2]),
              selp_f32(split, d[4 * (F1 + j) + 3], d[4 * j + 3]));
        }
      } else {
#pragma unroll
        for (int j = 0; j < F1; j++) {
          *(float4*)(smem + ((F1 + j) * 128 + t) * 16) = make_float4(
              selp_f32(split, d[4 * j], d[4 * (F1 + j)]),
              selp_f32(split, d[4 * j + 1], d[4 * (F1 + j) + 1]),
              selp_f32(split, d[4 * j + 2], d[4 * (F1 + j) + 2]),
              selp_f32(split, d[4 * j + 3], d[4 * (F1 + j) + 3]));
        }
      }
      named_bar(3, 256);
      if (wgi == 1) {
        float4 p_send[F1];
#pragma unroll
        for (int j = 0; j < F1; j++) {
          const float4 v = *(const float4*)(smem + ((F1 + j) * 128 + t) * 16);
          p_send[j] = make_float4(
              selp_f32(split, d[4 * j], d[4 * (F1 + j)]) + v.x,
              selp_f32(split, d[4 * j + 1], d[4 * (F1 + j) + 1]) + v.y,
              selp_f32(split, d[4 * j + 2], d[4 * (F1 + j) + 2]) + v.z,
              selp_f32(split, d[4 * j + 3], d[4 * (F1 + j) + 3]) + v.w);
        }
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        const int peer = split ^ 1;
#pragma unroll
        for (int j = 0; j < F1; j++) {
          st_async_f4(rbase + ((split * MAXF + j) * 128 + t) * 16, smem_u32(&rbar), peer, p_send[j]);
        }
        cluster_sync_all();
      }
    } else {
      if (wgi == 1) {
#pragma unroll
        for (int f = 0; f < NF; f++) *(float4*)(smem + (f * 128 + t) * 16) = make_float4(d[4 * f], d[4 * f + 1], d[4 * f + 2], d[4 * f + 3]);
      }
      named_bar(3, 256);
      if (wgi == 1 && S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
    }
    if (wgi == 0) {
    constexpr int SR = 64 + 8;
    float4 av[MAXF];
    if constexpr (S == 2 && (NF % 2 == 0)) {
      constexpr int F1 = NF / 2;
#pragma unroll
      for (int j = 0; j < F1; j++) {
        const float4 v = *(const float4*)(smem + (j * 128 + t) * 16);
        av[j] = make_float4(
            selp_f32(split, d[4 * (F1 + j)], d[4 * j]) + v.x,
            selp_f32(split, d[4 * (F1 + j) + 1], d[4 * j + 1]) + v.y,
            selp_f32(split, d[4 * (F1 + j) + 2], d[4 * j + 2]) + v.z,
            selp_f32(split, d[4 * (F1 + j) + 3], d[4 * j + 3]) + v.w);
      }
      asm volatile("bar.sync 4, 160;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      mbar_wait(smem_u32(&rbar), 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#pragma unroll
      for (int j = 0; j < F1; j++) {
        const float4 rv = *(const float4*)(smem + ST * STG + (((split ^ 1) * MAXF + j) * 128 + t) * 16);
        av[j].x += rv.x; av[j].y += rv.y; av[j].z += rv.z; av[j].w += rv.w;
      }
      named_bar(1, 128);
    } else {
#pragma unroll
    for (int f = 0; f < NF; f++) {
      const float4 v = *(const float4*)(smem + (f * 128 + t) * 16);
      d[4 * f] += v.x; d[4 * f + 1] += v.y; d[4 * f + 2] += v.z; d[4 * f + 3] += v.w;
    }
    named_bar(1, 128);
    if (S > 1) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
      for (int f = 0; f < NF; f++) {
        int o = 0;
#pragma unroll
        for (int j = 1; j < S; j++) o += (f >= j * NF / S);
        if (o != split)
          st_async_f4(rbase + ((split * MAXF + f - o * NF / S) * 128 + t) * 16, smem_u32(&rbar), o,
                      make_float4(d[4 * f], d[4 * f + 1], d[4 * f + 2], d[4 * f + 3]));
      }
      mbar_wait(smem_u32(&rbar), 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
    named_bar(1, 128);
    asm volatile("bar.sync 4, 160;" ::: "memory");     // escape list + x words are in smem
#pragma unroll
    for (int j = 0; j < MAXF; j++) {
      if constexpr (S == 1 || NF == 1) {
        av[j] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
      } else if constexpr (S == 2) {
        constexpr int F1 = NF / 2;
        const int idx1 = (F1 + j < NF) ? (F1 + j) : 0;
        av[j] = make_float4(selp_f32(split, d[4 * idx1], d[4 * j]),
                            selp_f32(split, d[4 * idx1 + 1], d[4 * j + 1]),
                            selp_f32(split, d[4 * idx1 + 2], d[4 * j + 2]),
                            selp_f32(split, d[4 * idx1 + 3], d[4 * j + 3]));
      } else if constexpr (S == 3) {
        constexpr int F1 = NF / 3, F2 = (2 * NF) / 3;
        const int idx1 = (F1 + j < NF) ? (F1 + j) : 0;
        const int idx2 = (F2 + j < NF) ? (F2 + j) : 0;
        const float4 a0 = make_float4(selp_f32(split == 1, d[4 * idx1], d[4 * j]),
                                      selp_f32(split == 1, d[4 * idx1 + 1], d[4 * j + 1]),
                                      selp_f32(split == 1, d[4 * idx1 + 2], d[4 * j + 2]),
                                      selp_f32(split == 1, d[4 * idx1 + 3], d[4 * j + 3]));
        av[j] = make_float4(selp_f32(split == 2, d[4 * idx2], a0.x),
                            selp_f32(split == 2, d[4 * idx2 + 1], a0.y),
                            selp_f32(split == 2, d[4 * idx2 + 2], a0.z),
                            selp_f32(split == 2, d[4 * idx2 + 3], a0.w));
      } else {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int f = 0; f < NF; f++) {
          const int q = f == f0 + j;
          a.x = selp_f32(q, d[4 * f], a.x); a.y = selp_f32(q, d[4 * f + 1], a.y);
          a.z = selp_f32(q, d[4 * f + 2], a.z); a.w = selp_f32(q, d[4 * f + 3], a.w);
        }
        av[j] = a;
      }
    }
    float4 rv[S > 1 ? S - 1 : 1][MAXF];
#pragma unroll
    for (int p = 1; p < S; p++)
#pragma unroll
      for (int j = 0; j < MAXF; j++)
        rv[p - 1][j] = *(const float4*)(smem + ST * STG + ((((split + p) % S) * MAXF + j) * 128 + t) * 16);
#pragma unroll
    for (int p = 0; p + 1 < S; p++)
#pragma unroll
      for (int j = 0; j < MAXF; j++) { av[j].x += rv[p][j].x; av[j].y += rv[p][j].y; av[j].z += rv[p][j].z; av[j].w += rv[p][j].w; }
    }
    if constexpr (HC) {
#pragma unroll
      for (int j = 0; j < MAXF; j++) {
        const float4 c = *(const float4*)(DL + (j * 128 + t) * 4);
        av[j].x += c.x; av[j].y += c.y; av[j].z += c.z; av[j].w += c.w;
      }
    } else {
      const int er0 = erng[rpi], er1 = erng[rpi + 1];
      const float vp = __uint_as_float(eb2v << 24);
      constexpr int EU = 4;
      for (int eb = er0; eb < er1; eb += EU) {
        int2 E[EU];
#pragma unroll
        for (int i = 0; i < EU; i++) E[i] = (eb + i < er1) ? esm[eb + i] : make_int2(0, 0);
        uint2 xw[EU][MAXF];
#pragma unroll
        for (int i = 0; i < EU; i++)
#pragma unroll
          for (int j = 0; j < MAXF; j++) xw[i][j] = *(const uint2*)(XC + (eb + i) * MAXT + 8 * j + 2 * (t & 3));
#pragma unroll
        for (int i = 0; i < EU; i++) {
          const int kk = E[i].x >> 2, hi = (E[i].x >> 1) & 1;
          const float dv = (eb + i < er1) ? __uint_as_float((u32)E[i].y << 16) - vp : 0.f;
          const u32 sh = (kk & 1) ? 0u : 16u;
#pragma unroll
          for (int j = 0; j < MAXF; j++) {
            const float x0 = __uint_as_float((xw[i][j].x << sh) & 0xFFFF0000u) * dv;
            const float x1 = __uint_as_float((xw[i][j].y << sh) & 0xFFFF0000u) * dv;
            if (hi) { av[j].z += x0; av[j].w += x1; } else { av[j].x += x0; av[j].y += x1; }
          }
        }
      }
    }
    // EPI 3 preserves the pooler's norm fold: exact FP32 sums of p^2 per 64 columns,
    // plus BF16(p * pre_w). The MoE applies the reciprocal RMS after its first GEMM.
    float* ps = (float*)(smem + 8 * MAXF * SR * 2);
    if constexpr (EPI == 3) {
#pragma unroll
      for (int j = 0; j < MAXF; j++) {
        float s0 = av[j].x * av[j].x + av[j].z * av[j].z;
        float s1 = av[j].y * av[j].y + av[j].w * av[j].w;
#pragma unroll
        for (int sh = 4; sh <= 16; sh *= 2) {
          s0 += __shfl_xor_sync(0xffffffffu, s0, sh);
          s1 += __shfl_xor_sync(0xffffffffu, s1, sh);
        }
        if ((t & 31) < 4) {
          const int at = j * 32 + (t >> 5) * 8 + 2 * (t & 3);
          ps[at] = s0; ps[at + 1] = s1;
        }
        av[j].x *= w0; av[j].y *= w0;
        av[j].z *= w1; av[j].w *= w1;
      }
    }
    if constexpr (EPI == 1 || EPI == 2) {
      // FP32 projection output and all four statistics consumed by the residual boundary.
      // A 68-float row pitch makes the register-fragment transpose conflict-free.
      constexpr int FSR = 68;
      float* fo = (float*)smem;
      float4* sums = (float4*)(smem + 8 * MAXF * FSR * 4);
#pragma unroll
      for (int j = 0; j < MAXF; j++) {
        const int tok = 8 * (f0 + j) + 2 * (t & 3);
        float4 svj = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok < m) {
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(svj.x) : "l"(residual + (size_t)tok * 8192 + row));
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(svj.z) : "l"(residual + (size_t)tok * 8192 + row + 8));
        }
        if (tok + 1 < m) {
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(svj.y) : "l"(residual + (size_t)(tok + 1) * 8192 + row));
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(svj.w) : "l"(residual + (size_t)(tok + 1) * 8192 + row + 8));
        }
        const float v0 = av[j].x * w0, v1 = av[j].y * w0;
        const float v2 = av[j].z * w1, v3 = av[j].w * w1;
        const int at = (8 * j + 2 * (t & 3)) * FSR + rr;
        fo[at] = v0; fo[at + FSR] = v1;
        fo[at + 8] = v2; fo[at + FSR + 8] = v3;
        float q00 = v0 * v0 + v2 * v2, q01 = v1 * v1 + v3 * v3;
        float q10 = a0 * b0 * svj.x * v0 + a1 * b1 * svj.z * v2;
        float q11 = a0 * b0 * svj.y * v1 + a1 * b1 * svj.w * v3;
        float q20 = EPI == 1 ? a0 * a0 * svj.x * svj.x + a1 * a1 * svj.z * svj.z : 0.f;
        float q21 = EPI == 1 ? a0 * a0 * svj.y * svj.y + a1 * a1 * svj.w * svj.w : 0.f;
        float q30 = b0 * b0 * v0 * v0 + b1 * b1 * v2 * v2;
        float q31 = b0 * b0 * v1 * v1 + b1 * b1 * v3 * v3;
#pragma unroll
        for (int sh = 4; sh <= 16; sh *= 2) {
          q00 += __shfl_xor_sync(0xffffffffu, q00, sh); q01 += __shfl_xor_sync(0xffffffffu, q01, sh);
          q10 += __shfl_xor_sync(0xffffffffu, q10, sh); q11 += __shfl_xor_sync(0xffffffffu, q11, sh);
          if constexpr (EPI == 1) {
            q20 += __shfl_xor_sync(0xffffffffu, q20, sh); q21 += __shfl_xor_sync(0xffffffffu, q21, sh);
          }
          q30 += __shfl_xor_sync(0xffffffffu, q30, sh); q31 += __shfl_xor_sync(0xffffffffu, q31, sh);
        }
        if ((t & 31) < 4) {
          const int si = j * 32 + (t >> 5) * 8 + 2 * (t & 3);
          sums[si] = make_float4(q00, q10, q20, q30);
          sums[si + 1] = make_float4(q01, q11, q21, q31);
        }
      }
      named_bar(1, 128);
      const int ntok = 8 * (f1 - f0);
      for (int v = t; v < ntok * 16; v += 128) {
        const int tl = v >> 4, col = (v & 15) * 4, tok = 8 * f0 + tl;
        if (tok < m) *(float4*)((float*)out + (size_t)tok * N + tile * 64 + col) = *(const float4*)(fo + tl * FSR + col);
      }
      for (int v = t; v < ntok; v += 128) {
        const int tok = 8 * f0 + v;
        const int si = (v >> 3) * 32 + (v & 7);
        const float4 q0 = sums[si], q1 = sums[si + 8], q2 = sums[si + 16], q3 = sums[si + 24];
        if (tok < m) *(float4*)(pre_stats + ((size_t)tile * m + tok) * 4) =
          make_float4((q0.x + q1.x) + (q2.x + q3.x), (q0.y + q1.y) + (q2.y + q3.y),
                      (q0.z + q1.z) + (q2.z + q3.z), (q0.w + q1.w) + (q2.w + q3.w));
      }
      if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      return;
    }
    u32 pk[MAXF][2];
#pragma unroll
    for (int j = 0; j < MAXF; j++) {
      pk[j][0] = pack_bf16x2(av[j].x, av[j].y);
      pk[j][1] = pack_bf16x2(av[j].z, av[j].w);
    }
    {
      const int l = t & 31, mi = l >> 3, r8 = l & 7;
      const int wrow = (t >> 5) * 16 + (mi & 1) * 8;
      const int nown = f1 - f0;
#pragma unroll
      for (int j = 0; j < MAXF; j += 2) {
        if (j + 1 < nown) {
          stsm_x4_t(sbase + ((8 * (j + (mi >> 1)) + r8) * SR + wrow) * 2, pk[j][0], pk[j][1], pk[j + 1][0], pk[j + 1][1]);
        } else if (j < nown) {
          stsm_x2_t(sbase + ((8 * j + r8) * SR + wrow) * 2, pk[j][0], pk[j][1]);
        }
      }
    }
    named_bar(1, 128);
    constexpr int NWV = (MAXF + 1) / 2;
    const int tl0 = t >> 3, c = t & 7;
    const u32 st_addr = sbase + (tl0 * SR + c * 8) * 2;
    const int ntok = min(8 * f1, m) - 8 * f0;
    if (ntok > 0) {
      const u32 stride16 = (u32)N * 16u;
      u16* out_base = out + (u64)(u32)(8 * f0 + tl0) * (u32)N + tile * 64 + c * 8;
      uint4 sv[NWV];
#pragma unroll
      for (int u = 0; u < NWV; u++) sv[u] = lds128u(st_addr + u * (16 * SR * 2));
#pragma unroll
      for (int u = 0; u < NWV; u++) {
        stg128_pred(out_base + (u64)(u * stride16), sv[u], u * 16 + tl0 < ntok);
      }
    }
    const int ntok_ps = 8 * (f1 - f0);
    if constexpr (EPI == 3) {
      for (int v = t; v < ntok_ps; v += 128) {
        const int tok = 8 * f0 + v;
        const int at = (v >> 3) * 32 + (v & 7);
        if (tok < m) pre_stats[(size_t)tile * m + tok] = (ps[at] + ps[at + 8]) + (ps[at + 16] + ps[at + 24]);
      }
    }
    if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
}

DEV u32 selp_u32(int p, u32 a, u32 b) {
  u32 r;
  asm("{\n .reg .pred q;\n setp.ne.s32 q, %3, 0;\n selp.b32 %0, %1, %2, q;\n}" : "=r"(r) : "r"(a), "r"(b), "r"(p));
  return r;
}
DEV uint2 lds_u64(u32 addr) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr)); return v; }
DEV void st_async_u2_wg(u32 addr, u32 bar, u32 rank, u32 x, u32 y) {
  u32 ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(rank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
               :: "r"(ra), "r"(x), "r"(y), "r"(rb) : "memory");
}
DEV u32 add_bf16x2_wg(u32 a, u32 b) {
  u32 r;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
DEV void tma2d_s2g(const void* tmap, int c0, int c1, u32 src) {
  asm volatile(
    "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n\t"
    "cp.async.bulk.commit_group;"
    :: "l"((u64)tmap), "r"(c0), "r"(c1), "r"(src) : "memory");
}
DEV void step_ring(int& s, int& par, int st) {
  s++;
  if (s == st) {
    s = 0;
    par ^= 1;
  }
}

template <int BT, int KB, int ST, int S, int EPI = 0, int PDL = 0>
__global__ void __cluster_dims__(1, S, 1) __launch_bounds__(160, 1)
wg_gemm(const unsigned char* __restrict__ wpk, const __grid_constant__ TmapT tmX,
        const __grid_constant__ TmapT tmOut, u16* __restrict__ out,
        int m, int N, int K) {
  if constexpr (S == 3) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int WKB = 64 * 128;
  constexpr int XKB = BT * 128;
  constexpr int STG = KB * (WKB + XKB);
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  constexpr int MAXF = (((NF + S - 1) / S + 1) & ~1);
  constexpr int RECVB = S > 1 ? (S - 1) * MAXF * 128 * 8 : 0;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, split = blockIdx.y;
  const int nkb = K >> 6;
  const int kb0 = split * nkb / S, kb1 = (split + 1) * nkb / S;
  const int nst = (kb1 - kb0) / KB;
  const int f0 = split * MAXF, f1 = min(NF, (split + 1) * MAXF);
  const int nown = max(0, f1 - f0);
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 rbase = sbase + ST * STG;
  const u32 full_b = rbase + RECVB;
  const u32 empty_b = full_b + ST * 8;
  const u32 rbar_b = empty_b + ST * 8;

  if (warp == 4) {
    const unsigned char* wsrc = wpk + ((size_t)tile * nkb + kb0) * WKB;
    auto issue = [&](int i, int s) {
      const u32 fb = full_b + s * 8;
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, STG);
      tma_bulk_g2s(base, wsrc + (size_t)i * KB * WKB, KB * WKB, fb);
#pragma unroll
      for (int q = 0; q < KB; q++) tma2d(base + KB * WKB + q * XKB, &tmX, (kb0 + i * KB + q) * 64, 0, fb);
    };
    constexpr int P0 = (S == 1) ? (ST < 4 ? ST : 4) : (ST < 2 ? ST : 2);
    if constexpr (PDL != 0) {
      if (lane == 0) {
        for (int s = 0; s < ST; s++) mbar_init(full_b + s * 8, 1);
        for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, 1);
        if (S > 1) mbar_init(rbar_b, 1);
        mbar_init_fence();
        for (int i = 0; i < P0 && i < nst; i++) {
          mbar_expect_tx(full_b + i * 8, STG);
          tma_bulk_g2s(sbase + i * STG, wsrc + (size_t)i * KB * WKB, KB * WKB, full_b + i * 8);
        }
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmOut) : "memory");
      }
      __syncwarp();
      asm volatile("bar.arrive 2, 160;" ::: "memory");
      if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      if (lane == 0) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int i = 0; i < P0 && i < nst; i++)
#pragma unroll
          for (int q = 0; q < KB; q++)
            tma2d(sbase + i * STG + KB * WKB + q * XKB, &tmX, (kb0 + i * KB + q) * 64, 0, full_b + i * 8);
        if constexpr (S != 2 && (ST & (ST - 1)) != 0) {
          int s = P0 % ST, par = P0 >= ST ? 0 : 1;
          for (int i = P0; i < nst; i++) {
            if (i >= ST) mbar_wait(empty_b + s * 8, par);
            issue(i, s);
            step_ring(s, par, ST);
          }
        } else {
          for (int i = P0; i < nst; i++) {
            if (i >= ST) mbar_wait(empty_b + (i % ST) * 8, ((i / ST) & 1) ^ 1);
            issue(i, i % ST);
          }
        }
      }
    } else {
      if (lane == 0) {
        for (int s = 0; s < P0; s++) mbar_init(full_b + s * 8, 1);
        mbar_init_fence();
        mbar_expect_tx(full_b, STG);
        tma_bulk_g2s(sbase, wsrc, KB * WKB, full_b);
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmOut) : "memory");
#pragma unroll
        for (int q = 0; q < KB; q++) tma2d(sbase + KB * WKB + q * XKB, &tmX, (kb0 + q) * 64, 0, full_b);
        for (int i = 1; i < P0 && i < nst; i++) issue(i, i);
        for (int s = P0; s < ST; s++) mbar_init(full_b + s * 8, 1);
        for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, 1);
        if (S > 1) mbar_init(rbar_b, 1);
        mbar_init_fence();
      }
      __syncwarp();
      asm volatile("bar.arrive 2, 160;" ::: "memory");
      if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      if (lane == 0) {
        if constexpr (S != 2 && (ST & (ST - 1)) != 0) {
          int s = P0 % ST, par = P0 >= ST ? 0 : 1;
          for (int i = P0; i < nst; i++) {
            if (i >= ST) mbar_wait(empty_b + s * 8, par);
            issue(i, s);
            step_ring(s, par, ST);
          }
        } else {
          for (int i = P0; i < nst; i++) {
            if (i >= ST) mbar_wait(empty_b + (i % ST) * 8, ((i / ST) & 1) ^ 1);
            issue(i, i % ST);
          }
        }
      }
    }
    __syncwarp();
    if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 160;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    const int t = threadIdx.x;
    if constexpr (S != 2 && (ST & (ST - 1)) != 0) {
      int s = 0, par = 0, prev_s = ST - 1;
#pragma unroll 1
      for (int i = 0; i < nst; i++) {
        mbar_wait(full_b + s * 8, par);
        const u32 base = sbase + s * STG;
        wgmma_fence();
        const u64 da = sw128_desc(base), db = sw128_desc(base + KB * WKB);
#pragma unroll
        for (int q = 0; q < KB; q++)
#pragma unroll
          for (int j = 0; j < 4; j++)
            wgmma_ss<BT>(d, da + q * (WKB / 16) + j * 2, db + q * (XKB / 16) + j * 2);
        wgmma_commit();
        wgmma_wait<1>();
        mbar_arrive_pred(empty_b + prev_s * 8, i > 0 && t == 0);
        prev_s = s;
        step_ring(s, par, ST);
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < nst; i++) {
        const int s = i % ST;
        mbar_wait(full_b + s * 8, (i / ST) & 1);
        const u32 base = sbase + s * STG;
        wgmma_fence();
        const u64 da = sw128_desc(base), db = sw128_desc(base + KB * WKB);
#pragma unroll
        for (int q = 0; q < KB; q++)
#pragma unroll
          for (int j = 0; j < 4; j++)
            wgmma_ss<BT>(d, da + q * (WKB / 16) + j * 2, db + q * (XKB / 16) + j * 2);
        wgmma_commit();
        wgmma_wait<1>();
        mbar_arrive_pred(empty_b + ((i + ST - 1) % ST) * 8, i > 0 && t == 0);
      }
    }
    wgmma_wait<0>();
    if constexpr (S != 3) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");

    if constexpr (S > 1) {
      u32 pk_all[NF][2];
#pragma unroll
      for (int f = 0; f < NF; f++) {
        pk_all[f][0] = pack_bf16x2(d[4 * f], d[4 * f + 1]);
        pk_all[f][1] = pack_bf16x2(d[4 * f + 2], d[4 * f + 3]);
      }
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (t == 0 && nown > 0) mbar_expect_tx(rbar_b, (S - 1) * nown * 128 * 8);
#pragma unroll
      for (int f = 0; f < NF; f++) {
        const int o = f / MAXF;
        if (o != split) {
          const int peer_slot = split < o ? split : split - 1;
          const u32 slot = rbase + ((peer_slot * MAXF + (f % MAXF)) * 128 + t) * 8;
          st_async_u2_wg(slot, rbar_b, o, pk_all[f][0], pk_all[f][1]);
        }
      }
      if (nown > 0) mbar_wait(rbar_b, 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      {
        const int l = t & 31, mi = l >> 3, j = l & 7;
        const int wrow = ((t >> 5) * 16 + (mi & 1) * 8) ^ (j << 3);
        u32 pk[MAXF][2];
#pragma unroll
        for (int jj = 0; jj < MAXF; jj++) {
          u32 p0 = pk_all[jj][0], p1 = pk_all[jj][1];
          if constexpr (S >= 2) {
            if (MAXF + jj < NF) {
              p0 = selp_u32(split == 1, pk_all[MAXF + jj][0], p0);
              p1 = selp_u32(split == 1, pk_all[MAXF + jj][1], p1);
            }
          }
          if constexpr (S >= 3) {
            if (2 * MAXF + jj < NF) {
              p0 = selp_u32(split == 2, pk_all[2 * MAXF + jj][0], p0);
              p1 = selp_u32(split == 2, pk_all[2 * MAXF + jj][1], p1);
            }
          }
#pragma unroll
          for (int p = 0; p < S - 1; p++) {
            const uint2 rv = lds_u64(rbase + ((p * MAXF + jj) * 128 + t) * 8);
            p0 = add_bf16x2_wg(p0, rv.x);
            p1 = add_bf16x2_wg(p1, rv.y);
          }
          pk[jj][0] = p0;
          pk[jj][1] = p1;
        }
#pragma unroll
        for (int jj = 0; jj < MAXF; jj += 2) {
          stsm_x4_t(sbase + ((8 * (jj + (mi >> 1)) + j) * 64 + wrow) * 2,
                    pk[jj][0], pk[jj][1], pk[jj + 1][0], pk[jj + 1][1]);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar(1, 128);
      if (t == 0 && nown > 0) {
        tma2d_s2g(&tmOut, tile * 64, 8 * f0, sbase);
      }
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {
      {
        const int l = t & 31, mi = l >> 3, j = l & 7;
        const int wrow = ((t >> 5) * 16 + (mi & 1) * 8) ^ (j << 3);
#pragma unroll
        for (int f = 0; f < NF; f += 2) {
          const u32 p00 = pack_bf16x2(d[4 * f], d[4 * f + 1]);
          const u32 p01 = pack_bf16x2(d[4 * f + 2], d[4 * f + 3]);
          if (f + 1 < NF) {
            const u32 p10 = pack_bf16x2(d[4 * f + 4], d[4 * f + 5]);
            const u32 p11 = pack_bf16x2(d[4 * f + 6], d[4 * f + 7]);
            stsm_x4_t(sbase + ((8 * (f + (mi >> 1)) + j) * 64 + wrow) * 2, p00, p01, p10, p11);
          } else {
            stsm_x2_t(sbase + ((8 * f + j) * 64 + wrow) * 2, p00, p01);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar(1, 128);
      if (t == 0) {
        tma2d_s2g(&tmOut, tile * 64, 0, sbase);
      }
    }
  }
}

DEV int atom_add_acqrel(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
DEV int ld_acquire(const int* p) {
  int r;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
  return r;
}
DEV void st_relaxed(int* p, int v) { asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV void red_add_f4(float* p, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

template <int NW, int ST, int STG, int NST>
DEV void wgr_loop(float* d, u32 full_b, u32 empty_b, u32 sbase, u32 xoff, int t) {
  if constexpr (ST >= NST) {
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
      mbar_wait(full_b + i * 8, 0);
      const u32 base = sbase + i * STG;
      const u64 da0 = sw128_desc(base), da1 = sw128_desc(base + 8192), db = sw128_desc(base + xoff);
      wgmma_fence();
#pragma unroll
      for (int j = 0; j < 4; j++) wgmma_ss<NW>(d, da0 + j * 2, db + j * 2);
#pragma unroll
      for (int j = 0; j < 4; j++) wgmma_ss<NW>(d, da1 + j * 2, db + j * 2);
      wgmma_commit();
      wgmma_wait<1>();
    }
  } else {
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
      const int s = i % ST;
      mbar_wait(full_b + s * 8, (i / ST) & 1);
      const u32 base = sbase + s * STG;
      const u64 da0 = sw128_desc(base), da1 = sw128_desc(base + 8192), db = sw128_desc(base + xoff);
      wgmma_fence();
#pragma unroll
      for (int j = 0; j < 4; j++) wgmma_ss<NW>(d, da0 + j * 2, db + j * 2);
#pragma unroll
      for (int j = 0; j < 4; j++) wgmma_ss<NW>(d, da1 + j * 2, db + j * 2);
      wgmma_commit();
      wgmma_wait<1>();
      mbar_arrive_pred(empty_b + ((i + ST - 1) % ST) * 8, i > 0 && t == 0);
    }
  }
  wgmma_wait<0>();
}

template <int BT, int ST, int STG, int NST>
DEV void wgr_loop_plane(float* d, u32 full_b, u32 empty_b, u32 sbase, u32 woff, u32 xoff, int t) {
  if constexpr (ST >= NST && BT >= 64) {
#pragma unroll
    for (int i = 0; i < NST; i++) {
      mbar_wait(full_b + i * 8, 0);
      const u32 base = sbase + i * STG;
      const u64 da = sw128_desc(base + woff), db = sw128_desc(base + xoff);
      wgmma_fence();
#pragma unroll
      for (int j = 0; j < 4; j++)
        wgmma_ss<BT>(d, da + j * 2, db + j * 2);
      wgmma_commit();
      wgmma_wait<1>();
    }
  } else if constexpr (ST >= NST) {
    wgmma_fence();
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
      mbar_wait(full_b + i * 8, 0);
      const u32 base = sbase + i * STG;
      const u64 da = sw128_desc(base + woff), db = sw128_desc(base + xoff);
#pragma unroll
      for (int j = 0; j < 4; j++)
        wgmma_ss<BT>(d, da + j * 2, db + j * 2);
      wgmma_commit();
      wgmma_wait<1>();
    }
  } else {
    int s = 0, par = 0, prev_s = ST - 1;
    wgmma_fence();
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
      mbar_wait(full_b + s * 8, par);
      const u32 base = sbase + s * STG;
      const u64 da = sw128_desc(base + woff), db = sw128_desc(base + xoff);
#pragma unroll
      for (int j = 0; j < 4; j++)
        wgmma_ss<BT>(d, da + j * 2, db + j * 2);
      wgmma_commit();
      wgmma_wait<1>();
      mbar_arrive_pred(empty_b + prev_s * 8, i > 0 && t == 0);
      prev_s = s;
      if (++s == ST) { s = 0; par ^= 1; }
    }
  }
  wgmma_wait<0>();
}

template <int BT, int ST, int NST, bool PLANE_SPLIT>
__global__ void __launch_bounds__(288, 1)
wgr_gemm(const unsigned char* __restrict__ wpk, const __grid_constant__ TmapT tmX, float* __restrict__ out,
         int* __restrict__ cnt, int m, int N, int K) {
  constexpr int WKB = 2 * 64 * 128;
  constexpr int XKB = BT * 128;
  constexpr int STG = WKB + XKB;
  constexpr int NW0 = PLANE_SPLIT ? BT : ((BT / 8 + 1) / 2 * 8);
  constexpr int NW1 = PLANE_SPLIT ? BT : (BT - NW0);
  constexpr int NACC = NW0 / 2;
  constexpr int BIG = 1 << 20;
  constexpr int SR = 64 + 4;
  constexpr bool W8_ZERO = (ST >= NST && BT <= 64);
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 full_b = sbase + ST * STG;
  const u32 empty_b = full_b + ST * 8;
  const u32 zbar_b = empty_b + ST * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, tt = blockIdx.y, split = blockIdx.z, S = gridDim.z;
  const int nkb = K >> 6;
  const int kb0 = split * NST;
  const int tok0 = tt * BT;
  int* const cp = cnt + tile * gridDim.y + tt;
  if (warp == 8) {
    const unsigned char* wsrc = wpk + ((size_t)tile * nkb + kb0) * WKB;
    auto issue = [&](int i, int s) {
      const u32 fb = full_b + s * 8;
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, STG);
      tma_bulk_g2s(base, wsrc + (size_t)i * WKB, WKB, fb);
      tma2d(base + WKB, &tmX, (kb0 + i) * 64, tok0, fb);
    };
    constexpr int P0 = (ST >= NST && BT > 64) ? 4 : (ST < 2 ? ST : 2);
    if (lane == 0) {
      for (int s = 0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      if constexpr (ST < NST) {
        for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, NW1 > 0 ? 2 : 1);
      }
      mbar_init(zbar_b, 1);
      mbar_init_fence();
      for (int i = 0; i < P0 && i < NST; i++) {
        mbar_expect_tx(full_b + i * 8, STG);
        tma_bulk_g2s(sbase + i * STG, wsrc + (size_t)i * WKB, WKB, full_b + i * 8);
      }
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 288;" ::: "memory");
    if (lane == 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < P0 && i < NST; i++)
        tma2d(sbase + i * STG + WKB, &tmX, (kb0 + i) * 64, tok0, full_b + i * 8);
      if constexpr (ST >= NST) {
#pragma unroll
        for (int i = P0; i < NST; i++) issue(i, i);
      } else {
        int s = P0 % ST, par = P0 >= ST ? 0 : 1;
        for (int i = P0; i < NST; i++) {
          if (i >= ST) mbar_wait(empty_b + s * 8, par);
          issue(i, s);
          if (++s == ST) { s = 0; par ^= 1; }
        }
      }
    }
    __syncwarp();
    if (split == 0) {
      if constexpr (W8_ZERO) {
        for (int v = lane; v < BT * 16; v += 32) {
          const int tok = tok0 + (v >> 4);
          if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + (v & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(zbar_b);
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == S - 1) st_relaxed(cp, 0);
        }
      } else {
        asm volatile("bar.sync 4, 288;" ::: "memory");
        if (lane == 0) {
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == S - 1) st_relaxed(cp, 0);
        }
      }
    } else if (lane == 0) {
      const int old = atom_add_acqrel(cp, 1);
      if (old < BIG) {
        int c;
        do { c = ld_acquire(cp); } while (c < BIG && c != 0);
      }
      if (old == BIG + S - 2) st_relaxed(cp, 0);
      mbar_arrive(zbar_b);
    }
  } else {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    const int t = threadIdx.x & 127, wgi = threadIdx.x >> 7;
    constexpr int NWV = (BT + 15) / 16;
    const int tl0 = threadIdx.x >> 4, c = threadIdx.x & 15;
    const int ntok = min(BT, m - tok0);
    float* out_base = out + (u64)(u32)(tok0 + tl0) * 256u + tile * 64 + c * 4;
    if constexpr (!W8_ZERO) {
      if (split == 0) {
        if constexpr (NWV <= 4) {
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int u = 0; u < NWV; u++) {
            stg128_pred(out_base + u * 4096, z4, u * 16 + tl0 < ntok);
          }
        } else {
          for (int v = threadIdx.x; v < BT * 16; v += 256) {
            const int tok = tok0 + (v >> 4);
            if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + (v & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        asm volatile("bar.arrive 4, 288;" ::: "memory");
      }
    }
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    if constexpr (PLANE_SPLIT) {
      const int wgi_u = __shfl_sync(0xffffffffu, wgi, 0);
      wgr_loop_plane<BT, ST, STG, NST>(d, full_b, empty_b, sbase, wgi_u * 8192, WKB, t);
#pragma unroll
      for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
      constexpr u32 EOFF = (ST < NST && ((NST - 1) % ST <= 2 || (NST - 2) % ST <= 2)) ? (3 * STG) : 0u;
      constexpr int SR32 = 32 + 4;
      const u32 my_sbase = sbase + EOFF + wgi_u * (BT * SR32 * 4);
      {
        const int col = t >> 2;
#pragma unroll
        for (int g = 0; g < BT / 8; g++) {
          const int tl = 8 * g + 2 * (t & 3);
          const float s0 = d[4 * g] + d[4 * g + 2];
          const float s1 = d[4 * g + 1] + d[4 * g + 3];
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(my_sbase + (tl * SR32 + col) * 4), "f"(s0) : "memory");
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(my_sbase + ((tl + 1) * SR32 + col) * 4), "f"(s1) : "memory");
        }
      }
      if (wgi_u == 0) named_bar(1, 128);
      else named_bar(3, 128);
      const int tl32 = t >> 3, c32 = t & 7;
      const u32 st_addr = my_sbase + (tl32 * SR32 + c32 * 4) * 4;
      float* out_wgi = out + (u64)(u32)(tok0 + tl32) * 256u + tile * 64 + wgi_u * 32 + c32 * 4;
      uint4 rv[NWV];
#pragma unroll
      for (int u = 0; u < NWV; u++) rv[u] = lds128u(st_addr + u * (16 * SR32 * 4));
      if (W8_ZERO || split != 0) mbar_wait(zbar_b, 0);
#pragma unroll
      for (int u = 0; u < NWV; u++) {
        int p = u * 16 + tl32 < ntok;
        asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; @q red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4}; }"
                     :: "l"(out_wgi + u * 4096), "f"(__uint_as_float(rv[u].x)), "f"(__uint_as_float(rv[u].y)),
                        "f"(__uint_as_float(rv[u].z)), "f"(__uint_as_float(rv[u].w)), "r"(p) : "memory");
      }
    } else {
      if (wgi == 0) wgr_loop<NW0, ST, STG, NST>(d, full_b, empty_b, sbase, WKB, t);
      else if constexpr (NW1 > 0) wgr_loop<NW1, ST, STG, NST>(d, full_b, empty_b, sbase, WKB + NW0 * 128, t);
#pragma unroll
      for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
      constexpr u32 EOFF = (ST < NST && ((NST - 1) % ST <= 2 || (NST - 2) % ST <= 2)) ? (3 * STG) : 0u;
      const u32 ebase = sbase + EOFF;
      {
        const int nfw = (wgi ? NW1 : NW0) / 8;
        const int r = (t >> 5) * 16 + ((t & 31) >> 2);
#pragma unroll
        for (int g = 0; g < NW0 / 8; g++) {
          if (g < nfw) {
            const int tl = wgi * NW0 + 8 * g + 2 * (t & 3);
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ebase + (tl * SR + r) * 4), "f"(d[4 * g]) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ebase + ((tl + 1) * SR + r) * 4), "f"(d[4 * g + 1]) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ebase + (tl * SR + r + 8) * 4), "f"(d[4 * g + 2]) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ebase + ((tl + 1) * SR + r + 8) * 4), "f"(d[4 * g + 3]) : "memory");
          }
        }
      }
      named_bar(3, 256);
      if constexpr (NWV <= 4) {
        const u32 st_addr = ebase + (tl0 * SR + c * 4) * 4;
        uint4 rv[NWV];
#pragma unroll
        for (int u = 0; u < NWV; u++) rv[u] = lds128u(st_addr + u * (16 * SR * 4));
        if (W8_ZERO || split != 0) mbar_wait(zbar_b, 0);
#pragma unroll
        for (int u = 0; u < NWV; u++) {
          int p = u * 16 + tl0 < ntok;
          asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; @q red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4}; }"
                       :: "l"(out_base + u * 4096), "f"(__uint_as_float(rv[u].x)), "f"(__uint_as_float(rv[u].y)),
                          "f"(__uint_as_float(rv[u].z)), "f"(__uint_as_float(rv[u].w)), "r"(p) : "memory");
        }
      } else {
        if (W8_ZERO || split != 0) mbar_wait(zbar_b, 0);
        for (int v = threadIdx.x; v < BT * 16; v += 256) {
          const int tl = v >> 4, tok = tok0 + tl;
          if (tok < m) {
            const uint4 rv = lds128u(ebase + (tl * SR + (v & 15) * 4) * 4);
            red_add_f4(out + (size_t)tok * N + tile * 64 + (v & 15) * 4,
                       make_float4(__uint_as_float(rv.x), __uint_as_float(rv.y), __uint_as_float(rv.z), __uint_as_float(rv.w)));
          }
        }
      }
    }
  }
}

DEV float4 ldg_f4_cg(const float* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
DEV float4 ldg_nc_f4_cg(const float* p) {
  float4 v;
  asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
DEV uint4 ldg_u4_cg(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV void bf16x2_to_f2(u32 pk, float& x, float& y) {
  x = __uint_as_float(pk << 16);
  y = __uint_as_float(pk & 0xffff0000u);
}

template <int MODE>
__global__ void __launch_bounds__(512, 2)
norm_res_pdl_kernel(const float* __restrict__ s, const u16* __restrict__ b,
                    const float* __restrict__ al, const float* __restrict__ be,
                    const float* __restrict__ w, const float* __restrict__ pw,
                    float* __restrict__ s_out, u16* __restrict__ out) {
  const int t = blockIdx.x, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int c0 = tid * 8, c1 = c0 + 4096;
  __shared__ float red1[16], red2[16];

  const float4 s00 = ldg_f4_cg(s + (size_t)t * 8192 + c0);
  const float4 s01 = ldg_f4_cg(s + (size_t)t * 8192 + c0 + 4);
  const float4 s10 = ldg_f4_cg(s + (size_t)t * 8192 + c1);
  const float4 s11 = ldg_f4_cg(s + (size_t)t * 8192 + c1 + 4);

  asm volatile("griddepcontrol.wait;" : "+l"(b) :: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const uint4 b0u = ldg_u4_cg(b + (size_t)t * 8192 + c0);
  const uint4 b1u = ldg_u4_cg(b + (size_t)t * 8192 + c1);

  float b0[8], b1[8];
  bf16x2_to_f2(b0u.x, b0[0], b0[1]); bf16x2_to_f2(b0u.y, b0[2], b0[3]);
  bf16x2_to_f2(b0u.z, b0[4], b0[5]); bf16x2_to_f2(b0u.w, b0[6], b0[7]);
  bf16x2_to_f2(b1u.x, b1[0], b1[1]); bf16x2_to_f2(b1u.y, b1[2], b1[3]);
  bf16x2_to_f2(b1u.z, b1[4], b1[5]); bf16x2_to_f2(b1u.w, b1[6], b1[7]);

  if constexpr (MODE == 1) {
    const float4 pw00 = ldg_nc_f4_cg(pw + c0), pw01 = ldg_nc_f4_cg(pw + c0 + 4);
    const float4 pw10 = ldg_nc_f4_cg(pw + c1), pw11 = ldg_nc_f4_cg(pw + c1 + 4);
    b0[0] *= pw00.x; b0[1] *= pw00.y; b0[2] *= pw00.z; b0[3] *= pw00.w;
    b0[4] *= pw01.x; b0[5] *= pw01.y; b0[6] *= pw01.z; b0[7] *= pw01.w;
    b1[0] *= pw10.x; b1[1] *= pw10.y; b1[2] *= pw10.z; b1[3] *= pw10.w;
    b1[4] *= pw11.x; b1[5] *= pw11.y; b1[6] *= pw11.z; b1[7] *= pw11.w;
  }

  float sb2 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) sb2 += b0[i] * b0[i] + b1[i] * b1[i];
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sb2 += __shfl_xor_sync(0xffffffffu, sb2, m);
  if (lane == 0) red1[warp] = sb2;
  __syncthreads();
  float tot_b2 = (lane < 16) ? red1[lane] : 0.f;
#pragma unroll
  for (int m = 8; m > 0; m >>= 1) tot_b2 += __shfl_xor_sync(0xffffffffu, tot_b2, m);
  const float r1 = rsqrtf(__shfl_sync(0xffffffffu, tot_b2, 0) * (1.f / 8192.f) + 1e-8f);

  const float4 al00 = ldg_nc_f4_cg(al + c0), al01 = ldg_nc_f4_cg(al + c0 + 4);
  const float4 al10 = ldg_nc_f4_cg(al + c1), al11 = ldg_nc_f4_cg(al + c1 + 4);
  const float4 be00 = ldg_nc_f4_cg(be + c0), be01 = ldg_nc_f4_cg(be + c0 + 4);
  const float4 be10 = ldg_nc_f4_cg(be + c1), be11 = ldg_nc_f4_cg(be + c1 + 4);

  float4 n00 = make_float4(al00.x * s00.x + be00.x * r1 * b0[0], al00.y * s00.y + be00.y * r1 * b0[1],
                           al00.z * s00.z + be00.z * r1 * b0[2], al00.w * s00.w + be00.w * r1 * b0[3]);
  float4 n01 = make_float4(al01.x * s01.x + be01.x * r1 * b0[4], al01.y * s01.y + be01.y * r1 * b0[5],
                           al01.z * s01.z + be01.z * r1 * b0[6], al01.w * s01.w + be01.w * r1 * b0[7]);
  float4 n10 = make_float4(al10.x * s10.x + be10.x * r1 * b1[0], al10.y * s10.y + be10.y * r1 * b1[1],
                           al10.z * s10.z + be10.z * r1 * b1[2], al10.w * s10.w + be10.w * r1 * b1[3]);
  float4 n11 = make_float4(al11.x * s11.x + be11.x * r1 * b1[4], al11.y * s11.y + be11.y * r1 * b1[5],
                           al11.z * s11.z + be11.z * r1 * b1[6], al11.w * s11.w + be11.w * r1 * b1[7]);

  *(float4*)(s_out + (size_t)t * 8192 + c0) = n00;
  *(float4*)(s_out + (size_t)t * 8192 + c0 + 4) = n01;
  *(float4*)(s_out + (size_t)t * 8192 + c1) = n10;
  *(float4*)(s_out + (size_t)t * 8192 + c1 + 4) = n11;

  float ss2 = (n00.x * n00.x + n00.y * n00.y + n00.z * n00.z + n00.w * n00.w)
            + (n01.x * n01.x + n01.y * n01.y + n01.z * n01.z + n01.w * n01.w)
            + (n10.x * n10.x + n10.y * n10.y + n10.z * n10.z + n10.w * n10.w)
            + (n11.x * n11.x + n11.y * n11.y + n11.z * n11.z + n11.w * n11.w);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, m);
  if (lane == 0) red2[warp] = ss2;
  __syncthreads();
  float tot_s2 = (lane < 16) ? red2[lane] : 0.f;
#pragma unroll
  for (int m = 8; m > 0; m >>= 1) tot_s2 += __shfl_xor_sync(0xffffffffu, tot_s2, m);
  const float r2 = rsqrtf(__shfl_sync(0xffffffffu, tot_s2, 0) * (1.f / 8192.f) + 1e-5f);

  const float4 w00 = ldg_nc_f4_cg(w + c0), w01 = ldg_nc_f4_cg(w + c0 + 4);
  const float4 w10 = ldg_nc_f4_cg(w + c1), w11 = ldg_nc_f4_cg(w + c1 + 4);

  *(uint4*)(out + (size_t)t * 8192 + c0) = make_uint4(
      pack_bf16x2(n00.x * r2 * w00.x, n00.y * r2 * w00.y),
      pack_bf16x2(n00.z * r2 * w00.z, n00.w * r2 * w00.w),
      pack_bf16x2(n01.x * r2 * w01.x, n01.y * r2 * w01.y),
      pack_bf16x2(n01.z * r2 * w01.z, n01.w * r2 * w01.w));
  *(uint4*)(out + (size_t)t * 8192 + c1) = make_uint4(
      pack_bf16x2(n10.x * r2 * w10.x, n10.y * r2 * w10.y),
      pack_bf16x2(n10.z * r2 * w10.z, n10.w * r2 * w10.w),
      pack_bf16x2(n11.x * r2 * w11.x, n11.y * r2 * w11.y),
      pack_bf16x2(n11.z * r2 * w11.z, n11.w * r2 * w11.w));
}

DEV u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
DEV u32 hibytes(u32 c4, u32 eb4) { return ((c4 & 0x08080808u) << 4) | ((c4 & 0x07070707u) + eb4); }
DEV uint4 ldnc_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

template <int R, int HL, int K, int NW, int EC, int MINB>
__global__ void __launch_bounds__((NW + 1) * 32, MINB)
cgemv_ldg_qkv(const uint4* __restrict__ wc, const u16* __restrict__ x, void* __restrict__ out,
              const uint2* __restrict__ esc, int eb0, int eb1) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int DR = R * HL;
  constexpr int NQ = DR;
  __shared__ __align__(16) float red[DR][NW];
  __shared__ float corr[R];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  if (warp == NW) {
    for (int r = lane; r < R; r += 32) corr[r] = 0.f;
    __syncwarp();
    const uint2* ebase = esc + blockIdx.x * EC;
#pragma unroll
    for (int i = 0; i < EC / 32; i++) {
      const uint2 en = ebase[i * 32 + lane];
      if (en.y != 0) {
        const float xv = __uint_as_float((u32)x[en.x & 0xffff] << 16);
        atomicAdd(&corr[(int)(en.x >> 16) / HL], fmaf(xv, __uint_as_float(en.y << 16), -xv * __uint_as_float(en.y & 0xffff0000u)));
      }
    }
    __syncwarp();
    asm volatile("bar.arrive 1, %0;" :: "n"((NW + 1) * 32) : "memory");
    return;
  }

  const uint4* wbase = wc + ((size_t)blockIdx.x * NQ * NW + warp) * 3 * 32 + lane;
  constexpr int STRIDE_Q = NW * 3 * 32;

  float xr[4][8];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int bpos = warp + NW * j;
    const uint4 v = *(const uint4*)(x + bpos * 256 + lane * 8);
    const u32 vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; q++) { xr[j][2 * q] = __uint_as_float(vv[q] << 16); xr[j][2 * q + 1] = __uint_as_float(vv[q] & 0xffff0000u); }
  }

  const u32 eb4 = (u32)eb0 * 0x01010101u;
  auto decode_row = [&](uint4 l0, uint4 l1, uint4 nb) {
    const u32 lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    const u32 nw[4] = {nb.x, nb.y, nb.z, nb.w};
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const u32 he = hibytes(nw[j], eb4), ho = hibytes(nw[j] >> 4, eb4);
      const u32 u0 = prmt(lw[2 * j], he, 0x5140), u1 = prmt(lw[2 * j], he, 0x7362);
      const u32 u2 = prmt(lw[2 * j + 1], ho, 0x5140), u3 = prmt(lw[2 * j + 1], ho, 0x7362);
      a0 = fmaf(__uint_as_float(u0 << 16), xr[j][0], a0);
      a1 = fmaf(__uint_as_float(u2 << 16), xr[j][1], a1);
      a0 = fmaf(__uint_as_float(u0 & 0xffff0000u), xr[j][2], a0);
      a1 = fmaf(__uint_as_float(u2 & 0xffff0000u), xr[j][3], a1);
      a0 = fmaf(__uint_as_float(u1 << 16), xr[j][4], a0);
      a1 = fmaf(__uint_as_float(u3 << 16), xr[j][5], a1);
      a0 = fmaf(__uint_as_float(u1 & 0xffff0000u), xr[j][6], a0);
      a1 = fmaf(__uint_as_float(u3 & 0xffff0000u), xr[j][7], a1);
    }
    return a0 + a1;
  };

  float v[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const uint4* wp = wbase + (size_t)i * STRIDE_Q;
    const uint4 l0 = ldnc_u4(wp);
    const uint4 l1 = ldnc_u4(wp + 32);
    const uint4 nb = ldnc_u4(wp + 64);
    v[i] = decode_row(l0, l1, nb);
  }
  const uint4* wp8 = wbase + 8 * STRIDE_Q;
  const uint4 l0_8 = ldnc_u4(wp8);
  const uint4 l1_8 = ldnc_u4(wp8 + 32);
  const uint4 nb_8 = ldnc_u4(wp8 + 64);

#pragma unroll
  for (int st = 0; st < 3; st++) {
    const int half = 4 >> st, mask = 16 >> st;
    const bool up = lane & mask;
#pragma unroll
    for (int i = 0; i < half; i++) {
      const float send = up ? v[i] : v[i + half];
      const float keep = up ? v[i + half] : v[i];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, mask);
    }
  }
  v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
  v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
  const int ri = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
  if ((lane & 3) == 0) red[ri][warp] = v[0];

  float v8 = decode_row(l0_8, l1_8, nb_8);
  v8 += __shfl_xor_sync(0xffffffffu, v8, 16);
  v8 += __shfl_xor_sync(0xffffffffu, v8, 8);
  v8 += __shfl_xor_sync(0xffffffffu, v8, 4);
  v8 += __shfl_xor_sync(0xffffffffu, v8, 2);
  v8 += __shfl_xor_sync(0xffffffffu, v8, 1);
  if (lane == 0) red[8][warp] = v8;

  asm volatile("bar.sync 1, %0;" :: "n"((NW + 1) * 32) : "memory");
  if (threadIdx.x < R) {
    const int r = threadIdx.x;
    const float4 r0 = *(const float4*)(&red[r][0]);
    const float4 r1 = *(const float4*)(&red[r][4]);
    float val = corr[r] + (r0.x + r0.y + r0.z + r0.w) + (r1.x + r1.y + r1.z + r1.w);
    ((u16*)out)[blockIdx.x * R + r] = (u16)(pack_bf16x2(val, 0.f) & 0xffff);
  }
}

template <int EC>
__global__ void __launch_bounds__(17 * 32, 2)
cgemv_ldg_router16(const uint4* __restrict__ wc, const u16* __restrict__ x, float* __restrict__ out,
                   const uint2* __restrict__ esc, int eb0, int eb1) {
  __shared__ __align__(16) float red[16];
  __shared__ float corr;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  if (warp == 16) {
    const uint2* ebase = esc + blockIdx.x * EC;
    uint2 en[EC / 32];
#pragma unroll
    for (int i = 0; i < EC / 32; i++) en[i] = ebase[i * 32 + lane];
    asm volatile("griddepcontrol.wait;" : "+l"(x) :: "memory");
    float c_sum = 0.f;
#pragma unroll
    for (int i = 0; i < EC / 32; i++) {
      if (en[i].y != 0) {
        const float xv = __uint_as_float((u32)x[en[i].x & 0xffff] << 16);
        c_sum += fmaf(xv, __uint_as_float(en[i].y << 16), -xv * __uint_as_float(en[i].y & 0xffff0000u));
      }
    }
    c_sum += __shfl_xor_sync(0xffffffffu, c_sum, 16);
    c_sum += __shfl_xor_sync(0xffffffffu, c_sum, 8);
    c_sum += __shfl_xor_sync(0xffffffffu, c_sum, 4);
    c_sum += __shfl_xor_sync(0xffffffffu, c_sum, 2);
    c_sum += __shfl_xor_sync(0xffffffffu, c_sum, 1);
    if (lane == 0) corr = c_sum;
    asm volatile("bar.arrive 1, 544;" ::: "memory");
    return;
  }

  const uint4* wbase = wc + ((size_t)blockIdx.x * 16 + warp) * 3 * 32 + lane;
  const uint4 l0 = ldnc_u4(wbase);
  const uint4 l1 = ldnc_u4(wbase + 32);
  const uint4 nb = ldnc_u4(wbase + 64);

  asm volatile("griddepcontrol.wait;" : "+l"(x), "+r"(l0.x), "+r"(l1.x), "+r"(nb.x) :: "memory");

  float xr[2][8];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const int bpos = warp + 16 * j;
    const uint4 v = *(const uint4*)(x + bpos * 256 + lane * 8);
    const u32 vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; q++) { xr[j][2 * q] = __uint_as_float(vv[q] << 16); xr[j][2 * q + 1] = __uint_as_float(vv[q] & 0xffff0000u); }
  }

  const u32 eb4a = (u32)eb0 * 0x01010101u, eb4b = (u32)eb1 * 0x01010101u;
  const u32 lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
  const u32 nw[4] = {nb.x, nb.y, nb.z, nb.w};
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const u32 eb4 = (j < 2) ? eb4a : eb4b;
    const int xj = j & 1;
    const u32 he = hibytes(nw[j], eb4), ho = hibytes(nw[j] >> 4, eb4);
    const u32 u0 = prmt(lw[2 * j], he, 0x5140), u1 = prmt(lw[2 * j], he, 0x7362);
    const u32 u2 = prmt(lw[2 * j + 1], ho, 0x5140), u3 = prmt(lw[2 * j + 1], ho, 0x7362);
    a0 = fmaf(__uint_as_float(u0 << 16), xr[xj][0], a0);
    a1 = fmaf(__uint_as_float(u2 << 16), xr[xj][1], a1);
    a0 = fmaf(__uint_as_float(u0 & 0xffff0000u), xr[xj][2], a0);
    a1 = fmaf(__uint_as_float(u2 & 0xffff0000u), xr[xj][3], a1);
    a0 = fmaf(__uint_as_float(u1 << 16), xr[xj][4], a0);
    a1 = fmaf(__uint_as_float(u3 << 16), xr[xj][5], a1);
    a0 = fmaf(__uint_as_float(u1 & 0xffff0000u), xr[xj][6], a0);
    a1 = fmaf(__uint_as_float(u3 & 0xffff0000u), xr[xj][7], a1);
  }
  float v = a0 + a1;
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  if (lane == 0) red[warp] = v;

  asm volatile("bar.sync 1, 544;" ::: "memory");
  if (threadIdx.x == 0) {
    const float4 r0 = *(const float4*)(&red[0]);
    const float4 r1 = *(const float4*)(&red[4]);
    const float4 r2 = *(const float4*)(&red[8]);
    const float4 r3 = *(const float4*)(&red[12]);
    out[blockIdx.x] = corr + (r0.x + r0.y + r0.z + r0.w) + (r1.x + r1.y + r1.z + r1.w)
                           + (r2.x + r2.y + r2.z + r2.w) + (r3.x + r3.y + r3.z + r3.w);
  }
}


template <int R, int EC>
__global__ void __launch_bounds__(17 * 32, 2)
cgemv_ldg_o_epi1(const uint4* __restrict__ wc, const u16* __restrict__ x, float* __restrict__ out,
                 const uint2* __restrict__ esc, int eb0, float* __restrict__ pre_stats,
                 const float* __restrict__ residual, const float* __restrict__ alpha, const float* __restrict__ beta) {
  constexpr int RPS = R / 16;
  __shared__ __align__(16) float red[R];
  __shared__ __align__(16) float corr[R];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  if (warp == 16) {
    corr[lane] = 0.f;
    __syncwarp();
    const uint2* ebase = esc + blockIdx.x * EC;
    uint2 en[EC / 32];
#pragma unroll
    for (int i = 0; i < EC / 32; i++) en[i] = ebase[i * 32 + lane];
    const int row = blockIdx.x * R + lane;
    float s_r, al_r, be_r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(s_r) : "l"(residual + row));
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(al_r) : "l"(alpha + row));
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(be_r) : "l"(beta + row));
    asm volatile("griddepcontrol.wait;" : "+l"(x) :: "memory");
#pragma unroll
    for (int i = 0; i < EC / 32; i++) {
      if (en[i].y != 0) {
        const float xv = __uint_as_float((u32)x[en[i].x & 0xffff] << 16);
        atomicAdd(&corr[en[i].x >> 16], fmaf(xv, __uint_as_float(en[i].y << 16), -xv * __uint_as_float(en[i].y & 0xffff0000u)));
      }
    }
    asm volatile("bar.sync 1, 544;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const float val = corr[lane] + red[lane];
    out[row] = val;
    float q0 = val * val;
    float q1 = al_r * be_r * s_r * val;
    float q2 = al_r * al_r * s_r * s_r;
    float q3 = be_r * be_r * val * val;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      q0 += __shfl_xor_sync(0xffffffffu, q0, m);
      q1 += __shfl_xor_sync(0xffffffffu, q1, m);
      q2 += __shfl_xor_sync(0xffffffffu, q2, m);
      q3 += __shfl_xor_sync(0xffffffffu, q3, m);
    }
    if (lane == 0) *(float4*)(pre_stats + blockIdx.x * 4) = make_float4(q0, q1, q2, q3);
    return;
  }

  const uint4* wbase = wc + ((size_t)blockIdx.x * R + warp) * 3 * 32 + lane;
  uint4 l0[RPS], l1[RPS], nb[RPS];
#pragma unroll
  for (int s = 0; s < RPS; s++) {
    const uint4* wp = wbase + s * 16 * 3 * 32;
    l0[s] = ldnc_u4(wp);
    l1[s] = ldnc_u4(wp + 32);
    nb[s] = ldnc_u4(wp + 64);
  }

  asm volatile("griddepcontrol.wait;" : "+l"(x), "+r"(l0[0].x), "+r"(l1[0].x), "+r"(nb[0].x) :: "memory");

  float xr[4][8];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint4 v = *(const uint4*)(x + j * 256 + lane * 8);
    const u32 vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; q++) { xr[j][2 * q] = __uint_as_float(vv[q] << 16); xr[j][2 * q + 1] = __uint_as_float(vv[q] & 0xffff0000u); }
  }

  const u32 eb4 = (u32)eb0 * 0x01010101u;
#pragma unroll
  for (int s = 0; s < RPS; s++) {
    const u32 lw[8] = {l0[s].x, l0[s].y, l0[s].z, l0[s].w, l1[s].x, l1[s].y, l1[s].z, l1[s].w};
    const u32 nw[4] = {nb[s].x, nb[s].y, nb[s].z, nb[s].w};
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const u32 he = hibytes(nw[j], eb4), ho = hibytes(nw[j] >> 4, eb4);
      const u32 u0 = prmt(lw[2 * j], he, 0x5140), u1 = prmt(lw[2 * j], he, 0x7362);
      const u32 u2 = prmt(lw[2 * j + 1], ho, 0x5140), u3 = prmt(lw[2 * j + 1], ho, 0x7362);
      a0 = fmaf(__uint_as_float(u0 << 16), xr[j][0], a0);
      a1 = fmaf(__uint_as_float(u2 << 16), xr[j][1], a1);
      a0 = fmaf(__uint_as_float(u0 & 0xffff0000u), xr[j][2], a0);
      a1 = fmaf(__uint_as_float(u2 & 0xffff0000u), xr[j][3], a1);
      a0 = fmaf(__uint_as_float(u1 << 16), xr[j][4], a0);
      a1 = fmaf(__uint_as_float(u3 << 16), xr[j][5], a1);
      a0 = fmaf(__uint_as_float(u1 & 0xffff0000u), xr[j][6], a0);
      a1 = fmaf(__uint_as_float(u3 & 0xffff0000u), xr[j][7], a1);
    }
    float v = a0 + a1;
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (lane == 0) red[s * 16 + warp] = v;
  }
  asm volatile("bar.arrive 1, 544;" ::: "memory");
}

template <int R, int EC>
__global__ void __launch_bounds__(17 * 32, 2)
cgemv_ldg_unpool_epi2(const uint4* __restrict__ wc, const u16* __restrict__ x, float* __restrict__ out,
                      const uint2* __restrict__ esc, int eb0, const float* __restrict__ pre_w,
                      float* __restrict__ pre_stats, const float* __restrict__ residual,
                      const float* __restrict__ alpha, const float* __restrict__ beta) {
  __shared__ __align__(16) float red[R][4];
  __shared__ __align__(16) float corr[R];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  if (warp == 16) {
    if (lane < R) corr[lane] = 0.f;
    __syncwarp();
    const uint2* ebase = esc + blockIdx.x * EC;
    uint2 en[EC / 32];
#pragma unroll
    for (int i = 0; i < EC / 32; i++) en[i] = ebase[i * 32 + lane];
    const int row = blockIdx.x * R + (lane < R ? lane : 0);
    float w_r, s_r, al_r, be_r;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(w_r) : "l"(pre_w + row));
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(s_r) : "l"(residual + row));
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(al_r) : "l"(alpha + row));
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(be_r) : "l"(beta + row));
    asm volatile("griddepcontrol.wait;" : "+l"(x) :: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int i = 0; i < EC / 32; i++) {
      if (en[i].y != 0) {
        const float xv = __uint_as_float((u32)x[en[i].x & 0xffff] << 16);
        atomicAdd(&corr[en[i].x >> 16], fmaf(xv, __uint_as_float(en[i].y << 16), -xv * __uint_as_float(en[i].y & 0xffff0000u)));
      }
    }
    asm volatile("bar.sync 1, 544;" ::: "memory");
    float q0 = 0.f, q1 = 0.f, q3 = 0.f;
    if (lane < R) {
      const float4 r0 = *(const float4*)(&red[lane][0]);
      const float raw = corr[lane] + (r0.x + r0.y + r0.z + r0.w);
      const float val = raw * w_r;
      out[blockIdx.x * R + lane] = val;
      q0 = val * val;
      q1 = al_r * be_r * s_r * val;
      q3 = be_r * be_r * val * val;
    }
#pragma unroll
    for (int m = R / 2; m > 0; m >>= 1) {
      q0 += __shfl_xor_sync(0xffffffffu, q0, m);
      q1 += __shfl_xor_sync(0xffffffffu, q1, m);
      q3 += __shfl_xor_sync(0xffffffffu, q3, m);
    }
    if (lane == 0) *(float4*)(pre_stats + blockIdx.x * 4) = make_float4(q0, q1, 0.f, q3);
    return;
  }

  const int rw = warp >> 2, kw = warp & 3;
  constexpr int RPS = R / 4;
  const uint4* wbase = wc + ((size_t)(blockIdx.x * R + rw) * 4 + kw) * 3 * 32 + lane;
  uint4 l0[RPS], l1[RPS], nb[RPS];
#pragma unroll
  for (int s = 0; s < RPS; s++) {
    const uint4* wp = wbase + s * 4 * 4 * 3 * 32;
    l0[s] = ldnc_u4(wp);
    l1[s] = ldnc_u4(wp + 32);
    nb[s] = ldnc_u4(wp + 64);
  }

  asm volatile("griddepcontrol.wait;" : "+l"(x), "+r"(l0[0].x), "+r"(l1[0].x), "+r"(nb[0].x) :: "memory");

  float xr[4][8];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int bpos = kw + 4 * j;
    const uint4 v = *(const uint4*)(x + bpos * 256 + lane * 8);
    const u32 vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; q++) { xr[j][2 * q] = __uint_as_float(vv[q] << 16); xr[j][2 * q + 1] = __uint_as_float(vv[q] & 0xffff0000u); }
  }

  const u32 eb4 = (u32)eb0 * 0x01010101u;
#pragma unroll
  for (int s = 0; s < RPS; s++) {
    const u32 lw[8] = {l0[s].x, l0[s].y, l0[s].z, l0[s].w, l1[s].x, l1[s].y, l1[s].z, l1[s].w};
    const u32 nw[4] = {nb[s].x, nb[s].y, nb[s].z, nb[s].w};
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const u32 he = hibytes(nw[j], eb4), ho = hibytes(nw[j] >> 4, eb4);
      const u32 u0 = prmt(lw[2 * j], he, 0x5140), u1 = prmt(lw[2 * j], he, 0x7362);
      const u32 u2 = prmt(lw[2 * j + 1], ho, 0x5140), u3 = prmt(lw[2 * j + 1], ho, 0x7362);
      a0 = fmaf(__uint_as_float(u0 << 16), xr[j][0], a0);
      a1 = fmaf(__uint_as_float(u2 << 16), xr[j][1], a1);
      a0 = fmaf(__uint_as_float(u0 & 0xffff0000u), xr[j][2], a0);
      a1 = fmaf(__uint_as_float(u2 & 0xffff0000u), xr[j][3], a1);
      a0 = fmaf(__uint_as_float(u1 << 16), xr[j][4], a0);
      a1 = fmaf(__uint_as_float(u3 << 16), xr[j][5], a1);
      a0 = fmaf(__uint_as_float(u1 & 0xffff0000u), xr[j][6], a0);
      a1 = fmaf(__uint_as_float(u3 & 0xffff0000u), xr[j][7], a1);
    }
    float v = a0 + a1;
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (lane == 0) red[s * 4 + rw][kw] = v;
  }
  asm volatile("bar.arrive 1, 544;" ::: "memory");
}

DEV u32 mapa_u32(u32 addr, u32 rank) {
  u32 r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEV void st_async_u4_ra(u32 ra, u32 rb, uint4 v) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(ra), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rb) : "memory");
}
DEV void st_async_u2_ra(u32 ra, u32 rb, u32 x, u32 y) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
               :: "r"(ra), "r"(x), "r"(y), "r"(rb) : "memory");
}
DEV void st_async_u2(u32 addr, u32 bar, u32 rank, u32 x, u32 y) {
  u32 ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(rank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
               :: "r"(ra), "r"(x), "r"(y), "r"(rb) : "memory");
}
DEV u32 add_bf16x2(u32 a, u32 b) {
  u32 r;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
DEV void red_add_bf16x8_pred(void* p, uint4 v, int pred) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n @q red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n}"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(pred) : "memory");
}
DEV u32 lds32u(u32 addr) {
  u32 v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}
template <bool WAIT1>
DEV void decode_kb13(u32 ws, int t, u32 eb, u32 (&A)[4][4], u32 emp_bar, int emp_pred) {
  const uint4 nb = lds128u(ws + 4096 + t * 16);
  const u32 sb = lds32u(ws + 6144 + t * 4);
  const uint4 l0 = lds128u(ws + t * 16);
  const uint4 l1 = lds128u(ws + 2048 + t * 16);
  if constexpr (WAIT1) {
    asm volatile("wgmma.wait_group.sync.aligned 1;" :: "r"(nb.x), "r"(sb), "r"(l0.x), "r"(l1.x) : "memory");
    mbar_arrive_pred(emp_bar, emp_pred);
  }
  const u32 lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
  const u32 nw[4] = {nb.x, nb.y, nb.z, nb.w};
  asm("" : "+r"(eb));
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const u32 w = nw[j];
    const u32 hlo = ((w & 0x0f0f0f0fu) + eb) | ((sb << (2 * j)) & 0x80808080u);
    const u32 hhi = (((w >> 4) & 0x0f0f0f0fu) + eb) | ((sb << (2 * j + 1)) & 0x80808080u);
    A[j][0] = __byte_perm(lw[2 * j], hlo, 0x5140u);
    A[j][1] = __byte_perm(lw[2 * j], hlo, 0x7362u);
    A[j][2] = __byte_perm(lw[2 * j + 1], hhi, 0x5140u);
    A[j][3] = __byte_perm(lw[2 * j + 1], hhi, 0x7362u);
  }
}

template <int BT, int ST, int S, int EPI = 2>
__global__ void __cluster_dims__(1, S, 1) __launch_bounds__(288, 1)
wgc13_u8_gemm(const unsigned char* __restrict__ wpk, u64 eb_arg, const __grid_constant__ TmapT tmX,
              u16* __restrict__ out, int m, int N, int K, const u16* __restrict__ xg, const int* __restrict__ pe_blk,
              const float* __restrict__ pre_w, float* __restrict__ pre_stats,
              const float* __restrict__ residual, const float* __restrict__ alpha, const float* __restrict__ beta) {
  constexpr int WKB = 6656;
  constexpr int XOFF = 7168;
  constexpr int XKB = BT * 128;
  constexpr int STG = XOFF + XKB;
  constexpr int NACC = BT / 2;
  constexpr int RECVB = 2 * S * 16 * 16;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const u32 sbase = smem_u32(smem);
  const u32 rbase = sbase + ST * STG;
  const u32 full_b = rbase + RECVB;
  const u32 rbar_b = full_b + ST * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, split = blockIdx.y;
  const int nkb = K >> 6;
  const int kb0 = split * ST;
  if (warp == 8) {
    const unsigned char* wsrc = wpk + ((size_t)tile * nkb + kb0) * WKB;
    constexpr int P0 = 8;
    if (lane == 0) {
      for (int s = 0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      mbar_init(rbar_b, 1);
      mbar_init_fence();
      for (int i = 0; i < P0; i++) {
        mbar_expect_tx(full_b + i * 8, WKB + XKB);
        tma_bulk_g2s(sbase + i * STG, wsrc + (size_t)i * WKB, WKB, full_b + i * 8);
      }
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 288;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (lane == 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < P0; i++)
        tma2d(sbase + i * STG + XOFF, &tmX, (kb0 + i) * 64, 0, full_b + i * 8);
    }
    __syncwarp();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x & 127;
    const int wgi = __shfl_sync(0xffffffffu, threadIdx.x >> 7, 0);
    const u32 eb = (u32)eb_arg * 0x01010101u;
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
    {
      const int i0 = wgi, i1 = wgi + 2, i2 = wgi + 4, i3 = wgi + 6;
      {
        mbar_wait(full_b + i0 * 8, 0);
        const u32 base_ = sbase + i0 * STG;
        decode_kb13<false>(base_, t, eb, A0, 0, 0);
        const u64 db_ = sw128_desc(base_ + XOFF);
        wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
      }
      {
        mbar_wait(full_b + i1 * 8, 0);
        const u32 base_ = sbase + i1 * STG;
        decode_kb13<false>(base_, t, eb, A1, 0, 0);
        const u64 db_ = sw128_desc(base_ + XOFF);
        wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
      }
      {
        mbar_wait(full_b + i2 * 8, 0);
        const u32 base_ = sbase + i2 * STG;
        decode_kb13<true>(base_, t, eb, A0, 0, 0);
        const u64 db_ = sw128_desc(base_ + XOFF);
        wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
      }
      {
        mbar_wait(full_b + i3 * 8, 0);
        const u32 base_ = sbase + i3 * STG;
        decode_kb13<true>(base_, t, eb, A1, 0, 0);
        const u64 db_ = sw128_desc(base_ + XOFF);
        wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
      }
    }
    wgmma_wait<0>();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    if (threadIdx.x == 0) mbar_expect_tx(rbar_b, (2 * S - 1) * 16 * 16);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int o = t >> 4, idx = t & 15;
    const float4 v = make_float4(d[0], d[1], d[2], d[3]);
    if (o != split) {
      const int pslot = wgi * (S - 1) + (split < o ? split : split - 1);
      st_async_f4(rbase + (pslot * 16 + idx) * 16, rbar_b, o, v);
    } else if (wgi == 1) {
      st_async_f4(rbase + (2 * (S - 1) * 16 + idx) * 16, rbar_b, split, v);
    } else {
      const int g0 = idx >> 2, tq = idx & 3;
      const int r0 = tile * 64 + (split >> 1) * 16 + (split & 1) * 4 + g0;
      const int r1 = r0 + 8;
      float w0 = 1.f, w1 = 1.f, a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
      float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
      if constexpr (EPI == 2) {
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(w0) : "l"(pre_w + r0));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(w1) : "l"(pre_w + r1));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(a0) : "l"(alpha + r0));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(a1) : "l"(alpha + r1));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(b0) : "l"(beta + r0));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(b1) : "l"(beta + r1));
        const int tk0 = 2 * tq, tk1 = 2 * tq + 1;
        if (tk0 < m) {
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(s00) : "l"(residual + (size_t)tk0 * 8192 + r0));
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(s01) : "l"(residual + (size_t)tk0 * 8192 + r1));
        }
        if (tk1 < m) {
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(s10) : "l"(residual + (size_t)tk1 * 8192 + r0));
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(s11) : "l"(residual + (size_t)tk1 * 8192 + r1));
        }
      }
      mbar_wait(rbar_b, 0);
#pragma unroll
      for (int p = 0; p < 2 * S - 1; p++) {
        const uint4 rv = lds128u(rbase + (p * 16 + idx) * 16);
        d[0] += __uint_as_float(rv.x);
        d[1] += __uint_as_float(rv.y);
        d[2] += __uint_as_float(rv.z);
        d[3] += __uint_as_float(rv.w);
      }
      const int* erng = pe_blk + (size_t)tile * 64;
      if (__builtin_expect(erng[32] > 0, 0)) {
        asm volatile("griddepcontrol.wait;" : "+l"(xg) :: "memory");
        const int2* esm = (const int2*)(erng + 36);
        const int rpi = (split >> 1) * 8 + (split & 1) * 4 + g0;
        const float vp = __uint_as_float((u32)eb_arg << 24);
        for (int e = erng[rpi]; e < erng[rpi + 1]; e++) {
          const int2 E = esm[e];
          const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
          const float dv = __uint_as_float((u32)E.y << 16) - vp;
          const int tk0 = 2 * tq;
          const float x0 = (tk0 < m) ? (__uint_as_float((u32)xg[(size_t)tk0 * K + kk] << 16) * dv) : 0.f;
          const float x1 = (tk0 + 1 < m) ? (__uint_as_float((u32)xg[(size_t)(tk0 + 1) * K + kk] << 16) * dv) : 0.f;
          if (hi) { d[2] += x0; d[3] += x1; } else { d[0] += x0; d[1] += x1; }
        }
      }
      if constexpr (EPI == 2) {
        const float v0 = d[0] * w0, v1 = d[1] * w0, v2 = d[2] * w1, v3 = d[3] * w1;
        float* sm = (float*)smem;
        sm[(2 * tq) * 8 + g0] = v0;
        sm[(2 * tq) * 8 + 4 + g0] = v2;
        sm[(2 * tq + 1) * 8 + g0] = v1;
        sm[(2 * tq + 1) * 8 + 4 + g0] = v3;
        const u32 mask = (split & 1) ? 0xffff0000u : 0x0000ffffu;
        __syncwarp(mask);
        const int tok = idx >> 1, half = idx & 1;
        const int row0 = tile * 64 + (split >> 1) * 16 + (split & 1) * 4 + half * 8;
        if (tok < m) *(float4*)((float*)out + (size_t)tok * N + row0) = *(const float4*)(sm + idx * 4);
        float q00 = v0 * v0 + v2 * v2, q01 = v1 * v1 + v3 * v3;
        float q10 = a0 * b0 * s00 * v0 + a1 * b1 * s01 * v2;
        float q11 = a0 * b0 * s10 * v1 + a1 * b1 * s11 * v3;
        float q30 = b0 * b0 * v0 * v0 + b1 * b1 * v2 * v2;
        float q31 = b0 * b0 * v1 * v1 + b1 * b1 * v3 * v3;
#pragma unroll
        for (int sh = 4; sh <= 8; sh *= 2) {
          q00 += __shfl_xor_sync(mask, q00, sh); q01 += __shfl_xor_sync(mask, q01, sh);
          q10 += __shfl_xor_sync(mask, q10, sh); q11 += __shfl_xor_sync(mask, q11, sh);
          q30 += __shfl_xor_sync(mask, q30, sh); q31 += __shfl_xor_sync(mask, q31, sh);
        }
        if (g0 == 0) {
          const int tk0 = 2 * tq, tk1 = 2 * tq + 1;
          const int blk_idx = tile * 8 + split;
          if (tk0 < m) *(float4*)(pre_stats + ((size_t)blk_idx * m + tk0) * 4) = make_float4(q00, q10, 0.f, q30);
          if (tk1 < m) *(float4*)(pre_stats + ((size_t)blk_idx * m + tk1) * 4) = make_float4(q01, q11, 0.f, q31);
        }
      }
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}

template <int BT, int ST, int S, int PDL = 0>
__global__ void __cluster_dims__(1, S, 1) __launch_bounds__(192, 1)
wgc13_gemm(const unsigned char* __restrict__ wpk, u64 eb2_arg, const __grid_constant__ TmapT tmX,
           u16* __restrict__ out, int m, int N, int K, const u16* __restrict__ xg, const int* __restrict__ pe_blk) {
  if constexpr (S == 3) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int WKB = 6656;
  constexpr int XKB = BT * 128;
  constexpr int STG_TOTAL = ST * (XKB + WKB);
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  constexpr int MAXF = (NF + S - 1) / S;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  __shared__ __align__(8) u64 full[ST], empty[ST], rbar;
  constexpr int EBLK = 256;
  __shared__ __align__(128) int eblk[EBLK / 4];
  __shared__ __align__(8) u64 hbar;
  int* erng = eblk;
  int2* esm = (int2*)(eblk + 36);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, split = blockIdx.y;
  const int nkb = K >> 6;
  const int kb0 = split * nkb / S, kb1 = (split + 1) * nkb / S;
  const int nst = kb1 - kb0;
  const int f0 = split * NF / S, f1 = (split + 1) * NF / S;
  const u32 sbase = smem_u32(smem);
  const u32 wbase = sbase + ST * XKB;
  const u32 rbase = sbase + STG_TOTAL;
  constexpr int RECVB = S > 1 ? (S - 1) * MAXF * 128 * 8 : 0;
  constexpr int MAXT = 8 * MAXF;
  u32* XC = (u32*)(smem + STG_TOTAL + RECVB);
  float d[NACC];
  if (warp == 4) {
    const bool INTERLEAVED = (K >= 4096);
    const int wstride = INTERLEAVED ? (2 * WKB) : WKB;
    const unsigned char* wsrc = INTERLEAVED
        ? (wpk + (((size_t)(tile >> 1) * nkb + kb0) * 2 + (tile & 1)) * WKB)
        : (wpk + ((size_t)tile * nkb + kb0) * WKB);
    auto issue = [&](int i) {
      const int s = i % ST;
      const u32 fb = smem_u32(&full[s]);
      mbar_expect_tx(fb, WKB + XKB);
      tma_bulk_g2s(wbase + s * WKB, wsrc + (size_t)i * wstride, WKB, fb);
      tma2d(sbase + s * XKB, &tmX, (kb0 + i) * 64, 0, fb);
    };
    constexpr int P0 = ST < 2 ? ST : 2;
    if constexpr (PDL != 0) {
      if (lane == 0) {
        for (int s = 0; s < ST; s++) mbar_init(smem_u32(&full[s]), 1);
        for (int s = 0; s < ST; s++) mbar_init(smem_u32(&empty[s]), 1);
        mbar_init(smem_u32(&rbar), 1);
        mbar_init_fence();
        for (int i = 0; i < P0 && i < nst; i++) {
          mbar_expect_tx(smem_u32(&full[i]), WKB + XKB);
          tma_bulk_g2s(wbase + i * WKB, wsrc + (size_t)i * wstride, WKB, smem_u32(&full[i]));
        }
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      }
      __syncwarp();
      asm volatile("bar.arrive 2, 192;" ::: "memory");
      if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      if (lane == 0) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int i = 0; i < P0 && i < nst; i++)
          tma2d(sbase + i * XKB, &tmX, (kb0 + i) * 64, 0, smem_u32(&full[i]));
        for (int i = P0; i < nst; i++) {
          if (i >= ST) mbar_wait(smem_u32(&empty[i % ST]), ((i / ST) & 1) ^ 1);
          issue(i);
        }
      }
    } else {
      if (lane == 0) {
        for (int s = 0; s < P0; s++) mbar_init(smem_u32(&full[s]), 1);
        mbar_init_fence();
        mbar_expect_tx(smem_u32(&full[0]), WKB + XKB);
        tma_bulk_g2s(wbase, wsrc, WKB, smem_u32(&full[0]));
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
        tma2d(sbase, &tmX, kb0 * 64, 0, smem_u32(&full[0]));
        for (int i = 1; i < P0 && i < nst; i++) issue(i);
        for (int s = P0; s < ST; s++) mbar_init(smem_u32(&full[s]), 1);
        for (int s = 0; s < ST; s++) mbar_init(smem_u32(&empty[s]), 1);
        mbar_init(smem_u32(&rbar), 1);
        mbar_init_fence();
      }
      __syncwarp();
      asm volatile("bar.arrive 2, 192;" ::: "memory");
      if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      if (lane == 0) {
        for (int i = P0; i < nst; i++) {
          if (i >= ST) mbar_wait(smem_u32(&empty[i % ST]), ((i / ST) & 1) ^ 1);
          issue(i);
        }
      }
    }
    __syncwarp();
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else if (warp == 5) {
    if (lane == 0) {
      mbar_init(smem_u32(&hbar), 1);
      mbar_init_fence();
      mbar_expect_tx(smem_u32(&hbar), EBLK);
      tma_bulk_g2s(smem_u32(eblk), pe_blk + (size_t)tile * (EBLK / 4), EBLK, smem_u32(&hbar));
    }
    asm volatile("bar.sync 2, 192;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    mbar_wait(smem_u32(&hbar), 0);
    const int ne = erng[32];
    if (ne > 0) {
      if constexpr (PDL != 0) asm volatile("griddepcontrol.wait;" : "+l"(xg) :: "memory");
      const int t0 = 8 * f0, nt = max(0, min(8 * f1, m) - t0);
      for (int p = lane; p < ne * MAXT; p += 32) {
        const int e = p / MAXT, tk = p % MAXT;
        if (tk < nt) {
          const int kk = esm[e].x >> 2;
          cp_async4(smem_u32(XC + e * MAXT + tk), xg + (size_t)(t0 + tk) * K + (kk & ~1));
        }
      }
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 4, 160;" ::: "memory");
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else {
    asm volatile("bar.sync 2, 192;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x;
    const u32 eb2 = (u32)eb2_arg;
    const u32 eb = eb2 * 0x01010101u;
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
#define WGC13_STEP(AB, II, PREV) \
    { \
      const int s_ = (II) % ST; \
      mbar_wait(smem_u32(&full[s_]), ((II) / ST) & 1); \
      decode_kb13<BT <= 96>(wbase + s_ * WKB, t, eb, AB, smem_u32(&empty[((PREV) + ST) % ST]), (PREV) >= 0 && t == 0); \
      const u64 db_ = sw128_desc(sbase + s_ * XKB); \
      wgmma_rs4<BT>(d, AB, db_, db_ + 2, db_ + 4, db_ + 6); \
      if constexpr (BT > 96) { \
        wgmma_wait<1>(); \
        mbar_arrive_pred(smem_u32(&empty[((PREV) + ST) % ST]), (PREV) >= 0 && t == 0); \
      } \
    }
    int i = 0;
#pragma unroll 1
    for (; i + 1 < nst; i += 2) {
      WGC13_STEP(A0, i, i - 1)
      WGC13_STEP(A1, i + 1, i)
    }
    if (i < nst) { WGC13_STEP(A0, i, i - 1) }
    wgmma_wait<0>();
    if constexpr (S != 3) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int q = 0; q < NACC; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    if (S > 1) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (t == 0) mbar_expect_tx(smem_u32(&rbar), (S - 1) * (f1 - f0) * 128 * 8);
      if constexpr (S == 2 && (NF % 2 == 0)) {
        const u32 peer = split ^ 1;
        const u32 ra0 = mapa_u32(rbase + t * 8, peer);
        const u32 rb = mapa_u32(smem_u32(&rbar), peer);
        constexpr int F1 = NF / 2;
#pragma unroll
        for (int j = 0; j < MAXF; j++) {
          const u32 p0 = pack_bf16x2(selp_f32(split, d[4 * j], d[4 * (F1 + j)]),
                                     selp_f32(split, d[4 * j + 1], d[4 * (F1 + j) + 1]));
          const u32 p1 = pack_bf16x2(selp_f32(split, d[4 * j + 2], d[4 * (F1 + j) + 2]),
                                     selp_f32(split, d[4 * j + 3], d[4 * (F1 + j) + 3]));
          st_async_u2_ra(ra0 + j * 1024, rb, p0, p1);
        }
      } else {
#pragma unroll
        for (int f = 0; f < NF; f++) {
          int o = 0;
#pragma unroll
          for (int j = 1; j < S; j++) o += (f >= j * NF / S);
          if (o != split) {
            const int pslot = (S == 2) ? 0 : (split < o ? split : split - 1);
            st_async_u2(rbase + ((pslot * MAXF + f - o * NF / S) * 128 + t) * 8, smem_u32(&rbar), o,
                        pack_bf16x2(d[4 * f], d[4 * f + 1]), pack_bf16x2(d[4 * f + 2], d[4 * f + 3]));
          }
        }
      }
    }
    constexpr int SR = 64 + 8;
    named_bar(1, 128);
    asm volatile("bar.sync 4, 160;" ::: "memory");
    float4 av[MAXF];
#pragma unroll
    for (int j = 0; j < MAXF; j++) {
      if constexpr (S == 1 || NF == 1) {
        av[j] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
      } else if constexpr (S == 2) {
        constexpr int F1 = NF / 2;
        const int idx1 = (F1 + j < NF) ? (F1 + j) : 0;
        av[j] = make_float4(selp_f32(split, d[4 * idx1], d[4 * j]),
                            selp_f32(split, d[4 * idx1 + 1], d[4 * j + 1]),
                            selp_f32(split, d[4 * idx1 + 2], d[4 * j + 2]),
                            selp_f32(split, d[4 * idx1 + 3], d[4 * j + 3]));
      } else if constexpr (S == 3) {
        constexpr int F1 = NF / 3, F2 = (2 * NF) / 3;
        const int idx1 = (F1 + j < NF) ? (F1 + j) : 0;
        const int idx2 = (F2 + j < NF) ? (F2 + j) : 0;
        const float4 a0 = make_float4(selp_f32(split == 1, d[4 * idx1], d[4 * j]),
                                      selp_f32(split == 1, d[4 * idx1 + 1], d[4 * j + 1]),
                                      selp_f32(split == 1, d[4 * idx1 + 2], d[4 * j + 2]),
                                      selp_f32(split == 1, d[4 * idx1 + 3], d[4 * j + 3]));
        av[j] = make_float4(selp_f32(split == 2, d[4 * idx2], a0.x),
                            selp_f32(split == 2, d[4 * idx2 + 1], a0.y),
                            selp_f32(split == 2, d[4 * idx2 + 2], a0.z),
                            selp_f32(split == 2, d[4 * idx2 + 3], a0.w));
      } else {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int f = 0; f < NF; f++) {
          const int q = f == f0 + j;
          a.x = selp_f32(q, d[4 * f], a.x); a.y = selp_f32(q, d[4 * f + 1], a.y);
          a.z = selp_f32(q, d[4 * f + 2], a.z); a.w = selp_f32(q, d[4 * f + 3], a.w);
        }
        av[j] = a;
      }
      if constexpr (S > 1) asm volatile("" : "+f"(av[j].x), "+f"(av[j].y), "+f"(av[j].z), "+f"(av[j].w));
    }
    if (erng[32] > 0) {
      const int rpi = (t >> 5) * 8 + ((t & 31) >> 2);
      const int er0 = erng[rpi], er1 = erng[rpi + 1];
      const float vp = __uint_as_float(eb2 << 24);
      for (int eb_ = er0; eb_ < er1; eb_++) {
        const int2 E = esm[eb_];
        const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
        const float dv = __uint_as_float((u32)E.y << 16) - vp;
        const u32 sh = (kk & 1) ? 0u : 16u;
#pragma unroll
        for (int j = 0; j < MAXF; j++) {
          const uint2 xw = *(const uint2*)(XC + eb_ * MAXT + 8 * j + 2 * (t & 3));
          const float x0 = __uint_as_float((xw.x << sh) & 0xFFFF0000u) * dv;
          const float x1 = __uint_as_float((xw.y << sh) & 0xFFFF0000u) * dv;
          if (hi) { av[j].z += x0; av[j].w += x1; } else { av[j].x += x0; av[j].y += x1; }
        }
      }
    }
    u32 pk[MAXF][2];
#pragma unroll
    for (int j = 0; j < MAXF; j++) {
      pk[j][0] = pack_bf16x2(av[j].x, av[j].y);
      pk[j][1] = pack_bf16x2(av[j].z, av[j].w);
    }
    if (S > 1) {
      mbar_wait(smem_u32(&rbar), 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#pragma unroll
      for (int p = 0; p + 1 < S; p++)
#pragma unroll
        for (int j = 0; j < MAXF; j++) {
          const uint2 rv = *(const uint2*)(smem + STG_TOTAL + ((p * MAXF + j) * 128 + t) * 8);
          pk[j][0] = add_bf16x2(pk[j][0], rv.x);
          pk[j][1] = add_bf16x2(pk[j][1], rv.y);
        }
    }
    {
      const int l = t & 31, mi = l >> 3, r8 = l & 7;
      const int wrow = (t >> 5) * 16 + (mi & 1) * 8;
      const u32 sb0 = sbase + ((8 * (mi >> 1) + r8) * SR + wrow) * 2;
#pragma unroll
      for (int j = 0; j < MAXF; j += 2) {
        if (j + 1 < MAXF) {
          stsm_x4_t(sb0 + j * (8 * SR * 2), pk[j][0], pk[j][1], pk[j + 1][0], pk[j + 1][1]);
        } else {
          stsm_x2_t(sbase + ((8 * j + r8) * SR + wrow) * 2, pk[j][0], pk[j][1]);
        }
      }
    }
    named_bar(1, 128);
    {
      constexpr int NWV = (MAXF + 1) / 2;
      const int tl0 = t >> 3, c = t & 7;
      const u32 st_addr = sbase + (tl0 * SR + c * 8) * 2;
      const int ntok = min(8 * f1, m) - 8 * f0;
      const u32 stride16 = (u32)N * 16u;
      u16* out_base = out + (u64)(u32)(8 * f0 + tl0) * (u32)N + tile * 64 + c * 8;
      uint4 sv[NWV];
#pragma unroll
      for (int u = 0; u < NWV; u++) sv[u] = lds128u(st_addr + u * (16 * SR * 2));
#pragma unroll
      for (int u = 0; u < NWV; u++) {
        stg128_pred(out_base + (u64)(u * stride16), sv[u], u * 16 + tl0 < ntok);
      }
    }
    if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}

template <int BT, int ST, int S, int PDL = 0>
__global__ void __cluster_dims__(1, 2, 1) __launch_bounds__(320, 1)
wgc13_gemm_r2(const unsigned char* __restrict__ wpk, u64 eb2_arg, const __grid_constant__ TmapT tmX,
              u16* __restrict__ out, int m, int N, int K, const u16* __restrict__ xg,
              const int* __restrict__ pe_blk, int* __restrict__ cnt) {
  if constexpr (S == 6) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int G = S / 2;
  constexpr int BIG = 1 << 20;
  constexpr int WKB = 6656;
  constexpr int WKB2 = 2 * WKB;
  constexpr int XKB = BT * 128;
  constexpr int STG_TOTAL = ST * (WKB2 + XKB);
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  constexpr int NPAIR = (NF + 1) / 2;
  constexpr int HPAIR = NPAIR / 2;
  constexpr int HT = HPAIR * 16;
  constexpr int ZROWS = HT > (BT - HT) ? HT : (BT - HT);
  constexpr int EBLK = 256;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  __shared__ __align__(8) u64 full[ST], empty[ST], rbar0, rbar1, hbar, zbar;
  __shared__ __align__(16) int eblk[EBLK / 4];
  const int* erng = eblk;
  const int2* esm = (const int2*)(eblk + 36);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pair_tile = blockIdx.x, split = blockIdx.y;
  const int c_rank = (G > 1) ? (split & 1) : split;
  const int g = (G > 1) ? (split >> 1) : 0;
  const int own_tile = 2 * pair_tile + c_rank;
  int* const cp = cnt + own_tile;
  const int nkb = K >> 6;
  const int kb0 = split * nkb / S, kb1 = (split + 1) * nkb / S;
  const int nst = kb1 - kb0;
  const u32 sbase = smem_u32(smem);
  const u32 wbase = sbase + ST * XKB;
  const u32 rbase = sbase + STG_TOTAL;
  constexpr int RECVB = NPAIR * 128 * 16;
  constexpr int MAXT = 8 * NF;
  u32* XC = (u32*)(smem + STG_TOTAL + RECVB);
  float d[NACC];
  if (warp == 8) {
    const unsigned char* wsrc = wpk + ((size_t)pair_tile * nkb + kb0) * WKB2;
    auto issue = [&](int i) {
      const int s = i % ST;
      const u32 fb = smem_u32(&full[s]);
      mbar_expect_tx(fb, WKB2 + XKB);
      tma_bulk_g2s(wbase + s * WKB2, wsrc + (size_t)i * WKB2, WKB2, fb);
      tma2d(sbase + s * XKB, &tmX, (kb0 + i) * 64, 0, fb);
    };
    constexpr int P0 = ST < 2 ? ST : 2;
    if constexpr (PDL != 0) {
      if (lane == 0) {
        for (int s = 0; s < ST; s++) mbar_init(smem_u32(&full[s]), 1);
        for (int s = 0; s < ST; s++) mbar_init(smem_u32(&empty[s]), 2);
        mbar_init(smem_u32(&rbar0), 1);
        mbar_init(smem_u32(&rbar1), 1);
        if constexpr (G > 1) mbar_init(smem_u32(&zbar), 1);
        mbar_init_fence();
        mbar_expect_tx(smem_u32(&rbar0), HPAIR * 128 * 16);
        mbar_expect_tx(smem_u32(&rbar1), (NPAIR - HPAIR) * 128 * 16);
        for (int i = 0; i < P0 && i < nst; i++) {
          mbar_expect_tx(smem_u32(&full[i]), WKB2 + XKB);
          tma_bulk_g2s(wbase + i * WKB2, wsrc + (size_t)i * WKB2, WKB2, smem_u32(&full[i]));
        }
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      }
      __syncwarp();
      asm volatile("bar.arrive 2, 320;" ::: "memory");
      if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      if (lane == 0) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int i = 0; i < P0 && i < nst; i++)
          tma2d(sbase + i * XKB, &tmX, (kb0 + i) * 64, 0, smem_u32(&full[i]));
        for (int i = P0; i < ST && i < nst; i++) issue(i);
        if constexpr (G > 1) {
          int s = 0, par = 0;
          for (int i = ST; i < nst; i++) {
            mbar_wait(smem_u32(&empty[s]), par);
            const u32 fb = smem_u32(&full[s]);
            mbar_expect_tx(fb, WKB2 + XKB);
            tma_bulk_g2s(wbase + s * WKB2, wsrc + (size_t)i * WKB2, WKB2, fb);
            tma2d(sbase + s * XKB, &tmX, (kb0 + i) * 64, 0, fb);
            if (++s == ST) { s = 0; par ^= 1; }
          }
        } else {
          for (int i = ST; i < nst; i++) {
            mbar_wait(smem_u32(&empty[i % ST]), ((i / ST) & 1) ^ 1);
            issue(i);
          }
        }
      }
    } else {
      if (lane == 0) {
        for (int s = 0; s < P0; s++) mbar_init(smem_u32(&full[s]), 1);
        mbar_init_fence();
        mbar_expect_tx(smem_u32(&full[0]), WKB2 + XKB);
        tma_bulk_g2s(wbase, wsrc, WKB2, smem_u32(&full[0]));
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
        tma2d(sbase, &tmX, kb0 * 64, 0, smem_u32(&full[0]));
        for (int i = 1; i < P0 && i < nst; i++) issue(i);
        for (int s = P0; s < ST; s++) mbar_init(smem_u32(&full[s]), 1);
        for (int s = 0; s < ST; s++) mbar_init(smem_u32(&empty[s]), 2);
        mbar_init(smem_u32(&rbar0), 1);
        mbar_init(smem_u32(&rbar1), 1);
        if constexpr (G > 1) mbar_init(smem_u32(&zbar), 1);
        mbar_init_fence();
        mbar_expect_tx(smem_u32(&rbar0), HPAIR * 128 * 16);
        mbar_expect_tx(smem_u32(&rbar1), (NPAIR - HPAIR) * 128 * 16);
      }
      __syncwarp();
      asm volatile("bar.arrive 2, 320;" ::: "memory");
      if (lane == 0) {
        for (int i = P0; i < ST && i < nst; i++) issue(i);
      }
      if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      if (lane == 0) {
        if constexpr (G > 1) {
          int s = 0, par = 0;
          for (int i = ST; i < nst; i++) {
            mbar_wait(smem_u32(&empty[s]), par);
            const u32 fb = smem_u32(&full[s]);
            mbar_expect_tx(fb, WKB2 + XKB);
            tma_bulk_g2s(wbase + s * WKB2, wsrc + (size_t)i * WKB2, WKB2, fb);
            tma2d(sbase + s * XKB, &tmX, (kb0 + i) * 64, 0, fb);
            if (++s == ST) { s = 0; par ^= 1; }
          }
        } else {
          for (int i = ST; i < nst; i++) {
            mbar_wait(smem_u32(&empty[i % ST]), ((i / ST) & 1) ^ 1);
            issue(i);
          }
        }
      }
    }
    __syncwarp();
    if constexpr (G == 2) {
      asm volatile("bar.sync 3, 64;" ::: "memory");
      constexpr int NWV_Z = (ZROWS + 7) / 8;
      const int tid64 = lane;
      const int tlz = (g ? HT : 0) + (tid64 >> 3), cz = tid64 & 7;
      const int lim = min(g ? BT : HT, m);
      u16* zbase = out + (u64)(u32)tlz * (u32)N + own_tile * 64 + cz * 8;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int u = 0; u < NWV_Z; u++) {
        stg128_pred(zbase + (u64)(u * 8 * (u32)N), z4, tlz + u * 8 < lim);
      }
      asm volatile("bar.sync 3, 64;" ::: "memory");
      if (lane == 0) {
        __threadfence();
        const int old = atom_add_acqrel(cp, BIG + 1);
        if (old < BIG) {
          int c;
          do { c = ld_acquire(cp); } while (c < 2 * BIG && c != 0);
        }
        if (old == BIG + 1) st_relaxed(cp, 0);
        mbar_arrive(smem_u32(&zbar));
      }
    } else if constexpr (G > 2) {
      if (g == 0) {
        asm volatile("bar.sync 3, 288;" ::: "memory");
        if (lane == 0) {
          __threadfence();
          if (atom_add_acqrel(cp, BIG) == G - 1) st_relaxed(cp, 0);
        }
      } else if (lane == 0) {
        const int old = atom_add_acqrel(cp, 1);
        if (old < BIG) {
          int c;
          do { c = ld_acquire(cp); } while (c < BIG && c != 0);
        }
        if (old == BIG + G - 2) st_relaxed(cp, 0);
        mbar_arrive(smem_u32(&zbar));
      }
    }
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else if (warp == 9) {
    if ((G == 1 || g == 0) && lane == 0) {
      mbar_init(smem_u32(&hbar), 1);
      mbar_init_fence();
      mbar_expect_tx(smem_u32(&hbar), EBLK);
      tma_bulk_g2s(smem_u32(eblk), pe_blk + (size_t)own_tile * (EBLK / 4), EBLK, smem_u32(&hbar));
    }
    asm volatile("bar.sync 2, 320;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (G == 1 || g == 0) {
      mbar_wait(smem_u32(&hbar), 0);
      const int ne = erng[32];
      if (ne > 0) {
        if constexpr (PDL != 0) asm volatile("griddepcontrol.wait;" : "+l"(xg) :: "memory");
        const int nt = min(BT, m);
        for (int p = lane; p < ne * MAXT; p += 32) {
          const int e = p / MAXT, tk = p % MAXT;
          if (tk < nt) {
            const int kk = esm[e].x >> 2;
            cp_async4(smem_u32(XC + e * MAXT + tk), xg + (size_t)tk * K + (kk & ~1));
          }
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
      }
      __syncwarp();
      asm volatile("bar.arrive 4, 160;" ::: "memory");
    }
    if constexpr (G == 2) {
      asm volatile("bar.sync 3, 64;" ::: "memory");
      constexpr int NWV_Z = (ZROWS + 7) / 8;
      const int tid64 = 32 + lane;
      const int tlz = (g ? HT : 0) + (tid64 >> 3), cz = tid64 & 7;
      const int lim = min(g ? BT : HT, m);
      u16* zbase = out + (u64)(u32)tlz * (u32)N + own_tile * 64 + cz * 8;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int u = 0; u < NWV_Z; u++) {
        stg128_pred(zbase + (u64)(u * 8 * (u32)N), z4, tlz + u * 8 < lim);
      }
      asm volatile("bar.arrive 3, 64;" ::: "memory");
    }
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else {
    asm volatile("bar.sync 2, 320;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x & 127;
    const int wgi = __shfl_sync(0xffffffffu, threadIdx.x >> 7, 0);
    if constexpr (G > 2) {
      if (g == 0) {
        constexpr int NWV_Z = (BT + 31) / 32;
        const int tlz = threadIdx.x >> 3, cz = threadIdx.x & 7;
        const int ntok = min(BT, m);
        u16* zbase = out + (u64)(u32)tlz * (u32)N + own_tile * 64 + cz * 8;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int u = 0; u < NWV_Z; u++) {
          stg128_pred(zbase + (u64)(u * 32 * (u32)N), z4, u * 32 + tlz < ntok);
        }
        asm volatile("bar.arrive 3, 288;" ::: "memory");
      }
    }
    const u32 eb2 = (u32)eb2_arg;
    const u32 eb = eb2 * 0x01010101u;
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
    const u32 my_wbase = wbase + wgi * WKB;
#define WGC13_R2_STEP(AB, II, PREV) \
    { \
      const int s_ = (II) % ST; \
      mbar_wait(smem_u32(&full[s_]), ((II) / ST) & 1); \
      decode_kb13<false>(my_wbase + s_ * WKB2, t, eb, AB, 0, 0); \
      const u64 db_ = sw128_desc(sbase + s_ * XKB); \
      wgmma_rs4<BT>(d, AB, db_, db_ + 2, db_ + 4, db_ + 6); \
      wgmma_wait<1>(); \
      mbar_arrive_pred(smem_u32(&empty[((PREV) + ST) % ST]), (PREV) >= 0 && t == 0); \
    }
#define WGC13_R2_G_STEP(AB, S_CUR, PAR_CUR, S_EMP, HAS_PREV) \
    { \
      mbar_wait(smem_u32(&full[S_CUR]), PAR_CUR); \
      decode_kb13<true>(my_wbase + (S_CUR) * WKB2, t, eb, AB, smem_u32(&empty[S_EMP]), (HAS_PREV) && t == 0); \
      const u64 db_ = sw128_desc(sbase + (S_CUR) * XKB); \
      wgmma_rs4<BT>(d, AB, db_, db_ + 2, db_ + 4, db_ + 6); \
    }
    if constexpr (G > 1) {
      int i = 0, s = 0, par = 0, prev2_s = ST - 2, prev1_s = ST - 1;
#pragma unroll 1
      for (; i + 1 < nst; i += 2) {
        WGC13_R2_G_STEP(A0, s, par, prev2_s, i >= 2)
        WGC13_R2_G_STEP(A1, s + 1, par, prev1_s, i >= 1)
        prev2_s = s;
        prev1_s = s + 1;
        s += 2;
        if (s == ST) { s = 0; par ^= 1; }
      }
      if (i < nst) { WGC13_R2_G_STEP(A0, s, par, prev2_s, i >= 2) }
    } else {
      int i = 0;
#pragma unroll 1
      for (; i + 1 < nst; i += 2) {
        WGC13_R2_STEP(A0, i, i - 1)
        WGC13_R2_STEP(A1, i + 1, i)
      }
      if (i < nst) { WGC13_R2_STEP(A0, i, i - 1) }
    }
    wgmma_wait<0>();
    if constexpr (S != 6) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int q = 0; q < NACC; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (wgi != c_rank) {
      const u32 peer = c_rank ^ 1;
      const u32 ra0 = mapa_u32(rbase + t * 16, peer);
      const u32 rb0 = mapa_u32(smem_u32(&rbar0), peer);
      const u32 rb1 = mapa_u32(smem_u32(&rbar1), peer);
#pragma unroll
      for (int p = 0; p < HPAIR; p++) {
        const int f = 2 * p;
        st_async_u4_ra(ra0 + p * 2048, rb0, make_uint4(
            pack_bf16x2(d[4 * f], d[4 * f + 1]), pack_bf16x2(d[4 * f + 2], d[4 * f + 3]),
            pack_bf16x2(d[4 * f + 4], d[4 * f + 5]), pack_bf16x2(d[4 * f + 6], d[4 * f + 7])));
      }
#pragma unroll
      for (int p = HPAIR; p < NPAIR; p++) {
        const int f = 2 * p;
        const u32 p2 = (f + 1 < NF) ? pack_bf16x2(d[4 * f + 4], d[4 * f + 5]) : 0u;
        const u32 p3 = (f + 1 < NF) ? pack_bf16x2(d[4 * f + 6], d[4 * f + 7]) : 0u;
        st_async_u4_ra(ra0 + p * 2048, rb1, make_uint4(
            pack_bf16x2(d[4 * f], d[4 * f + 1]), pack_bf16x2(d[4 * f + 2], d[4 * f + 3]), p2, p3));
      }
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {
      constexpr int SR = 64 + 8;
      if (G == 1 || g == 0) asm volatile("bar.sync 4, 160;" ::: "memory");
      float4 av[NF];
#pragma unroll
      for (int f = 0; f < NF; f++) av[f] = make_float4(d[4 * f], d[4 * f + 1], d[4 * f + 2], d[4 * f + 3]);
      if ((G == 1 || g == 0) && erng[32] > 0) {
        const int rpi = (t >> 5) * 8 + ((t & 31) >> 2);
        const int er0 = erng[rpi], er1 = erng[rpi + 1];
        const float vp = __uint_as_float(eb2 << 24);
        for (int eb_ = er0; eb_ < er1; eb_++) {
          const int2 E = esm[eb_];
          const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
          const float dv = __uint_as_float((u32)E.y << 16) - vp;
          const u32 sh = (kk & 1) ? 0u : 16u;
#pragma unroll
          for (int f = 0; f < NF; f++) {
            const uint2 xw = *(const uint2*)(XC + eb_ * MAXT + 8 * f + 2 * (t & 3));
            const float x0 = __uint_as_float((xw.x << sh) & 0xFFFF0000u) * dv;
            const float x1 = __uint_as_float((xw.y << sh) & 0xFFFF0000u) * dv;
            if (hi) { av[f].z += x0; av[f].w += x1; } else { av[f].x += x0; av[f].y += x1; }
          }
        }
      }
      u32 my_pk[NF][2];
#pragma unroll
      for (int f = 0; f < NF; f++) {
        my_pk[f][0] = pack_bf16x2(av[f].x, av[f].y);
        my_pk[f][1] = pack_bf16x2(av[f].z, av[f].w);
      }
      const int l = t & 31, mi = l >> 3, r8 = l & 7;
      const int wrow = (t >> 5) * 16 + (mi & 1) * 8;
      const u32 sb0 = sbase + ((8 * (mi >> 1) + r8) * SR + wrow) * 2;
      const int tl0 = t >> 3, c = t & 7;
      const u32 st_addr = sbase + (tl0 * SR + c * 8) * 2;
      const int ntok = min(BT, m);
      const u32 stride16 = (u32)N * 16u;
      u16* out_base = out + (u64)(u32)tl0 * (u32)N + own_tile * 64 + c * 8;

      mbar_wait(smem_u32(&rbar0), 0);
      uint4 rv0[HPAIR];
#pragma unroll
      for (int p = 0; p < HPAIR; p++) rv0[p] = lds128u(rbase + (p * 128 + t) * 16);
#pragma unroll
      for (int p = 0; p < HPAIR; p++) {
        const int f = 2 * p;
        stsm_x4_t(sb0 + f * (8 * SR * 2),
                  add_bf16x2(my_pk[f][0], rv0[p].x), add_bf16x2(my_pk[f][1], rv0[p].y),
                  add_bf16x2(my_pk[f + 1][0], rv0[p].z), add_bf16x2(my_pk[f + 1][1], rv0[p].w));
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      constexpr int NWV0 = HPAIR;
      uint4 sv0[NWV0];
#pragma unroll
      for (int u = 0; u < NWV0; u++) sv0[u] = lds128u(st_addr + u * (16 * SR * 2));
      if constexpr (G > 1) {
        if (g != 0) mbar_wait(smem_u32(&zbar), 0);
#pragma unroll
        for (int u = 0; u < NWV0; u++) {
          red_add_bf16x8_pred(out_base + (u64)(u * stride16), sv0[u], u * 16 + tl0 < ntok);
        }
      } else {
#pragma unroll
        for (int u = 0; u < NWV0; u++) {
          stg128_pred(out_base + (u64)(u * stride16), sv0[u], u * 16 + tl0 < ntok);
        }
      }

      mbar_wait(smem_u32(&rbar1), 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      uint4 rv1[NPAIR - HPAIR];
#pragma unroll
      for (int p = HPAIR; p < NPAIR; p++) rv1[p - HPAIR] = lds128u(rbase + (p * 128 + t) * 16);
#pragma unroll
      for (int p = HPAIR; p < NPAIR; p++) {
        const int f = 2 * p;
        const u32 p0 = add_bf16x2(my_pk[f][0], rv1[p - HPAIR].x);
        const u32 p1 = add_bf16x2(my_pk[f][1], rv1[p - HPAIR].y);
        if (f + 1 < NF) {
          stsm_x4_t(sb0 + f * (8 * SR * 2), p0, p1,
                    add_bf16x2(my_pk[f + 1][0], rv1[p - HPAIR].z), add_bf16x2(my_pk[f + 1][1], rv1[p - HPAIR].w));
        } else {
          stsm_x2_t(sbase + ((8 * f + r8) * SR + wrow) * 2, p0, p1);
        }
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      constexpr int NWV = NPAIR;
      uint4 sv1[NWV - NWV0];
#pragma unroll
      for (int u = NWV0; u < NWV; u++) sv1[u - NWV0] = lds128u(st_addr + u * (16 * SR * 2));
      if constexpr (G > 1) {
        if (G == 2 && g == 0) mbar_wait(smem_u32(&zbar), 0);
#pragma unroll
        for (int u = NWV0; u < NWV; u++) {
          red_add_bf16x8_pred(out_base + (u64)(u * stride16), sv1[u - NWV0], u * 16 + tl0 < ntok);
        }
      } else {
#pragma unroll
        for (int u = NWV0; u < NWV; u++) {
          stg128_pred(out_base + (u64)(u * stride16), sv1[u - NWV0], u * 16 + tl0 < ntok);
        }
      }
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
}

template <int BT, int ST, int NST>
__global__ void __launch_bounds__(288, 1)
wgr13_gemm(const unsigned char* __restrict__ wpk, u64 eb_arg, const __grid_constant__ TmapT tmX,
           float* __restrict__ out, int* __restrict__ cnt, int m, int N, int K) {
  constexpr int WKB = 6656;
  constexpr int W2KB = 2 * WKB;
  constexpr int XKB = BT * 128;
  constexpr int STG = W2KB + XKB;
  constexpr int NACC = BT / 2;
  constexpr int BIG = 1 << 20;
  constexpr int SR = 64 + 4;
  constexpr bool W8_ZERO = (ST >= NST && BT <= 64);
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 full_b = sbase + ST * STG;
  const u32 empty_b = full_b + ST * 8;
  const u32 zbar_b = empty_b + ST * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, tt = blockIdx.y, split = blockIdx.z, S = gridDim.z;
  const int nkb = K >> 6;
  const int kb0 = split * NST;
  const int tok0 = tt * BT;
  int* const cp = cnt + tile * gridDim.y + tt;
  if (warp == 8) {
    const unsigned char* wsrc = wpk + ((size_t)tile * nkb + kb0) * W2KB;
    auto issue = [&](int i) {
      const int s = (ST >= NST) ? i : (i % ST);
      const u32 fb = full_b + s * 8;
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, STG);
      tma_bulk_g2s(base, wsrc + (size_t)i * W2KB, W2KB, fb);
      tma2d(base + W2KB, &tmX, (kb0 + i) * 64, tok0, fb);
    };
    constexpr int P0 = (ST >= NST && BT > 64) ? 4 : (ST < 2 ? ST : 2);
    if (lane == 0) {
      for (int s = 0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      if constexpr (ST < NST) {
        for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, 2);
      }
      mbar_init(zbar_b, 1);
      mbar_init_fence();
      for (int i = 0; i < P0 && i < NST; i++) {
        mbar_expect_tx(full_b + i * 8, STG);
        tma_bulk_g2s(sbase + i * STG, wsrc + (size_t)i * W2KB, W2KB, full_b + i * 8);
      }
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 288;" ::: "memory");
    if (lane == 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < P0 && i < NST; i++)
        tma2d(sbase + i * STG + W2KB, &tmX, (kb0 + i) * 64, tok0, full_b + i * 8);
      if constexpr (ST >= NST) {
#pragma unroll
        for (int i = P0; i < NST; i++) issue(i);
      } else {
        for (int i = P0; i < NST; i++) {
          if (i >= ST) mbar_wait(empty_b + (i % ST) * 8, ((i / ST) & 1) ^ 1);
          issue(i);
        }
      }
    }
    __syncwarp();
    if (split == 0) {
      if constexpr (W8_ZERO) {
        for (int v = lane; v < BT * 16; v += 32) {
          const int tok = tok0 + (v >> 4);
          if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + (v & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(zbar_b);
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == S - 1) st_relaxed(cp, 0);
        }
      } else {
        asm volatile("bar.sync 4, 288;" ::: "memory");
        if (lane == 0) {
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == S - 1) st_relaxed(cp, 0);
        }
      }
    } else if (lane == 0) {
      const int old = atom_add_acqrel(cp, 1);
      if (old < BIG) {
        int c;
        do { c = ld_acquire(cp); } while (c < BIG && c != 0);
      }
      if (old == BIG + S - 2) st_relaxed(cp, 0);
      mbar_arrive(zbar_b);
    }
  } else {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    const int t = threadIdx.x & 127, wgi = threadIdx.x >> 7;
    const int wgi_u = __shfl_sync(0xffffffffu, wgi, 0);
    constexpr int NWV = (BT + 15) / 16;
    const int tl0 = threadIdx.x >> 4, c = threadIdx.x & 15;
    const int ntok = min(BT, m - tok0);
    float* out_base = out + (u64)(u32)(tok0 + tl0) * 256u + tile * 64 + c * 4;
    if constexpr (!W8_ZERO) {
      if (split == 0) {
        if constexpr (NWV <= 4) {
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int u = 0; u < NWV; u++) {
            stg128_pred(out_base + u * 4096, z4, u * 16 + tl0 < ntok);
          }
        } else {
          for (int v = threadIdx.x; v < BT * 16; v += 256) {
            const int tok = tok0 + (v >> 4);
            if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + (v & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        asm volatile("bar.arrive 4, 288;" ::: "memory");
      }
    }
    const u32 eb = (u32)eb_arg;
    const u32 woff = wgi_u * WKB;
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
    if constexpr (ST >= NST) {
#pragma unroll 1
      for (int i = 0; i < NST; i += 2) {
        {
          mbar_wait(full_b + i * 8, 0);
          const u32 base_ = sbase + i * STG;
          decode_kb13<false>(base_ + woff, t, eb, A0, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
        }
        {
          mbar_wait(full_b + (i + 1) * 8, 0);
          const u32 base_ = sbase + (i + 1) * STG;
          decode_kb13<false>(base_ + woff, t, eb, A1, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
        }
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < NST; i += 2) {
        {
          const int s_ = i % ST;
          mbar_wait(full_b + s_ * 8, (i / ST) & 1);
          const u32 base_ = sbase + s_ * STG;
          decode_kb13<false>(base_ + woff, t, eb, A0, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
          mbar_arrive_pred(empty_b + ((i + ST - 1) % ST) * 8, i > 0 && t == 0);
        }
        {
          const int s_ = (i + 1) % ST;
          mbar_wait(full_b + s_ * 8, ((i + 1) / ST) & 1);
          const u32 base_ = sbase + s_ * STG;
          decode_kb13<false>(base_ + woff, t, eb, A1, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
          mbar_arrive_pred(empty_b + ((i + 1 + ST - 1) % ST) * 8, t == 0);
        }
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    if (wgi_u == 0) named_bar(1, 128);
    else named_bar(3, 128);
    constexpr int SR32 = 32 + 4;
    const u32 my_sbase = sbase + wgi_u * (BT * SR32 * 4);
    {
      const int col = t >> 2;
#pragma unroll
      for (int g = 0; g < BT / 8; g++) {
        const int tl = 8 * g + 2 * (t & 3);
        const float s0 = d[4 * g] + d[4 * g + 2];
        const float s1 = d[4 * g + 1] + d[4 * g + 3];
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(my_sbase + (tl * SR32 + col) * 4), "f"(s0) : "memory");
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(my_sbase + ((tl + 1) * SR32 + col) * 4), "f"(s1) : "memory");
      }
    }
    if (wgi_u == 0) named_bar(1, 128);
    else named_bar(3, 128);
    const int tl32 = t >> 3, c32 = t & 7;
    const u32 st_addr = my_sbase + (tl32 * SR32 + c32 * 4) * 4;
    float* out_wgi = out + (u64)(u32)(tok0 + tl32) * 256u + tile * 64 + wgi_u * 32 + c32 * 4;
    uint4 rv[NWV];
#pragma unroll
    for (int u = 0; u < NWV; u++) rv[u] = lds128u(st_addr + u * (16 * SR32 * 4));
    if (W8_ZERO || split != 0) mbar_wait(zbar_b, 0);
#pragma unroll
    for (int u = 0; u < NWV; u++) {
      int p = u * 16 + tl32 < ntok;
      asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; @q red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4}; }"
                   :: "l"(out_wgi + u * 4096), "f"(__uint_as_float(rv[u].x)), "f"(__uint_as_float(rv[u].y)),
                      "f"(__uint_as_float(rv[u].z)), "f"(__uint_as_float(rv[u].w)), "r"(p) : "memory");
    }
  }
}

template <int BT, int ST, int NST>
__global__ void __cluster_dims__(1, 1, 2) __launch_bounds__(288, 1)
wgr13_c2_gemm(const unsigned char* __restrict__ wpk, u64 eb_arg, const __grid_constant__ TmapT tmX,
              float* __restrict__ out, int* __restrict__ cnt, int m, int N, int K) {
  constexpr int WKB = 6656;
  constexpr int W2KB = 2 * WKB;
  constexpr int XKB = BT * 128;
  constexpr int STG = W2KB + XKB;
  constexpr int NACC = BT / 2;
  constexpr int BIG = 1 << 20;
  constexpr int RECVB = BT * 128;
  constexpr bool W8_ZERO = (ST >= NST && BT <= 64);
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 rbase = sbase + ST * STG;
  const u32 full_b = rbase + RECVB;
  const u32 empty_b = full_b + ST * 8;
  const u32 zbar_b = empty_b + ST * 8;
  const u32 rbar_b = zbar_b + 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, tt = blockIdx.y, split = blockIdx.z;
  const int c_rank = split & 1, g_split = split >> 1, G = gridDim.z >> 1;
  const int nkb = K >> 6;
  const int kb0 = split * NST;
  const int tok0 = tt * BT;
  int* const cp = cnt + (tile * gridDim.y + tt) * 2 + c_rank;
  if (warp == 8) {
    const unsigned char* wsrc = wpk + ((size_t)tile * nkb + kb0) * W2KB;
    auto issue = [&](int i) {
      const int s = (ST >= NST) ? i : (i % ST);
      const u32 fb = full_b + s * 8;
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, STG);
      tma_bulk_g2s(base, wsrc + (size_t)i * W2KB, W2KB, fb);
      tma2d(base + W2KB, &tmX, (kb0 + i) * 64, tok0, fb);
    };
    constexpr int P0 = (ST >= NST && BT > 64) ? 4 : (ST < 2 ? ST : 2);
    if (lane == 0) {
      for (int s = 0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      if constexpr (ST < NST) {
        for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, 2);
      }
      mbar_init(zbar_b, 1);
      mbar_init(rbar_b, 1);
      mbar_init_fence();
      mbar_expect_tx(rbar_b, RECVB);
      for (int i = 0; i < P0 && i < NST; i++) {
        mbar_expect_tx(full_b + i * 8, STG);
        tma_bulk_g2s(sbase + i * STG, wsrc + (size_t)i * W2KB, W2KB, full_b + i * 8);
      }
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 288;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (lane == 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < P0 && i < NST; i++)
        tma2d(sbase + i * STG + W2KB, &tmX, (kb0 + i) * 64, tok0, full_b + i * 8);
      if constexpr (ST >= NST) {
#pragma unroll
        for (int i = P0; i < NST; i++) issue(i);
      } else {
        for (int i = P0; i < NST; i++) {
          if (i >= ST) mbar_wait(empty_b + (i % ST) * 8, ((i / ST) & 1) ^ 1);
          issue(i);
        }
      }
    }
    __syncwarp();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (g_split == 0) {
      if constexpr (W8_ZERO) {
        for (int v = lane; v < BT * 8; v += 32) {
          const int tok = tok0 + (v >> 3);
          if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + c_rank * 32 + (v & 7) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(zbar_b);
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == G - 1) st_relaxed(cp, 0);
        }
      } else {
        asm volatile("bar.sync 4, 288;" ::: "memory");
        if (lane == 0) {
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == G - 1) st_relaxed(cp, 0);
        }
      }
    } else if (lane == 0) {
      const int old = atom_add_acqrel(cp, 1);
      if (old < BIG) {
        int c;
        do { c = ld_acquire(cp); } while (c < BIG && c != 0);
      }
      if (old == BIG + G - 2) st_relaxed(cp, 0);
      mbar_arrive(zbar_b);
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x & 127, wgi = threadIdx.x >> 7;
    const int wgi_u = __shfl_sync(0xffffffffu, wgi, 0);
    constexpr int NWV = (BT + 15) / 16;
    const int ntok = min(BT, m - tok0);
    if constexpr (!W8_ZERO) {
      if (g_split == 0) {
        for (int v = threadIdx.x; v < BT * 8; v += 256) {
          const int tok = tok0 + (v >> 3);
          if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + c_rank * 32 + (v & 7) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        asm volatile("bar.arrive 4, 288;" ::: "memory");
      }
    }
    const u32 eb = (u32)eb_arg;
    const u32 woff = wgi_u * WKB;
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
    if constexpr (ST >= NST) {
#pragma unroll 1
      for (int i = 0; i < NST; i += 2) {
        {
          mbar_wait(full_b + i * 8, 0);
          const u32 base_ = sbase + i * STG;
          decode_kb13<false>(base_ + woff, t, eb, A0, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
        }
        {
          mbar_wait(full_b + (i + 1) * 8, 0);
          const u32 base_ = sbase + (i + 1) * STG;
          decode_kb13<false>(base_ + woff, t, eb, A1, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
        }
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < NST; i += 2) {
        {
          const int s_ = i % ST;
          mbar_wait(full_b + s_ * 8, (i / ST) & 1);
          const u32 base_ = sbase + s_ * STG;
          decode_kb13<false>(base_ + woff, t, eb, A0, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
          mbar_arrive_pred(empty_b + ((i + ST - 1) % ST) * 8, i > 0 && t == 0);
        }
        {
          const int s_ = (i + 1) % ST;
          mbar_wait(full_b + s_ * 8, ((i + 1) / ST) & 1);
          const u32 base_ = sbase + s_ * STG;
          decode_kb13<false>(base_ + woff, t, eb, A1, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
          mbar_arrive_pred(empty_b + ((i + 1 + ST - 1) % ST) * 8, t == 0);
        }
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (wgi_u != c_rank) {
      const u32 peer = c_rank ^ 1;
      const u32 ra0 = mapa_u32(rbase + t * 8, peer);
      const u32 rb = mapa_u32(rbar_b, peer);
#pragma unroll
      for (int g = 0; g < BT / 8; g++) {
        const float s0 = d[4 * g] + d[4 * g + 2];
        const float s1 = d[4 * g + 1] + d[4 * g + 3];
        st_async_u2_ra(ra0 + g * 1024, rb, __float_as_uint(s0), __float_as_uint(s1));
      }
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {
      float s0[BT / 8], s1[BT / 8];
#pragma unroll
      for (int g = 0; g < BT / 8; g++) {
        s0[g] = d[4 * g] + d[4 * g + 2];
        s1[g] = d[4 * g + 1] + d[4 * g + 3];
      }
      mbar_wait(rbar_b, 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      constexpr int SR32 = 32 + 4;
      const int col = t >> 2;
#pragma unroll
      for (int g = 0; g < BT / 8; g++) {
        uint2 pv;
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(pv.x), "=r"(pv.y) : "r"(rbase + g * 1024 + t * 8));
        const float v0 = s0[g] + __uint_as_float(pv.x);
        const float v1 = s1[g] + __uint_as_float(pv.y);
        const int tl = 8 * g + 2 * (t & 3);
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(sbase + (tl * SR32 + col) * 4), "f"(v0) : "memory");
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(sbase + ((tl + 1) * SR32 + col) * 4), "f"(v1) : "memory");
      }
      named_bar(1, 128);
      const int tl32 = t >> 3, c32 = t & 7;
      const u32 st_addr = sbase + (tl32 * SR32 + c32 * 4) * 4;
      float* out_wgi = out + (u64)(u32)(tok0 + tl32) * 256u + tile * 64 + c_rank * 32 + c32 * 4;
      uint4 rv[NWV];
#pragma unroll
      for (int u = 0; u < NWV; u++) rv[u] = lds128u(st_addr + u * (16 * SR32 * 4));
      if (W8_ZERO || g_split != 0) mbar_wait(zbar_b, 0);
#pragma unroll
      for (int u = 0; u < NWV; u++) {
        int p = u * 16 + tl32 < ntok;
        asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; @q red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4}; }"
                     :: "l"(out_wgi + u * 4096), "f"(__uint_as_float(rv[u].x)), "f"(__uint_as_float(rv[u].y)),
                        "f"(__uint_as_float(rv[u].z)), "f"(__uint_as_float(rv[u].w)), "r"(p) : "memory");
      }
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
}


"""

# Exact BF16 QKV compression adapted from the owner-curated muse_bf16_proj kernel (Apache-2.0).
# Both the compressed bytes and escape bits preserve the original weights.
CG_MAX_T = 32
CG_ST = 16
CG_SPLIT = 3
CG_ESC_MAX = 125
CG_EBLK = 1280
_CG_MODULE = {}


def _cg_check(result):
    if int(result[0]) != 0:
        raise RuntimeError(f"CUDA tensor map error: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


def _cg_compress(w: torch.Tensor):
    """Lossless 12-bit packing of a bf16 [N, K] weight for wgc_gemm (format described in _CUDA_SRC).
    Returns (stream uint8 [N/64, K/64, 6144], eb int32 [N/64], escape blocks int32 [N/64, CG_EBLK / 4], max escapes
    per tile). A tile's block holds its 32 row-pair start offsets + end (33 ints), 3 pad ints, then its escapes as
    (k << 2 | hi << 1, original bf16 bits) pairs sorted by (row pair, k)."""
    n, k = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ehi = (u >> 8) & 0x7F
    sign = (u >> 15) & 1
    l8 = u & 0xFF
    t = ehi.view(n // 64, 64 * k)
    hist = torch.zeros(n // 64, 128, dtype=torch.float32, device=w.device)
    hist.scatter_add_(1, t.long(), torch.ones(t.shape, dtype=torch.float32, device=w.device))
    win = torch.nn.functional.conv1d(hist.view(n // 64, 1, 128), torch.ones(1, 1, 8, device=w.device)).squeeze(1)
    eb = win.argmax(dim=1).to(torch.int32)
    ebr = eb.repeat_interleave(64).view(n, 1)
    delta = ehi - ebr
    ok = (delta >= 0) & (delta <= 7)
    nib = torch.where(ok, sign * 8 + delta, torch.zeros_like(delta))
    l8 = torch.where(ok, l8, torch.zeros_like(l8))
    esc = (~ok).nonzero()
    nt_, kb_ = n // 64, k // 64
    # fragment order: row = 16 wi + 8 rh + g, col = 16 j + 8 ch + 2 tq + e; thread = 32 wi + 4 g + tq,
    # value v = 8 j + 2 (2 ch + rh) + e
    lv = l8.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 32)
    cv = nib.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 4, 8)
    codes = (cv[..., :4] | (cv[..., 4:] << 4)).reshape(nt_, kb_, 128, 16)
    stream = torch.stack([lv[..., :16], lv[..., 16:], codes], dim=2).to(torch.uint8).contiguous()
    stream = stream.view(nt_, kb_, 6144)
    rows, cols = esc[:, 0], esc[:, 1]
    tiles = rows // 64
    rl = rows % 64
    rp = (rl // 16) * 8 + (rl % 8)
    hi = ((rl % 16) >= 8).to(torch.int64)
    order = torch.argsort((tiles * 32 + rp) * k + cols)
    rows, cols, tiles, rp, hi = rows[order], cols[order], tiles[order], rp[order], hi[order]
    key = ((cols << 2) | (hi << 1)).to(torch.int32)
    val = u[rows, cols].to(torch.int32)
    pe = torch.cat([torch.stack([key, val], dim=1),
                    torch.zeros(2, 2, dtype=torch.int32, device=w.device)]).contiguous()
    counts = torch.bincount(tiles * 32 + rp, minlength=nt_ * 32)
    cs = torch.cumsum(counts, 0).view(nt_, 32)
    prev_end = torch.cat([torch.zeros(1, dtype=cs.dtype, device=w.device), cs[:-1, -1]]).view(nt_, 1)
    pe_off = torch.cat([prev_end, cs], dim=1).flatten().to(torch.int32).contiguous()
    per_tile = int(torch.bincount(tiles, minlength=nt_).max()) if len(tiles) else 0
    # per-tile escape block for one bulk copy: row-pair ranges (33 ints, relative), 3 pad, then the entries
    po = pe_off.view(nt_, 33).to(torch.int64)
    blk = torch.zeros(nt_, CG_EBLK // 4, dtype=torch.int32, device=w.device)
    blk[:, :33] = (po - po[:, :1]).to(torch.int32)
    if len(tiles):
        idx = torch.arange(len(tiles), device=w.device) - po[tiles, 0]
        if per_tile <= CG_ESC_MAX:
            blk[tiles, 36 + 2 * idx] = key
            blk[tiles, 37 + 2 * idx] = val
    return stream, eb, blk.contiguous(), per_tile


def _cg_tmap_x(x: torch.Tensor, box_rows: int):
    from cuda.bindings import driver
    rows, cols = x.shape
    tm = _cg_check(driver.cuTensorMapEncodeTiled(
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, driver.cuuint32_t(2), x.data_ptr(),
        [driver.cuuint64_t(cols), driver.cuuint64_t(rows)], [driver.cuuint64_t(cols * 2)],
        [driver.cuuint32_t(64), driver.cuuint32_t(box_rows)], [driver.cuuint32_t(1), driver.cuuint32_t(1)],
        driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE))
    return (ctypes.c_uint64 * 16).from_buffer_copy(bytes((ctypes.c_char * 128).from_address(int(tm.getPtr()))))



def _cg_plan(bt, n, k, st, split, epi):
    if split == 3 and bt >= 24:
        st = 12
    nf = bt // 8
    maxf = (nf + split - 1) // split
    stg = (6144 + bt * 128 + 1023) // 1024 * 1024
    recv = split * maxf * 128 * 16 if split > 1 else 0
    xc = 128 * 8 * maxf * 4
    hc = 1
    dl = maxf * 128 * 16 * hc
    smem = st * stg + recv + xc + dl + 1024
    is_o = (n == 8192 and k == 1024)
    if n <= 1024 or n == 2304 or is_o:
        rot = 0
    elif bt <= 16:
        rot = 1
    else:
        rot = 2
    return f"wgc_gemm<{bt},{st},{split},{epi},{hc},{rot}>", smem


def _cg_prepare(w, st=CG_ST, split=CG_SPLIT, epilogues=(0,)):
    n, k = w.shape
    if n % 64 or k % 64 or (k // 64) // split < 2:
        return None
    stream, eb, escapes, count = _cg_compress(w)
    if count > CG_ESC_MAX:
        return None
    import cupy as cp
    key = (st, split, epilogues, n, k)
    mod = _CG_MODULE.get(key)
    if mod is None:
        names = tuple(_cg_plan(bt, n, k, st, split, ep)[0]
                      for bt in range(8, CG_MAX_T + 1, 8) for ep in epilogues)
        mod = cp.RawModule(code=CG_SRC, options=("-std=c++17", "-arch=sm_90a"), name_expressions=names)
        _CG_MODULE[key] = mod
    plans = {}
    for bt in range(8, CG_MAX_T + 1, 8):
        for ep in epilogues:
            name, smem = _cg_plan(bt, n, k, st, split, ep)
            fn = mod.get_function(name)
            fn.max_dynamic_shared_size_bytes = smem
            plans[(bt, ep)] = (fn, smem, split)
    return stream, eb, escapes, plans, n, k


def _cg_launch(x, packed, out, pw=None, stats=None, epi=None, residual=None, alpha=None, beta=None, pdl=False):
    w, eb, escapes, plans, n, k = packed
    m = x.shape[0]
    bt = (m + 7) // 8 * 8
    if epi is None:
        epi = 3 if pw is not None else 0
    fn, smem, split = plans[(bt, epi)]
    tm = _cg_tmap_x(x, bt)
    vals = [ctypes.c_uint64(w.data_ptr()), ctypes.c_uint64(eb.data_ptr()), tm,
            ctypes.c_uint64(out.data_ptr()), ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k),
            ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(escapes.data_ptr()),
            ctypes.c_uint64(pw.data_ptr() if pw is not None else 0),
            ctypes.c_uint64(stats.data_ptr() if stats is not None else 0),
            ctypes.c_uint64(residual.data_ptr() if residual is not None else 0),
            ctypes.c_uint64(alpha.data_ptr() if alpha is not None else 0),
            ctypes.c_uint64(beta.data_ptr() if beta is not None else 0)]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    if pdl:
        cfg, attrs = _cluster_config(fn, (n // 64, split, 1), (320, 1, 1), smem, stream, 1, True)
        err = _libcuda().cuLaunchKernelEx(ctypes.byref(cfg), ctypes.c_void_p(fn.kernel.ptr), params, None)
    else:
        err = _libcuda().cuLaunchKernel(ctypes.c_void_p(fn.kernel.ptr), n // 64, split, 1, 320, 1, 1, smem,
                                       ctypes.c_void_p(stream), params, None)
    if err:
        raise RuntimeError(f"compressed projection launch failed ({err})")


def _pack_sw128(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    v = w.view(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device).view(64, 1)
    c = torch.arange(8, device=w.device).view(1, 8)
    idx = (c ^ (r % 8)).view(1, 1, 64, 8, 1).expand(n // 64, k // 64, 64, 8, 8)
    return torch.gather(v, 3, idx).contiguous()


def _wgmma_ss_src(n):
    nreg = n // 2
    regs = ", ".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"template <> DEV void wgmma_ss<{n}>(float* d, u64 da, u64 db) {{\n"
            f"  asm volatile(\"{{\\n wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, "
            f"%{nreg}, %{nreg + 1}, 1, 1, 1, 0, 0;\\n}}\"\n               : {outs} : \"l\"(da), \"l\"(db));\n}}\n")



def _wgmma_rs4_src(n):
    nreg = n // 2
    dregs = ", ".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    body = "wgmma.fence.sync.aligned;\\n"
    for j in range(4):
        a = ", ".join(f"%{nreg + 4 * j + q}" for q in range(4))
        body += f" wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dregs}}}, {{{a}}}, %{nreg + 16 + j}, 1, 1, 1, 0;\\n"
    body += " wgmma.commit_group.sync.aligned;"
    ins = ", ".join([f'"r"(A[{j}][{q}])' for j in range(4) for q in range(4)] + [f'"l"(db{j})' for j in range(4)])
    return (f"template <> DEV void wgmma_rs4<{n}>(float* d, const u32 (&A)[4][4], u64 db0, u64 db1, u64 db2, u64 db3) {{\n"
            f"  asm volatile(\"{{\\n{body}\\n}}\" : {outs} : {ins} : \"memory\");\n}}\n")


WGC13_ESC_MAX = 14
WGC13_EBLK = 256


def _compress13(w: torch.Tensor):
    n, k = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ehi = (u >> 8) & 0x7F
    sign = (u >> 15) & 1
    l8 = u & 0xFF
    hist = torch.bincount(ehi.flatten(), minlength=128)
    eb = max(range(0, 113), key=lambda e: int(hist[e:e + 16].sum()))
    delta = ehi - eb
    ok = (delta >= 0) & (delta <= 15)
    nib = torch.where(ok, delta, torch.zeros_like(delta))
    l8 = torch.where(ok, l8, torch.zeros_like(l8))
    sgn = torch.where(ok, sign, torch.zeros_like(sign))
    esc = (~ok).nonzero()
    nt_, kb_ = n // 64, k // 64
    lv = l8.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 32)
    cv = nib.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 4, 8)
    codes = (cv[..., :4] | (cv[..., 4:] << 4)).reshape(nt_, kb_, 128, 16)
    main_stream = torch.stack([lv[..., :16], lv[..., 16:], codes], dim=2).to(torch.uint8).reshape(nt_, kb_, 6144)
    sv = sgn.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 8, 4)
    g_idx = torch.arange(8, device=w.device).view(1, 1, 1, 8, 1)
    b_idx = torch.arange(4, device=w.device).view(1, 1, 1, 1, 4)
    shifts = (7 - g_idx) + 8 * b_idx
    sb = (sv << shifts).sum(dim=(-1, -2)).to(torch.int32)
    sb_bytes = sb.view(torch.uint8).reshape(nt_, kb_, 512)
    stream = torch.cat([main_stream, sb_bytes], dim=-1).contiguous()
    rows, cols = esc[:, 0], esc[:, 1]
    tiles = rows // 64
    rl = rows % 64
    rp = (rl // 16) * 8 + (rl % 8)
    hi = ((rl % 16) >= 8).to(torch.int64)
    order = torch.argsort((tiles * 32 + rp) * k + cols)
    rows, cols, tiles, rp, hi = rows[order], cols[order], tiles[order], rp[order], hi[order]
    key = ((cols << 2) | (hi << 1)).to(torch.int32)
    val = u[rows, cols].to(torch.int32)
    counts = torch.bincount(tiles * 32 + rp, minlength=nt_ * 32)
    cs = torch.cumsum(counts, 0).view(nt_, 32)
    prev_end = torch.cat([torch.zeros(1, dtype=cs.dtype, device=w.device), cs[:-1, -1]]).view(nt_, 1)
    pe_off = torch.cat([prev_end, cs], dim=1).flatten().to(torch.int32).contiguous()
    per_tile = int(torch.bincount(tiles, minlength=nt_).max()) if len(tiles) else 0
    po = pe_off.view(nt_, 33).to(torch.int64)
    blk = torch.zeros(nt_, WGC13_EBLK // 4, dtype=torch.int32, device=w.device)
    blk[:, :33] = (po - po[:, :1]).to(torch.int32)
    if len(tiles) and per_tile <= WGC13_ESC_MAX:
        idx = torch.arange(len(tiles), device=w.device) - po[tiles, 0]
        blk[tiles, 36 + 2 * idx] = key
        blk[tiles, 37 + 2 * idx] = val
    return stream, eb, blk.contiguous(), per_tile


def _cg13_plan(layer: str, bt: int, n: int, k: int, pdl: int = 0):
    nf = bt // 8
    if layer == "unpooler" and n == 8192 and bt >= 88:
        kind, st, s = "r2", 6, 2
    elif layer == "qkv_gate" and bt >= 88:
        kind, st, s = "r2", 6, 6
    elif layer == "pooler" and bt >= 104:
        kind, st, s = "r2", 6, 4
    elif layer in ("o", "unpooler"):
        kind, st, s = "r1", 8, 1
    elif layer == "pooler":
        kind, st, s = "r1", 8, 2
    elif layer == "qkv_gate":
        kind, st, s = "r1", 8, 3
    else:
        return None
    if kind == "r2":
        recv = ((nf + 1) // 2) * 128 * 16
        xc = (WGC13_ESC_MAX + 1) * bt * 4
        smem = st * (bt * 128 + 2 * 6656) + recv + xc + 1024
        return f"wgc13_gemm_r2<{bt},{st},{s},{pdl}>", (n // 128, s), 320, smem, 2
    maxf = (nf + s - 1) // s
    recv = (s - 1) * maxf * 128 * 8 if s > 1 else 0
    xc = (WGC13_ESC_MAX + 1) * 8 * maxf * 4
    smem = st * (bt * 128 + 6656) + recv + xc + 1024
    return f"wgc13_gemm<{bt},{st},{s},{pdl}>", (n // 64, s), 192, smem, s


def _cg13_prepare(layer: str, w: torch.Tensor, pdls=(0,), cnt: torch.Tensor = None):
    import cupy as cp
    n, k = w.shape
    stream13, eb13, pe_blk13, per_tile13 = _compress13(w)
    if per_tile13 > WGC13_ESC_MAX:
        return None
    if layer in ("unpooler", "qkv_gate", "pooler") and n >= 2304:
        stream13 = stream13.view(n // 128, 2, k // 64, 6656).permute(0, 2, 1, 3).contiguous()
    if cnt is None:
        cnt = torch.zeros(128, dtype=torch.int32, device=w.device)
    if layer == "unpooler" and n == 1024:
        smem_u8 = 8 * (7168 + 8 * 128) + 2 * 8 * 16 * 16 + 1024
        nm_u8 = "wgc13_u8_gemm<8,8,8,2>"
        key = ("cg13_u8", nm_u8)
        mod = _CG_MODULE.get(key)
        if mod is None:
            mod = cp.RawModule(code=CG_SRC, options=("-std=c++17", "-arch=sm_90a"), name_expressions=(nm_u8,))
            _CG_MODULE[key] = mod
        fn = mod.get_function(nm_u8)
        fn.max_dynamic_shared_size_bytes = smem_u8
        return stream13, int(eb13), pe_blk13, cnt, {(8, 1): (fn, (16, 8), 288, smem_u8, 8)}, n, k
    bts = range(40, 129, 8)
    key = ("cg13", layer, n, k, pdls)
    mod = _CG_MODULE.get(key)
    if mod is None:
        names = tuple(_cg13_plan(layer, bt, n, k, pd)[0] for bt in bts for pd in pdls)
        mod = cp.RawModule(code=CG_SRC, options=("-std=c++17", "-arch=sm_90a"), name_expressions=names)
        _CG_MODULE[key] = mod
    plans = {}
    for bt in bts:
        for pd in pdls:
            name, grid, threads, smem, cl = _cg13_plan(layer, bt, n, k, pd)
            fn = mod.get_function(name)
            fn.max_dynamic_shared_size_bytes = smem
            plans[(bt, pd)] = (fn, grid, threads, smem, cl)
    return stream13, int(eb13), pe_blk13, cnt, plans, n, k



def _cgemv_compress(w: torch.Tensor):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo, hi = bits & 0xFF, bits >> 8
    sgn, pair = hi >> 7, hi & 0x7F
    hist = torch.bincount(pair.flatten(), minlength=128)
    eb = max(range(0, 121), key=lambda e: int(hist[e:e + 8].sum()))
    c = pair - eb
    inwin = (c >= 0) & (c <= 7)
    code = torch.where(inwin, (sgn << 3) | c, sgn << 3)
    dec = (torch.where(inwin, hi, (sgn << 7) | eb) << 8) | lo
    esc = (~inwin).nonzero()
    escapes = (esc[:, 0], esc[:, 1], bits[~inwin], dec[~inwin])
    lo_b = lo.view(n, k // 256, 32, 4, 2).permute(0, 1, 2, 4, 3).reshape(n, k // 256, 256)
    cd = code.view(n, k // 256, 32, 8).to(torch.int64)
    word = sum(cd[..., i] << (4 * i) for i in range(8))
    nib_b = (word.unsqueeze(-1) >> torch.tensor([0, 8, 16, 24], device=w.device)) & 0xFF
    packed = torch.cat([lo_b, nib_b.reshape(n, k // 256, 128)], dim=2).to(torch.uint8).contiguous()
    return packed, eb, escapes


def _cgemv_escape_table(escapes, n, r):
    rows, ks, orig, dec = escapes
    cta = rows // r
    order = torch.argsort(cta, stable=True)
    rows, ks, orig, dec, cta = rows[order], ks[order], orig[order], dec[order], cta[order]
    counts = torch.bincount(cta, minlength=n // r)
    max_c = int(counts.max().item()) if len(counts) else 0
    ec = max(32, (max_c + 31) // 32 * 32)
    cs = torch.cumsum(counts, 0)
    starts = torch.cat([torch.zeros(1, dtype=cs.dtype, device=rows.device), cs[:-1]])
    idx = torch.arange(len(cta), device=rows.device) - starts[cta]
    ex = ks.to(torch.int64) | ((rows % r).to(torch.int64) << 16)
    ey = orig.to(torch.int64) | (dec.to(torch.int64) << 16)
    ex = torch.where(ex >= 2**31, ex - 2**32, ex).to(torch.int32)
    ey = torch.where(ey >= 2**31, ey - 2**32, ey).to(torch.int32)
    ents = torch.zeros((n // r, ec, 2), dtype=torch.int32, device=rows.device)
    if len(cta):
        ents[cta, idx, 0] = ex
        ents[cta, idx, 1] = ey
    return ec, ents.view(-1, 2).contiguous()


def _cgemv_pack_ldg(packed, n_cta, nq, nw):
    p = packed.view(n_cta, nq, 4, nw, 384).permute(0, 1, 3, 2, 4)
    lo = p[..., :256].view(n_cta, nq, nw, 4, 32, 8)
    lo0 = torch.cat([lo[:, :, :, 0], lo[:, :, :, 1]], dim=-1)
    lo1 = torch.cat([lo[:, :, :, 2], lo[:, :, :, 3]], dim=-1)
    nb = p[..., 256:].view(n_cta, nq, nw, 4, 32, 4).permute(0, 1, 2, 4, 3, 5).reshape(n_cta, nq, nw, 32, 16)
    return torch.stack([lo0, lo1, nb], dim=3).contiguous()


def _cgemv_prepare(layer: str, planes):
    import cupy as cp
    n, k = planes[0].shape
    comps = [_cgemv_compress(w) for w in planes]
    hl = len(planes)
    packed = torch.stack([c[0] for c in comps], 1).reshape(n * hl, k // 256, 384).contiguous()
    escapes = tuple(torch.cat([c[2][0] * hl + h for h, c in enumerate(comps)]) if i == 0 else
                    torch.cat([c[2][i] for c in comps]) for i in range(4))
    if layer == "qkv_gate":
        r_ldg, nw_ldg = 9, 8
        ec, ents = _cgemv_escape_table(escapes, n * hl, r_ldg * hl)
        name = f"cgemv_ldg_qkv<{r_ldg},{hl},{k},{nw_ldg},{ec},2>"
        pk_ldg = _cgemv_pack_ldg(packed, n // r_ldg, r_ldg * hl, nw_ldg)
        packed.copy_(pk_ldg.view_as(packed))
        grid, threads = n // r_ldg, (nw_ldg + 1) * 32
    elif layer == "o":
        r_ldg = 32
        ec, ents = _cgemv_escape_table(escapes, n, r_ldg)
        name = f"cgemv_ldg_o_epi1<{r_ldg},{ec}>"
        pk_ldg = _cgemv_pack_ldg(packed, n // r_ldg, r_ldg, 1)
        packed.copy_(pk_ldg.view_as(packed))
        grid, threads = n // r_ldg, 17 * 32
    elif layer == "unpool_s":
        r_ldg, nw_ldg = 8, 4
        ec, ents = _cgemv_escape_table(escapes, n, r_ldg)
        name = f"cgemv_ldg_unpool_epi2<{r_ldg},{ec}>"
        pk_ldg = _cgemv_pack_ldg(packed, n // r_ldg, r_ldg, nw_ldg)
        packed.copy_(pk_ldg.view_as(packed))
        grid, threads = n // r_ldg, 17 * 32
    else:
        ec, ents = _cgemv_escape_table(escapes, n * hl, hl)
        name = f"cgemv_ldg_router16<{ec}>"
        pk_ldg = _cgemv_pack_ldg(packed.view(n, 64, 384), n, 1, 16)
        packed.copy_(pk_ldg.view_as(packed))
        grid, threads = n, 17 * 32
    key = ("cgemv", name)
    mod = _CG_MODULE.get(key)
    if mod is None:
        mod = cp.RawModule(code=CG_SRC, options=("-std=c++17", "-arch=sm_90a"), name_expressions=(name,))
        _CG_MODULE[key] = mod
    fn = mod.get_function(name)
    return fn, grid, threads, packed, int(comps[0][1]), int(comps[-1][1]), ents


def _cgemv_launch(x: torch.Tensor, plan, out: torch.Tensor, pdl: bool = False,
                  pw=None, stats=None, residual=None, alpha=None, beta=None):
    fn, grid, threads, packed, eb0, eb1, ents = plan
    if stats is not None and pw is None:
        vals = [ctypes.c_uint64(packed.data_ptr()), ctypes.c_uint64(x.data_ptr()),
                ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(ents.data_ptr()),
                ctypes.c_int(eb0), ctypes.c_uint64(stats.data_ptr()),
                ctypes.c_uint64(residual.data_ptr()), ctypes.c_uint64(alpha.data_ptr()),
                ctypes.c_uint64(beta.data_ptr())]
    elif stats is not None and pw is not None:
        vals = [ctypes.c_uint64(packed.data_ptr()), ctypes.c_uint64(x.data_ptr()),
                ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(ents.data_ptr()),
                ctypes.c_int(eb0), ctypes.c_uint64(pw.data_ptr()),
                ctypes.c_uint64(stats.data_ptr()), ctypes.c_uint64(residual.data_ptr()),
                ctypes.c_uint64(alpha.data_ptr()), ctypes.c_uint64(beta.data_ptr())]
    else:
        vals = [ctypes.c_uint64(packed.data_ptr()), ctypes.c_uint64(x.data_ptr()),
                ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(ents.data_ptr()),
                ctypes.c_int(eb0), ctypes.c_int(eb1)]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    if pdl:
        cfg, attrs = _cluster_config(fn, (grid, 1, 1), (threads, 1, 1), 0, stream, 1, True)
        err = _libcuda().cuLaunchKernelEx(ctypes.byref(cfg), ctypes.c_void_p(fn.kernel.ptr), params, None)
    else:
        err = _libcuda().cuLaunchKernel(ctypes.c_void_p(fn.kernel.ptr), grid, 1, 1, threads, 1, 1, 0,
                                       ctypes.c_void_p(stream), params, None)
    if err:
        raise RuntimeError(f"cgemv launch failed ({err})")


def _norm_res_pdl(mode: int, s: torch.Tensor, b: torch.Tensor, al: torch.Tensor, be: torch.Tensor,
                  w: torch.Tensor, pw: torch.Tensor, pdl: bool = True):
    import cupy as cp
    key = ("norm_res_pdl",)
    mod = _CG_MODULE.get(key)
    if mod is None:
        mod = cp.RawModule(code=CG_SRC, options=("-std=c++17", "-arch=sm_90a"),
                           name_expressions=("norm_res_pdl_kernel<0>", "norm_res_pdl_kernel<1>"))
        _CG_MODULE[key] = mod
    fn = mod.get_function(f"norm_res_pdl_kernel<{mode}>")
    tokens = s.shape[0]
    s_out = torch.empty((tokens, 8192), dtype=torch.float32, device=s.device)
    out = torch.empty((tokens, 8192), dtype=torch.bfloat16, device=s.device)
    vals = [ctypes.c_uint64(s.data_ptr()), ctypes.c_uint64(b.data_ptr()),
            ctypes.c_uint64(al.data_ptr()), ctypes.c_uint64(be.data_ptr()),
            ctypes.c_uint64(w.data_ptr()), ctypes.c_uint64(pw.data_ptr() if pw is not None else 0),
            ctypes.c_uint64(s_out.data_ptr()), ctypes.c_uint64(out.data_ptr())]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    if pdl:
        cfg, attrs = _cluster_config(fn, (tokens, 1, 1), (512, 1, 1), 0, stream, 1, True)
        err = _libcuda().cuLaunchKernelEx(ctypes.byref(cfg), ctypes.c_void_p(fn.kernel.ptr), params, None)
    else:
        err = _libcuda().cuLaunchKernel(ctypes.c_void_p(fn.kernel.ptr), tokens, 1, 1, 512, 1, 1, 0,
                                       ctypes.c_void_p(stream), params, None)
    if err:
        raise RuntimeError(f"norm_res_pdl launch failed ({err})")
    return out, s_out


def _cg13_launch(x: torch.Tensor, packed, out: torch.Tensor, pw=None, stats=None, epi=None,
                 residual=None, alpha=None, beta=None, pdl: bool = False):
    stream13, eb13, pe_blk13, cnt, plans, n, k = packed
    m = x.shape[0]
    bt = (m + 7) // 8 * 8
    pd = 1 if pdl else 0
    fn, grid, threads, smem, cl = plans[(bt, pd)]
    tm = _cg_tmap_x(x, bt)
    if n == 1024 and bt == 8:
        vals = [ctypes.c_uint64(stream13.data_ptr()), ctypes.c_uint64(eb13), tm,
                ctypes.c_uint64(out.data_ptr()), ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k),
                ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(pe_blk13.data_ptr()),
                ctypes.c_uint64(pw.data_ptr() if pw is not None else 0),
                ctypes.c_uint64(stats.data_ptr() if stats is not None else 0),
                ctypes.c_uint64(residual.data_ptr() if residual is not None else 0),
                ctypes.c_uint64(alpha.data_ptr() if alpha is not None else 0),
                ctypes.c_uint64(beta.data_ptr() if beta is not None else 0)]
    elif threads == 320:
        vals = [ctypes.c_uint64(stream13.data_ptr()), ctypes.c_uint64(eb13), tm,
                ctypes.c_uint64(out.data_ptr()), ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k),
                ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(pe_blk13.data_ptr()),
                ctypes.c_uint64(cnt.data_ptr())]
    else:
        vals = [ctypes.c_uint64(stream13.data_ptr()), ctypes.c_uint64(eb13), tm,
                ctypes.c_uint64(out.data_ptr()), ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k),
                ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(pe_blk13.data_ptr())]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    if pdl:
        cfg, attrs = _cluster_config(fn, (grid[0], grid[1], 1), (threads, 1, 1), smem, stream, 1, True)
        err = _libcuda().cuLaunchKernelEx(ctypes.byref(cfg), ctypes.c_void_p(fn.kernel.ptr), params, None)
    else:
        err = _libcuda().cuLaunchKernel(ctypes.c_void_p(fn.kernel.ptr), grid[0], grid[1], 1, threads, 1, 1, smem,
                                       ctypes.c_void_p(stream), params, None)
    if err:
        raise RuntimeError(f"wgc13 launch failed ({err})")

CG_SRC = CG_SRC.replace("template <> DEV void wgmma_rs4<8>",
                        "".join(_wgmma_ss_src(n) for n in range(136, 257, 8))
                        + "".join(_wgmma_rs4_src(n) for n in range(40, 129, 8))
                        + "template <> DEV void wgmma_rs4<8>")


WGR_MAX_M = 512
WG_MAX_T = 256
QKV_WG_MAX_T = 192
POOLER_WG_MAX_T = 200
_LT_RANGES = {
    "pooler": [(201, 256, (0, 66, 18, 35, 2, 0))],
    "qkv_gate": [(193, 208, (1, 66, 134, 35, 9, 0)), (241, 256, (1, 66, 124, 35, 2, 0))],
    "unpooler": [(241, 256, (0, 66, 20, 35, 5, 6))],
}
ROUTER_SIDE_256 = False
_LT_WS_BYTES = 4 << 20


def _lt_setup(state, weights):
    lt = ctypes.CDLL("libcublasLt.so.13")
    lt.cublasLtMatmul.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_size_t, ctypes.c_void_p]
    handle = ctypes.c_void_p()
    if lt.cublasLtCreate(ctypes.byref(handle)) != 0:
        state["_lt_plans"] = {}
        return
    state["_lt"] = lt
    state["_lt_handle"] = handle
    state["_lt_ws"] = torch.empty(_LT_WS_BYTES, dtype=torch.uint8, device=weights["qkv_gate"].device)
    state["_lt_scalars"] = (ctypes.c_float(1.0), ctypes.c_float(0.0))
    plans = {}
    state["_lt_plans"] = plans
    for layer, ranges in _LT_RANGES.items():
        w = state["dense"][layer]
        n, k = w.shape
        if any(cfg[0] == 0 for _, _, cfg in ranges):
            state[f"{layer}_wt"] = w.t().contiguous()
        for m0, m1, cfg in ranges:
            transa, algo_id, tile, stages, cluster, custom = cfg
            for m in range(m0, m1 + 1):
                desc = ctypes.c_void_p()
                lt.cublasLtMatmulDescCreate(ctypes.byref(desc), 68, 0)
                for attr, val in ((3, transa), (4, 0)):
                    v = ctypes.c_int32(val)
                    lt.cublasLtMatmulDescSetAttribute(desc, attr, ctypes.byref(v), 4)
                lays = []
                a_shape = (k, n, k) if transa else (n, k, n)
                for rows, cols, ld in (a_shape, (k, m, k), (n, m, n)):
                    lay = ctypes.c_void_p()
                    lt.cublasLtMatrixLayoutCreate(ctypes.byref(lay), 14, ctypes.c_uint64(rows),
                                                  ctypes.c_uint64(cols), ctypes.c_int64(ld))
                    lays.append(lay)
                algo = (ctypes.c_uint64 * 8)()
                lt.cublasLtMatmulAlgoInit(handle, 68, 0, 14, 14, 14, 14, algo_id, algo)
                for attr, val, ct in ((1, tile, ctypes.c_uint32), (6, stages, ctypes.c_uint32),
                                      (2, 1, ctypes.c_int32), (8, cluster, ctypes.c_uint16),
                                      (5, custom, ctypes.c_uint32)):
                    v = ct(val)
                    lt.cublasLtMatmulAlgoConfigSetAttribute(algo, attr, ctypes.byref(v), ctypes.sizeof(v))
                result = (ctypes.c_uint8 * 96)()
                ok = (lt.cublasLtMatmulAlgoCheck(handle, desc, lays[0], lays[1], lays[2], lays[2], algo, result) == 0
                      and int.from_bytes(bytes(result[64:72]), "little") <= _LT_WS_BYTES)
                if ok:
                    w_ptr = w.data_ptr() if transa else state[f'{layer}_wt'].data_ptr()
                    plans[(layer, m)] = (desc, lays, algo, w_ptr)
                else:
                    for lay in lays:
                        lt.cublasLtMatrixLayoutDestroy(lay)
                    lt.cublasLtMatmulDescDestroy(desc)


def _launch_lt(state, layer, x, m, n):
    desc, (la, lb, lc), algo, w_ptr = state["_lt_plans"][(layer, m)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    alpha, beta = state["_lt_scalars"]
    if state["_lt"].cublasLtMatmul(
            state["_lt_handle"], desc, ctypes.byref(alpha), w_ptr, la, x.data_ptr(), lb,
            ctypes.byref(beta), out.data_ptr(), lc, out.data_ptr(), lc, ctypes.byref(algo),
            state["_lt_ws"].data_ptr(), _LT_WS_BYTES, torch.cuda.current_stream().cuda_stream) != 0:
        raise RuntimeError("cuBLASLt matmul failed")
    return out


def _wg_plan_bt(bt, s, kb=1, max_st=8, epi=0, pdl=0):
    nf = bt // 8
    maxf = (((nf + s - 1) // s + 1) & ~1)
    recv = (s - 1) * maxf * 128 * 8 if s > 1 else 0
    stg = kb * (64 * 128 + bt * 128)
    if s == 3 and bt > 96:
        max_st = min(max_st, 7)
    elif s == 2 and bt > 96:
        max_st = min(max_st, 6)
    elif s == 1 and bt > 96:
        max_st = min(max_st, 7)
    st = min(max_st, (225 * 1024 - recv) // stg)
    box_h = (8 * maxf) if s > 1 else bt
    return f"wg_gemm<{bt},{kb},{st},{s},{epi},{pdl}>", st * stg + recv + 1280, box_h


def _wg_prepare(w: torch.Tensor, split: int, kb: int = 1, max_st: int = 8, epilogues=(0,), pdls=(0,), max_t: int = WG_MAX_T):
    import cupy as cp
    n, k = w.shape
    wpk = _pack_sw128(w)
    bts = tuple(bt for bt in range(136, max_t + 1, 8))
    key = ("wg_tma2d", split, kb, max_st, epilogues, pdls, max_t)
    mod = _CG_MODULE.get(key)
    if mod is None:
        names = tuple(_wg_plan_bt(bt, split, kb, max_st, ep, pd)[0]
                      for bt in bts for ep in epilogues for pd in pdls
                      if ep == 0 or bt <= GEMV_MAX_T)
        mod = cp.RawModule(code=CG_SRC, options=("-std=c++17", "-arch=sm_90a"), name_expressions=names)
        _CG_MODULE[key] = mod
    plans = {}
    for bt in bts:
        for ep in epilogues:
            if ep != 0 and bt > GEMV_MAX_T:
                continue
            for pd in pdls:
                name, smem, box_h = _wg_plan_bt(bt, split, kb, max_st, ep, pd)
                fn = mod.get_function(name)
                fn.max_dynamic_shared_size_bytes = smem
                plans[(bt, ep, pd)] = (fn, smem, split, box_h)
    return wpk, plans, n, k


def _wg_launch(x: torch.Tensor, packed, out: torch.Tensor, pw=None, stats=None, epi=None,
               residual=None, alpha=None, beta=None, pdl: bool = False):
    wpk, plans, n, k = packed
    m = x.shape[0]
    bt = (m + 7) // 8 * 8
    if epi is None:
        epi = 3 if pw is not None else 0
    pd = 1 if pdl else 0
    fn, smem, split, box_h = plans[(bt, epi, pd)]
    tm = _cg_tmap_x(x, bt)
    tm_out = _cg_tmap_x(out, box_h)
    vals = [ctypes.c_uint64(wpk.data_ptr()), tm, tm_out, ctypes.c_uint64(out.data_ptr()),
            ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k)]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    if pdl:
        cfg, attrs = _cluster_config(fn, (n // 64, split, 1), (160, 1, 1), smem, stream, 1, True)
        err = _libcuda().cuLaunchKernelEx(ctypes.byref(cfg), ctypes.c_void_p(fn.kernel.ptr), params, None)
    else:
        err = _libcuda().cuLaunchKernel(ctypes.c_void_p(fn.kernel.ptr), n // 64, split, 1, 160, 1, 1, smem,
                                       ctypes.c_void_p(stream), params, None)
    if err:
        raise RuntimeError(f"wg_gemm launch failed ({err})")


def _compress13_router_rh(hi_w: torch.Tensor, lo_w: torch.Tensor):
    n, k = hi_w.shape
    nt_, kb_ = (n * 2) // 64, k // 64
    ls, ns, ss, ebs = [], [], [], []
    for w in (hi_w, lo_w):
        u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        ehi = (u >> 8) & 0x7F
        sign = (u >> 15) & 1
        l8 = u & 0xFF
        hist = torch.bincount(ehi.flatten(), minlength=128)
        eb = max(range(0, 113), key=lambda e: int(hist[e:e + 16].sum()))
        delta = ehi - eb
        ok = (delta >= 0) & (delta <= 15)
        if not bool(ok.all()):
            return None, 0, False
        ls.append(l8.view(nt_, 4, 1, 8, k))
        ns.append(delta.view(nt_, 4, 1, 8, k))
        ss.append(sign.view(nt_, 4, 1, 8, k))
        ebs.append(int(eb))
    l8 = torch.cat(ls, dim=2)
    nib = torch.cat(ns, dim=2)
    sgn = torch.cat(ss, dim=2)
    lv = l8.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 32)
    cv = nib.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 4, 8)
    codes = (cv[..., :4] | (cv[..., 4:] << 4)).reshape(nt_, kb_, 128, 16)
    main_stream = torch.stack([lv[..., :16], lv[..., 16:], codes], dim=2).to(torch.uint8).reshape(nt_, kb_, 6144)
    sv = sgn.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 8, 4)
    g_idx = torch.arange(8, device=hi_w.device).view(1, 1, 1, 8, 1)
    b_idx = torch.arange(4, device=hi_w.device).view(1, 1, 1, 1, 4)
    shifts = (7 - g_idx) + 8 * b_idx
    sb = (sv << shifts).sum(dim=(-1, -2)).to(torch.int32)
    sb_bytes = sb.view(torch.uint8).reshape(nt_, kb_, 512)
    stream = torch.cat([main_stream, sb_bytes], dim=-1).view(n // 64, 2, kb_, 6656).permute(0, 2, 1, 3).contiguous()
    eb_mixed = (ebs[0] * 0x00000101) | (ebs[1] * 0x01010000)
    return stream, eb_mixed, True


def _wgr_plan_m(m: int, use13: bool = False):
    n, k = 256, 8192
    if use13 and m <= 192:
        t = 1 if m <= 16 else 2
        bt = (-(-m // t) + 7) // 8 * 8
        s = 32 // t
        nst = (k // 64) // s
        stg = 2 * 6656 + bt * 128
        st = min(nst, 10, (226 * 1024 - bt * 128) // stg)
        smem = max(120 * 1024, st * stg + bt * 128 + 1024, 2 * bt * 36 * 4 + 1024)
        kname = f"wgr13_gemm<{bt},{st},{nst}>"
        return kname, (n // 64, t, s), smem, bt, True
    t = 1 if m <= 16 else (2 if m <= 192 else 4)
    bt = (-(-m // t) + 7) // 8 * 8
    s = 32 // t
    nst = (k // 64) // s
    ps = 1
    stg = 2 * 64 * 128 + bt * 128
    st = min(nst, 12 if bt == 8 else (9 if m <= 256 else 7), (226 * 1024) // stg)
    smem = max(120 * 1024, st * stg + 1024, 2 * bt * 36 * 4 + 1024)
    return f"wgr_gemm<{bt},{st},{nst},{ps}>", (n // 64, t, s), smem, bt, False


def _wgr_prepare(hi: torch.Tensor, lo: torch.Tensor):
    import cupy as cp
    w_rh16 = torch.cat([hi.view(8, 4, 1, 8, 8192), lo.view(8, 4, 1, 8, 8192)], dim=2).reshape(512, 8192)
    wpk = _pack_sw128(w_rh16).view(4, 2, 128, 64, 8, 8).permute(0, 2, 1, 3, 4, 5).contiguous()
    cnt = torch.zeros(128, dtype=torch.int32, device=hi.device)
    mask_r = (lo == 0) & (hi != 0)
    hi_rn = torch.where(mask_r, (hi.view(torch.int16) - 1).view(torch.bfloat16), hi)
    lo_rn = ((hi.float() + lo.float()) - hi_rn.float()).to(torch.bfloat16)
    s13, eb13, use13 = _compress13_router_rh(hi_rn, lo_rn)
    wgr13 = (s13, eb13) if use13 else None
    m_plans = {}
    variants = {}
    for m in range(1, WGR_MAX_M + 1):
        kname, grid, smem, bt, is13 = _wgr_plan_m(m, use13=use13)
        m_plans[m] = (kname, grid, smem, bt, is13)
        variants[kname] = max(variants.get(kname, 0), smem)
    key = ("wgr_rh_v3", tuple(sorted(variants.items())))
    mod = _CG_MODULE.get(key)
    if mod is None:
        mod = cp.RawModule(code=CG_SRC, options=("-std=c++17", "-arch=sm_90a"), name_expressions=tuple(variants.keys()))
        _CG_MODULE[key] = mod
    fns = {}
    for kname, smem in variants.items():
        fn = mod.get_function(kname)
        fn.max_dynamic_shared_size_bytes = smem
        fns[kname] = fn
    plans = {m: (fns[kname], grid, smem, bt, is13) for m, (kname, grid, smem, bt, is13) in m_plans.items()}
    return wpk, cnt, plans, wgr13


def _wgr_launch(x: torch.Tensor, wgr, out: torch.Tensor, pdl: bool = True):
    wpk, cnt, plans, wgr13 = wgr
    m, k = x.shape
    n = 256
    fn, grid, smem, bt, is13 = plans[m]
    tm = _cg_tmap_x(x, bt)
    if is13:
        wpk13, eb13 = wgr13
        vals = [ctypes.c_uint64(wpk13.data_ptr()), ctypes.c_uint64(eb13), tm,
                ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(cnt.data_ptr()),
                ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k)]
    else:
        vals = [ctypes.c_uint64(wpk.data_ptr()), tm, ctypes.c_uint64(out.data_ptr()),
                ctypes.c_uint64(cnt.data_ptr()), ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k)]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    if pdl:
        cfg, attrs = _cluster_config(fn, grid, (288, 1, 1), smem, stream, 1, True)
        err = _libcuda().cuLaunchKernelEx(ctypes.byref(cfg), ctypes.c_void_p(fn.kernel.ptr), params, None)
    else:
        err = _libcuda().cuLaunchKernel(ctypes.c_void_p(fn.kernel.ptr), grid[0], grid[1], grid[2], 288, 1, 1, smem,
                                       ctypes.c_void_p(stream), params, None)
    if err:
        raise RuntimeError(f"wgr_gemm launch failed ({err})")


def _res_vectors(weights):
    """fp32 per-column vectors of the two residual boundaries: SGLang's residual coefficients and the (1 + w) gains."""
    v = {}
    for name, key in (("1", "attn_residual_gate"), ("2", "ffn_residual_gate")):
        gate = _residual(weights[key])
        v["al" + name] = gate._alpha.float().reshape(-1).contiguous()
        v["be" + name] = gate._beta.float().reshape(-1).contiguous()
    for name in ("pre_ffn_norm", "post_ffn_norm", "next_pre_attn_norm"):
        v[name] = (1.0 + weights[name].float()).contiguous()
    return v


# CUTLASS 4.5 (BSD-3-Clause), owner-curated SM90 ping-pong pooler.
CUTLASS_PP_MIN_M, CUTLASS_PP_MAX_M = 201, 256
_CUTLASS_PP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"
using namespace cute;
using TileShape = Shape<_64, _128, _64>;
using ClusterShape = Shape<_1, _1, _1>;
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, cutlass::layout::RowMajor, 8,
    cutlass::bfloat16_t, cutlass::layout::RowMajor, 8, cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Main = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, cutlass::bfloat16_t, cutlass::layout::RowMajor, 8,
    cutlass::bfloat16_t, cutlass::layout::ColumnMajor, 8, float, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, cutlass::gemm::PersistentScheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

static Gemm::Arguments make_args(int M, int N, int K, void* a, void* b, void* d) {
  using G = Gemm::GemmKernel;
  return Gemm::Arguments{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
      {reinterpret_cast<cutlass::bfloat16_t*>(a), cutlass::make_cute_packed_stride(G::StrideA{}, make_shape(M, K, 1)),
       reinterpret_cast<cutlass::bfloat16_t*>(b), cutlass::make_cute_packed_stride(G::StrideB{}, make_shape(N, K, 1))},
      {{1.0f, 0.0f}, nullptr, cutlass::make_cute_packed_stride(G::StrideC{}, make_shape(M, N, 1)),
       reinterpret_cast<cutlass::bfloat16_t*>(d), cutlass::make_cute_packed_stride(G::StrideD{}, make_shape(M, N, 1))}};
}

int64_t workspace_size(int64_t M, int64_t N, int64_t K) {
  return static_cast<int64_t>(Gemm::get_workspace_size(make_args(M, N, K, nullptr, nullptr, nullptr)));
}

void gemm(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  Gemm op;
  auto args = make_args(x.size(0), w.size(0), x.size(1), x.data_ptr(), w.data_ptr(), out.data_ptr());
  auto s = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(op.can_implement(args) == cutlass::Status::kSuccess, "cutlass: cannot implement");
  TORCH_CHECK(op.initialize(args, ws.numel() ? ws.data_ptr() : nullptr, s) == cutlass::Status::kSuccess, "cutlass: init");
  TORCH_CHECK(op.run(s) == cutlass::Status::kSuccess, "cutlass: run");
}
"""


def _build_cutlass_pp():
    import flashinfer
    from torch.utils.cpp_extension import load_inline

    root = os.path.join(os.path.dirname(flashinfer.__file__), "data", "cutlass")
    return load_inline(
        name="muse_decode_cutlass_pp",
        cpp_sources="int64_t workspace_size(int64_t, int64_t, int64_t);\n"
                    "void gemm(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);",
        cuda_sources=_CUTLASS_PP_SRC, functions=["workspace_size", "gemm"],
        extra_include_paths=[f"{root}/include", f"{root}/tools/util/include"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr",
                           "-DNDEBUG"])


def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state_cnt = torch.zeros(128, dtype=torch.int32, device=device)
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "qkv_p": _repack_bf16(weights["qkv_gate"]),
        "qkv_cgemv": _cgemv_prepare("qkv_gate", [weights["qkv_gate"]]),
        "qkv_cg": _cg_prepare(weights["qkv_gate"]),
        "qkv_cg13": _cg13_prepare("qkv_gate", weights["qkv_gate"], pdls=(0,)),
        "qkv_wg": _wg_prepare(weights["qkv_gate"], split=3, max_t=QKV_WG_MAX_T),
        "pooler_p": _repack_bf16(weights["pooler"]),
        "pooler_c": _compress_bf16_gv(weights["pooler"]),
        "pooler_cg": _cg_prepare(weights["pooler"], st=16, split=2, epilogues=(0, 3)),
        "pooler_cg13": _cg13_prepare("pooler", weights["pooler"], pdls=(0,), cnt=state_cnt),
        "pooler_wg": _wg_prepare(weights["pooler"], split=2, epilogues=(0,), max_t=POOLER_WG_MAX_T),
        # router hi/lo BF16 split, row block rb = hi rows 32 rb .. 32 rb + 31, then the same lo rows
        "router_hl_p": _repack_bf16(torch.stack([hi.view(8, 32, HIDDEN), lo.view(8, 32, HIDDEN)], 1).reshape(512, HIDDEN)),
        "router_cgemv": _cgemv_prepare("router", [hi, lo]),
        "router_wgr": _wgr_prepare(hi, lo),
        "router_bias": weights["router_bias"].float().contiguous(),
        "o_p": _repack_bf16(weights["o"]),
        "o_cgemv": _cgemv_prepare("o", [weights["o"]]),
        "o_cg": _cg_prepare(weights["o"], st=16, split=1, epilogues=(1,)),
        "o_cg13": _cg13_prepare("o", weights["o"], pdls=(1,), cnt=state_cnt),
        "o_wg": _wg_prepare(weights["o"], split=1, epilogues=(0,), pdls=(1,)),
        "unpool_p": _repack_bf16(weights["unpooler"]),
        "unpool_cg": _cg_prepare(weights["unpooler"], st=16, split=1, epilogues=(2,)),
        "unpool_cg13": _cg13_prepare("unpooler", weights["unpooler"], pdls=(0, 1), cnt=state_cnt),
        "unpool_wg": _wg_prepare(weights["unpooler"], split=1, epilogues=(0,), pdls=(1,)),
        "unpool_s_p": _repack_bf16(weights["unpooler"][:UNPOOL_SLICE]),
        "unpool_s_cg": _cg_prepare(weights["unpooler"][:UNPOOL_SLICE].contiguous(), st=8, split=8, epilogues=(2,)),
        "unpool_s_cgemv": _cgemv_prepare("unpool_s", [weights["unpooler"][:UNPOOL_SLICE].contiguous()]),
        "unpool_s_cg13": _cg13_prepare("unpooler", weights["unpooler"][:UNPOOL_SLICE].contiguous(), pdls=(1,), cnt=state_cnt),
        "res": _res_vectors(weights),
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "router_hl_t": torch.cat([hi, lo], 0).t().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        "moe": _moe_bank(weights),
        "side_stream": torch.cuda.Stream(device),
        "empty_f32": torch.empty(0, dtype=torch.float32, device=device),
        "empty_i32": torch.empty(0, dtype=torch.int32, device=device),
        "inv_freq": inv_freq.contiguous(),
        "inv_freq0": torch.zeros(32, dtype=torch.float32, device=device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn),
    }
    del freqs
    _lt_setup(state, weights)
    if any(("pooler", m) not in state["_lt_plans"] for m in range(CUTLASS_PP_MIN_M, CUTLASS_PP_MAX_M + 1)):
        state["cutlass_pooler"] = _build_cutlass_pp()
        pn, pk = weights["pooler"].shape
        pws = max(state["cutlass_pooler"].workspace_size(m, pn, pk)
                  for m in (CUTLASS_PP_MIN_M, CUTLASS_PP_MAX_M))
        state["cutlass_pooler_ws"] = torch.empty((pws,), device=device, dtype=torch.uint8)
    if ATTN_SHARED:
        _attn_module()
    torch.cuda.synchronize()
    return state


def _attention_fallback(data, state, cfg):
    """qkv epilogue path: split-KV decode kernel for single-token steps, FA3 otherwise; bf16 [T, 1024]."""
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    window, page = cfg["window"], cfg["page_size"]
    q8, gate = _front(data, state, cfg)
    if length == 1 and page & (page - 1) == 0:
        return _attn_decode(q8, gate, data, cfg)
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q8.view(FP8).view(tokens, hq, d),
        k_cache=data["k_cache"],
        v_cache=data["v_cache"],
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    return state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    small = tokens <= GEMV_MAX_T
    dev = data["stream"].device
    window = cfg["window"]
    page = cfg["page_size"]
    if ATTN_SHARED and _attn_supported(cfg):
        if tokens <= QKV_WG_MAX_T:
            qkv = torch.empty((tokens, (2 * hq + 2 * hkv) * d), dtype=torch.bfloat16, device=dev)
            if tokens == 1 and state["qkv_cgemv"] is not None:
                _cgemv_launch(data["attn_input"], state["qkv_cgemv"], qkv)
            elif tokens <= CG_MAX_T and state["qkv_cg"] is not None:
                _cg_launch(data["attn_input"], state["qkv_cg"], qkv)
            elif tokens <= 128 and state["qkv_cg13"] is not None:
                _cg13_launch(data["attn_input"], state["qkv_cg13"], qkv)
            elif tokens > CG_MAX_T and state["qkv_wg"] is not None:
                _wg_launch(data["attn_input"], state["qkv_wg"], qkv)
            else:
                _ext().gemv(data["attn_input"], state["qkv_p"], qkv, qkv.shape[1], HIDDEN, QKV_SPLIT, QKV_CPS,
                            state["empty_f32"], state["empty_f32"], _gemv_kw(tokens, "qkv"))
        elif ("qkv_gate", tokens) in state["_lt_plans"]:
            qkv = _launch_lt(state, "qkv_gate", data["attn_input"], tokens, (2 * hq + 2 * hkv) * d)
        else:
            qkv = _gemm(data["attn_input"], dense["qkv_gate"])
        o = _attn_shared(qkv, data, cfg, state)
    else:
        o = _attention_fallback(data, state, cfg)
    res = state["res"]
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    if small:
        # o projection with the attention boundary's row sums, then the boundary as an elementwise pass
        attn_output = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)  # all-reduce: identity
        st1 = torch.empty((HIDDEN // 64, tokens, 4), dtype=torch.float32, device=dev)
        c2 = torch.empty((8, tokens), dtype=torch.float32, device=dev)
        osplit = OPROJ_SPLIT if tokens > 8 else 1
        if tokens <= CG_MAX_T and state["o_cg"] is not None:
            _cg_launch(o, state["o_cg"], attn_output, stats=st1, epi=1, residual=data["stream"],
                       alpha=res["al1"], beta=res["be1"], pdl=tokens <= PDL_OPROJ_MAX_T)
        elif tokens <= WG_MAX_T and state["o_wg"] is not None:
            _wg_launch(o, state["o_wg"], attn_output, stats=st1, epi=1, residual=data["stream"],
                       alpha=res["al1"], beta=res["be1"], pdl=True)
        else:
            _ext().gemv_stats(o, state["o_p"], attn_output, HIDDEN, hq * d, osplit, GEMV_CPS, 1, data["stream"], res["al1"],
                              res["be1"], res["al1"], st1, tokens <= PDL_OPROJ_MAX_T, _gemv_kw(tokens, "oproj"))
        stream = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
        ffn_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
        router_input = state["empty_f32"] if split_router else torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
        _ext().boundary(0, data["stream"], attn_output, st1, res["al1"], res["be1"], res["pre_ffn_norm"], res["al2"],
                        stream, ffn_input, router_input, c2)
    else:
        if tokens <= 128 and state["o_cg13"] is not None:
            attn_output = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
            _cg13_launch(o, state["o_cg13"], attn_output, pdl=True)
        elif tokens <= WG_MAX_T and state["o_wg"] is not None:
            attn_output = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
            _wg_launch(o, state["o_wg"], attn_output, epi=0, pdl=True)
        else:
            attn_output = _gemm(o, dense["o"])  # all-reduce: identity
        # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
        if tokens > 128 and tokens <= WG_MAX_T and split_router:
            ffn_input, stream = _norm_res_pdl(0, data["stream"], attn_output, res["al1"], res["be1"], res["pre_ffn_norm"], None, pdl=True)
            router_input = None
        else:
            ffn_input, stream, router_input = state["attn_boundary"](
                data["stream"], attn_output, branch_dtype=torch.bfloat16,
                router_dtype=None if split_router else torch.float32)
    # The router runs on a side stream, overlapping the pooler on the main one; routing runs in the experts' prep.
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    # T > WGR_MAX_M: hi | lo partial logits from one GEMM, summed by the routing kernel
    logits = torch.empty((tokens, N_EXPERTS * (1 if tokens <= WGR_MAX_M else 2)), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
    v14 = MOE_MW and MOE_V14 and state["moe"]["mw"] is not None
    plan = _mw_plan(tokens, dev) if MOE_MW and not v14 and state["moe"]["mw"] is not None else None
    side_stream.wait_stream(main_stream)
    if 1 < tokens <= POOLER_WG_MAX_T:
        with torch.cuda.stream(side_stream):
            if split_router or state["router_wgr"] is not None:
                _wgr_launch(ffn_input, state["router_wgr"], logits)
            else:
                _ext().router_logits(router_input, state["router"], ffn_input, state["router_hl_p"], logits, 0, 0)
            if plan is not None and tokens <= 8:
                _mw_prep(plan, topk_ids, topk_weights, data["local_start"], logits, state["router_bias"])
            else:
                _ext().route(logits, state["router_bias"], topk_ids, topk_weights,
                             state["empty_i32"])
                if plan is not None:
                    _mw_prep(plan, topk_ids, topk_weights, data["local_start"], state["empty_f32"], state["router_bias"])
    elif POOLER_WG_MAX_T < tokens <= WGR_MAX_M:
        _wgr_launch(ffn_input, state["router_wgr"], logits)
        side_stream.wait_stream(main_stream)
    pre_stats = None
    if tokens <= GEMV_MAX_T:
        expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        if v14 and PRENORM_FOLD and _mw14_variant(tokens) not in MW14_CH8:  # no room in the 8-token-chunk variants
            # pooler output times the pre-expert norm's (1 + w), with row sums of squares: the experts apply the
            # norm's per-token scale after their first GEMM
            pre_stats = torch.empty((D_EXPERT // 64, tokens), dtype=torch.float32, device=dev)
            _pooler_gemv(ffn_input, state, expert_input, state["moe"]["pre_w"], pre_stats, _gemv_kw(tokens, "pooler"))
        else:
            _pooler_gemv(ffn_input, state, expert_input, state["empty_f32"], state["empty_f32"], _gemv_kw(tokens, "pooler"))
    elif tokens <= 128 and state["pooler_cg13"] is not None:
        expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _cg13_launch(ffn_input, state["pooler_cg13"], expert_input)
    elif tokens <= POOLER_WG_MAX_T and state["pooler_wg"] is not None:
        expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _wg_launch(ffn_input, state["pooler_wg"], expert_input)
    elif ("pooler", tokens) in state["_lt_plans"]:
        expert_input = _launch_lt(state, "pooler", ffn_input, tokens, D_EXPERT)
    elif CUTLASS_PP_MIN_M <= tokens <= CUTLASS_PP_MAX_M:
        expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        state["cutlass_pooler"].gemm(ffn_input, dense["pooler"], expert_input, state["cutlass_pooler_ws"])
    else:
        expert_input = _gemm(ffn_input, dense["pooler"])
    if not (1 < tokens <= POOLER_WG_MAX_T):
        with torch.cuda.stream(side_stream):
            if tokens <= GEMV_MAX_T:
                if tokens == 1 and state["router_cgemv"] is not None:
                    _cgemv_launch(ffn_input, state["router_cgemv"], logits, pdl=True)
                elif split_router:
                    _wgr_launch(ffn_input, state["router_wgr"], logits)
                else:
                    _ext().router_logits(router_input, state["router"], ffn_input, state["router_hl_p"], logits, 0, 0)
            elif tokens > WGR_MAX_M:
                torch.mm(ffn_input, state["router_hl_t"], out_dtype=torch.float32, out=logits)
            if plan is not None and tokens <= 8:  # one token per warp of the prep CTA
                _mw_prep(plan, topk_ids, topk_weights, data["local_start"], logits, state["router_bias"])
            else:
                _ext().route(logits, state["router_bias"], topk_ids, topk_weights,
                             state["empty_i32"])
                if plan is not None:
                    _mw_prep(plan, topk_ids, topk_weights, data["local_start"], state["empty_f32"], state["router_bias"])
    main_stream.wait_stream(side_stream)
    # all-reduce: identity
    if v14:
        expert_output = _mw14_run(expert_input, topk_ids, topk_weights, data["local_start"], state["moe"], pre_stats)
    elif plan is not None:
        expert_output = _mw_run(plan, expert_input, state["moe"])
    else:
        expert_output = _moe(expert_input, topk_ids, topk_weights, data["local_start"], state)
    if small:
        # unpooler (this GPU's slice up to 8 tokens; the all-gather's zeros stay implicit) with the FFN boundary's row
        # sums, then the boundary as an elementwise pass
        nb = UNPOOL_SLICE if tokens <= SLICED_UNPOOL_MAX_TOKENS else HIDDEN
        ffn_output = torch.empty((tokens, nb), dtype=torch.float32, device=dev)
        use_u_cgemv = tokens == 1 and state["unpool_s_cgemv"] is not None
        use_u8_13 = not use_u_cgemv and tokens <= SLICED_UNPOOL_MAX_TOKENS and state["unpool_s_cg13"] is not None
        st2 = torch.empty((128 if (use_u_cgemv or use_u8_13) else (nb // 64), tokens, 4), dtype=torch.float32, device=dev)
        if use_u_cgemv:
            _cgemv_launch(expert_output, state["unpool_s_cgemv"], ffn_output, pdl=True, pw=res["post_ffn_norm"],
                          stats=st2, residual=stream, alpha=res["al2"], beta=res["be2"])
        elif use_u8_13:
            _cg13_launch(expert_output, state["unpool_s_cg13"], ffn_output, res["post_ffn_norm"], st2, epi=2,
                         residual=stream, alpha=res["al2"], beta=res["be2"], pdl=tokens <= PDL_UNPOOL_MAX_T)
        elif tokens <= SLICED_UNPOOL_MAX_TOKENS and state["unpool_s_cg"] is not None:
            _cg_launch(expert_output, state["unpool_s_cg"], ffn_output, res["post_ffn_norm"], st2, epi=2,
                       residual=stream, alpha=res["al2"], beta=res["be2"], pdl=tokens <= PDL_UNPOOL_MAX_T)
        elif 8 < tokens <= CG_MAX_T and state["unpool_cg"] is not None:
            _cg_launch(expert_output, state["unpool_cg"], ffn_output, res["post_ffn_norm"], st2, epi=2,
                       residual=stream, alpha=res["al2"], beta=res["be2"], pdl=tokens <= PDL_UNPOOL_MAX_T)
        elif tokens > CG_MAX_T and state["unpool_wg"] is not None:
            _wg_launch(expert_output, state["unpool_wg"], ffn_output, res["post_ffn_norm"], st2, epi=2,
                       residual=stream, alpha=res["al2"], beta=res["be2"], pdl=tokens <= PDL_UNPOOL_MAX_T)
        else:
            _ext().gemv_stats(expert_output, state["unpool_s_p"] if nb == UNPOOL_SLICE else state["unpool_p"], ffn_output, nb,
                              D_EXPERT, 8 if nb == UNPOOL_SLICE else UNPOOL_SPLIT, GEMV_CPS, 2, stream, res["al2"], res["be2"],
                              res["post_ffn_norm"], st2, tokens <= PDL_UNPOOL_MAX_T, _gemv_kw(tokens, "unpool"))
        stream_out = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
        next_attn_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
        _ext().boundary(1, stream, ffn_output, st2, res["al2"], res["be2"], res["next_pre_attn_norm"], res["al2"],
                        stream_out, next_attn_input, state["empty_f32"], c2)
        return next_attn_input, stream_out, topk_ids
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    elif tokens <= 128 and state["unpool_cg13"] is not None:
        ffn_output = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
        _cg13_launch(expert_output, state["unpool_cg13"], ffn_output, pdl=True)
    elif ("unpooler", tokens) in state["_lt_plans"]:
        ffn_output = _launch_lt(state, "unpooler", expert_output, tokens, HIDDEN)
    elif tokens <= WG_MAX_T and state["unpool_wg"] is not None:
        ffn_output = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
        _wg_launch(expert_output, state["unpool_wg"], ffn_output, epi=0, pdl=True)
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"])

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids
