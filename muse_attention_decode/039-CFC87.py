# okc: problem=muse_attention_decode
# resubmission of d43d0dcd3f3a, 2026-11-01 (comment only)
"""Fused gated attention decode for a paged FP8 KV cache (H200).

One split-KV kernel does QK-norm (+RoPE), the new tokens' FP8 cache write, and the attention
with FP8 mma.sync (m16n8k32, E4M3 queries/keys, E4M3 probabilities like FA3 with a 2^8 offset);
a second kernel merges the split partials and applies rmsnorm(attn) * sigmoid(gate)."""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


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
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void cp_async16(uint32_t dst, const void* src, int src_size) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_size));
}
DEVI void cp_async4(uint32_t dst, const void* src, int src_size) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_size));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

DEVI float ex2(float x) { float y; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

DEVI uint32_t pack_e4m3x4(float a0, float a1, float a2, float a3) {
    // byte0=a0, byte1=a1, byte2=a2, byte3=a3
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(a1), "f"(a0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(a3), "f"(a2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEVI uint16_t pack_e4m3x2(float a0, float a1) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(a1), "f"(a0));
    return r;
}

DEVI void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
DEVI uint32_t mapa(uint32_t a, uint32_t rank) {
    uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
DEVI void st_dsmem4(uint32_t a, float4 v) {
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEVI void st_dsmem4u(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    asm volatile("st.shared::cluster.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
DEVI float2 ld_dsmem2(uint32_t a) {
    float2 v; asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v;
}

DEVI void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEVI void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
DEVI void cmb_init(uint32_t a) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(a) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
DEVI void cmb_expect(uint32_t a, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
DEVI void cmb_wait0(uint32_t a) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done) : "r"(a), "r"(0) : "memory");
}
DEVI void st_async4f(uint32_t a, uint32_t mb, float4 v) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
                 :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mb) : "memory");
}
DEVI void st_async4u(uint32_t a, uint32_t mb, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
                 :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w), "r"(mb) : "memory");
}
DEVI uint32_t pack_bf2(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }

struct Params {   // fields read first (prologue chains) share the first 64 bytes of the parameter bank
    int pt_stride;
    int page_size;
    int window;
    int hq, hkv;
    int nsplit;
    float score_scale;       // sm_scale * qk_factor * log2(e)
    int pad_;
    const int* seq_lens;
    const int* page_table;
    const __nv_bfloat16* qkv;
    const float* k_scale;
    const float* v_scale;
    const int64_t* positions;
    const int64_t* cache_loc;
    uint8_t* k_cache;
    uint8_t* v_cache;
    const float* inv_freq;   // nullptr: no rope
    float* ws_o;             // [R][NSP][64]
    float2* ws_ml;           // [R][NSP]
};

// Partials of this CTA are in smem part[ROWS][68] = {m, l, -, -, o[64]} (row = token*16 + head-in-pair).
// The cluster (csize CTAs along the split axis) merges them through DSMEM: rank k merges rows
// k, k+C, ... (one warp per row).  If the cluster spans every split the final output is written, else
// one merged partial per cluster goes to the workspace for the combine kernel.
// gate of this warp's first output row, prefetched at kernel start
template <int ROWS, int L>
DEVI __nv_bfloat162 load_gate(const Params& p, int C, int b, int hp, int warp, int lane) {
    __nv_bfloat162 g2 = __floats2bfloat162_rn(0.f, 0.f);
    if (C > 1 && p.nsplit == C) {
        const int r = (int)cluster_rank() + C * warp;
        if (r < ROWS)
            g2 = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + r / 16) * (2 * p.hq + 2 * p.hkv) * 64 +
                                                         (p.hq + 2 * p.hkv) * 64 + (hp * 16 + (r & 15)) * 64 + 2 * lane);
    }
    return g2;
}

template <int ROWS, int L>
DEVI void cluster_epilogue(const Params& p, int C, __nv_bfloat16* outp, const float* part, float* recv, int b, int hp, int s, int warp, int lane, __nv_bfloat162 g2, float vsc) {
    // push model: every CTA stores its partial of row r into recv[(r / C) * C + rank] of the CTA owning r
    // (rank r % C); after the cluster barrier each owner merges from its own smem.
    const int rank = (int)cluster_rank();
    const bool final_out = (p.nsplit == C);
    const int qkv_stride = (2 * p.hq + 2 * p.hkv) * 64;
    __syncthreads();
    const uint32_t rbase = smem_u32(recv);
    for (int i = threadIdx.x; i < ROWS * 17; i += 256) {
        const int r = i / 17, q = i - r * 17;
        const float4 v = reinterpret_cast<const float4*>(part + r * 68)[q];
        const int owner = r % C, slot = (r / C) * C + rank;
        st_dsmem4(mapa(rbase + (slot * 68 + q * 4) * 4, owner), v);
    }
    cluster_sync();
    for (int it = warp; rank + C * it < ROWS; it += 8) {
        const int r = rank + C * it;
        const float* rv = recv + it * C * 68;
        float2 ml[16], ov[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c < C) {
                ml[c] = *reinterpret_cast<const float2*>(rv + c * 68);
                ov[c] = *reinterpret_cast<const float2*>(rv + c * 68 + 4 + 2 * lane);
            }
        }
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < 16; ++c) if (c < C) M = fmaxf(M, ml[c].x);
        float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c < C) {
                float w = (ml[c].x == -INFINITY) ? 0.f : ex2(ml[c].x - M);
                l += w * ml[c].y; a0 += w * ov[c].x; a1 += w * ov[c].y;
            }
        }
        const int R = (b * L + r / 16) * p.hq + hp * 16 + (r & 15);
        if (final_out) {
            __nv_bfloat162 gg = g2;
            if (it != warp)
                gg = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + r / 16) * qkv_stride +
                                                             (p.hq + 2 * p.hkv) * 64 + (hp * 16 + (r & 15)) * 64 + 2 * lane);
            float inv = vsc / l;
            a0 *= inv; a1 *= inv;
            float ss = a0 * a0 + a1 * a1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            float g0 = 1.f / (1.f + __expf(-__bfloat162float(gg.x)));
            float g1 = 1.f / (1.f + __expf(-__bfloat162float(gg.y)));
            __nv_bfloat162 res;
            res.x = __float2bfloat16(a0 * rn * g0);
            res.y = __float2bfloat16(a1 * rn * g1);
            *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)R * 64 + 2 * lane) = res;
        } else {
            const int NSPc = p.nsplit / C;
            const int cid = s / C;
            *reinterpret_cast<float2*>(p.ws_o + ((size_t)R * NSPc + cid) * 64 + 2 * lane) = make_float2(a0, a1);
            if (lane == 0) p.ws_ml[(size_t)R * NSPc + cid] = make_float2(M, l);
        }
    }
}

template <int ROWS, int L, int NW>
DEVI void cluster_epi_n(const Params& p, int C, __nv_bfloat16* outp, const float* part, float* recv, int b, int hp, int s, int warp, int lane, __nv_bfloat162 g2, float vsc, uint32_t cmb, const float* part1 = nullptr, int redoff = 0) {
    // push model: every CTA stores its partial of row r into recv[(r / C) * C + rank] of the CTA owning r
    // (rank r % C); after the cluster barrier each owner merges from its own smem.
    const int rank = (int)cluster_rank();
    const bool final_out = (p.nsplit == C);
    const int qkv_stride = (2 * p.hq + 2 * p.hkv) * 64;
    if (part1 == nullptr) __syncthreads();
    const uint32_t rbase = smem_u32(recv);
    if (threadIdx.x == 0) cmb_expect(cmb, (uint32_t)((ROWS - rank + C - 1) / C) * C * 144u);
    cl_wait();   // every CTA's mbarrier is initialised
    for (int i = threadIdx.x; i < ROWS * 9; i += NW * 32) {
        const int r = i / 9, q = i - r * 9;
        const int owner = r % C, slot = (r / C) * C + rank;
        const uint32_t ra = mapa(rbase + (slot * 36 + q * 4) * 4, owner);
        const uint32_t mb = mapa(cmb, owner);
        if (part1 != nullptr) {
        const float* pr0 = part + r * 68;
        const float* pr1 = part1 + r * 68;
        const float* rd0 = part + redoff + r;
        const float* rd1 = part1 + redoff + r;
        const float m0 = pr0[0], m1 = pr1[0];
        const float l0 = (rd0[0] + rd0[16]) + (rd0[32] + rd0[48]);
        const float l1 = (rd1[0] + rd1[16]) + (rd1[32] + rd1[48]);
        const float M = fmaxf(m0, m1);
        const float w0 = (m0 == -INFINITY) ? 0.f : ex2(m0 - M), w1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - M);
        if (q == 0) {
            st_async4f(ra, mb, make_float4(M, w0 * l0 + w1 * l1, 0.f, 0.f));
        } else {
            const float4 a0 = reinterpret_cast<const float4*>(pr0 + 4)[2 * q - 2], a1 = reinterpret_cast<const float4*>(pr0 + 4)[2 * q - 1];
            const float4 b0 = reinterpret_cast<const float4*>(pr1 + 4)[2 * q - 2], b1 = reinterpret_cast<const float4*>(pr1 + 4)[2 * q - 1];
            st_async4u(ra, mb, pack_bf2(w0 * a0.x + w1 * b0.x, w0 * a0.y + w1 * b0.y), pack_bf2(w0 * a0.z + w1 * b0.z, w0 * a0.w + w1 * b0.w),
                       pack_bf2(w0 * a1.x + w1 * b1.x, w0 * a1.y + w1 * b1.y), pack_bf2(w0 * a1.z + w1 * b1.z, w0 * a1.w + w1 * b1.w));
        }
        } else
        if (q == 0) {
            st_async4f(ra, mb, reinterpret_cast<const float4*>(part + r * 68)[0]);
        } else {
            const float4 x0 = reinterpret_cast<const float4*>(part + r * 68 + 4)[2 * q - 2];
            const float4 x1 = reinterpret_cast<const float4*>(part + r * 68 + 4)[2 * q - 1];
            st_async4u(ra, mb, pack_bf2(x0.x, x0.y), pack_bf2(x0.z, x0.w), pack_bf2(x1.x, x1.y), pack_bf2(x1.z, x1.w));
        }
    }
    __syncthreads();   // part is reused below
    cmb_wait0(cmb);
    if (final_out && C == ROWS && NW == 8) {   // one row per CTA: all 8 warps merge 2 partials each
        const float* rv = recv;
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < ROWS; ++c) M = fmaxf(M, rv[c * 36]);
        float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int c = 2 * warp + k;
            const float mc = rv[c * 36];
            const float w = (mc == -INFINITY) ? 0.f : ex2(mc - M);
            const float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rv + c * 36 + 4 + lane));
            l += w * rv[c * 36 + 1]; a0 += w * ov.x; a1 += w * ov.y;
        }
        float* tmp = const_cast<float*>(part);
        *reinterpret_cast<float2*>(tmp + warp * 68 + 4 + 2 * lane) = make_float2(a0, a1);
        if (lane == 0) tmp[warp * 68] = l;
        __syncthreads();
        if (warp == 0) {
            float A0 = 0.f, A1 = 0.f, Ls = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float2 v = *reinterpret_cast<const float2*>(tmp + w * 68 + 4 + 2 * lane);
                A0 += v.x; A1 += v.y; Ls += tmp[w * 68];
            }
            const int r = rank;
            const int R = (b * L + r / 16) * p.hq + hp * 16 + (r & 15);
            const float inv = __fdividef(vsc, Ls);
            A0 *= inv; A1 *= inv;
            float ss = A0 * A0 + A1 * A1;
#pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            const float g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
            const float g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
            __nv_bfloat162 res;
            res.x = __float2bfloat16(A0 * rn * g0);
            res.y = __float2bfloat16(A1 * rn * g1);
            *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)R * 64 + 2 * lane) = res;
        }
        return;
    }
    for (int it = warp; rank + C * it < ROWS; it += NW) {
        const int r = rank + C * it;
        const float* rv = recv + it * C * 36;
        float2 ml[16], ov[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c < C) {
                ml[c] = *reinterpret_cast<const float2*>(rv + c * 36);
                ov[c] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rv + c * 36 + 4 + lane));
            }
        }
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < 16; ++c) if (c < C) M = fmaxf(M, ml[c].x);
        float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c < C) {
                float w = (ml[c].x == -INFINITY) ? 0.f : ex2(ml[c].x - M);
                l += w * ml[c].y; a0 += w * ov[c].x; a1 += w * ov[c].y;
            }
        }
        const int R = (b * L + r / 16) * p.hq + hp * 16 + (r & 15);
        if (final_out) {
            __nv_bfloat162 gg = g2;
            if (it != warp)
                gg = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + r / 16) * qkv_stride +
                                                             (p.hq + 2 * p.hkv) * 64 + (hp * 16 + (r & 15)) * 64 + 2 * lane);
            float inv = __fdividef(vsc, l);
            a0 *= inv; a1 *= inv;
            float ss = a0 * a0 + a1 * a1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            float g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gg.x)));
            float g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gg.y)));
            __nv_bfloat162 res;
            res.x = __float2bfloat16(a0 * rn * g0);
            res.y = __float2bfloat16(a1 * rn * g1);
            *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)R * 64 + 2 * lane) = res;
        } else {
            const int NSPc = p.nsplit / C;
            const int cid = s / C;
            *reinterpret_cast<float2*>(p.ws_o + ((size_t)R * NSPc + cid) * 64 + 2 * lane) = make_float2(a0, a1);
            if (lane == 0) p.ws_ml[(size_t)R * NSPc + cid] = make_float2(M, l);
        }
    }
}

constexpr int SMEM_RECV = 3 * 128 * 128 * 2 + 16 * 64 + 32 * 2 * 4 + 2 * 128;   // decode: cluster receive buffer [31][68] f32

// L: q_len. MT m-tiles per kv head. KG key groups. KPW keys per warp per tile.
template <int L, int KG, int KPW, int STAGES>
__global__ void __launch_bounds__(256, 2) attn_kernel(Params p, int csize, __nv_bfloat16* outp) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    constexpr int MT = (L * 8 + 15) / 16;
    constexpr int NW = 2 * MT * KG;
    static_assert(NW == 8, "8 warps");
    constexpr int TK = KPW * KG;
    constexpr int KW = TK / 8;          // keys loaded per warp per tile
    constexpr int NT = KPW / 8;         // n-tiles per warp
    constexpr int NSTEP = KPW / 32;     // PV k-steps
    constexpr int ROWS = L * 16;

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Ks = smem;                               // [STAGES][TK][128]
    uint8_t* Vs = smem + STAGES * TK * 128;           // [STAGES][TK][128]
    uint8_t* Qs = Vs + STAGES * TK * 128;             // [ROWS][64]
    float* cs_tab = (float*)(Qs + ROWS * 64);         // [L][32] cos
    float* sn_tab = cs_tab + L * 32;                  // [L][32] sin
    uint8_t* stage = (uint8_t*)(sn_tab + L * 32);     // new tokens' fp8 rows: K [L][128], V [L][128]

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int s = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;
    const int hq = p.hq, hkv = p.hkv;
    const int qkv_stride = (2 * hq + 2 * hkv) * 64;
    const int row_bytes = hkv * 64;

    const int seq = p.seq_lens[b];
    const int lo = p.window ? max(0, seq - p.window + 1) : 0;
    const int ncached = seq - lo;
    const int chunk = (ncached + p.nsplit - 1) / p.nsplit;
    const bool last = (s == p.nsplit - 1);
    const int kstart = min(lo + s * chunk, seq);
    const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq);
    const int nkeys = max(kend - kstart, 0);
    const int ntiles = (nkeys + TK - 1) / TK;
    // issue every query-row load up front (one DRAM round trip instead of ROWS/8)
    __nv_bfloat162 qpre[ROWS / 8];
#pragma unroll
    for (int k = 0; k < ROWS / 8; ++k) {
        const int r = warp + 8 * k;
        qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + (r >> 4)) * qkv_stride + (hp * 16 + (r & 15)) * 64 + 2 * lane);
    }
    const __nv_bfloat162 gate = load_gate<16, L>(p, csize, b, hp, warp, lane);
    // rope angle of this thread's (token, frequency) entry, loaded up front
    float ang_pre = 0.f;
    if (p.inv_freq && tid < L * 32) ang_pre = (float)p.positions[b * L + (tid >> 5)] * p.inv_freq[tid & 31];
    // last split: the new tokens' k / v rows and cache slots, loaded up front too
    constexpr int NKV = (2 * L + 7) / 8;
    __nv_bfloat162 kpre[NKV], vpre[NKV];
    int64_t locpre[NKV];
    if (last) {
#pragma unroll
        for (int k = 0; k < NKV; ++k) {
            const int r = warp + 8 * k;
            if (r < 2 * L) {
                const int j = r >> 1, hh = hp * 2 + (r & 1);
                const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                kpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + hh * 64 + 2 * lane);
                vpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + hh * 64 + 2 * lane);
                locpre[k] = p.cache_loc[b * L + j];
            }
        }
    }

    // ---- loader ----
    const int* ptab = p.page_table + (size_t)b * p.pt_stride;
    // raw page-table entry (int32, no dependent math so the load stays in flight); -1 = no key
    auto load_idx = [&](int tile) -> int {
        int idx = -1;
        if (lane < KW && tile < ntiles) {
            int pos = kstart + tile * TK + warp * KW + lane;
            if (pos < kend) idx = ptab[p.page_size == 1 ? pos : pos / p.page_size];
        }
        return idx;
    };
    auto issue = [&](int tile, int pidx, bool staged) {
        if (tile < ntiles) {
            int64_t idx = pidx;
            if (p.page_size != 1 && pidx >= 0) {
                int pos = kstart + tile * TK + warp * KW + lane;
                idx = (int64_t)pidx * p.page_size + pos % p.page_size;
            }
            int slot = tile % STAGES;
            const int c = lane & 7;
            if (kstart + (tile + 1) * TK <= seq) {   // no new token in this tile (all but the last split's end)
#pragma unroll
                for (int i = 0; i < KW / 2; ++i) {
                int r = 4 * i + (lane >> 3);
                int key = r % KW;
                bool isv = r >= KW;
                int64_t row = __shfl_sync(0xffffffff, idx, key);
                int kk = warp * KW + key;
                int swz = isv ? (kk & 7) : ((kk & 1) << 2);
                uint8_t* dst = (isv ? Vs : Ks) + (slot * TK + kk) * 128 + ((c ^ swz) << 4);
                    const uint8_t* src = (isv ? p.v_cache : p.k_cache) + (row >= 0 ? row : 0) * row_bytes + hp * 128 + c * 16;
                    cp_async16(smem_u32(dst), src, row >= 0 ? 16 : 0);
                }
            } else {
#pragma unroll
                for (int i = 0; i < KW / 2; ++i) {
                int r = 4 * i + (lane >> 3);
                int key = r % KW;
                bool isv = r >= KW;
                int64_t row = __shfl_sync(0xffffffff, idx, key);
                int kk = warp * KW + key;
                int swz = isv ? (kk & 7) : ((kk & 1) << 2);
                uint8_t* dst = (isv ? Vs : Ks) + (slot * TK + kk) * 128 + ((c ^ swz) << 4);
                    const int pos = kstart + tile * TK + kk;
                    if (pos >= seq && pos < kend) {
                        if (staged) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(stage + (isv ? L * 128 : 0) + (pos - seq) * 128 + c * 16);
                    } else {
                        const uint8_t* src = (isv ? p.v_cache : p.k_cache) + (row >= 0 ? row : 0) * row_bytes + hp * 128 + c * 16;
                        cp_async16(smem_u32(dst), src, row >= 0 ? 16 : 0);
                    }
                }
            }
        }
        cp_commit();
    };

    int idx = load_idx(0);
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        int nidx = load_idx(st + 1);
        issue(st, idx, false);
        idx = nidx;
    }
    // ---- rope table ----
    if (p.inv_freq) {
        static_assert(L * 32 <= 256, "one rope entry per thread");
        if (tid < L * 32) {
            float sv, cv;
            sincosf(ang_pre, &sv, &cv);
            cs_tab[tid] = cv; sn_tab[tid] = sv;
        }
        __syncthreads();
    }
    // ---- queries: rmsnorm (+rope) -> fp8 ----
#pragma unroll
    for (int k = 0; k < ROWS / 8; ++k) {
        const int r = warp + 8 * k;
        int j = r >> 4, hl = r & 15;
        __nv_bfloat162 v2 = qpre[k];
        float x0 = __bfloat162float(v2.x), x1 = __bfloat162float(v2.y);
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        x0 *= rn; x1 *= rn;
        if (p.inv_freq) {
            float c = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
            float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
            x0 = y0; x1 = y1;
        }
        *reinterpret_cast<uint16_t*>(Qs + r * 64 + 2 * lane) = pack_e4m3x2(x0, x1);
    }
    // ---- new keys / values (last split only) ----
    if (last) {
        const float ks = 1.f / *p.k_scale, vs = 1.f / *p.v_scale;
#pragma unroll
        for (int k = 0; k < NKV; ++k) {
            const int r = warp + 8 * k;
            if (r >= 2 * L) break;
            int j = r >> 1, hh = hp * 2 + (r & 1);
            __nv_bfloat162 k2 = kpre[k];
            __nv_bfloat162 v2 = vpre[k];
            float x0 = __bfloat162float(k2.x), x1 = __bfloat162float(k2.y);
            float ss = x0 * x0 + x1 * x1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if (p.inv_freq) {
                float c = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
                x0 = y0; x1 = y1;
            }
            int64_t row = locpre[k];
            const uint16_t kq = pack_e4m3x2(x0 * ks, x1 * ks);
            const uint16_t vq = pack_e4m3x2(__bfloat162float(v2.x) * vs, __bfloat162float(v2.y) * vs);
            *reinterpret_cast<uint16_t*>(p.k_cache + row * row_bytes + hh * 64 + 2 * lane) = kq;
            *reinterpret_cast<uint16_t*>(p.v_cache + row * row_bytes + hh * 64 + 2 * lane) = vq;
            *reinterpret_cast<uint16_t*>(stage + j * 128 + (r & 1) * 64 + 2 * lane) = kq;
            *reinterpret_cast<uint16_t*>(stage + L * 128 + j * 128 + (r & 1) * 64 + 2 * lane) = vq;
        }
    }
    __syncthreads();

    if (last) {
        // new tokens of tiles already issued: copy from the staging area (visible after the loop's barrier)
        for (int q = tid; q < L * 16; q += 256) {
            const int j = q >> 4, ch = q & 15, c = ch & 7;
            const bool isv = ch >= 8;
            const int rel = seq + j - kstart, tile = rel / TK, kk = rel % TK;
            if (tile < STAGES - 1) {
                const int swz = isv ? (kk & 7) : ((kk & 1) << 2);
                uint8_t* dst = (isv ? Vs : Ks) + ((tile % STAGES) * TK + kk) * 128 + ((c ^ swz) << 4);
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(stage + (isv ? L * 128 : 0) + j * 128 + c * 16);
            }
        }
    }
    // ---- warp roles ----
    const int kg = warp / (2 * MT);
    const int rem = warp % (2 * MT);
    const int h = rem / MT;          // kv head within pair
    const int mt = rem % MT;
    const int g = lane >> 2, t = lane & 3;
    // rows: g -> (token tokA, head h*8+g), g+8 -> (token tokB) (L==1: invalid)
    const int tokA = (L == 1) ? 0 : 2 * mt;
    const int tokB = (L == 1) ? -1 : 2 * mt + 1;

    uint4 qa = *reinterpret_cast<const uint4*>(Qs + (tokA * 16 + h * 8 + g) * 64 + t * 16);
    uint4 qb = make_uint4(0, 0, 0, 0);
    if (tokB >= 0) qb = *reinterpret_cast<const uint4*>(Qs + (tokB * 16 + h * 8 + g) * 64 + t * 16);

    const int posA = seq + tokA;
    const int posB = seq + (tokB >= 0 ? tokB : 0);
    const int win = p.window;
    const float sc = p.score_scale * (*p.k_scale);

    float o[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;


    for (int it = 0; it < ntiles; ++it) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            int nidx = load_idx(it + STAGES);
            issue(it + STAGES - 1, idx, true);
            idx = nidx;
        }
        const int slot = it % STAGES;
        const uint8_t* Kt = Ks + slot * TK * 128;
        const uint8_t* Vt = Vs + slot * TK * 128;
        const int tb = kstart + it * TK + kg * KPW;   // position of warp's first key

        float sfr[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            sfr[n][0] = sfr[n][1] = sfr[n][2] = sfr[n][3] = 0.f;
            int kk = kg * KPW + n * 8 + g;
            uint4 kr = *reinterpret_cast<const uint4*>(Kt + kk * 128 + (((h * 4 + t) ^ ((kk & 1) << 2)) << 4));
            mma_fp8(sfr[n], qa.x, qb.x, qa.y, qb.y, kr.x, kr.y);
            mma_fp8(sfr[n], qa.z, qb.z, qa.w, qb.w, kr.z, kr.w);
        }
        // mask needed?
        const int tlast = tb + KPW - 1;
        bool need_mask = (tlast >= kend) || (tlast > seq) || (win && tb <= seq + (L - 1) - win);
        float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = sfr[n][e] * sc;
                if (need_mask) {
                    int kp = tb + n * 8 + 2 * t + (e & 1);
                    int pr = (e < 2) ? posA : posB;
                    bool ok = (kp < kend) && (kp <= pr) && (!win || kp > pr - win);
                    v = ok ? v : -INFINITY;
                }
                sfr[n][e] = v;
            }
            mxA = fmaxf(mxA, fmaxf(sfr[n][0], sfr[n][1]));
            mxB = fmaxf(mxB, fmaxf(sfr[n][2], sfr[n][3]));
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
        float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
        float muA = (mnA == -INFINITY) ? 0.f : mnA - 8.f;
        float muB = (mnB == -INFINITY) ? 0.f : mnB - 8.f;
        float alA = ex2(mA - 8.f - muA), alB = ex2(mB - 8.f - muB);
        mA = mnA; mB = mnB;
        lA *= alA; lB *= alB;
#pragma unroll
        for (int i = 0; i < 8; ++i) { o[i][0] *= alA; o[i][1] *= alA; o[i][2] *= alB; o[i][3] *= alB; }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            sfr[n][0] = ex2(sfr[n][0] - muA);
            sfr[n][1] = ex2(sfr[n][1] - muA);
            sfr[n][2] = ex2(sfr[n][2] - muB);
            sfr[n][3] = ex2(sfr[n][3] - muB);
            lA += sfr[n][0] + sfr[n][1];
            lB += sfr[n][2] + sfr[n][3];
        }
#pragma unroll
        for (int m = 0; m < NSTEP; ++m) {
            uint32_t a0 = pack_e4m3x4(sfr[4 * m][0], sfr[4 * m][1], sfr[4 * m + 1][0], sfr[4 * m + 1][1]);
            uint32_t a1 = pack_e4m3x4(sfr[4 * m][2], sfr[4 * m][3], sfr[4 * m + 1][2], sfr[4 * m + 1][3]);
            uint32_t a2 = pack_e4m3x4(sfr[4 * m + 2][0], sfr[4 * m + 2][1], sfr[4 * m + 3][0], sfr[4 * m + 3][1]);
            uint32_t a3 = pack_e4m3x4(sfr[4 * m + 2][2], sfr[4 * m + 2][3], sfr[4 * m + 3][2], sfr[4 * m + 3][3]);
            const int kbase = kg * KPW + m * 32 + (lane >> 3) * 8 + (lane & 7);   // this lane's row address
            const uint32_t vrow = smem_u32(Vt + kbase * 128);
#pragma unroll
            for (int db = 0; db < 4; ++db) {
                uint32_t r0, r1, r2, r3;
                ldsm_x4_t(vrow + (((h * 4 + db) ^ (lane & 7)) << 4), r0, r1, r2, r3);
                uint32_t b0e = __byte_perm(r0, r1, 0x6420), b0o = __byte_perm(r0, r1, 0x7531);
                uint32_t b1e = __byte_perm(r2, r3, 0x6420), b1o = __byte_perm(r2, r3, 0x7531);
                mma_fp8(o[2 * db], a0, a1, a2, a3, b0e, b1e);
                mma_fp8(o[2 * db + 1], a0, a1, a2, a3, b0o, b1o);
            }
        }
    }
    cp_wait<0>();
    const float vsc_e = *p.v_scale;   // for the cluster epilogue: issued before the key-group merge

    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);

    if (KG > 1) {
        // merge the key groups inside the CTA (register-layout dump, kg 0 merges)
        __syncthreads();
        float* red = reinterpret_cast<float*>(smem);
        if (kg > 0) {
            float* d = red + ((kg * (2 * MT) + rem) * 36) * 32 + lane;
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) d[(i * 4 + e) * 32] = o[i][e];
            d[32 * 32] = mA; d[33 * 32] = mB; d[34 * 32] = lA; d[35 * 32] = lB;
        }
        __syncthreads();
        if (kg == 0) {
#pragma unroll
        for (int k = 1; k < KG; ++k) {
            const float* d = red + ((k * (2 * MT) + rem) * 36) * 32 + lane;
            float mA2 = d[32 * 32], mB2 = d[33 * 32];
            float nA = fmaxf(mA, mA2), nB = fmaxf(mB, mB2);
            float w1A = (mA == -INFINITY) ? 0.f : ex2(mA - nA), w2A = (mA2 == -INFINITY) ? 0.f : ex2(mA2 - nA);
            float w1B = (mB == -INFINITY) ? 0.f : ex2(mB - nB), w2B = (mB2 == -INFINITY) ? 0.f : ex2(mB2 - nB);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[i][0] = o[i][0] * w1A + d[(i * 4 + 0) * 32] * w2A;
                o[i][1] = o[i][1] * w1A + d[(i * 4 + 1) * 32] * w2A;
                o[i][2] = o[i][2] * w1B + d[(i * 4 + 2) * 32] * w2B;
                o[i][3] = o[i][3] * w1B + d[(i * 4 + 3) * 32] * w2B;
            }
            lA = lA * w1A + d[34 * 32] * w2A;
            lB = lB * w1B + d[35 * 32] * w2B;
            mA = nA; mB = nB;
        }
        }
    }
    static_assert(L == 1, "decode kernel epilogue assumes one token");
    if (csize == 1) {
        if (kg == 0) {
            const int NSP = p.nsplit;
            int R = (b * L + tokA) * hq + hp * 16 + h * 8 + g;
            float4* dst = reinterpret_cast<float4*>(p.ws_o + ((size_t)R * NSP + s) * 64 + 4 * t);
#pragma unroll
            for (int db = 0; db < 4; ++db) dst[4 * db] = make_float4(o[2 * db][0], o[2 * db + 1][0], o[2 * db][1], o[2 * db + 1][1]);
            if (t == 0) p.ws_ml[(size_t)R * NSP + s] = make_float2(mA, lA);
        }
        return;
    }
    float* part = reinterpret_cast<float*>(smem + 40960);   // [16][68], clear of the KG-merge area
    if (kg == 0) {
        const int r = h * 8 + g;
        float4* dst = reinterpret_cast<float4*>(part + r * 68 + 4 + 4 * t);
#pragma unroll
        for (int db = 0; db < 4; ++db) dst[4 * db] = make_float4(o[2 * db][0], o[2 * db + 1][0], o[2 * db][1], o[2 * db + 1][1]);
        if (t == 0) *reinterpret_cast<float2*>(part + r * 68) = make_float2(mA, lA);
    }
    cluster_epilogue<16, L>(p, csize, outp, part, reinterpret_cast<float*>(smem + SMEM_RECV), b, hp, s, warp, lane, gate, vsc_e);
}

// ---- wgmma helpers ----
DEVI uint64_t make_desc(uint32_t saddr, uint32_t sbo, uint32_t swz) {
    uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
    d |= (uint64_t)1 << 16;
    d |= (uint64_t)((sbo & 0x3FFFF) >> 4) << 32;
    d |= (uint64_t)swz << 62;
    return d;
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI void reg_fence(float* d) {
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

DEVI void wgmma_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void wgmma_rs(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, 1, 1, 1;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}

// One CTA = (split, kv-head pair, request). Warpgroup h handles kv head h of the pair:
// 64 rows = (token j, head hg) at row j*8+hg (L=1: rows 0..7 valid).
// S = Q K^T (wgmma SS, fp8), softmax in registers, O += P V (wgmma RS, V transposed to K-major).
template <int L, int STAGES>
__global__ void __launch_bounds__(256, 2) attn_wg(Params p) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    constexpr int TK = 64;
    constexpr int ROWS = L * 16;
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw_u32 = smem_u32(smem_raw);
    uint8_t* smem = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
    uint8_t* Ks = smem;                          // [STAGES][64][128]  SW128
    uint8_t* Vs = Ks + STAGES * 8192;            // [STAGES][64][128]  SW128
    uint8_t* Vt = Vs + STAGES * 8192;            // [2][64 dims][64 keys] SW64
    uint8_t* Qs = Vt + 8192;                     // [64 rows][128] SW128
    float* cs_tab = (float*)(Qs + 8192);
    float* sn_tab = cs_tab + L * 32;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int s = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;
    const int hq = p.hq, hkv = p.hkv;
    const int qkv_stride = (2 * hq + 2 * hkv) * 64;
    const int row_bytes = hkv * 64;

    const int seq = p.seq_lens[b];
    const int lo = p.window ? max(0, seq - p.window + 1) : 0;
    const int ncached = seq - lo;
    const int chunk = (ncached + p.nsplit - 1) / p.nsplit;
    const bool last = (s == p.nsplit - 1);
    const int kstart = min(lo + s * chunk, seq);
    const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq);
    const int nkeys = max(kend - kstart, 0);
    const int ntiles = (nkeys + TK - 1) / TK;
    // issue every query-row load up front (one DRAM round trip instead of ROWS/8)
    __nv_bfloat162 qpre[ROWS / 8];
#pragma unroll
    for (int k = 0; k < ROWS / 8; ++k) {
        const int r = warp + 8 * k;
        qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + (r >> 4)) * qkv_stride + (hp * 16 + (r & 15)) * 64 + 2 * lane);
    }

    // ---- loader: warp w loads keys [w*8, w*8+8) of a tile, K and V rows (16 rows x 128B) ----
    constexpr int KW = TK / 8;
    const int* ptab = p.page_table + (size_t)b * p.pt_stride;
    // raw page-table entry (int32, no dependent math so the load stays in flight); -1 = no key
    auto load_idx = [&](int tile) -> int {
        int idx = -1;
        if (lane < KW && tile < ntiles) {
            int pos = kstart + tile * TK + warp * KW + lane;
            if (pos < kend) idx = ptab[p.page_size == 1 ? pos : pos / p.page_size];
        }
        return idx;
    };
    auto issue = [&](int tile, int pidx) {
        if (tile < ntiles) {
            int64_t idx = pidx;
            if (p.page_size != 1 && pidx >= 0) {
                int pos = kstart + tile * TK + warp * KW + lane;
                idx = (int64_t)pidx * p.page_size + pos % p.page_size;
            }
            int slot = tile % STAGES;
            const int c = lane & 7;
#pragma unroll
            for (int i = 0; i < KW / 2; ++i) {
                int r = 4 * i + (lane >> 3);
                int key = r % KW;
                bool isv = r >= KW;
                int64_t row = __shfl_sync(0xffffffff, idx, key);
                int kk = warp * KW + key;
                uint8_t* dst = (isv ? Vs : Ks) + slot * 8192 + kk * 128 + ((c ^ (kk & 7)) << 4);
                const uint8_t* src = (isv ? p.v_cache : p.k_cache) + (row >= 0 ? row : 0) * row_bytes + hp * 128 + c * 16;
                cp_async16(smem_u32(dst), src, row >= 0 ? 16 : 0);
            }
        }
        cp_commit();
    };

    int idx = -1;
    if (!last) {
        idx = load_idx(0);
#pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            int nidx = load_idx(st + 1);
            issue(st, idx);
            idx = nidx;
        }
    }
    // zero Q (rows beyond L*8 stay zero)
    reinterpret_cast<uint4*>(Qs)[tid * 2] = make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(Qs)[tid * 2 + 1] = make_uint4(0, 0, 0, 0);
    if (p.inv_freq) {
        for (int i = tid; i < L * 32; i += 256) {
            int j = i >> 5, f = i & 31;
            float ang = (float)p.positions[b * L + j] * p.inv_freq[f];
            float sv, cv;
            sincosf(ang, &sv, &cv);
            cs_tab[i] = cv; sn_tab[i] = sv;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < ROWS / 8; ++k) {
        const int r = warp + 8 * k;
        int j = r >> 4, hl = r & 15;
        __nv_bfloat162 v2 = qpre[k];
        float x0 = __bfloat162float(v2.x), x1 = __bfloat162float(v2.y);
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        x0 *= rn; x1 *= rn;
        if (p.inv_freq) {
            float c = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
            float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
            x0 = y0; x1 = y1;
        }
        int h = hl >> 3, qr = j * 8 + (hl & 7);
        int off = qr * 128 + ((((h * 4 + (lane >> 3)) ^ (qr & 7))) << 4) + (lane & 7) * 2;
        *reinterpret_cast<uint16_t*>(Qs + off) = pack_e4m3x2(x0, x1);
    }
    if (last) {
        const float ks = 1.f / *p.k_scale, vs = 1.f / *p.v_scale;
        for (int r = warp; r < L * 2; r += 8) {
            int j = r >> 1, hh = hp * 2 + (r & 1);
            const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
            __nv_bfloat162 k2 = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + hh * 64 + 2 * lane);
            __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + hh * 64 + 2 * lane);
            float x0 = __bfloat162float(k2.x), x1 = __bfloat162float(k2.y);
            float ss = x0 * x0 + x1 * x1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if (p.inv_freq) {
                float c = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
                x0 = y0; x1 = y1;
            }
            int64_t row = p.cache_loc[b * L + j];
            *reinterpret_cast<uint16_t*>(p.k_cache + row * row_bytes + hh * 64 + 2 * lane) = pack_e4m3x2(x0 * ks, x1 * ks);
            *reinterpret_cast<uint16_t*>(p.v_cache + row * row_bytes + hh * 64 + 2 * lane) =
                pack_e4m3x2(__bfloat162float(v2.x) * vs, __bfloat162float(v2.y) * vs);
        }
        __threadfence();
    }
    fence_async_smem();
    __syncthreads();

    if (last) {
        idx = load_idx(0);
#pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            int nidx = load_idx(st + 1);
            issue(st, idx);
            idx = nidx;
        }
    }
    const int h = warp >> 2;      // kv head in pair == warpgroup
    const int wq = warp & 3;      // warp in warpgroup: rows 16wq..16wq+15
    const int g = lane >> 2, t = lane & 3;
    const int tokA = (L == 1) ? 0 : 2 * wq;
    const int tokB = (L == 1) ? 0 : 2 * wq + 1;
    const bool active = (L == 8) || (wq == 0);
    const int posA = seq + tokA, posB = seq + tokB;
    const int win = p.window;
    const float sc = p.score_scale * (*p.k_scale);

    const uint32_t qs_u = smem_u32(Qs);
    const uint32_t ks_u = smem_u32(Ks);
    const uint32_t vt_u = smem_u32(Vt) + h * 4096;
    uint8_t* vt_h = Vt + h * 4096;

    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    float sfr[32];
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;


    for (int it = 0; it < ntiles; ++it) {
        cp_wait<STAGES - 2>();
        fence_async_smem();
        __syncthreads();
        {
            int nidx = load_idx(it + STAGES);
            issue(it + STAGES - 1, idx);
            idx = nidx;
        }
        const int slot = it % STAGES;
        // S = Q K^T
        wg_fence();
        {
            uint64_t da0 = make_desc(qs_u + h * 64, 1024, 1);
            uint64_t db0 = make_desc(ks_u + slot * 8192 + h * 64, 1024, 1);
            wgmma_ss(sfr, da0, db0, 0);
            uint64_t da1 = make_desc(qs_u + h * 64 + 32, 1024, 1);
            uint64_t db1 = make_desc(ks_u + slot * 8192 + h * 64 + 32, 1024, 1);
            wgmma_ss(sfr, da1, db1, 1);
        }
        wg_commit();
        // V^T for this tile (head h): warp wq handles dims 16wq..16wq+15
        {
            const uint8_t* vtile = Vs + slot * 8192;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                int key = blk * 32 + lane;   // (lane>>3)*8 + (lane&7)
                uint32_t addr = smem_u32(vtile + key * 128 + ((((h * 4 + wq) ^ (lane & 7))) << 4));
                uint32_t r0, r1, r2, r3;
                ldsm_x4_t(addr, r0, r1, r2, r3);
                uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                 __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int d = 16 * wq + 2 * g + (q & 1);
                    int kb = blk * 32 + (q >> 1) * 16 + 4 * t;
                    *reinterpret_cast<uint32_t*>(vt_h + d * 64 + ((((kb >> 4) ^ ((d >> 1) & 3))) << 4) + (kb & 15)) = w[q];
                }
            }
        }
        fence_async_smem();
        named_bar(1 + h, 128);
        wg_wait<0>();
        reg_fence(sfr);

        uint32_t pa[2][4];
        if (active) {
            const int tb = kstart + it * TK;
            const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (win && tb <= seq + (L - 1) - win);
            if (need_mask) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        int kp = tb + n * 8 + 2 * t + (e & 1);
                        int pr = (e < 2) ? posA : posB;
                        bool ok = (kp < kend) && (kp <= pr) && (!win || kp > pr - win);
                        sfr[4 * n + e] = ok ? sfr[4 * n + e] : -INFINITY;
                    }
                }
            }
            float mxA = fmaxf(sfr[0], sfr[1]), mxB = fmaxf(sfr[2], sfr[3]);
#pragma unroll
            for (int n = 1; n < 8; ++n) {
                mxA = fmaxf(mxA, fmaxf(sfr[4 * n], sfr[4 * n + 1]));
                mxB = fmaxf(mxB, fmaxf(sfr[4 * n + 2], sfr[4 * n + 3]));
            }
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
            const float mnA = fmaxf(mA, mxA * sc), mnB = fmaxf(mB, mxB * sc);
            const float alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
            const float alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
            mA = mnA; mB = mnB;
            const float bA = (mA == -INFINITY) ? 0.f : 8.f - mA;
            const float bB = (mB == -INFINITY) ? 0.f : 8.f - mB;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
            }
            float sA = 0.f, sB = 0.f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                sfr[4 * n] = ex2(fmaf(sfr[4 * n], sc, bA));
                sfr[4 * n + 1] = ex2(fmaf(sfr[4 * n + 1], sc, bA));
                sfr[4 * n + 2] = ex2(fmaf(sfr[4 * n + 2], sc, bB));
                sfr[4 * n + 3] = ex2(fmaf(sfr[4 * n + 3], sc, bB));
                sA += sfr[4 * n] + sfr[4 * n + 1];
                sB += sfr[4 * n + 2] + sfr[4 * n + 3];
            }
            lA = lA * alA + sA; lB = lB * alB + sB;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const float* s0 = sfr + 16 * m;
                pa[m][0] = pack_e4m3x4(s0[0], s0[1], s0[4], s0[5]);
                pa[m][1] = pack_e4m3x4(s0[2], s0[3], s0[6], s0[7]);
                pa[m][2] = pack_e4m3x4(s0[8], s0[9], s0[12], s0[13]);
                pa[m][3] = pack_e4m3x4(s0[10], s0[11], s0[14], s0[15]);
            }
        } else {
#pragma unroll
            for (int m = 0; m < 2; ++m) pa[m][0] = pa[m][1] = pa[m][2] = pa[m][3] = 0u;
        }
        // O += P V
        wg_fence();
        wgmma_rs(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], make_desc(vt_u, 512, 2));
        wgmma_rs(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], make_desc(vt_u + 32, 512, 2));
        wg_commit();
        wg_wait<0>();
        reg_fence(o);
    }
    cp_wait<0>();
    if (!active) return;

    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);

    const int NSP = p.nsplit;
    const int head = hp * 16 + h * 8 + g;
    {
        int R = (b * L + tokA) * hq + head;
        float* dst = p.ws_o + ((size_t)R * NSP + s) * 64 + 2 * t;
#pragma unroll
        for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(dst + 8 * n) = make_float2(o[4 * n], o[4 * n + 1]);
        if (t == 0) p.ws_ml[(size_t)R * NSP + s] = make_float2(mA, lA);
    }
    if (L == 8) {
        int R = (b * L + tokB) * hq + head;
        float* dst = p.ws_o + ((size_t)R * NSP + s) * 64 + 2 * t;
#pragma unroll
        for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(dst + 8 * n) = make_float2(o[4 * n + 2], o[4 * n + 3]);
        if (t == 0) p.ws_ml[(size_t)R * NSP + s] = make_float2(mB, lB);
    }
}


DEVI void wgmma_ss16(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
        : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void reg_fence16(uint32_t* d) {
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
}
DEVI void wgmma_ss18(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %20, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17}, %18, %19, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17])
        : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void reg_fence18(uint32_t* d) {
#pragma unroll
    for (int i = 0; i < 18; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
}
DEVI uint32_t h2ex2(uint32_t x) { uint32_t y; asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y; }
DEVI uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
DEVI uint32_t hmax2u(uint32_t a, uint32_t b) { uint32_t d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t hadd2u(uint32_t a, uint32_t b) { uint32_t d; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t f2h2(float lo, float hi) { uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
DEVI float2 h22f(uint32_t x) { __half2 h = *reinterpret_cast<__half2*>(&x); return __half22float2(h); }
DEVI uint32_t e8x2(uint32_t h2) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2)); return r; }

// ---- mbarrier helpers ----
DEVI void mbar_init(uint32_t a, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory"); }
DEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
DEVI void mbar_cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
    asm volatile(
        "{\n.reg .pred P;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1, 1000000;\n"
        "@!P bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
DEVI void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
DEVI void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

// ---- full-layer verify kernel, warp specialized: one CTA per (split, kv-head pair, request) ----
// warps 0-3 / 4-7: consumer warpgroup of kv head 0 / 1 (64 rows = token j * 8 + q head); warp 8: producer.
// The producer gathers whole 128-byte K and V rows (both heads) with cp.async into a STAGES-deep ring
// (full / empty mbarriers); page-table entries reach smem VPD tiles ahead.  No RoPE (full layers), page 1.

// 2^x for packed f16 x (x <= ~8), on the FMA/ALU pipes: x clamped to >= -14 (smaller values round to 0 in e4m3),
// x = n + f with n = round(x), 2^f by a degree-2 polynomial (max rel. error 0.35%), 2^n built in the exponent bits.
DEVI uint32_t hmul2u(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t hsub2u(uint32_t a, uint32_t b) { uint32_t d; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t ex2_poly(uint32_t x) {
    x = hmax2u(x, 0xCB00CB00u);                  // -14
    const uint32_t t = hadd2u(x, 0x66006600u);   // x + 1536: rounds x to an integer n, bits 0x6600 + n
    const uint32_t n = hadd2u(t, 0xE600E600u);   // n
    const uint32_t f = hsub2u(x, n);             // [-0.5, 0.5]
    const uint32_t q = hfma2u(f, 0x33983398u, 0x399C399Cu);
    const uint32_t pp = hfma2u(q, f, 0x3C003C00u);
    const uint32_t pw = (t << 10) + 0x3A683C00u; // per half (n + 15) << 10 = 2^n
    return hmul2u(pp, pw);
}
#ifndef VPOLY
#define VPOLY 0x0
#endif

// O (64 dims) plus 8 columns of fp8 ones in V^T: columns 64-71 accumulate the row sum of P
DEVI void reg_fence36(float* d) {
#pragma unroll
    for (int i = 0; i < 36; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEVI void wgmma_rs72(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
        "{%36,%37,%38,%39}, %40, 1, 1, 1;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
DEVI void wgmma_rs16q(uint32_t* d, const uint32_t* a, uint64_t db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEVI void wgmma_rs16qz(uint32_t* d, const uint32_t* a, uint64_t db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(0));
}
constexpr int VPD = 6, VIR = 8;
constexpr int VP_STAGES = 4, NUM_SMS_C = 132;
constexpr int VNT = 2, VTD = 3;   // XP: V^T ring slots; the producer transposes tile T - VTD at iteration T
template <int STAGES>
constexpr size_t smem_v_bytes() { return 1024 + (size_t)STAGES * 16384 + 9216 + 8192 + 2048 + VIR * 256 + 2 * STAGES * 8 + 2048; }

__device__ unsigned g_cnt[2][4096];
DEVI unsigned ld_acq_gpu(const unsigned* a) { unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v; }
DEVI void group_signal(unsigned gid) { __threadfence(); atomicAdd(&g_cnt[0][gid], 1u); }
// full layers: relabel blockIdx.z -> request so that CTAs sharing an SM (block ids k, k + #SMs) get complementary
// lengths: positions 0.. take the longer-than-mean ones (index order), the rest the shorter ones (O(log) cost)
DEVI int cls_perm_(const int* seq_lens, int z, int Bn, int lane) {
    const int sv = lane < Bn ? seq_lens[lane] : 0;
    int sum = sv;
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    const bool lg = lane < Bn && sv * Bn > sum;
    const unsigned Lm = __ballot_sync(0xffffffff, lg), Sm = __ballot_sync(0xffffffff, lane < Bn && !lg);
    const int nL = __popc(Lm);
    const unsigned M = z < nL ? Lm : Sm;
    const int n = z < nL ? z : z - nL;
    const unsigned lt = (1u << lane) - 1u;
    return __ffs(__ballot_sync(0xffffffff, ((M >> lane) & 1u) && __popc(M & lt) == n)) - 1;
}
// rank by length (16-bit keys, two per shuffle): z < B/2 takes the z-th longest, z >= B/2 the (z - B/2)-th shortest
DEVI int pair_perm16_(const int* seq_lens, int z, int Bn, int lane) {
    const int sv = lane < Bn ? seq_lens[lane] : -1;
    const unsigned key = lane < Bn ? ((unsigned)min(sv >> 6, 2047) << 5) | (unsigned)(31 - lane) : 0u;   // larger = earlier
    const unsigned w = key | (__shfl_xor_sync(0xffffffff, key, 16) << 16);   // lanes 0..15: keys of lane and lane + 16
    int rk = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned x = __shfl_sync(0xffffffff, w, i);
        rk += ((x & 0xffffu) > key) + ((x >> 16) > key);
    }
    const int h = Bn >> 1;
    const int t = z < h ? z : Bn - 1 - (z - h);
    return __ffs(__ballot_sync(0xffffffff, lane < Bn && rk == t)) - 1;
}
// length rank of the batch entries through a per-warp smem copy of the keys (8 broadcast vector reads; no shuffle chain):
// z < B/2 takes the z-th longest entry, z >= B/2 the (z - B/2)-th shortest.  Blocks k and ~k + 128 share an SM.
DEVI int pair_perm_s_(const int* seq_lens, int z, int Bn, int lane, unsigned* scr) {
    const int sv = lane < Bn ? seq_lens[lane] : -1;
    const unsigned key = lane < Bn ? ((unsigned)max(sv, 0) << 5) | (unsigned)(31 - lane) : 0u;   // larger = earlier
    scr[lane] = key;
    __syncwarp();
    const uint32_t sa = smem_u32(scr);
    int rk = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned x0, x1, x2, x3;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(sa + 16 * i));
        rk += (x0 > key) + (x1 > key) + (x2 > key) + (x3 > key);
    }
    const int h = Bn >> 1;
    const int t = z < h ? z : Bn - 1 - (z - h);
    return __ffs(__ballot_sync(0xffffffff, lane < Bn && rk == t)) - 1;
}
template <int STAGES, int U, bool WIN, bool SEM = false, bool PP = false>
__global__ void __launch_bounds__(320, PP ? 1 : 2) attn_v(Params p) {
    constexpr int TK = 64, L = 8;
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw_u32 = smem_u32(smem_raw);
    uint8_t* smem = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
    uint8_t* Ks = smem;                          // [STAGES][64 keys][128B] SW128
    uint8_t* Vs = Ks + STAGES * 8192;            // [STAGES][64 keys][128B] SW128
    uint8_t* Vt = Vs + STAGES * 8192;            // [2 heads][72 dims][64 keys] SW64, dims 64-71 = 1.0
    uint8_t* Qs = Vt + 9216;                     // [64 rows][128B] SW128 (head h at byte 64h)
    uint8_t* stK = Qs + 8192;                    // [L][128B] new-token K (both heads), then V
    uint8_t* stV = stK + L * 128;
    int* idx_ring = reinterpret_cast<int*>(stV + L * 128);   // [VIR][64]
    uint64_t* bars = reinterpret_cast<uint64_t*>(idx_ring + VIR * 64);   // full[STAGES], empty[STAGES]
    const uint32_t bar_u = smem_u32(bars);
    float* rtab = reinterpret_cast<float*>(bars + 2 * STAGES);   // WIN: cos [L][32], sin [L][32]
    uint8_t* Vt2 = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(rtab + 512) + 1023) & ~(uintptr_t)1023);   // PP: 2nd V^T buffer
    const uint32_t vtdl = smem_u32(Vt2) - smem_u32(Vt);
    constexpr bool XP = (WIN && !PP) || (U == 1 && !WIN && !PP && !SEM);   // producer warps transpose V
    constexpr bool TWO = !WIN && !PP && U == STAGES && (STAGES % 2) == 0;   // 128 keys per consumer step
    constexpr int VPDk = TWO ? 4 : VPD;   // page-table prefetch distance (tiles)
    const uint32_t vfb = smem_u32(rtab + 512);   // XP: vfull[VNT][2] (count 1), vempty[VNT][2] (count 4)
    uint8_t* VtX = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(rtab + 512 + 16) + 1023) & ~(uintptr_t)1023);   // XP: V^T slot 1
    const uint32_t vtxl = smem_u32(VtX) - smem_u32(Vt);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int s = blockIdx.x, hp = blockIdx.y;
    const int b = (!WIN && !PP && U == STAGES && gridDim.z <= 32) ? pair_perm_s_(p.seq_lens, blockIdx.z, gridDim.z, lane, reinterpret_cast<unsigned*>(Ks) + 32 * warp) : blockIdx.z;
    const int hq = p.hq, hkv = p.hkv;
    const int qkv_stride = (2 * hq + 2 * hkv) * 64;
    const int row_bytes = hkv * 64;

    const int seq = p.seq_lens[b];
    const bool last = (s == p.nsplit - 1);
    const int lo = WIN ? max(0, seq - p.window + 1) : 0;
    // WIN: the last split holds only the newest TK - L cached keys + the L new tokens (one staged tile)
    const int ncl = (WIN && p.nsplit > 1) ? min(seq - lo, TK - L) : 0;
    const int nsr = (WIN && p.nsplit > 1) ? p.nsplit - 1 : p.nsplit;
    const int chunk = ((((seq - lo - ncl) + nsr - 1) / nsr) + TK - 1) / TK * TK;
    const int kstart = (last && WIN && p.nsplit > 1) ? seq - ncl : min(lo + s * chunk, seq - ncl);
    const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq - ncl);
    float angv = 0.f;
    if (WIN && tid < 256) angv = (float)p.positions[b * L + (tid >> 5)] * p.inv_freq[tid & 31];
    const int nkeys = max(kend - kstart, 0);
    const int ntiles = (nkeys + TK - 1) / TK;
    constexpr int SP_ = 4, SCAP_ = 3072;
    const int nfullv = (min(kend, seq) - kstart) / TK;
    const int nsv = (TWO && p.page_size == 1 && (p.pt_stride & 3) == 0 && nfullv > SP_) ? min(nfullv - SP_, SCAP_ / TK) : 0;
    uint32_t dsz_;
    asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dsz_));
    int* soff = reinterpret_cast<int*>(smem_raw + dsz_ - 12816);   // [65] bucket starts, then cursors [64], flag
    int* scur = soff + 65;
    int* sflag = scur + 64;
    int* slist = reinterpret_cast<int*>(smem_raw + dsz_ - 12816 + 528);

    if (tid == 256) {
        for (int i = 0; i < STAGES; ++i) { mbar_init(bar_u + 8 * i, 64); mbar_init(bar_u + 8 * (STAGES + i), XP ? 8 : 2); }
        if constexpr (XP) for (int i = 0; i < 2 * VNT; ++i) { mbar_init(vfb + 8 * i, 1); mbar_init(vfb + 8 * (2 * VNT + i), 4); }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (tid < 256) {  // the ones rows of both heads' V^T (4 bytes each)
        *reinterpret_cast<uint32_t*>(Vt + (tid >> 7) * 4608 + 4096 + (tid & 127) * 4) = 0x38383838u;
        if constexpr (PP || TWO) *reinterpret_cast<uint32_t*>(Vt2 + (tid >> 7) * 4608 + 4096 + (tid & 127) * 4) = 0x38383838u;
        if constexpr (XP) *reinterpret_cast<uint32_t*>(VtX + (tid >> 7) * 4608 + 4096 + (tid & 127) * 4) = 0x38383838u;
    }
    __syncthreads();

    if (warp >= 8) {
        const int pw = warp - 8;   // producer warp: keys 32pw .. 32pw+31 of each tile
        // ---------------- producer ----------------
        const int* ptab = p.page_table + (size_t)b * p.pt_stride + kstart;
        const uint32_t ring_u = smem_u32(idx_ring);
        bool srt_ok = false;
        auto issue_idx = [&](int tile) {   // 64 page-table entries of a tile -> ring slot (zero beyond the keys)
            if (tile < ntiles && !(srt_ok && tile >= SP_ && tile < SP_ + nsv)) {
                const int k0 = tile * TK + pw * 32 + lane;
                const uint32_t d = ring_u + ((tile % VIR) * 64 + pw * 32 + lane) * 4;
                cp_async4(d, ptab + (k0 < nkeys ? k0 : 0), k0 < nkeys ? 4 : 0);
            }
        };
#pragma unroll
        for (int t = 0; t < VPDk; ++t) { issue_idx(t); cp_commit(); }
        const int c = lane & 7, rsub = pw * 4 + (lane >> 3);   // lane: 16B chunk c of keys rsub*8 + i
        const uint64_t kb_u = reinterpret_cast<uint64_t>(p.k_cache + hp * 128 + c * 16);
        const uint64_t vb_u = reinterpret_cast<uint64_t>(p.v_cache + hp * 128 + c * 16);
        const uint32_t rbu = (uint32_t)row_bytes;
        const uint32_t ks_u = smem_u32(Ks) + rsub * 1024, vs_u = smem_u32(Vs) + rsub * 1024;
        const int cache_end = min(kend, seq);   // keys below come from the cache
        uint32_t dsw[8];   // smem offset of row rsub*16 + j (j < 8) of a slot, chunk c, 128B swizzle
#pragma unroll
        for (int j = 0; j < 8; ++j) dsw[j] = j * 128 + ((c ^ j) << 4);
        uint32_t rbu2;
        asm volatile("mov.u32 %0, %1;" : "=r"(rbu2) : "r"(rbu));
        bool staged_ready = false;
        const uint32_t xg = lane >> 2, xt = lane & 3;
        const uint32_t xvt = smem_u32(Vt) + pw * 4608 + 2 * xg * 64 + 4 * xt;
        auto xpose = [&](int tt) {   // XP: V^T of head pw (the work of the 4 consumer warps)
            const int xs = tt % STAGES, xv = tt % VNT;
            if (tt >= VNT) mbar_wait(vfb + 8 * (2 * VNT + 2 * xv + pw), ((tt / VNT) - 1) & 1);
            mbar_wait(bar_u + 8 * xs, (tt / STAGES) & 1);
            const uint32_t vo = xv ? vtxl : 0u;
#pragma unroll
            for (int wq = 0; wq < 4; ++wq) {
                const uint32_t lb = smem_u32(Vs) + lane * 128 + (((pw * 4 + wq) ^ (lane & 7)) << 4) + xs * 8192;
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    uint32_t r0, r1, r2, r3;
                    ldsm_x4_t(lb + blk * 4096, r0, r1, r2, r3);
                    const uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                           __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t m = blk * 2 + (q >> 1);
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(xvt + wq * 1024 + ((m ^ (xg & 3)) << 4) + (q & 1) * 64 + vo), "r"(w[q]) : "memory");
                    }
                }
            }
            fence_async_smem();
            __syncwarp();
            if (lane == 0) mbar_arrive(vfb + 8 * (2 * xv + pw));
        };
        for (int T = 0; T < ntiles; ++T) {
            if (T == max(0, ntiles - (TWO ? 4 : 8))) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
            const int slot = T % STAGES;
            if (TWO && nsv > 0 && T == SP_) { named_bar(10, 320); srt_ok = (*reinterpret_cast<volatile int*>(sflag) == 0); }
            if ((WIN || U == 1) && T == 1) named_bar(5, 320);
            if (TWO && !WIN && U != 1 && T == 2) named_bar(5, 320);   // queries first: later tiles wait for the prologue
            if (T >= STAGES) mbar_wait(bar_u + 8 * (STAGES + slot), ((T / STAGES) - 1) & 1);
            issue_idx(T + VPDk);
            cp_wait<VPDk - 1>();   // this tile's page-table entries have landed
            __syncwarp();
            const uint32_t ir = ring_u + ((T % VIR) * 64 + rsub * 8) * 4;
            int rows[8];
            if (srt_ok && T >= SP_ && T < SP_ + nsv) {
                const uint32_t la = smem_u32(slist + (T - SP_) * TK + rsub * 8);
#pragma unroll
                for (int q = 0; q < 2; ++q)
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(rows[4 * q]), "=r"(rows[4 * q + 1]), "=r"(rows[4 * q + 2]), "=r"(rows[4 * q + 3]) : "r"(la + 16 * q));
            } else {
#pragma unroll
            for (int q = 0; q < 2; ++q)
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(rows[4 * q]), "=r"(rows[4 * q + 1]), "=r"(rows[4 * q + 2]), "=r"(rows[4 * q + 3]) : "r"(ir + 16 * q));
            }
            const int kpos0 = kstart + T * TK + rsub * 8;
            const uint32_t kso = ks_u + slot * 8192, vso = vs_u + slot * 8192;
            const bool staged = last && kstart + T * TK + TK > seq;   // warp-uniform
            if (!staged && kpos0 + 8 <= cache_end) {   // all 8 rows of this lane come from the cache
#define VROW(I, OFF) { uint64_t ka, va; \
                    asm volatile("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rows[I]), "r"(rbu), "l"(kb_u)); \
                    asm volatile("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rows[I]), "r"(rbu2), "l"(vb_u)); \
                    const uint32_t d = kso + dsw[(I) & 7]; \
                    asm volatile("cp.async.cg.shared.global.L2::128B [%0+" #OFF "], [%1], 16;\n" :: "r"(d), "l"(ka)); \
                    asm volatile("cp.async.cg.shared.global.L2::128B [%0+%2], [%1], 16;\n" :: "r"(d + STAGES * 8192), "l"(va), "n"(OFF)); }
                VROW(0, 0) VROW(1, 0) VROW(2, 0) VROW(3, 0) VROW(4, 0) VROW(5, 0) VROW(6, 0) VROW(7, 0)
#undef VROW
                mbar_cp_arrive(bar_u + 8 * slot);
            } else if (!staged) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int z = (kpos0 + i < cache_end) ? 16 : 0;
                    const uint64_t off = (uint64_t)(uint32_t)rows[i] * rbu;
                    const uint32_t dof = i * 128 + ((c ^ (i & 7)) << 4);
                    cp_async16(kso + dof, reinterpret_cast<const void*>(kb_u + off), z);
                    cp_async16(vso + dof, reinterpret_cast<const void*>(vb_u + off), z);
                }
                mbar_cp_arrive(bar_u + 8 * slot);
            } else {
                if (!staged_ready) { named_bar(3, 320); staged_ready = true; }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int pos = kpos0 + i;
                    const uint32_t dof = i * 128 + ((c ^ (i & 7)) << 4);
                    if (pos >= seq && pos < kend) {
                        const int j = pos - seq;
                        *reinterpret_cast<uint4*>(Ks + slot * 8192 + rsub * 1024 + dof) = *reinterpret_cast<const uint4*>(stK + j * 128 + c * 16);
                        *reinterpret_cast<uint4*>(Vs + slot * 8192 + rsub * 1024 + dof) = *reinterpret_cast<const uint4*>(stV + j * 128 + c * 16);
                    } else {
                        const int z = (pos < cache_end) ? 16 : 0;
                        const uint64_t off = (uint64_t)(uint32_t)rows[i] * rbu;
                        cp_async16(kso + dof, reinterpret_cast<const void*>(kb_u + off), z);
                        cp_async16(vso + dof, reinterpret_cast<const void*>(vb_u + off), z);
                    }
                }
                cp_wait_all();
                fence_async_smem();
                mbar_arrive(bar_u + 8 * slot);
            }
            cp_commit();
            if constexpr (XP) {
                if (T >= VTD) xpose(T - VTD);
                named_bar(7, 64);   // both producer warps done with tile T - VTD before either reuses its slot
            }
        }
        if ((WIN || U == 1) && ntiles <= 1) named_bar(5, 320);
        if (TWO && !WIN && U != 1 && ntiles <= 2) named_bar(5, 320);
        if constexpr (XP) for (int tt = max(0, ntiles - VTD); tt < ntiles; ++tt) xpose(tt);
        cp_wait<0>();
        return;
    }

    // ---------------- consumers ----------------
    const int h = __shfl_sync(0xffffffff, warp >> 2, 0);    // kv head in pair == warpgroup (warp-uniform)
    const int wq = __shfl_sync(0xffffffff, warp & 3, 0);    // rows 16wq..16wq+15 = tokens 2wq, 2wq+1
    const int hl = lane & 15, hr = lane >> 4;
    const int hw = warp * 2 + hr;   // half-warp 0..15 = q head in pair
    // query rows: half-warp hw = q head hw of the pair, token k; 4 dims per lane
    uint2 qpre8[L];
#pragma unroll
    for (int k = 0; k < L; ++k)
        qpre8[k] = *reinterpret_cast<const uint2*>(p.qkv + (size_t)(b * L + k) * qkv_stride + (hp * 16 + hw) * 64 + 4 * hl);
    uint2 kpre8 = make_uint2(0, 0), vpre8 = make_uint2(0, 0);
    int64_t loc = 0;
    const int jn = hw >> 1, hn = hw & 1;   // new token jn, kv head hn
    if (last) {
        const __nv_bfloat16* base = p.qkv + (size_t)(b * L + jn) * qkv_stride;
        kpre8 = *reinterpret_cast<const uint2*>(base + hq * 64 + (hp * 2 + hn) * 64 + 4 * hl);
        vpre8 = *reinterpret_cast<const uint2*>(base + (hq + hkv) * 64 + (hp * 2 + hn) * 64 + 4 * hl);
        loc = p.cache_loc[b * L + jn];
    }
    if constexpr (TWO) {
        if (nsv > 0) {
            if (tid < 64) scur[tid] = 0;
            if (tid == 0) *sflag = 0;
            named_bar(4, 256);
            const int n4 = nsv * (TK / 4);
            const int* srcv = p.page_table + (size_t)b * p.pt_stride + kstart + SP_ * TK;
            int vv4[3][4];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int i = tid + 256 * j;
                vv4[j][0] = vv4[j][1] = vv4[j][2] = vv4[j][3] = -1;
                if (i < n4) asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];\n" : "=r"(vv4[j][0]), "=r"(vv4[j][1]), "=r"(vv4[j][2]), "=r"(vv4[j][3]) : "l"(srcv + 4 * i));
            }
            int bad = 0;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int* c4 = vv4[j];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int r = c4[q];
                    if (r >= 0) { if (r >= (1 << 22)) bad = 1; else atomicAdd(&scur[r >> 16], 1); }
                }
            }
            if (bad) atomicOr(sflag, 1);
            named_bar(4, 256);
            if (warp == 0) {
                const int h0 = scur[2 * lane], h1 = scur[2 * lane + 1];
                int x = h0 + h1;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
                const int ex = x - h0 - h1;
                soff[2 * lane] = ex; soff[2 * lane + 1] = ex + h0;
                if (lane == 31) soff[64] = x;
            }
            named_bar(4, 256);
            if (tid < 64) scur[tid] = soff[tid];
            named_bar(4, 256);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int* c4 = vv4[j];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int r = c4[q];
                    if (r >= 0 && r < (1 << 22)) slist[atomicAdd(&scur[r >> 16], 1)] = r;
                }
            }
            named_arrive(10, 320);
        }
    }
    if (WIN) {
        float sv, cv;
        sincosf(angv, &sv, &cv);
        rtab[tid] = cv; rtab[256 + tid] = sv;
        named_bar(4, 256);
    }
    {
        const int qh = hw >> 3;   // kv head of this q head
#pragma unroll
        for (int k = 0; k < L; ++k) {
            const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].x));
            const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].y));
            float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
            float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
            for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            const int qr = k * 8 + (hw & 7);
            const int off = qr * 128 + ((((qh * 4 + (hl >> 2)) ^ (qr & 7))) << 4) + (hl & 3) * 4;
            x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
            if (WIN) {
                const float2 cc = *reinterpret_cast<const float2*>(rtab + k * 32 + 2 * hl);
                const float2 sn = *reinterpret_cast<const float2*>(rtab + 256 + k * 32 + 2 * hl);
                const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
                const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
                x0 = y0; x1 = y1; x2 = y2; x3 = y3;
            }
            *reinterpret_cast<uint32_t*>(Qs + off) = (uint32_t)pack_e4m3x2(x0, x1) | ((uint32_t)pack_e4m3x2(x2, x3) << 16);
        }
        if (last) {
            const float ksc = 1.f / *p.k_scale, vsc = 1.f / *p.v_scale;
            const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8.x));
            const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8.y));
            float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
            float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
            for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * ksc;
            x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
            if (WIN) {
                const float2 cc = *reinterpret_cast<const float2*>(rtab + jn * 32 + 2 * hl);
                const float2 sn = *reinterpret_cast<const float2*>(rtab + 256 + jn * 32 + 2 * hl);
                const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
                const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
                x0 = y0; x1 = y1; x2 = y2; x3 = y3;
            }
            const uint32_t k8 = (uint32_t)pack_e4m3x2(x0, x1) | ((uint32_t)pack_e4m3x2(x2, x3) << 16);
            const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8.x));
            const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8.y));
            const uint32_t v8 = (uint32_t)pack_e4m3x2(v01.x * vsc, v01.y * vsc) | ((uint32_t)pack_e4m3x2(v23.x * vsc, v23.y * vsc) << 16);
            *reinterpret_cast<uint32_t*>(p.k_cache + loc * row_bytes + (hp * 2 + hn) * 64 + 4 * hl) = k8;
            *reinterpret_cast<uint32_t*>(p.v_cache + loc * row_bytes + (hp * 2 + hn) * 64 + 4 * hl) = v8;
            *reinterpret_cast<uint32_t*>(stK + jn * 128 + hn * 64 + 4 * hl) = k8;
            *reinterpret_cast<uint32_t*>(stV + jn * 128 + hn * 64 + 4 * hl) = v8;
            named_arrive(3, 320);
        }
    }
    if (WIN || U == 1 || TWO) named_arrive(5, 320);
    fence_async_smem();
    named_bar(4, 256);

    const int g = lane >> 2, t = lane & 3;
    const int tokA = 2 * wq, tokB = 2 * wq + 1;
    const int posA = seq + tokA, posB = seq + tokB;
    const float sc = p.score_scale * (*p.k_scale);
    const uint32_t qs_u = smem_u32(Qs), ks_u = smem_u32(Ks);
    const uint32_t vt_u = smem_u32(Vt) + h * 4608;
    const uint64_t dq0 = make_desc(qs_u + h * 64, 1024, 1);
    const uint64_t dk0 = make_desc(ks_u + h * 64, 1024, 1);
    const uint64_t dv = make_desc(vt_u, 512, 2);
    uint32_t qa[2][4];   // Q as the A operand of QK: rows 16wq+g (+8), dims 32kk + 4t (+16)
    {
        const int r = 16 * wq + g;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rr = r + 8 * (i & 1), ch = h * 4 + 2 * kk + (i >> 1);
                qa[kk][i] = *reinterpret_cast<const uint32_t*>(Qs + rr * 128 + ((ch ^ (rr & 7)) << 4) + 4 * t);
            }
    }

    float o[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;
    uint32_t sfr[16];
    float mA = -INFINITY, mB = -INFINITY;

    // transpose addresses (loop invariant): ldmatrix source rows, and the 4 swizzled Vt destinations of this lane
    const uint32_t ldsm_base = smem_u32(Vs) + lane * 128 + (((h * 4 + wq) ^ (lane & 7)) << 4);
    uint32_t vtd[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) vtd[m] = vt_u + (16 * wq + 2 * g) * 64 + 4 * t + ((m ^ (g & 3)) << 4);

    if constexpr (PP && false) {
    auto xpose = [&](int tt) {   // V^T of tile tt (head h, dims 16wq..) into buffer tt & 1
        const int sl = tt % STAGES;
        const uint32_t vo = (tt & 1) ? vtdl : 0u;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            uint32_t r0, r1, r2, r3;
            ldsm_x4_t(ldsm_base + sl * 8192 + blk * 4096, r0, r1, r2, r3);
            const uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                   __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
#pragma unroll
            for (int q = 0; q < 4; ++q)
                asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(vtd[blk * 2 + (q >> 1)] + (q & 1) * 64 + vo), "r"(w[q]) : "memory");
        }
    };
    if (ntiles > 0) {
        mbar_wait(bar_u, 0u);
        wg_fence();
        wgmma_rs16qz(sfr, qa[0], dk0);
        wgmma_rs16q(sfr, qa[1], dk0 + 2);
        wg_commit();
        xpose(0);
        fence_async_smem();
        named_bar(1 + h, 128);
        wg_wait<0>();
        reg_fence16(sfr);
        if (wq == 0 && lane == 0) mbar_arrive(bar_u + 8 * STAGES);
    }
#pragma unroll 1
    for (int it = 0; it < ntiles; ++it) {
        const bool nx = it + 1 < ntiles;
        const int sn = (it + 1) % STAGES;
        uint32_t sfn[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) sfn[i] = 0u;
        if (nx) {
            mbar_wait(bar_u + 8 * sn, (uint32_t)((it + 1) / STAGES) & 1u);
            const uint64_t db = dk0 + (uint64_t)(sn * 512);
            wg_fence();
            wgmma_rs16qz(sfn, qa[0], db);
            wgmma_rs16q(sfn, qa[1], db + 2);
            wg_commit();
        }
        uint32_t pa[2][4];
        float alA, alB;
        bool grow;
        {
            const int tb = kstart + it * TK;
            const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (WIN && tb <= seq + L - 1 - p.window);
            if (need_mask) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int pr = rr ? posB : posA;
                        const int kp = tb + n * 8 + 2 * t;
                        const bool ok0 = (kp < kend) && (kp <= pr) && (!WIN || kp > pr - p.window);
                        const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr) && (!WIN || kp + 1 > pr - p.window);
                        uint32_t v = sfr[2 * n + rr];
                        v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                        v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                        sfr[2 * n + rr] = v;
                    }
                }
            }
            uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
#pragma unroll
            for (int n = 2; n < 8; ++n) { xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]); }
            float2 fa = h22f(xa), fb = h22f(xb);
            float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
            grow = __any_sync(0xffffffff, mxA * sc > mA + 0.5f || mxB * sc > mB + 0.5f);
            alA = 1.f; alB = 1.f;
            if (grow) {
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
                const float mnA = ceilf(fmaxf(mA, mxA * sc) * 8.f) * 0.125f, mnB = ceilf(fmaxf(mB, mxB * sc) * 8.f) * 0.125f;
                alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
                alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
                mA = mnA; mB = mnB;
            }
            const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
            const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
            const uint32_t sc2 = f2h2(8.f * sc, 8.f * sc), bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB);
            const uint32_t lo2 = 0x64006400u;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                if ((VPOLY >> n) & 1) {
                    sfr[2 * n] = ex2_poly(hfma2u(sfr[2 * n], sc2, bA2));
                    sfr[2 * n + 1] = ex2_poly(hfma2u(sfr[2 * n + 1], sc2, bB2));
                } else {
                    sfr[2 * n] = hmax2u(hfma2u(sfr[2 * n], sc2, bA2), lo2);
                    sfr[2 * n + 1] = hmax2u(hfma2u(sfr[2 * n + 1], sc2, bB2), lo2);
                }
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint32_t* q8 = sfr + 8 * m;
                pa[m][0] = __byte_perm(q8[0], q8[2], 0x6420);
                pa[m][1] = __byte_perm(q8[1], q8[3], 0x6420);
                pa[m][2] = __byte_perm(q8[4], q8[6], 0x6420);
                pa[m][3] = __byte_perm(q8[5], q8[7], 0x6420);
            }
        }
        if (grow) {
#pragma unroll
            for (int n = 0; n < 9; ++n) {
                o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
            }
        }
        wg_fence();
        const uint64_t dvb = dv + (uint64_t)(((it & 1) ? vtdl : 0u) >> 4);
        wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dvb);
        wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dvb + 2);
        wg_commit();
        if (nx) xpose(it + 1);
        fence_async_smem();
        named_bar(1 + h, 128);
        wg_wait<0>();
        reg_fence36(o);
        reg_fence16(sfn);
        if (nx && wq == 0 && lane == 0) mbar_arrive(bar_u + 8 * (STAGES + sn));
#pragma unroll
        for (int i = 0; i < 16; ++i) sfr[i] = sfn[i];
    }
    } else if constexpr (TWO) {
    const uint32_t sc2 = f2h2(8.f * sc, 8.f * sc);
    const uint32_t lo2 = 0x64006400u;
    auto maskt = [&](uint32_t* sf, int tb) {
        if ((tb + TK - 1 >= kend) || (tb + TK - 1 > seq)) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int pr = rr ? posB : posA;
                    const int kp = tb + n * 8 + 2 * t;
                    const bool ok0 = (kp < kend) && (kp <= pr);
                    const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr);
                    uint32_t v = sf[2 * n + rr];
                    v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                    v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                    sf[2 * n + rr] = v;
                }
            }
        }
    };
    auto xposeT = [&](int slot, uint32_t off) {
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            uint32_t r0, r1, r2, r3;
            ldsm_x4_t(ldsm_base + slot * 8192 + blk * 4096, r0, r1, r2, r3);
            const uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                   __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
#pragma unroll
            for (int q = 0; q < 4; ++q)
                asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(vtd[blk * 2 + (q >> 1)] + (q & 1) * 64 + off), "r"(w[q]) : "memory");
        }
    };
    // running max update from the tile max (packed f16 xa / xb of rows A / B): returns the rescale factors
    auto mupd = [&](uint32_t xa, uint32_t xb, float& alA, float& alB) -> bool {
        float2 fa = h22f(xa), fb = h22f(xb);
        float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
        const bool grow = __any_sync(0xffffffff, mxA * sc > mA + 0.5f || mxB * sc > mB + 0.5f);
        alA = 1.f; alB = 1.f;
        if (grow) {
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
            const float mnA = ceilf(fmaxf(mA, mxA * sc) * 8.f) * 0.125f, mnB = ceilf(fmaxf(mB, mxB * sc) * 8.f) * 0.125f;
            alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
            alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
            mA = mnA; mB = mnB;
        }
        return grow;
    };
    auto cvtp = [&](uint32_t* sf, uint32_t (*pa)[4], uint32_t bA2, uint32_t bB2) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            sf[2 * n] = hmax2u(hfma2u(sf[2 * n], sc2, bA2), lo2);
            sf[2 * n + 1] = hmax2u(hfma2u(sf[2 * n + 1], sc2, bB2), lo2);
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const uint32_t* q8 = sf + 8 * m;
            pa[m][0] = __byte_perm(q8[0], q8[2], 0x6420);
            pa[m][1] = __byte_perm(q8[1], q8[3], 0x6420);
            pa[m][2] = __byte_perm(q8[4], q8[6], 0x6420);
            pa[m][3] = __byte_perm(q8[5], q8[7], 0x6420);
        }
    };
    auto rescale = [&](bool grow, float alA, float alB) {
        if (grow) {
#pragma unroll
            for (int n = 0; n < 9; ++n) {
                o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
            }
        }
    };
    auto tile1 = [&](int it, int slot) {
        mbar_wait(bar_u + 8 * slot, (uint32_t)(it / STAGES) & 1u);
        wg_fence();
        wgmma_ss16(sfr, dq0, dk0 + (uint64_t)(slot * 512), 0);
        wgmma_ss16(sfr, dq0 + 2, dk0 + (uint64_t)(slot * 512) + 2, 1);
        wg_commit();
        xposeT(slot, 0u);
        fence_async_smem();
        named_bar(1 + h, 128);
        wg_wait<0>();
        reg_fence16(sfr);
        if (wq == 0 && lane == 0) mbar_arrive(bar_u + 8 * (STAGES + slot));
        maskt(sfr, kstart + it * TK);
        uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
#pragma unroll
        for (int n = 2; n < 8; ++n) { xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]); }
        float alA, alB;
        const bool grow = mupd(xa, xb, alA, alB);
        const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
        const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
        uint32_t pa[2][4];
        cvtp(sfr, pa, f2h2(bA, bA), f2h2(bB, bB));
        rescale(grow, alA, alB);
        wg_fence();
        wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dv);
        wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dv + 2);
        wg_commit();
        wg_wait<0>();
        reg_fence36(o);
    };
    auto tile2 = [&](int it, int sa) {   // tiles it (slot sa) and it + 1 (slot sa + 1), same ring phase
        const int sb = sa + 1;
        const uint32_t ph = (uint32_t)(it / STAGES) & 1u;
        uint32_t s1[16];
        mbar_wait(bar_u + 8 * sa, ph);
        wg_fence();
        wgmma_ss16(sfr, dq0, dk0 + (uint64_t)(sa * 512), 0);
        wgmma_ss16(sfr, dq0 + 2, dk0 + (uint64_t)(sa * 512) + 2, 1);
        wg_commit();
        xposeT(sa, 0u);
        mbar_wait(bar_u + 8 * sb, ph);
        wg_fence();
        wgmma_ss16(s1, dq0, dk0 + (uint64_t)(sb * 512), 0);
        wgmma_ss16(s1, dq0 + 2, dk0 + (uint64_t)(sb * 512) + 2, 1);
        wg_commit();
        xposeT(sb, vtdl);
        fence_async_smem();
        named_bar(1 + h, 128);
        wg_wait<0>();
        reg_fence16(sfr);
        reg_fence16(s1);
        if (wq == 0 && lane == 0) { mbar_arrive(bar_u + 8 * (STAGES + sa)); mbar_arrive(bar_u + 8 * (STAGES + sb)); }
        maskt(sfr, kstart + it * TK);
        maskt(s1, kstart + (it + 1) * TK);
        uint32_t xa = hmax2u(sfr[0], s1[0]), xb = hmax2u(sfr[1], s1[1]);
#pragma unroll
        for (int n = 1; n < 8; ++n) { xa = hmax2u(xa, hmax2u(sfr[2 * n], s1[2 * n])); xb = hmax2u(xb, hmax2u(sfr[2 * n + 1], s1[2 * n + 1])); }
        float alA, alB;
        const bool grow = mupd(xa, xb, alA, alB);
        const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
        const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
        const uint32_t bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB);
        uint32_t pa[2][4], pb[2][4];
        cvtp(sfr, pa, bA2, bB2);
        cvtp(s1, pb, bA2, bB2);
        rescale(grow, alA, alB);
        const uint64_t dv2 = dv + (uint64_t)(vtdl >> 4);
        wg_fence();
        wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dv);
        wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dv + 2);
        wgmma_rs72(o, pb[0][0], pb[0][1], pb[0][2], pb[0][3], dv2);
        wgmma_rs72(o, pb[1][0], pb[1][1], pb[1][2], pb[1][3], dv2 + 2);
        wg_commit();
        wg_wait<0>();
        reg_fence36(o);
    };
    int it = 0;
    for (; it + 4 <= ntiles; it += 4) { tile2(it, 0); tile2(it + 2, 2); }
    {
        const int rem = ntiles - it;
        if (rem >= 2) tile2(it, 0);
        if (rem == 3) tile1(it + 2, 2);
        if (rem == 1) tile1(it, 0);
    }
    } else {
    // U == STAGES: the loop is unrolled over the ring so slots, descriptors and addresses are constants
    for (int it0 = 0; it0 < ntiles; it0 += U) {
#pragma unroll
    for (int k = 0; k < U; ++k) {
        const int it = it0 + k;
        if (it >= ntiles) break;
        const int slot = (U == STAGES) ? k : it % STAGES;
        const uint32_t ph = (uint32_t)(it / STAGES) & 1u;
        mbar_wait(bar_u + 8 * slot, ph);
        {
            const uint64_t db = dk0 + (uint64_t)(slot * 512);   // 8192 B >> 4
            wg_fence();
            wgmma_rs16qz(sfr, qa[0], db);
            wgmma_rs16q(sfr, qa[1], db + 2);
            wg_commit();
        }
        const int vs = (U == STAGES) ? (k % VNT) : (it % VNT);
        if constexpr (!XP) {
        // V^T for this tile (head h): warp wq handles dims 16wq..16wq+15
    #pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                uint32_t r0, r1, r2, r3;
                ldsm_x4_t(ldsm_base + slot * 8192 + blk * 4096, r0, r1, r2, r3);
                const uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                       __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
    #pragma unroll
                for (int q = 0; q < 4; ++q)
                    asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(vtd[blk * 2 + (q >> 1)] + (q & 1) * 64), "r"(w[q]) : "memory");
            }
            fence_async_smem();
            named_bar(1 + h, 128);
            wg_wait<0>();
            reg_fence16(sfr);
            if (wq == 0 && lane == 0) mbar_arrive(bar_u + 8 * (STAGES + slot));   // K and V of the slot consumed
        } else {
            wg_wait<0>();
            reg_fence16(sfr);
            if (lane == 0) mbar_arrive(bar_u + 8 * (STAGES + slot));   // K read
        }

        uint32_t pa[2][4];
        float alA, alB;
        bool grow;
        {
            const int tb = kstart + it * TK;
            const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (WIN && tb <= seq + L - 1 - p.window);
            if (need_mask) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int pr = rr ? posB : posA;
                        const int kp = tb + n * 8 + 2 * t;
                        const bool ok0 = (kp < kend) && (kp <= pr) && (!WIN || kp > pr - p.window);
                        const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr) && (!WIN || kp + 1 > pr - p.window);
                        uint32_t v = sfr[2 * n + rr];
                        v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                        v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                        sfr[2 * n + rr] = v;
                    }
                }
            }
            uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
#pragma unroll
            for (int n = 2; n < 8; ++n) { xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]); }
            float2 fa = h22f(xa), fb = h22f(xb);
            float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
            grow = __any_sync(0xffffffff, mxA * sc > mA + 0.5f || mxB * sc > mB + 0.5f);
            alA = 1.f; alB = 1.f;
            if (grow) {
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
                const float mnA = ceilf(fmaxf(mA, mxA * sc) * 8.f) * 0.125f, mnB = ceilf(fmaxf(mB, mxB * sc) * 8.f) * 0.125f;
                alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
                alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
                mA = mnA; mB = mnB;
            }
            const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
            const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
            const uint32_t sc2 = f2h2(8.f * sc, 8.f * sc), bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB);
            const uint32_t lo2 = 0x64006400u;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                if ((VPOLY >> n) & 1) {
                    sfr[2 * n] = ex2_poly(hfma2u(sfr[2 * n], sc2, bA2));
                    sfr[2 * n + 1] = ex2_poly(hfma2u(sfr[2 * n + 1], sc2, bB2));
                } else {
                    sfr[2 * n] = hmax2u(hfma2u(sfr[2 * n], sc2, bA2), lo2);
                    sfr[2 * n + 1] = hmax2u(hfma2u(sfr[2 * n + 1], sc2, bB2), lo2);
                }
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint32_t* q8 = sfr + 8 * m;
                pa[m][0] = __byte_perm(q8[0], q8[2], 0x6420);
                pa[m][1] = __byte_perm(q8[1], q8[3], 0x6420);
                pa[m][2] = __byte_perm(q8[4], q8[6], 0x6420);
                pa[m][3] = __byte_perm(q8[5], q8[7], 0x6420);
            }
        }
        if (grow) {
#pragma unroll
            for (int n = 0; n < 9; ++n) {
                o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
            }
        }
        uint64_t dvb = dv;
        if constexpr (XP) {
            mbar_wait(vfb + 8 * (2 * vs + h), (uint32_t)(it / VNT) & 1u);   // V^T of this tile ready
            dvb = dv + (uint64_t)((vs ? vtxl : 0u) >> 4);
        }
        wg_fence();
        wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dvb);
        wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dvb + 2);
        wg_commit();
        wg_wait<0>();
        reg_fence36(o);
        if constexpr (XP) { if (lane == 0) mbar_arrive(vfb + 8 * (2 * VNT + 2 * vs + h)); }   // V^T slot free
    }
    }
    }

    const float lA = o[32], lB = o[34];

    const int NSP = p.nsplit;
    const int head = hp * 16 + h * 8 + g;
    {
        const int R = (b * L + tokA) * hq + head;
        // bf16, full 32B sectors: lane t of a quad gathers dims 16m + 4t .. +3 from its quad (shfl)
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.ws_o) + ((size_t)R * NSP + s) * 64 + 4 * t;
        const int sa = (lane & ~3) | ((2 * t) & 3), sb = (lane & ~3) | ((2 * t + 1) & 3);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t q[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) q[u] = pack_bf2(o[4 * (2 * m + u)], o[4 * (2 * m + u) + 1]);
            const uint32_t a0 = __shfl_sync(0xffffffff, q[0], sa), a1 = __shfl_sync(0xffffffff, q[1], sa);
            const uint32_t b0 = __shfl_sync(0xffffffff, q[0], sb), b1 = __shfl_sync(0xffffffff, q[1], sb);
            *reinterpret_cast<uint2*>(dst + 16 * m) = t < 2 ? make_uint2(a0, b0) : make_uint2(a1, b1);
        }
        if (t == 0) p.ws_ml[((size_t)(R >> 3) * NSP + s) * 8 + (R & 7)] = make_float2(mA, lA);
    }
    {
        const int R = (b * L + tokB) * hq + head;
        // bf16, full 32B sectors: lane t of a quad gathers dims 16m + 4t .. +3 from its quad (shfl)
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.ws_o) + ((size_t)R * NSP + s) * 64 + 4 * t;
        const int sa = (lane & ~3) | ((2 * t) & 3), sb = (lane & ~3) | ((2 * t + 1) & 3);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t q[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) q[u] = pack_bf2(o[4 * (2 * m + u) + 2], o[4 * (2 * m + u) + 3]);
            const uint32_t a0 = __shfl_sync(0xffffffff, q[0], sa), a1 = __shfl_sync(0xffffffff, q[1], sa);
            const uint32_t b0 = __shfl_sync(0xffffffff, q[0], sb), b1 = __shfl_sync(0xffffffff, q[1], sb);
            *reinterpret_cast<uint2*>(dst + 16 * m) = t < 2 ? make_uint2(a0, b0) : make_uint2(a1, b1);
        }
        if (t == 0) p.ws_ml[((size_t)(R >> 3) * NSP + s) * 8 + (R & 7)] = make_float2(mB, lB);
    }
    if constexpr (SEM) {
        named_bar(6, 256);
        if (threadIdx.x == 0) group_signal((unsigned)(b * (hkv / 2) + hp));
    }
}


// ---- verify kernel, one warpgroup per (split, kv head, request) ----
// 64 rows = (token j, q head hl of this kv head) at row j*8+hl.  K/V rows are this head's 64 bytes, kept in
// smem with the 64B swizzle; S = Q K^T (wgmma SS, f16 accumulators), softmax in f16x2, O += P V (wgmma RS,
// V transposed to K-major).
template <int L, int STAGES, int MINB, bool PS1, bool QH>
__global__ void __launch_bounds__(128, MINB) attn_h(Params p) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    const float kscl = *p.k_scale, vscl = *p.v_scale;
    constexpr int TK = 64;
    constexpr int ROWS = L * 8;
    static_assert(L == 8, "verify block");
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw_u32 = smem_u32(smem_raw);
    uint8_t* smem = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
    uint8_t* Ks = smem;                          // [STAGES][64 keys][64B]  SW64
    uint8_t* Vs = Ks + STAGES * 4096;            // [STAGES][64 keys][64B]  SW64
    uint8_t* Vt = Vs + STAGES * 4096;            // [64 dims][64 keys] SW64
    uint8_t* Qs = Vt + 4608;                     // [64 rows][64B] SW64 (Vt rows 64-71 = fp8 ones)
    float* cs_tab = (float*)Vt;                  // rope tables: prologue only, aliased with Vt
    float* sn_tab = cs_tab + L * 32;
    uint8_t* stK = Qs + 4096;                    // [L][64B] new-token K, then V
    uint8_t* stV = stK + L * 64;
    int* idx_sm = (int*)(stV + L * 64);          // [IR][64] page-table entries, loaded DI tiles ahead
    constexpr int IR = 4, DI = STAGES - 1;
    static_assert(IR >= DI + 1, "index ring");
    *reinterpret_cast<uint32_t*>(Vt + 4096 + (threadIdx.x & 127) * 4) = 0x38383838u;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int s = blockIdx.x, hh = blockIdx.y, b = blockIdx.z;
    const int hq = p.hq, hkv = p.hkv;
    const int qkv_stride = (2 * hq + 2 * hkv) * 64;
    const int row_bytes = hkv * 64;
    const int gq = hq / hkv;   // q heads per kv head (8)

    const int seq = p.seq_lens[b];
    const bool last = (s == p.nsplit - 1);
    // independent loads first: query rows, rope angles, and (last split) the new tokens' K/V and cache rows
    __nv_bfloat162 qpre[QH ? 1 : ROWS / 4];
#pragma unroll
    for (int k = 0; k < (QH ? 0 : ROWS / 4); ++k) {
        const int r = warp + 4 * k;
        qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + (r >> 3)) * qkv_stride + (hh * gq + (r & 7)) * 64 + 2 * lane);
    }
    // query rows: a half-warp per row, 4 dims per lane (lane & 15)
    const int hl = lane & 15, hr = lane >> 4;
    uint2 qpre8[QH ? ROWS / 8 : 1];
#pragma unroll
    for (int k = 0; k < (QH ? ROWS / 8 : 0); ++k) {
        const int r = warp + 4 * (2 * k + hr);
        qpre8[k] = *reinterpret_cast<const uint2*>(p.qkv + (size_t)(b * L + (r >> 3)) * qkv_stride + (hh * gq + (r & 7)) * 64 + 4 * hl);
    }
    float angp[L * 32 / 128];
    if (p.inv_freq) {
#pragma unroll
        for (int k = 0; k < L * 32 / 128; ++k) {
            const int i = tid + 128 * k;
            angp[k] = (float)p.positions[b * L + (i >> 5)] * p.inv_freq[i & 31];
        }
    }
    constexpr int NJ = (L + 3) / 4;
    __nv_bfloat162 kpre[NJ], vpre[NJ];
    int64_t locpre[NJ];
    constexpr int NJ8 = (L + 7) / 8;
    uint2 kpre8[NJ8], vpre8[NJ8];
    int64_t locpre8[NJ8];
    if (QH && last) {
#pragma unroll
        for (int k = 0; k < NJ8; ++k) {
            const int j = warp + 4 * (2 * k + hr);
            if (j < L) {
                const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                kpre8[k] = *reinterpret_cast<const uint2*>(base + hq * 64 + hh * 64 + 4 * hl);
                vpre8[k] = *reinterpret_cast<const uint2*>(base + (hq + hkv) * 64 + hh * 64 + 4 * hl);
                locpre8[k] = p.cache_loc[b * L + j];
            }
        }
    }
    if (!QH && last) {
#pragma unroll
        for (int k = 0; k < NJ; ++k) {
            const int j = warp + 4 * k;
            if (j < L) {
                const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                kpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + hh * 64 + 2 * lane);
                vpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + hh * 64 + 2 * lane);
                locpre[k] = p.cache_loc[b * L + j];
            }
        }
    }
    const int lo = p.window ? max(0, seq - p.window + 1) : 0;
    const int ncached = seq - lo;
    // whole tiles per split; the last split also takes the L new tokens
    const int chunk = (((ncached + p.nsplit - 1) / p.nsplit) + TK - 1) / TK * TK;
    const int kstart = min(lo + s * chunk, seq);
    const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq);
    const int nkeys = max(kend - kstart, 0);
    const int ntiles = (nkeys + TK - 1) / TK;
    // positions >= stage_from are the new tokens: their K/V come from smem (stage), not the cache
    const int stage_from = last ? seq : 0x7fffffff;

    // ---- loader: thread covers chunk (tid & 3) of keys (tid >> 2) and 32 + (tid >> 2), K and V ----
    const int* ptab = p.page_table + (size_t)b * p.pt_stride;
    const int kq = tid >> 2, c = tid & 3;
    // cache row of key k of a tile (page_size 1: the raw page-table entry, no dependent math); -1 = none
    const int rem0 = nkeys - kq, rem1 = nkeys - kq - 32;
    const int* pp = ptab + kstart + kq;
    auto load_idx = [&](int tile, int k) -> int {
        const int t64 = tile * TK;
        if (p.page_size == 1) {
            if (k == 0) return t64 < rem0 ? __ldg(pp + t64) : -1;
            return t64 < rem1 ? __ldg(pp + t64 + 32) : -1;
        }
        const int kk = k == 0 ? 0 : 32;
        const int pos = kstart + t64 + kq + kk;
        if (t64 >= (k == 0 ? rem0 : rem1)) return -1;
        const int pg = ptab[pos / p.page_size];
        return pg < 0 ? -1 : pg * p.page_size + pos % p.page_size;
    };
    const uint32_t idx_u = smem_u32(idx_sm);
    auto issue_idx = [&](int tile) {   // page_size 1: page-table entries of a tile -> ring (no wait)
        if (PS1 && tid < 64 && tile < ntiles) {
            const int t = tile * TK + tid;
            cp_async4(idx_u + ((tile % IR) * 64 + tid) * 4, ptab + kstart + (t < nkeys ? t : 0), t < nkeys ? 4 : 0);
        }
    };
    const uint8_t* kbase = p.k_cache + hh * 64 + c * 16;
    const uint8_t* vbase = p.v_cache + hh * 64 + c * 16;
    const uint32_t ks_u = smem_u32(Ks), vs_u = smem_u32(Vs);
    const uint32_t d0 = kq * 64 + ((c ^ ((kq >> 1) & 3)) << 4);
    const uint32_t d1 = (kq + 32) * 64 + ((c ^ (((kq + 32) >> 1) & 3)) << 4);
    const uint32_t rbu = (uint32_t)row_bytes;
    const ptrdiff_t vdiff = p.v_cache - p.k_cache;
    const uint32_t kd0 = ks_u + d0, kd1 = ks_u + d1, vd0 = vs_u + d0, vd1 = vs_u + d1;
    // staged: false in the prologue (stage not yet built: new-token rows are skipped and patched later)
    auto issue = [&](int tile, int r0, int r1, bool staged) {
        if (tile < ntiles) {
            const uint32_t so = (tile % STAGES) * 4096;
            const uint32_t u0 = (uint32_t)max(r0, 0), u1 = (uint32_t)max(r1, 0);
            const int z0 = r0 >= 0 ? 16 : 0, z1 = r1 >= 0 ? 16 : 0;
            if (kstart + (tile + 1) * TK <= stage_from) {
                cp_async16(ks_u + so + d0, kbase + (size_t)u0 * rbu, z0);
                cp_async16(ks_u + so + d1, kbase + (size_t)u1 * rbu, z1);
                cp_async16(vs_u + so + d0, vbase + (size_t)u0 * rbu, z0);
                cp_async16(vs_u + so + d1, vbase + (size_t)u1 * rbu, z1);
            } else {
                const int pos0 = kstart + tile * TK + kq, pos1 = pos0 + 32;
                if (pos0 >= stage_from && pos0 < kend) {
                    if (staged) {
                        *reinterpret_cast<uint4*>(Ks + so + d0) = *reinterpret_cast<const uint4*>(stK + (pos0 - seq) * 64 + c * 16);
                        *reinterpret_cast<uint4*>(Vs + so + d0) = *reinterpret_cast<const uint4*>(stV + (pos0 - seq) * 64 + c * 16);
                    }
                } else {
                    cp_async16(ks_u + so + d0, kbase + (size_t)u0 * rbu, z0);
                    cp_async16(vs_u + so + d0, vbase + (size_t)u0 * rbu, z0);
                }
                if (pos1 >= stage_from && pos1 < kend) {
                    if (staged) {
                        *reinterpret_cast<uint4*>(Ks + so + d1) = *reinterpret_cast<const uint4*>(stK + (pos1 - seq) * 64 + c * 16);
                        *reinterpret_cast<uint4*>(Vs + so + d1) = *reinterpret_cast<const uint4*>(stV + (pos1 - seq) * 64 + c * 16);
                    }
                } else {
                    cp_async16(ks_u + so + d1, kbase + (size_t)u1 * rbu, z1);
                    cp_async16(vs_u + so + d1, vbase + (size_t)u1 * rbu, z1);
                }
            }
        }
    };

    int ia = load_idx(0, 0), ib = load_idx(0, 1);
#pragma unroll
    for (int st = 0; st < (QH ? 1 : STAGES - 1); ++st) {
        const int na = load_idx(st + 1, 0), nb = load_idx(st + 1, 1);
        issue(st, ia, ib, false);
        cp_commit();
        ia = na; ib = nb;
    }
    if (p.inv_freq) {
#pragma unroll
        for (int k = 0; k < L * 32 / 128; ++k) {
            const int i = tid + 128 * k;
            float sv, cv;
            sincosf(angp[k], &sv, &cv);
            cs_tab[i] = cv; sn_tab[i] = sv;
        }
    }
    __syncthreads();
if constexpr (QH) {
#pragma unroll
    for (int k = 0; k < ROWS / 8; ++k) {
        const int r = warp + 4 * (2 * k + hr);     // = token*8 + head
        const int j = r >> 3;
        const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].x));
        const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].y));
        float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
        for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
        if (p.inv_freq) {
            const float2 cc = *reinterpret_cast<const float2*>(cs_tab + j * 32 + 2 * hl);
            const float2 sn = *reinterpret_cast<const float2*>(sn_tab + j * 32 + 2 * hl);
            const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
            const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
            x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        const int off = r * 64 + ((((hl >> 2) ^ ((r >> 1) & 3))) << 4) + (hl & 3) * 4;
        *reinterpret_cast<uint32_t*>(Qs + off) = (uint32_t)pack_e4m3x2(x0, x1) | ((uint32_t)pack_e4m3x2(x2, x3) << 16);
    }
    } else {
#pragma unroll
    for (int k = 0; k < ROWS / 4; ++k) {
        const int r = warp + 4 * k;     // = token*8 + head
        const int j = r >> 3;
        __nv_bfloat162 v2 = qpre[k];
        float x0 = __bfloat162float(v2.x), x1 = __bfloat162float(v2.y);
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        x0 *= rn; x1 *= rn;
        if (p.inv_freq) {
            float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
            float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
            x0 = y0; x1 = y1;
        }
        const int off = r * 64 + ((((lane >> 3) ^ ((r >> 1) & 3))) << 4) + (lane & 7) * 2;
        *reinterpret_cast<uint16_t*>(Qs + off) = pack_e4m3x2(x0, x1);
    }
    }
    if (last) {
        const float ksc = __frcp_rn(kscl), vsc = __frcp_rn(vscl);
        if constexpr (QH) {
#pragma unroll
        for (int k = 0; k < NJ8; ++k) {
            const int j = warp + 4 * (2 * k + hr);
            if (j < L) {
                const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8[k].x));
                const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8[k].y));
                float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
                float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
                for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
                if (p.inv_freq) {
                    const float2 cc = *reinterpret_cast<const float2*>(cs_tab + j * 32 + 2 * hl);
                    const float2 sn = *reinterpret_cast<const float2*>(sn_tab + j * 32 + 2 * hl);
                    const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
                    const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
                    x0 = y0; x1 = y1; x2 = y2; x3 = y3;
                }
                const uint32_t k8 = (uint32_t)pack_e4m3x2(x0 * ksc, x1 * ksc) | ((uint32_t)pack_e4m3x2(x2 * ksc, x3 * ksc) << 16);
                const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8[k].x));
                const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8[k].y));
                const uint32_t v8 = (uint32_t)pack_e4m3x2(v01.x * vsc, v01.y * vsc) | ((uint32_t)pack_e4m3x2(v23.x * vsc, v23.y * vsc) << 16);
                const int64_t row = locpre8[k];
                *reinterpret_cast<uint32_t*>(p.k_cache + row * row_bytes + hh * 64 + 4 * hl) = k8;
                *reinterpret_cast<uint32_t*>(p.v_cache + row * row_bytes + hh * 64 + 4 * hl) = v8;
                *reinterpret_cast<uint32_t*>(stK + j * 64 + 4 * hl) = k8;
                *reinterpret_cast<uint32_t*>(stV + j * 64 + 4 * hl) = v8;
            }
        }
        } else
#pragma unroll
        for (int k = 0; k < NJ; ++k) {
            const int j = warp + 4 * k;
            if (j < L) {
                float x0 = __bfloat162float(kpre[k].x), x1 = __bfloat162float(kpre[k].y);
                float ss = x0 * x0 + x1 * x1;
#pragma unroll
                for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                x0 *= rn; x1 *= rn;
                if (p.inv_freq) {
                    float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                    float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                    x0 = y0; x1 = y1;
                }
                const uint16_t k8 = pack_e4m3x2(x0 * ksc, x1 * ksc);
                const uint16_t v8 = pack_e4m3x2(__bfloat162float(vpre[k].x) * vsc, __bfloat162float(vpre[k].y) * vsc);
                const int64_t row = locpre[k];
                *reinterpret_cast<uint16_t*>(p.k_cache + row * row_bytes + hh * 64 + 2 * lane) = k8;
                *reinterpret_cast<uint16_t*>(p.v_cache + row * row_bytes + hh * 64 + 2 * lane) = v8;
                *reinterpret_cast<uint16_t*>(stK + j * 64 + 2 * lane) = k8;
                *reinterpret_cast<uint16_t*>(stV + j * 64 + 2 * lane) = v8;
            }
        }
        __syncthreads();
        // new-token rows of the tiles issued in the prologue
        for (int i = tid; i < L * 8; i += 128) {
            const int j = i >> 3, c2 = (i >> 1) & 3, isv = i & 1;
            const int rel = seq + j - kstart;
            const int tile = rel >> 6;
            if (tile < STAGES - 1 && tile < ntiles) {
                const int key = rel & 63;
                uint8_t* dst = (isv ? Vs : Ks) + (tile % STAGES) * 4096 + key * 64 + ((c2 ^ ((key >> 1) & 3)) << 4);
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>((isv ? stV : stK) + j * 64 + c2 * 16);
            }
        }
    }
    if constexpr (QH) {
#pragma unroll
        for (int st = 1; st < STAGES - 1; ++st) {
            const int na = load_idx(st + 1, 0), nb = load_idx(st + 1, 1);
            issue(st, ia, ib, false);
            cp_commit();
            ia = na; ib = nb;
        }
    }
    fence_async_smem();
    __syncthreads();

    const int wq = warp;          // rows 16wq..16wq+15
    const int g = lane >> 2, t = lane & 3;
    const int tokA = 2 * wq, tokB = 2 * wq + 1;
    const int posA = seq + tokA, posB = seq + tokB;
    const int win = p.window;
    const float sc = p.score_scale * (kscl);
    const uint64_t dq0 = make_desc(smem_u32(Qs), 512, 2);
    const uint64_t dk0 = make_desc(ks_u, 512, 2);
    const uint64_t dv = make_desc(smem_u32(Vt), 512, 2);

    float o[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;
    uint32_t sfr[16];
    float mA = -INFINITY, mB = -INFINITY;

    for (int it = 0; it < ntiles; ++it) {
        cp_wait<STAGES - 2>();
        fence_async_smem();
        __syncthreads();
        if (PS1) {
            const int T = it + STAGES - 1;
            const int na = load_idx(it + STAGES, 0), nb = load_idx(it + STAGES, 1);
            if (T < ntiles) {
                int ra = ia, rb = ib;
                if (kstart + (T + 1) * TK <= stage_from) {
                    const uint32_t so = ((uint32_t)T % STAGES) * 4096;
                    const uint8_t* ka = kbase + (size_t)(uint32_t)max(ra, 0) * rbu;
                    const uint8_t* kb2 = kbase + (size_t)(uint32_t)max(rb, 0) * rbu;
                    const int za = ra >= 0 ? 16 : 0, zb = rb >= 0 ? 16 : 0;
                    cp_async16(kd0 + so, ka, za);
                    cp_async16(kd1 + so, kb2, zb);
                    cp_async16(vd0 + so, ka + vdiff, za);
                    cp_async16(vd1 + so, kb2 + vdiff, zb);
                } else {
                    issue(T, ra, rb, true);
                }
            }
            cp_commit();
            ia = na; ib = nb;
        } else {
            const int na = load_idx(it + STAGES, 0), nb = load_idx(it + STAGES, 1);
            issue(it + STAGES - 1, ia, ib, true);
            cp_commit();
            ia = na; ib = nb;
        }
        const int slot = it % STAGES;
        {
            const uint64_t db = dk0 + (uint64_t)(slot * 256);
            wg_fence();
            wgmma_ss16(sfr, dq0, db, 0);
            wgmma_ss16(sfr, dq0 + 2, db + 2, 1);
            wg_commit();
        }
        // V^T for this tile: warp wq handles dims 16wq..16wq+15 (= 16B chunk wq of each 64B row)
        {
            const uint8_t* vtile = Vs + slot * 4096;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int key = blk * 32 + lane;
                const uint32_t addr = smem_u32(vtile + key * 64 + (((wq ^ ((key >> 1) & 3))) << 4));
                uint32_t r0, r1, r2, r3;
                ldsm_x4_t(addr, r0, r1, r2, r3);
                uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                 __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int d = 16 * wq + 2 * g + (q & 1);
                    int kb = blk * 32 + (q >> 1) * 16 + 4 * t;
                    *reinterpret_cast<uint32_t*>(Vt + d * 64 + ((((kb >> 4) ^ ((d >> 1) & 3))) << 4) + (kb & 15)) = w[q];
                }
            }
        }
        fence_async_smem();
        __syncwarp();
        named_bar(1, 128);
        wg_wait<0>();
        reg_fence16(sfr);

        uint32_t pa[2][4];
        float alA, alB;
        bool grow;
        {
            const int tb = kstart + it * TK;
            const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (win && tb <= seq + (L - 1) - win);
            if (need_mask) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int pr = rr ? posB : posA;
                        const int kp = tb + n * 8 + 2 * t;
                        const bool ok0 = (kp < kend) && (kp <= pr) && (!win || kp > pr - win);
                        const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr) && (!win || kp + 1 > pr - win);
                        uint32_t v = sfr[2 * n + rr];
                        v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                        v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                        sfr[2 * n + rr] = v;
                    }
                }
            }
            uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
#pragma unroll
            for (int n = 2; n < 8; ++n) { xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]); }
            float2 fa = h22f(xa), fb = h22f(xb);
            float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
            const float mnA = ceilf(fmaxf(mA, mxA * sc) * 8.f) * 0.125f, mnB = ceilf(fmaxf(mB, mxB * sc) * 8.f) * 0.125f;
            grow = __any_sync(0xffffffff, mnA > mA || mnB > mB);
            alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
            alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
            mA = mnA; mB = mnB;
            const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
            const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
            const uint32_t sc2 = f2h2(8.f * sc, 8.f * sc), bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB), lo2 = 0x64006400u;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                sfr[2 * n] = hmax2u(hfma2u(sfr[2 * n], sc2, bA2), lo2);
                sfr[2 * n + 1] = hmax2u(hfma2u(sfr[2 * n + 1], sc2, bB2), lo2);
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint32_t* q8 = sfr + 8 * m;
                pa[m][0] = __byte_perm(q8[0], q8[2], 0x6420);
                pa[m][1] = __byte_perm(q8[1], q8[3], 0x6420);
                pa[m][2] = __byte_perm(q8[4], q8[6], 0x6420);
                pa[m][3] = __byte_perm(q8[5], q8[7], 0x6420);
            }
        }
        if (grow) {
#pragma unroll
            for (int n = 0; n < 9; ++n) {
                o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
            }
        }
        wg_fence();
        wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dv);
        wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dv + 2);
        wg_commit();
        wg_wait<0>();
        reg_fence36(o);
    }
    cp_wait<0>();

    const float lA = o[32], lB = o[34];

    const int NSP = p.nsplit;
    const int head = hh * gq + g;
    {
        int R = (b * L + tokA) * hq + head;
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.ws_o) + ((size_t)R * NSP + s) * 64 + 4 * t;
        const int sa = (lane & ~3) | ((2 * t) & 3), sb = (lane & ~3) | ((2 * t + 1) & 3);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t q[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) q[u] = pack_bf2(o[4 * (2 * m + u)], o[4 * (2 * m + u) + 1]);
            const uint32_t a0 = __shfl_sync(0xffffffff, q[0], sa), a1 = __shfl_sync(0xffffffff, q[1], sa);
            const uint32_t b0 = __shfl_sync(0xffffffff, q[0], sb), b1 = __shfl_sync(0xffffffff, q[1], sb);
            *reinterpret_cast<uint2*>(dst + 16 * m) = t < 2 ? make_uint2(a0, b0) : make_uint2(a1, b1);
        }
        if (t == 0) p.ws_ml[((size_t)(R >> 3) * NSP + s) * 8 + (R & 7)] = make_float2(mA, lA);
    }
    {
        int R = (b * L + tokB) * hq + head;
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.ws_o) + ((size_t)R * NSP + s) * 64 + 4 * t;
        const int sa = (lane & ~3) | ((2 * t) & 3), sb = (lane & ~3) | ((2 * t + 1) & 3);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t q[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) q[u] = pack_bf2(o[4 * (2 * m + u) + 2], o[4 * (2 * m + u) + 3]);
            const uint32_t a0 = __shfl_sync(0xffffffff, q[0], sa), a1 = __shfl_sync(0xffffffff, q[1], sa);
            const uint32_t b0 = __shfl_sync(0xffffffff, q[0], sb), b1 = __shfl_sync(0xffffffff, q[1], sb);
            *reinterpret_cast<uint2*>(dst + 16 * m) = t < 2 ? make_uint2(a0, b0) : make_uint2(a1, b1);
        }
        if (t == 0) p.ws_ml[((size_t)(R >> 3) * NSP + s) * 8 + (R & 7)] = make_float2(mB, lB);
    }
}

template <int L, int STAGES, int MINB, bool PS1, bool QH, int NTS = 1>
__global__ void __launch_bounds__(256, MINB) attn_hc2(Params p, int csize, __nv_bfloat16* outp) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    __shared__ __align__(8) unsigned long long c_mbar_;
    const uint32_t cmb_ = smem_u32(&c_mbar_);
    if (threadIdx.x == 0) cmb_init(cmb_);
    cl_arrive_relaxed();
    const float kscl = *p.k_scale, vscl = *p.v_scale;
    constexpr int TK = 64;
    constexpr int ROWS = L * 8;
    static_assert(L == 8, "verify block");
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw_u32 = smem_u32(smem_raw);
    uint8_t* smem0 = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
    constexpr size_t WGB = ((size_t)STAGES * 9216 + 13312 + L * 128 + 1024 + 1023) / 1024 * 1024;
    const int wg = threadIdx.x >> 7;
    float* recv = reinterpret_cast<float*>(smem0 + 2 * WGB);
    uint8_t* smem = smem0 + wg * WGB;
    uint8_t* Ks = smem;                          // [STAGES][64 keys][64B]  SW64
    uint8_t* Vs = Ks + STAGES * 4608;            // [STAGES][64 keys][64B]  SW64
    uint8_t* Vt = Vs + STAGES * 4608;            // [64 dims][64 keys] SW64
    uint8_t* Vt2 = Vt + 4608;                   // keys 64..71 of a 72-key tile
    uint8_t* Qs = Vt2 + 4608;                     // [64 rows][64B] SW64 (Vt rows 64-71 = fp8 ones)
    float* cs_tab = (float*)Vt;                  // rope tables: prologue only, aliased with Vt
    float* sn_tab = cs_tab + L * 32;
    uint8_t* stK = Qs + 4096;                    // [L][64B] new-token K, then V
    uint8_t* stV = stK + L * 64;
    int* idx_sm = (int*)(stV + L * 64);          // [IR][64] page-table entries, loaded DI tiles ahead
    constexpr int IR = 4, DI = STAGES - 1;
    static_assert(IR >= DI + 1, "index ring");
    *reinterpret_cast<uint32_t*>(Vt + 4096 + (threadIdx.x & 127) * 4) = 0x38383838u;
    reinterpret_cast<uint4*>(Vt2)[threadIdx.x & 127] = make_uint4(0u, 0u, 0u, 0u);
    reinterpret_cast<uint4*>(Vt2)[(threadIdx.x & 127) + 128] = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint32_t*>(Vt2 + 4096 + (threadIdx.x & 127) * 4) = 0x38383838u;

    const int tid = threadIdx.x & 127, warp = tid >> 5, lane = tid & 31, gwarp = threadIdx.x >> 5;
    constexpr bool TS = NTS > 1; constexpr int TP = 8 / NTS;
    const int s = 2 * blockIdx.x + wg, hh = (int)blockIdx.y / NTS, b = blockIdx.z;
    const int th = (int)blockIdx.y % NTS;   // token part (TS)
    auto jg = [&](int j) { return TS ? th * TP + (j % TP) : j; };   // local row token -> request token
    const int NSV = 2 * p.nsplit;
    const int hq = p.hq, hkv = p.hkv;
    const int qkv_stride = (2 * hq + 2 * hkv) * 64;
    const int row_bytes = hkv * 64;
    const int gq = hq / hkv;   // q heads per kv head (8)

    const int seq = p.seq_lens[b];

    if (gridDim.z == 1) {   // speculative L2 prefetch of this request's page-table row
        const int nthr_ = gridDim.x * gridDim.y * blockDim.x;
        const int gt_ = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
        const uintptr_t r0_ = (uintptr_t)(p.page_table + (size_t)b * p.pt_stride);
        const uintptr_t ra_ = r0_ & ~(uintptr_t)127;
        const int nl_ = (int)((r0_ + (uintptr_t)p.pt_stride * 4 - ra_ + 127) >> 7);
        for (int i_ = gt_; i_ < nl_; i_ += nthr_) asm volatile("prefetch.global.L2 [%0];" :: "l"(ra_ + ((uintptr_t)i_ << 7)));
    }
    const bool last = (s == NSV - 1);
    // independent loads first: query rows, rope angles, and (last split) the new tokens' K/V and cache rows
    __nv_bfloat162 qpre[QH ? 1 : ROWS / 4];
#pragma unroll
    for (int k = 0; k < (QH ? 0 : ROWS / 4); ++k) {
        const int r = warp + 4 * k;
        qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + (r >> 3)) * qkv_stride + (hh * gq + (r & 7)) * 64 + 2 * lane);
    }
    // query rows: a half-warp per row, 4 dims per lane (lane & 15)
    const int hl = lane & 15, hr = lane >> 4;
    uint2 qpre8[QH ? ROWS / 8 : 1];
#pragma unroll
    for (int k = 0; k < (QH ? (ROWS / 8 / NTS) : 0); ++k) {
        const int r = warp + 4 * (2 * k + hr);
        qpre8[k] = *reinterpret_cast<const uint2*>(p.qkv + (size_t)(b * L + jg(r >> 3)) * qkv_stride + (hh * gq + (r & 7)) * 64 + 4 * hl);
    }
    float angp[L * 32 / 128];
    if (p.inv_freq) {
#pragma unroll
        for (int k = 0; k < L * 32 / 128; ++k) {
            const int i = tid + 128 * k;
            angp[k] = (float)p.positions[b * L + (i >> 5)] * p.inv_freq[i & 31];
        }
    }
    constexpr int NJ = (L + 3) / 4;
    __nv_bfloat162 kpre[NJ], vpre[NJ];
    int64_t locpre[NJ];
    constexpr int NJ8 = (L + 7) / 8;
    uint2 kpre8[NJ8], vpre8[NJ8];
    int64_t locpre8[NJ8];
    if (QH && last) {
#pragma unroll
        for (int k = 0; k < NJ8; ++k) {
            const int j = warp + 4 * (2 * k + hr);
            if (j < L) {
                const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                kpre8[k] = *reinterpret_cast<const uint2*>(base + hq * 64 + hh * 64 + 4 * hl);
                vpre8[k] = *reinterpret_cast<const uint2*>(base + (hq + hkv) * 64 + hh * 64 + 4 * hl);
                locpre8[k] = p.cache_loc[b * L + j];
            }
        }
    }
    if (!QH && last) {
#pragma unroll
        for (int k = 0; k < NJ; ++k) {
            const int j = warp + 4 * k;
            if (j < L) {
                const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                kpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + hh * 64 + 2 * lane);
                vpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + hh * 64 + 2 * lane);
                locpre[k] = p.cache_loc[b * L + j];
            }
        }
    }
    const int lo = p.window ? max(0, seq - p.window + 1) : 0;
    const int ncached = seq - lo;
    // whole tiles per split; the last split also takes the L new tokens
    const int chunk = (((ncached + NSV - 1) / NSV) + TK - 1) / TK * TK;
    const int kstart = min(lo + s * chunk, seq);
    const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq);
    const int nkeys = max(kend - kstart, 0);
    // the last split's final tile may take up to TK + L keys (its rows TK.. are new tokens)
    const int ntiles = last ? (nkeys <= 0 ? 0 : max(1, (nkeys - L + TK - 1) / TK)) : (nkeys + TK - 1) / TK;
    // positions >= stage_from are the new tokens: their K/V come from smem (stage), not the cache
    const int stage_from = last ? seq : 0x7fffffff;

    // ---- loader: thread covers chunk (tid & 3) of keys (tid >> 2) and 32 + (tid >> 2), K and V ----
    const int* ptab = p.page_table + (size_t)b * p.pt_stride;
    const int kq = tid >> 2, c = tid & 3;
    // cache row of key k of a tile (page_size 1: the raw page-table entry, no dependent math); -1 = none
    const int rem0 = nkeys - kq, rem1 = nkeys - kq - 32;
    const int* pp = ptab + kstart + kq;
    auto load_idx = [&](int tile, int k) -> int {
        const int t64 = tile * TK;
        if (p.page_size == 1) {
            if (k == 0) return t64 < rem0 ? __ldg(pp + t64) : -1;
            return t64 < rem1 ? __ldg(pp + t64 + 32) : -1;
        }
        const int kk = k == 0 ? 0 : 32;
        const int pos = kstart + t64 + kq + kk;
        if (t64 >= (k == 0 ? rem0 : rem1)) return -1;
        const int pg = ptab[pos / p.page_size];
        return pg < 0 ? -1 : pg * p.page_size + pos % p.page_size;
    };
    const uint32_t idx_u = smem_u32(idx_sm);
    auto issue_idx = [&](int tile) {   // page_size 1: page-table entries of a tile -> ring (no wait)
        if (PS1 && tid < 64 && tile < ntiles) {
            const int t = tile * TK + tid;
            cp_async4(idx_u + ((tile % IR) * 64 + tid) * 4, ptab + kstart + (t < nkeys ? t : 0), t < nkeys ? 4 : 0);
        }
    };
    const uint8_t* kbase = p.k_cache + hh * 64 + c * 16;
    const uint8_t* vbase = p.v_cache + hh * 64 + c * 16;
    const uint32_t ks_u = smem_u32(Ks), vs_u = smem_u32(Vs);
    const uint32_t d0 = kq * 64 + ((c ^ ((kq >> 1) & 3)) << 4);
    const uint32_t d1 = (kq + 32) * 64 + ((c ^ (((kq + 32) >> 1) & 3)) << 4);
    const uint32_t rbu = (uint32_t)row_bytes;
    const ptrdiff_t vdiff = p.v_cache - p.k_cache;
    const uint32_t kd0 = ks_u + d0, kd1 = ks_u + d1, vd0 = vs_u + d0, vd1 = vs_u + d1;
    // staged: false in the prologue (stage not yet built: new-token rows are skipped and patched later)
    auto issue = [&](int tile, int r0, int r1, bool staged) {
        if (tile < ntiles) {
            const uint32_t so = (tile % STAGES) * 4608;
            const uint32_t u0 = (uint32_t)max(r0, 0), u1 = (uint32_t)max(r1, 0);
            const int z0 = r0 >= 0 ? 16 : 0, z1 = r1 >= 0 ? 16 : 0;
            if (kstart + (tile + 1) * TK <= stage_from) {
                cp_async16(ks_u + so + d0, kbase + (size_t)u0 * rbu, z0);
                cp_async16(ks_u + so + d1, kbase + (size_t)u1 * rbu, z1);
                cp_async16(vs_u + so + d0, vbase + (size_t)u0 * rbu, z0);
                cp_async16(vs_u + so + d1, vbase + (size_t)u1 * rbu, z1);
            } else {
                const int pos0 = kstart + tile * TK + kq, pos1 = pos0 + 32;
                if (pos0 >= stage_from && pos0 < kend) {
                    if (staged) {
                        *reinterpret_cast<uint4*>(Ks + so + d0) = *reinterpret_cast<const uint4*>(stK + (pos0 - seq) * 64 + c * 16);
                        *reinterpret_cast<uint4*>(Vs + so + d0) = *reinterpret_cast<const uint4*>(stV + (pos0 - seq) * 64 + c * 16);
                    }
                } else {
                    cp_async16(ks_u + so + d0, kbase + (size_t)u0 * rbu, z0);
                    cp_async16(vs_u + so + d0, vbase + (size_t)u0 * rbu, z0);
                }
                if (pos1 >= stage_from && pos1 < kend) {
                    if (staged) {
                        *reinterpret_cast<uint4*>(Ks + so + d1) = *reinterpret_cast<const uint4*>(stK + (pos1 - seq) * 64 + c * 16);
                        *reinterpret_cast<uint4*>(Vs + so + d1) = *reinterpret_cast<const uint4*>(stV + (pos1 - seq) * 64 + c * 16);
                    }
                } else {
                    cp_async16(ks_u + so + d1, kbase + (size_t)u1 * rbu, z1);
                    cp_async16(vs_u + so + d1, vbase + (size_t)u1 * rbu, z1);
                }
                if (staged && last && tile == ntiles - 1 && tid < 32) {
                    const int key = TK + (tid >> 2), pos = kstart + tile * TK + key;
                    if (pos < kend) {
                        const uint32_t dd = key * 64 + ((c ^ ((key >> 1) & 3)) << 4);
                        *reinterpret_cast<uint4*>(Ks + so + dd) = *reinterpret_cast<const uint4*>(stK + (pos - seq) * 64 + c * 16);
                        *reinterpret_cast<uint4*>(Vs + so + dd) = *reinterpret_cast<const uint4*>(stV + (pos - seq) * 64 + c * 16);
                    }
                }
            }
        }
    };

    int ia = load_idx(0, 0), ib = load_idx(0, 1);
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        const int na = load_idx(st + 1, 0), nb = load_idx(st + 1, 1);
        issue(st, ia, ib, false);
        cp_commit();
        ia = na; ib = nb;
    }
    if (p.inv_freq) {
#pragma unroll
        for (int k = 0; k < L * 32 / 128; ++k) {
            const int i = tid + 128 * k;
            float sv, cv;
            sincosf(angp[k], &sv, &cv);
            cs_tab[i] = cv; sn_tab[i] = sv;
        }
    }
    named_bar(2 + wg, 128);
if constexpr (QH) {
#pragma unroll
    for (int k = 0; k < (ROWS / 8 / NTS); ++k) {
        const int r = warp + 4 * (2 * k + hr);     // = token*8 + head
        const int j = jg(r >> 3);
        const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].x));
        const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].y));
        float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
        for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
        if (p.inv_freq) {
            const float2 cc = *reinterpret_cast<const float2*>(cs_tab + j * 32 + 2 * hl);
            const float2 sn = *reinterpret_cast<const float2*>(sn_tab + j * 32 + 2 * hl);
            const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
            const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
            x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        const int off = r * 64 + ((((hl >> 2) ^ ((r >> 1) & 3))) << 4) + (hl & 3) * 4;
        const uint32_t qw_ = (uint32_t)pack_e4m3x2(x0, x1) | ((uint32_t)pack_e4m3x2(x2, x3) << 16);
        *reinterpret_cast<uint32_t*>(Qs + off) = qw_;
        #pragma unroll
        for (int m_ = 1; m_ < NTS; ++m_) *reinterpret_cast<uint32_t*>(Qs + off + m_ * TP * 8 * 64) = qw_;   // rows repeat
    }
    } else {
#pragma unroll
    for (int k = 0; k < ROWS / 4; ++k) {
        const int r = warp + 4 * k;     // = token*8 + head
        const int j = r >> 3;
        __nv_bfloat162 v2 = qpre[k];
        float x0 = __bfloat162float(v2.x), x1 = __bfloat162float(v2.y);
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        x0 *= rn; x1 *= rn;
        if (p.inv_freq) {
            float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
            float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
            x0 = y0; x1 = y1;
        }
        const int off = r * 64 + ((((lane >> 3) ^ ((r >> 1) & 3))) << 4) + (lane & 7) * 2;
        *reinterpret_cast<uint16_t*>(Qs + off) = pack_e4m3x2(x0, x1);
    }
    }
    if (last) {
        const float ksc = __frcp_rn(kscl), vsc = __frcp_rn(vscl);
        if constexpr (QH) {
#pragma unroll
        for (int k = 0; k < NJ8; ++k) {
            const int j = warp + 4 * (2 * k + hr);
            if (j < L) {
                const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8[k].x));
                const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8[k].y));
                float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
                float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
                for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
                if (p.inv_freq) {
                    const float2 cc = *reinterpret_cast<const float2*>(cs_tab + j * 32 + 2 * hl);
                    const float2 sn = *reinterpret_cast<const float2*>(sn_tab + j * 32 + 2 * hl);
                    const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
                    const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
                    x0 = y0; x1 = y1; x2 = y2; x3 = y3;
                }
                const uint32_t k8 = (uint32_t)pack_e4m3x2(x0 * ksc, x1 * ksc) | ((uint32_t)pack_e4m3x2(x2 * ksc, x3 * ksc) << 16);
                const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8[k].x));
                const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8[k].y));
                const uint32_t v8 = (uint32_t)pack_e4m3x2(v01.x * vsc, v01.y * vsc) | ((uint32_t)pack_e4m3x2(v23.x * vsc, v23.y * vsc) << 16);
                const int64_t row = locpre8[k];
                *reinterpret_cast<uint32_t*>(p.k_cache + row * row_bytes + hh * 64 + 4 * hl) = k8;
                *reinterpret_cast<uint32_t*>(p.v_cache + row * row_bytes + hh * 64 + 4 * hl) = v8;
                *reinterpret_cast<uint32_t*>(stK + j * 64 + 4 * hl) = k8;
                *reinterpret_cast<uint32_t*>(stV + j * 64 + 4 * hl) = v8;
                const int rel = seq + j - kstart;
                const int tile = min(rel >> 6, ntiles - 1);
                if (tile < STAGES - 1 && tile >= 0) {
                    const int key = rel - TK * tile;
                    const int dd = (tile % STAGES) * 4608 + key * 64 + ((((hl >> 2) ^ ((key >> 1) & 3))) << 4) + (hl & 3) * 4;
                    *reinterpret_cast<uint32_t*>(Ks + dd) = k8;
                    *reinterpret_cast<uint32_t*>(Vs + dd) = v8;
                }
            }
        }
        } else
#pragma unroll
        for (int k = 0; k < NJ; ++k) {
            const int j = warp + 4 * k;
            if (j < L) {
                float x0 = __bfloat162float(kpre[k].x), x1 = __bfloat162float(kpre[k].y);
                float ss = x0 * x0 + x1 * x1;
#pragma unroll
                for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                x0 *= rn; x1 *= rn;
                if (p.inv_freq) {
                    float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                    float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                    x0 = y0; x1 = y1;
                }
                const uint16_t k8 = pack_e4m3x2(x0 * ksc, x1 * ksc);
                const uint16_t v8 = pack_e4m3x2(__bfloat162float(vpre[k].x) * vsc, __bfloat162float(vpre[k].y) * vsc);
                const int64_t row = locpre[k];
                *reinterpret_cast<uint16_t*>(p.k_cache + row * row_bytes + hh * 64 + 2 * lane) = k8;
                *reinterpret_cast<uint16_t*>(p.v_cache + row * row_bytes + hh * 64 + 2 * lane) = v8;
                *reinterpret_cast<uint16_t*>(stK + j * 64 + 2 * lane) = k8;
                *reinterpret_cast<uint16_t*>(stV + j * 64 + 2 * lane) = v8;
            }
        }
        if constexpr (!QH) named_bar(2 + wg, 128);
        // new-token rows of the tiles issued in the prologue
        for (int i = tid; i < (QH ? 0 : L * 8); i += 128) {
            const int j = i >> 3, c2 = (i >> 1) & 3, isv = i & 1;
            const int rel = seq + j - kstart;
            const int tile = min(rel >> 6, ntiles - 1);
            if (tile < STAGES - 1 && tile >= 0) {
                const int key = rel - TK * tile;
                uint8_t* dst = (isv ? Vs : Ks) + (tile % STAGES) * 4608 + key * 64 + ((c2 ^ ((key >> 1) & 3)) << 4);
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>((isv ? stV : stK) + j * 64 + c2 * 16);
            }
        }
    }
    fence_async_smem();
    named_bar(2 + wg, 128);

    const int wq = warp;          // rows 16wq..16wq+15
    const int g = lane >> 2, t = lane & 3;
    const int tokA = 2 * wq, tokB = 2 * wq + 1;
    const int posA = seq + jg(tokA), posB = seq + jg(tokB);
    const int win = p.window;
    const float sc = p.score_scale * (kscl);
    const uint64_t dq0 = make_desc(smem_u32(Qs), 512, 2);
    const uint64_t dk0 = make_desc(ks_u, 512, 2);
    const uint64_t dv = make_desc(smem_u32(Vt), 512, 2);
    const uint64_t dv2 = make_desc(smem_u32(Vt2), 512, 2);

    float o[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;
    uint32_t sfr[18];
    float mA = -INFINITY, mB = -INFINITY;

    for (int it = 0; it < ntiles; ++it) {
        cp_wait<STAGES - 2>();
        fence_async_smem();
        named_bar(2 + wg, 128);
        if (PS1) {
            const int T = it + STAGES - 1;
            const int na = load_idx(it + STAGES, 0), nb = load_idx(it + STAGES, 1);
            if (T < ntiles) {
                int ra = ia, rb = ib;
                if (kstart + (T + 1) * TK <= stage_from) {
                    const uint32_t so = ((uint32_t)T % STAGES) * 4608;
                    const uint8_t* ka = kbase + (size_t)(uint32_t)max(ra, 0) * rbu;
                    const uint8_t* kb2 = kbase + (size_t)(uint32_t)max(rb, 0) * rbu;
                    const int za = ra >= 0 ? 16 : 0, zb = rb >= 0 ? 16 : 0;
                    cp_async16(kd0 + so, ka, za);
                    cp_async16(kd1 + so, kb2, zb);
                    cp_async16(vd0 + so, ka + vdiff, za);
                    cp_async16(vd1 + so, kb2 + vdiff, zb);
                } else {
                    issue(T, ra, rb, true);
                }
            }
            cp_commit();
            ia = na; ib = nb;
        } else {
            const int na = load_idx(it + STAGES, 0), nb = load_idx(it + STAGES, 1);
            issue(it + STAGES - 1, ia, ib, true);
            cp_commit();
            ia = na; ib = nb;
        }
        const int slot = it % STAGES;
        const bool ext = last && it == ntiles - 1 && nkeys - it * TK > TK;
        {
            const uint64_t db = dk0 + (uint64_t)(slot * 288);
            wg_fence();
            wgmma_ss18(sfr, dq0, db, 0);
            wgmma_ss18(sfr, dq0 + 2, db + 2, 1);
            wg_commit();
        }
        // V^T for this tile: warp wq handles dims 16wq..16wq+15 (= 16B chunk wq of each 64B row)
        {
            const uint8_t* vtile = Vs + slot * 4608;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int key = blk * 32 + lane;
                const uint32_t addr = smem_u32(vtile + key * 64 + (((wq ^ ((key >> 1) & 3))) << 4));
                uint32_t r0, r1, r2, r3;
                ldsm_x4_t(addr, r0, r1, r2, r3);
                uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                 __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int d = 16 * wq + 2 * g + (q & 1);
                    int kb = blk * 32 + (q >> 1) * 16 + 4 * t;
                    *reinterpret_cast<uint32_t*>(Vt + d * 64 + ((((kb >> 4) ^ ((d >> 1) & 3))) << 4) + (kb & 15)) = w[q];
                }
            }
        }
        if (ext) {   // keys 64..71 -> Vt2 at logical k 4t', 4t'+1 (key 64 + 2t' + i), zero when past kend
            const int d = tid >> 1, hf = tid & 1;
            const int tbx = kstart + it * TK + TK;
            const uint8_t* vtile = Vs + slot * 4608;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int tq = 2 * hf + u, ka = TK + 2 * tq;
                const int off = (((d >> 4) ^ (tq & 3)) << 4) + (d & 15);
                const uint32_t va = (tbx + 2 * tq < kend) ? vtile[ka * 64 + off] : 0u;
                const uint32_t vb = (tbx + 2 * tq + 1 < kend) ? vtile[(ka + 1) * 64 + off] : 0u;
                *reinterpret_cast<uint16_t*>(Vt2 + d * 64 + (((d >> 1) & 3) << 4) + 4 * tq) = (uint16_t)(va | (vb << 8));
            }
        }
        fence_async_smem();
        __syncwarp();
        named_bar(4 + wg, 128);
        wg_wait<0>();
        reg_fence18(sfr);

        uint32_t pa[2][4];
        float alA, alB;
        bool grow;
        {
            const int tb = kstart + it * TK;
            const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (win && tb <= seq + (L - 1) - win);
            if (need_mask || ext) {
#pragma unroll
                for (int n = 0; n < 9; ++n) {
                    if (n == 8 && !ext) break;
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int pr = rr ? posB : posA;
                        const int kp = tb + n * 8 + 2 * t;
                        const bool ok0 = (kp < kend) && (kp <= pr) && (!win || kp > pr - win);
                        const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr) && (!win || kp + 1 > pr - win);
                        uint32_t v = sfr[2 * n + rr];
                        v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                        v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                        sfr[2 * n + rr] = v;
                    }
                }
            }
            if (!ext) { sfr[16] = 0xFC00FC00u; sfr[17] = 0xFC00FC00u; }
            uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
#pragma unroll
            for (int n = 2; n < 9; ++n) { xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]); }
            float2 fa = h22f(xa), fb = h22f(xb);
            float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
            const float mnA = ceilf(fmaxf(mA, mxA * sc) * 8.f) * 0.125f, mnB = ceilf(fmaxf(mB, mxB * sc) * 8.f) * 0.125f;
            grow = __any_sync(0xffffffff, mnA > mA || mnB > mB);
            alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
            alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
            mA = mnA; mB = mnB;
            const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
            const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
            const uint32_t sc2 = f2h2(8.f * sc, 8.f * sc), bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB), lo2 = 0x64006400u;
#pragma unroll
            for (int n = 0; n < 9; ++n) {
                sfr[2 * n] = hmax2u(hfma2u(sfr[2 * n], sc2, bA2), lo2);
                sfr[2 * n + 1] = hmax2u(hfma2u(sfr[2 * n + 1], sc2, bB2), lo2);
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint32_t* q8 = sfr + 8 * m;
                pa[m][0] = __byte_perm(q8[0], q8[2], 0x6420);
                pa[m][1] = __byte_perm(q8[1], q8[3], 0x6420);
                pa[m][2] = __byte_perm(q8[4], q8[6], 0x6420);
                pa[m][3] = __byte_perm(q8[5], q8[7], 0x6420);
            }
        }
        if (grow) {
#pragma unroll
            for (int n = 0; n < 9; ++n) {
                o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
            }
        }
        wg_fence();
        wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dv);
        wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dv + 2);
        wgmma_rs72(o, __byte_perm(sfr[16], 0u, 0x4420), __byte_perm(sfr[17], 0u, 0x4420), 0u, 0u, dv2);   // A = 0 when !ext (no divergent wgmma)
        wg_commit();
        wg_wait<0>();
        reg_fence36(o);
    }
    cp_wait<0>();

    const float lA = o[32], lB = o[34];

    const int head = hh * gq + g;
    named_bar(2 + wg, 128);
    {
        float* part = reinterpret_cast<float*>(Ks);   // [64 rows j = tok * 8 + g][68] = {m, l, -, -, o[64]}
        float* pa = part + (tokA * 8 + g) * 68;
        float* pb = part + (tokB * 8 + g) * 68;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            *reinterpret_cast<float2*>(pa + 4 + 8 * n + 2 * t) = make_float2(o[4 * n], o[4 * n + 1]);
            *reinterpret_cast<float2*>(pb + 4 + 8 * n + 2 * t) = make_float2(o[4 * n + 2], o[4 * n + 3]);
        }
        if (t == 0) { pa[0] = mA; pa[1] = lA; pb[0] = mB; pb[1] = lB; }
    }
    // owner rows of this CTA: j = rank + 16 * kq, kq = gwarp >> 1 (C = 16, 64 rows); prefetch their gates
    const int rank = (int)cluster_rank();
    const int C = csize;
    const int jo = rank + C * (gwarp >> 1);
    const int Ro = (b * L + jg(jo / 8)) * hq + hh * gq + (jo % 8);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(Ro / hq) * qkv_stride + (hq + 2 * hkv) * 64 + (Ro % hq) * 64 + 2 * lane);
    __syncthreads();
    float* part0 = reinterpret_cast<float*>(smem0);
    const float* part1 = reinterpret_cast<const float*>(smem0 + WGB);
    // push row r's partial into owner (r % C), slot (r / C) * C + rank of its recv [64][68]
    const uint32_t rbase = smem_u32(recv);
    if (threadIdx.x == 0) cmb_expect(cmb_, (uint32_t)(((64 / NTS) - rank + C - 1) / C) * C * 144u);
    cl_wait();   // every CTA's mbarrier is initialised
    for (int i = threadIdx.x; i < (64 / NTS) * 9; i += 256) {
        const int r = i / 9, q = i - r * 9;
        const uint32_t ra = mapa(rbase + (((r / C) * C + rank) * 36 + q * 4) * 4, r % C);
        const uint32_t mb = mapa(cmb_, r % C);
        const float* pr0 = part0 + r * 68;
        const float* pr1 = part1 + r * 68;
        const float m0 = pr0[0], l0 = pr0[1], m1 = pr1[0], l1 = pr1[1];
        const float M = fmaxf(m0, m1);
        const float w0 = (m0 == -INFINITY) ? 0.f : ex2(m0 - M), w1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - M);
        if (q == 0) {
            st_async4f(ra, mb, make_float4(M, w0 * l0 + w1 * l1, 0.f, 0.f));
        } else {
            const float4 a0 = reinterpret_cast<const float4*>(pr0 + 4)[2 * q - 2], a1 = reinterpret_cast<const float4*>(pr0 + 4)[2 * q - 1];
            const float4 b0 = reinterpret_cast<const float4*>(pr1 + 4)[2 * q - 2], b1 = reinterpret_cast<const float4*>(pr1 + 4)[2 * q - 1];
            st_async4u(ra, mb, pack_bf2(w0 * a0.x + w1 * b0.x, w0 * a0.y + w1 * b0.y), pack_bf2(w0 * a0.z + w1 * b0.z, w0 * a0.w + w1 * b0.w),
                       pack_bf2(w0 * a1.x + w1 * b1.x, w0 * a1.y + w1 * b1.y), pack_bf2(w0 * a1.z + w1 * b1.z, w0 * a1.w + w1 * b1.w));
        }
    }
    __syncthreads();   // part0 is reused below
    cmb_wait0(cmb_);
    {
        const int kq = gwarp >> 1, half = gwarp & 1;
        const float* rv = recv + kq * C * 36;
        float M = -INFINITY;
#pragma unroll
        for (int c = 0; c < 16; ++c) M = fmaxf(M, rv[c * 36]);
        float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int c8 = 0; c8 < 8; ++c8) {
            const int c = half * 8 + c8;
            const float mc = rv[c * 36];
            const float w = (mc == -INFINITY) ? 0.f : ex2(mc - M);
            const float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rv + c * 36 + 4 + lane));
            l += w * rv[c * 36 + 1]; a0 += w * ov.x; a1 += w * ov.y;
        }
        float* tmp = part0;   // pushed already: reuse as [8 warps][68]
        *reinterpret_cast<float2*>(tmp + gwarp * 68 + 4 + 2 * lane) = make_float2(a0, a1);
        if (lane == 0) tmp[gwarp * 68] = l;
        __syncthreads();
        if (half == 0 && (kq < 4 / NTS)) {
            const float2 v = *reinterpret_cast<const float2*>(tmp + (gwarp + 1) * 68 + 4 + 2 * lane);
            a0 += v.x; a1 += v.y; l += tmp[(gwarp + 1) * 68];
            const float inv = __fdividef(vscl, l);
            a0 *= inv; a1 *= inv;
            float ss = a0 * a0 + a1 * a1;
#pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            const float s0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
            const float s1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
            __nv_bfloat162 res;
            res.x = __float2bfloat16(a0 * rn * s0);
            res.y = __float2bfloat16(a1 * rn * s1);
            *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)Ro * 64 + 2 * lane) = res;
        }
    }
}


DEVI void wgmma_ss16n128(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
        : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void reg_fence32u(uint32_t* d) {
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
}
// ---- verify kernel for long contexts: as attn_h with 128-key tiles (half the per-tile syncs per key) ----
template <int L, int STAGES, int MINB>
__global__ void __launch_bounds__(128, MINB) attn_h2(Params p) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    const float kscl = *p.k_scale, vscl = *p.v_scale;
    constexpr int TK = 128, NR = TK / 32, TB = TK * 64;
    constexpr int ROWS = L * 8;
    static_assert(L == 8, "verify block");
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw_u32 = smem_u32(smem_raw);
    uint8_t* smem = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
    uint8_t* Ks = smem;                          // [STAGES][128 keys][64B]  SW64
    uint8_t* Vs = Ks + STAGES * TB;              // [STAGES][128 keys][64B]  SW64
    uint8_t* Vt = Vs + STAGES * TB;              // 2 x [64 dims][64 keys] SW64
    uint8_t* Qs = Vt + 8192;                     // [64 rows][64B] SW64
    float* cs_tab = (float*)Vt;                  // rope tables: prologue only, aliased with Vt
    float* sn_tab = cs_tab + L * 32;
    uint8_t* stK = Qs + 4096;                    // [L][64B] new-token K, then V
    uint8_t* stV = stK + L * 64;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int s = blockIdx.x, hh = blockIdx.y, b = blockIdx.z;
    const int hq = p.hq, hkv = p.hkv;
    const int qkv_stride = (2 * hq + 2 * hkv) * 64;
    const int row_bytes = hkv * 64;
    const int gq = hq / hkv;

    const int seq = p.seq_lens[b];
    const bool last = (s == p.nsplit - 1);
    __nv_bfloat162 qpre[ROWS / 4];
#pragma unroll
    for (int k = 0; k < ROWS / 4; ++k) {
        const int r = warp + 4 * k;
        qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + (r >> 3)) * qkv_stride + (hh * gq + (r & 7)) * 64 + 2 * lane);
    }
    float angp[L * 32 / 128];
    if (p.inv_freq) {
#pragma unroll
        for (int k = 0; k < L * 32 / 128; ++k) {
            const int i = tid + 128 * k;
            angp[k] = (float)p.positions[b * L + (i >> 5)] * p.inv_freq[i & 31];
        }
    }
    constexpr int NJ = (L + 3) / 4;
    __nv_bfloat162 kpre[NJ], vpre[NJ];
    int64_t locpre[NJ];
    if (last) {
#pragma unroll
        for (int k = 0; k < NJ; ++k) {
            const int j = warp + 4 * k;
            if (j < L) {
                const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                kpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + hh * 64 + 2 * lane);
                vpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + hh * 64 + 2 * lane);
                locpre[k] = p.cache_loc[b * L + j];
            }
        }
    }
    const int lo = p.window ? max(0, seq - p.window + 1) : 0;
    const int ncached = seq - lo;
    const int chunk = (ncached + p.nsplit - 1) / p.nsplit;
    const int kstart = min(lo + s * chunk, seq);
    const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq);
    const int nkeys = max(kend - kstart, 0);
    const int ntiles = (nkeys + TK - 1) / TK;
    const int stage_from = last ? seq : 0x7fffffff;

    // ---- loader: thread covers chunk (tid & 3) of keys (tid >> 2) + 32j, j < NR, K and V ----
    const int* ptab = p.page_table + (size_t)b * p.pt_stride;
    const int kq = tid >> 2, c = tid & 3;
    const int rem = nkeys - kq;
    const int* pp = ptab + kstart + kq;
    auto load_idx = [&](int tile, int j) -> int {
        const int t0 = tile * TK + 32 * j;
        if (t0 >= rem) return -1;
        if (p.page_size == 1) return __ldg(pp + t0);
        const int pos = kstart + t0 + kq;
        const int pg = ptab[pos / p.page_size];
        return pg < 0 ? -1 : pg * p.page_size + pos % p.page_size;
    };
    const uint8_t* kbase = p.k_cache + hh * 64 + c * 16;
    const ptrdiff_t vdiff = p.v_cache - p.k_cache;
    const uint32_t ks_u = smem_u32(Ks), vs_u = smem_u32(Vs);
    const uint32_t d0 = kq * 64 + ((c ^ ((kq >> 1) & 3)) << 4);   // + 2048 j (same swizzle for kq + 32j)
    const uint32_t rbu = (uint32_t)row_bytes;
    auto issue = [&](int tile, const int* r, bool staged) {
        if (tile < ntiles) {
            const uint32_t so = ((uint32_t)tile % STAGES) * TB + d0;
            if (kstart + (tile + 1) * TK <= stage_from) {
#pragma unroll
                for (int j = 0; j < NR; ++j) {
                    const uint8_t* ka = kbase + (size_t)(uint32_t)max(r[j], 0) * rbu;
                    const int z = r[j] >= 0 ? 16 : 0;
                    cp_async16(ks_u + so + 2048 * j, ka, z);
                    cp_async16(vs_u + so + 2048 * j, ka + vdiff, z);
                }
            } else {
#pragma unroll
                for (int j = 0; j < NR; ++j) {
                    const int pos = kstart + tile * TK + kq + 32 * j;
                    if (pos >= stage_from && pos < kend) {
                        if (staged) {
                            *reinterpret_cast<uint4*>(Ks + so + 2048 * j) = *reinterpret_cast<const uint4*>(stK + (pos - seq) * 64 + c * 16);
                            *reinterpret_cast<uint4*>(Vs + so + 2048 * j) = *reinterpret_cast<const uint4*>(stV + (pos - seq) * 64 + c * 16);
                        }
                    } else {
                        const uint8_t* ka = kbase + (size_t)(uint32_t)max(r[j], 0) * rbu;
                        const int z = r[j] >= 0 ? 16 : 0;
                        cp_async16(ks_u + so + 2048 * j, ka, z);
                        cp_async16(vs_u + so + 2048 * j, ka + vdiff, z);
                    }
                }
            }
        }
    };

    int ix[NR];
#pragma unroll
    for (int j = 0; j < NR; ++j) ix[j] = load_idx(0, j);
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        int nx[NR];
#pragma unroll
        for (int j = 0; j < NR; ++j) nx[j] = load_idx(st + 1, j);
        issue(st, ix, false);
        cp_commit();
#pragma unroll
        for (int j = 0; j < NR; ++j) ix[j] = nx[j];
    }
    if (p.inv_freq) {
#pragma unroll
        for (int k = 0; k < L * 32 / 128; ++k) {
            const int i = tid + 128 * k;
            float sv, cv;
            sincosf(angp[k], &sv, &cv);
            cs_tab[i] = cv; sn_tab[i] = sv;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < ROWS / 4; ++k) {
        const int r = warp + 4 * k;
        const int j = r >> 3;
        __nv_bfloat162 v2 = qpre[k];
        float x0 = __bfloat162float(v2.x), x1 = __bfloat162float(v2.y);
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        x0 *= rn; x1 *= rn;
        if (p.inv_freq) {
            float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
            float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
            x0 = y0; x1 = y1;
        }
        const int off = r * 64 + ((((lane >> 3) ^ ((r >> 1) & 3))) << 4) + (lane & 7) * 2;
        *reinterpret_cast<uint16_t*>(Qs + off) = pack_e4m3x2(x0, x1);
    }
    if (last) {
        const float ksc = 1.f / kscl, vsc = 1.f / vscl;
#pragma unroll
        for (int k = 0; k < NJ; ++k) {
            const int j = warp + 4 * k;
            if (j < L) {
                float x0 = __bfloat162float(kpre[k].x), x1 = __bfloat162float(kpre[k].y);
                float ss = x0 * x0 + x1 * x1;
#pragma unroll
                for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                x0 *= rn; x1 *= rn;
                if (p.inv_freq) {
                    float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                    float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                    x0 = y0; x1 = y1;
                }
                const uint16_t k8 = pack_e4m3x2(x0 * ksc, x1 * ksc);
                const uint16_t v8 = pack_e4m3x2(__bfloat162float(vpre[k].x) * vsc, __bfloat162float(vpre[k].y) * vsc);
                const int64_t row = locpre[k];
                *reinterpret_cast<uint16_t*>(p.k_cache + row * row_bytes + hh * 64 + 2 * lane) = k8;
                *reinterpret_cast<uint16_t*>(p.v_cache + row * row_bytes + hh * 64 + 2 * lane) = v8;
                *reinterpret_cast<uint16_t*>(stK + j * 64 + 2 * lane) = k8;
                *reinterpret_cast<uint16_t*>(stV + j * 64 + 2 * lane) = v8;
            }
        }
        __syncthreads();
        for (int i = tid; i < L * 8; i += 128) {
            const int j = i >> 3, c2 = (i >> 1) & 3, isv = i & 1;
            const int rel = seq + j - kstart;
            const int tile = rel / TK;
            if (tile < STAGES - 1 && tile < ntiles) {
                const int key = rel % TK;
                uint8_t* dst = (isv ? Vs : Ks) + (tile % STAGES) * TB + key * 64 + ((c2 ^ ((key >> 1) & 3)) << 4);
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>((isv ? stV : stK) + j * 64 + c2 * 16);
            }
        }
    }
    fence_async_smem();
    __syncthreads();

    const int wq = warp;
    const int g = lane >> 2, t = lane & 3;
    const int tokA = 2 * wq, tokB = 2 * wq + 1;
    const int posA = seq + tokA, posB = seq + tokB;
    const int win = p.window;
    const float sc = p.score_scale * (kscl);
    const uint64_t dq0 = make_desc(smem_u32(Qs), 512, 2);
    const uint64_t dk0 = make_desc(ks_u, 512, 2);
    const uint64_t dv = make_desc(smem_u32(Vt), 512, 2);

    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    uint32_t sfr[32];
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;

    for (int it = 0; it < ntiles; ++it) {
        cp_wait<STAGES - 2>();
        fence_async_smem();
        __syncthreads();
        {
            int nx[NR];
#pragma unroll
            for (int j = 0; j < NR; ++j) nx[j] = load_idx(it + STAGES, j);
            issue(it + STAGES - 1, ix, true);
            cp_commit();
#pragma unroll
            for (int j = 0; j < NR; ++j) ix[j] = nx[j];
        }
        const int slot = it % STAGES;
        {
            const uint64_t db = dk0 + (uint64_t)(slot * (TB >> 4));
            wg_fence();
            wgmma_ss16n128(sfr, dq0, db, 0);
            wgmma_ss16n128(sfr, dq0 + 2, db + 2, 1);
            wg_commit();
        }
        {
            const uint8_t* vtile = Vs + slot * TB;
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const int key = blk * 32 + lane;
                const uint32_t addr = smem_u32(vtile + key * 64 + (((wq ^ ((key >> 1) & 3))) << 4));
                uint32_t r0, r1, r2, r3;
                ldsm_x4_t(addr, r0, r1, r2, r3);
                uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                 __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
                uint8_t* vh = Vt + (blk >> 1) * 4096;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int d = 16 * wq + 2 * g + (q & 1);
                    int kb = (blk & 1) * 32 + (q >> 1) * 16 + 4 * t;
                    *reinterpret_cast<uint32_t*>(vh + d * 64 + ((((kb >> 4) ^ ((d >> 1) & 3))) << 4) + (kb & 15)) = w[q];
                }
            }
        }
        fence_async_smem();
        __syncwarp();
        named_bar(1, 128);
        wg_wait<0>();
        reg_fence32u(sfr);

        uint32_t pa[4][4];
        float alA, alB;
        bool grow;
        {
            const int tb = kstart + it * TK;
            const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (win && tb <= seq + (L - 1) - win);
            if (need_mask) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int pr = rr ? posB : posA;
                        const int kp = tb + n * 8 + 2 * t;
                        const bool ok0 = (kp < kend) && (kp <= pr) && (!win || kp > pr - win);
                        const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr) && (!win || kp + 1 > pr - win);
                        uint32_t v = sfr[2 * n + rr];
                        v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                        v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                        sfr[2 * n + rr] = v;
                    }
                }
            }
            uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
            uint32_t ya = hmax2u(sfr[4], sfr[6]), yb = hmax2u(sfr[5], sfr[7]);
#pragma unroll
            for (int n = 4; n < 16; n += 2) {
                xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]);
                ya = hmax2u(ya, sfr[2 * n + 2]); yb = hmax2u(yb, sfr[2 * n + 3]);
            }
            xa = hmax2u(xa, ya); xb = hmax2u(xb, yb);
            float2 fa = h22f(xa), fb = h22f(xb);
            float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
            const float mnA = fmaxf(mA, mxA * sc), mnB = fmaxf(mB, mxB * sc);
            grow = __any_sync(0xffffffff, mnA > mA || mnB > mB);
            alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
            alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
            mA = mnA; mB = mnB;
            const float bA = (mA == -INFINITY) ? 0.f : 8.f - mA;
            const float bB = (mB == -INFINITY) ? 0.f : 8.f - mB;
            const uint32_t sc2 = f2h2(sc, sc), bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB);
            uint32_t suA = 0u, suB = 0u, suA2 = 0u, suB2 = 0u;
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                sfr[2 * n] = h2ex2(hfma2u(sfr[2 * n], sc2, bA2));
                sfr[2 * n + 1] = h2ex2(hfma2u(sfr[2 * n + 1], sc2, bB2));
                sfr[2 * n + 2] = h2ex2(hfma2u(sfr[2 * n + 2], sc2, bA2));
                sfr[2 * n + 3] = h2ex2(hfma2u(sfr[2 * n + 3], sc2, bB2));
                suA = hadd2u(suA, sfr[2 * n]);
                suB = hadd2u(suB, sfr[2 * n + 1]);
                suA2 = hadd2u(suA2, sfr[2 * n + 2]);
                suB2 = hadd2u(suB2, sfr[2 * n + 3]);
            }
            const float2 sa2 = h22f(suA), sb2 = h22f(suB), sa3 = h22f(suA2), sb3 = h22f(suB2);
            lA = lA * alA + ((sa2.x + sa2.y) + (sa3.x + sa3.y));
            lB = lB * alB + ((sb2.x + sb2.y) + (sb3.x + sb3.y));
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t* q8 = sfr + 8 * m;
                pa[m][0] = e8x2(q8[0]) | (e8x2(q8[2]) << 16);
                pa[m][1] = e8x2(q8[1]) | (e8x2(q8[3]) << 16);
                pa[m][2] = e8x2(q8[4]) | (e8x2(q8[6]) << 16);
                pa[m][3] = e8x2(q8[5]) | (e8x2(q8[7]) << 16);
            }
        }
        if (grow) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
            }
        }
        wg_fence();
        wgmma_rs(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dv);
        wgmma_rs(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dv + 2);
        wgmma_rs(o, pa[2][0], pa[2][1], pa[2][2], pa[2][3], dv + 256);
        wgmma_rs(o, pa[3][0], pa[3][1], pa[3][2], pa[3][3], dv + 258);
        wg_commit();
        wg_wait<0>();
        reg_fence(o);
    }
    cp_wait<0>();

    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);

    const int NSP = p.nsplit;
    const int head = hh * gq + g;
    {
        int R = (b * L + tokA) * hq + head;
        float* dst = p.ws_o + ((size_t)R * NSP + s) * 64 + 2 * t;
#pragma unroll
        for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(dst + 8 * n) = make_float2(o[4 * n], o[4 * n + 1]);
        if (t == 0) p.ws_ml[(size_t)R * NSP + s] = make_float2(mA, lA);
    }
    {
        int R = (b * L + tokB) * hq + head;
        float* dst = p.ws_o + ((size_t)R * NSP + s) * 64 + 2 * t;
#pragma unroll
        for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(dst + 8 * n) = make_float2(o[4 * n + 2], o[4 * n + 3]);
        if (t == 0) p.ws_ml[(size_t)R * NSP + s] = make_float2(mB, lB);
    }
}


// ---- decode kernel (q_len 1), wgmma: one warpgroup per (split, kv-head pair, request) ----
// Transposed scores S^T = K Q^T (wgmma m64n8k32, A = K tile [64 keys][128B] SW128, B = Q_h [8 q heads][64B] SW64):
// rows = keys, cols = the 8 q heads of kv head h.  P^T goes to smem as [q head][key] (B of the PV wgmma),
// V^T [dims][keys] (A of the PV wgmma) is transposed from the V tile; O^T [64 dims][8 q heads] per kv head.
DEVI void wgmma_n8rs(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
DEVI void wgmma_n8(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void reg_fence4(float* d) {
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int STAGES>
constexpr size_t smem_d_bytes() { return 1024 + (size_t)STAGES * 16384 + 8192 + 1024 + 1024 + 256 + 256 + 256; }

template <int STAGES, int MINB, bool SRT = false>
__global__ void __launch_bounds__(128, MINB) attn_d(Params p) {
    if (p.window) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // sliding: dependents early
    const float kscl = *p.k_scale, vscl = *p.v_scale;
    constexpr int TK = 64;
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw_u32 = smem_u32(smem_raw);
    uint8_t* smem = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
    uint8_t* Ks = smem;                       // [STAGES][64 keys][128B] SW128
    uint8_t* Vs = Ks + STAGES * 8192;         // [STAGES][64 keys][128B] SW128
    uint8_t* Vt = Vs + STAGES * 8192;         // [2 heads][64 dims][64 keys] SW64
    uint8_t* Qs = Vt + 8192;                  // [2 heads][8 q heads][64B] SW64
    uint8_t* Pt = Qs + 1024;                  // [2 heads][8 q heads][64 keys] SW64
    float* red = (float*)(Pt + 1024);         // [4 warps][16 cols]
    float* cs_tab = red + 64;                 // [32]
    float* sn_tab = cs_tab + 32;              // [32]
    uint8_t* stg = (uint8_t*)(sn_tab + 32);   // new token: K row [128], V row [128]

    const int tid = threadIdx.x, warp = __shfl_sync(0xffffffff, tid >> 5, 0), lane = tid & 31;
    const int s = blockIdx.x, hp = blockIdx.y;
    const int b = (SRT && gridDim.z <= 32) ? pair_perm_s_(p.seq_lens, blockIdx.z, gridDim.z, lane, reinterpret_cast<unsigned*>(Qs) + 32 * warp) : blockIdx.z;
    const int hq = p.hq, hkv = p.hkv;
    const int qkv_stride = (2 * hq + 2 * hkv) * 64;
    const int row_bytes = hkv * 64;

    const int seq = p.seq_lens[b];
    const bool last = (s == p.nsplit - 1);
    // independent loads first
    __nv_bfloat162 qpre[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int r = warp + 4 * k;   // q head within the pair (0..15)
        qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)b * qkv_stride + (hp * 16 + r) * 64 + 2 * lane);
    }
    float angp = 0.f;
    if (p.inv_freq && tid < 32) angp = (float)p.positions[b] * p.inv_freq[tid];
    __nv_bfloat162 kpre, vpre;
    int64_t locpre = 0;
    if (last && warp < 2) {
        const __nv_bfloat16* base = p.qkv + (size_t)b * qkv_stride;
        kpre = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + (hp * 2 + warp) * 64 + 2 * lane);
        vpre = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + (hp * 2 + warp) * 64 + 2 * lane);
        locpre = p.cache_loc[b];
    }
    const int lo = p.window ? max(0, seq - p.window + 1) : 0;
    const int ncached = seq - lo;
    const int chunk = (((ncached + p.nsplit - 1) / p.nsplit) + TK - 1) / TK * TK;
    const int kstart = min(lo + s * chunk, seq);
    const int kend = last ? seq + 1 : min(lo + (s + 1) * chunk, seq);
    const int nkeys = max(kend - kstart, 0);
    const int ntiles = (nkeys + TK - 1) / TK;
    const int stage_from = last ? seq : 0x7fffffff;

    // ---- loader: each cp.async of a warp covers 4 whole 128B rows (8 lanes per row): lane chunk c = lane & 7,
    // keys 4*warp + (lane >> 3) + 16*j (j < 4); lanes 0..15 hold the page-table entries of the warp's 16 keys ----
    const int* ptab = p.page_table + (size_t)b * p.pt_stride;
    const int kl = 4 * warp + (lane & 3) + 16 * (lane >> 2);   // key whose entry this lane loads (lane < 16)
    const int nfull_ = (min(kend, seq) - kstart) / TK;   // full tiles of cached keys (no masking)
    const int nsrt_t = (SRT && p.page_size == 1 && nfull_ > STAGES) ? min(nfull_ - STAGES, 2048 / TK) : 0;
    int* slist = reinterpret_cast<int*>(Vt);   // Vt is unused by the register-fed PV
    bool srt_ok = false;
    auto load_idx = [&](int tile) -> int {
        const int t64 = tile * TK;
        if (lane >= 16 || t64 + kl >= nkeys) return -1;
        if constexpr (SRT) { if (srt_ok && tile >= STAGES && tile < STAGES + nsrt_t) return slist[t64 - STAGES * TK + kl]; }
        const int pos = kstart + t64 + kl;
        if (p.page_size == 1) return __ldg(ptab + pos);
        const int pg = ptab[pos / p.page_size];
        return pg < 0 ? -1 : pg * p.page_size + pos % p.page_size;
    };
    const uint32_t ks_u = smem_u32(Ks), vs_u = smem_u32(Vs);
    const int cch = lane & 7, kr = 4 * warp + (lane >> 3);
    const uint8_t* kbase = p.k_cache + hp * 128 + cch * 16;
    const ptrdiff_t vdiff = p.v_cache - p.k_cache;
    const uint32_t dfo = kr * 128 + ((cch ^ (kr & 7)) << 4);   // key kr + 16j: + 2048 j (same swizzle)
    const uint8_t* kbase_f = p.k_cache + hp * 128 + cch * 16;
    const uint8_t* vbase_f = p.v_cache + hp * 128 + cch * 16;
    const uint32_t rbu_ = (uint32_t)row_bytes;
    const int fast_end = min(kend, stage_from);
    const bool ps1 = p.page_size == 1;
    auto issue = [&](int tile, int r, bool staged) {
        if (tile < ntiles && ps1 && kstart + tile * TK + TK <= fast_end) {
            const uint32_t kd = ks_u + (tile % STAGES) * 8192 + dfo, vd = vs_u + (tile % STAGES) * 8192 + dfo;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t row = (uint32_t)max(__shfl_sync(0xffffffff, r, (lane >> 3) + 4 * j), 0);
                const size_t off = (size_t)row * rbu_;
                asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(kd + 2048 * j), "l"(kbase_f + off) : "memory");
                asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(vd + 2048 * j), "l"(vbase_f + off) : "memory");
            }
        } else if (tile < ntiles) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = kr + 16 * j;
                const int row = __shfl_sync(0xffffffff, r, (lane >> 3) + 4 * j);
                const uint32_t d = (tile % STAGES) * 8192 + key * 128 + ((cch ^ (key & 7)) << 4);
                const int pos = kstart + tile * TK + key;
                if (pos >= stage_from && pos < kend) {
                    if (staged) {
                        *reinterpret_cast<uint4*>(Ks + d) = *reinterpret_cast<const uint4*>(stg + cch * 16);
                        *reinterpret_cast<uint4*>(Vs + d) = *reinterpret_cast<const uint4*>(stg + 128 + cch * 16);
                    }
                } else {
                    const uint8_t* src = kbase + (size_t)(uint32_t)max(row, 0) * row_bytes;
                    const int z = row >= 0 ? 16 : 0;
                    cp_async16(ks_u + d, src, z);
                    cp_async16(vs_u + d, src + vdiff, z);
                }
            }
        }
    };

    int rv_[SRT ? 16 : 1];
    if constexpr (SRT) {
        const int nsr = nsrt_t * TK;
        const int* srcp = ptab + kstart + STAGES * TK;
#pragma unroll
        for (int j = 0; j < 16; ++j) { const int i = j * 128 + tid; rv_[j] = i < nsr ? __ldg(srcp + i) : -1; }
    }
    int ia_[STAGES];
#pragma unroll
    for (int st = 0; st < STAGES; ++st) ia_[st] = load_idx(st);
#pragma unroll
    constexpr int PRO_ = (STAGES == 3 && !SRT) ? 1 : STAGES - 1;   // d1f: tile 1 is issued after the prologue
    for (int st = 0; st < PRO_; ++st) {
        issue(st, ia_[st], false);
        cp_commit();
    }
    int ia = ia_[STAGES - 1];
    if constexpr (SRT) {
        if (nsrt_t > 0) {   // counting partition by physical row bucket (row >> 16), per-warp histograms
            int* hist = reinterpret_cast<int*>(Pt);   // [4 warps][64]
            int* flag = reinterpret_cast<int*>(red);
#pragma unroll
            for (int q = 0; q < 2; ++q) hist[tid + 128 * q] = 0;
            if (tid == 0) *flag = 0;
            __syncthreads();
            int bad = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) if (rv_[j] >= 0) { if (rv_[j] >= (1 << 22)) bad = 1; else atomicAdd(&hist[warp * 64 + (rv_[j] >> 16)], 1); }
            if (bad) atomicOr(flag, 1);
            __syncthreads();
            if (warp == 0) {
                int c[2][4], tot[2];
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    tot[u] = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) { c[u][w] = hist[w * 64 + 2 * lane + u]; tot[u] += c[u][w]; }
                }
                int x = tot[0] + tot[1];
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
                int base = x - tot[0] - tot[1];
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    int run = base;
#pragma unroll
                    for (int w = 0; w < 4; ++w) { hist[w * 64 + 2 * lane + u] = run; run += c[u][w]; }
                    base += tot[u];
                }
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 16; ++j) if (rv_[j] >= 0 && rv_[j] < (1 << 22)) slist[atomicAdd(&hist[warp * 64 + (rv_[j] >> 16)], 1)] = rv_[j];
            __syncthreads();
            srt_ok = (*flag == 0);
        }
    }
    if (p.inv_freq && tid < 32) {
        float sv, cv;
        sincosf(angp, &sv, &cv);
        cs_tab[tid] = cv; sn_tab[tid] = sv;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int r = warp + 4 * k;
        const int h = r >> 3, qh = r & 7;
        float x0 = __bfloat162float(qpre[k].x), x1 = __bfloat162float(qpre[k].y);
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        x0 *= rn; x1 *= rn;
        if (p.inv_freq) {
            const float cc = cs_tab[lane], sn = sn_tab[lane];
            const float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
            x0 = y0; x1 = y1;
        }
        *reinterpret_cast<uint16_t*>(Qs + h * 512 + qh * 64 + ((((lane >> 3) ^ ((qh >> 1) & 3))) << 4) + (lane & 7) * 2) = pack_e4m3x2(x0, x1);
    }
    if (last) {
        if (warp < 2) {
            float x0 = __bfloat162float(kpre.x), x1 = __bfloat162float(kpre.y);
            float ss = x0 * x0 + x1 * x1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if (p.inv_freq) {
                const float cc = cs_tab[lane], sn = sn_tab[lane];
                const float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                x0 = y0; x1 = y1;
            }
            const float ksc = 1.f / kscl, vsc = 1.f / vscl;
            const uint16_t k8 = pack_e4m3x2(x0 * ksc, x1 * ksc);
            const uint16_t v8 = pack_e4m3x2(__bfloat162float(vpre.x) * vsc, __bfloat162float(vpre.y) * vsc);
            const int hh = hp * 2 + warp;
            *reinterpret_cast<uint16_t*>(p.k_cache + locpre * row_bytes + hh * 64 + 2 * lane) = k8;
            *reinterpret_cast<uint16_t*>(p.v_cache + locpre * row_bytes + hh * 64 + 2 * lane) = v8;
            *reinterpret_cast<uint16_t*>(stg + warp * 64 + 2 * lane) = k8;
            *reinterpret_cast<uint16_t*>(stg + 128 + warp * 64 + 2 * lane) = v8;
        }
        __syncthreads();
        // the new token's rows in tiles already issued
        if (tid < 16) {
            const int c = tid & 7, isv = tid >> 3;
            const int rel = seq - kstart, tile = rel >> 6;
            if (tile < PRO_ && tile < ntiles) {
                const int key = rel & 63;
                uint8_t* dst = (isv ? Vs : Ks) + (tile % STAGES) * 8192 + key * 128 + ((c ^ (key & 7)) << 4);
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(stg + isv * 128 + c * 16);
            }
        }
    }
    fence_async_smem();
    __syncthreads();
#pragma unroll
    for (int st = PRO_; st < STAGES - 1; ++st) { issue(st, ia_[st], true); cp_commit(); }

    const int g = lane >> 2, t = lane & 3;
    const int win = p.window;
    const float sc = p.score_scale * kscl;
    const uint64_t dq = make_desc(smem_u32(Qs), 512, 2);
    const uint64_t dvt = make_desc(smem_u32(Vt), 512, 2);
    const uint64_t dpt = make_desc(smem_u32(Pt), 512, 2);
    float o[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[h][i] = 0.f;
    float m[2][2], l[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) { m[h][0] = m[h][1] = -INFINITY; l[h][0] = l[h][1] = 0.f; }
    const int r0 = 16 * warp + g;   // this thread's rows (keys of S^T, dims of O^T): r0, r0 + 8

    for (int it = 0; it < ntiles; ++it) {
        if (!p.window && it == max(0, ntiles - 2)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // full: near the end
        cp_wait<STAGES - 2>();
        fence_async_smem();
        __syncthreads();
        const int slot = it % STAGES;
        float sacc[2][4];
        wg_fence();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t kb = ks_u + slot * 8192 + h * 64;
            wgmma_n8(sacc[h], make_desc(kb, 1024, 1), dq + h * 32, 0);
            wgmma_n8(sacc[h], make_desc(kb + 32, 1024, 1), dq + h * 32 + 2, 1);
        }
        wg_commit();
        // next loads after the wgmma issue: wgmma.fence would wait for an in-flight page-table load
        issue(it + STAGES - 1, ia, true);
        cp_commit();
        ia = load_idx(it + STAGES);
        // V^T: warp handles 16B chunk (4*hv + warp) of each 128B row = dims 16*warp .. +15 of kv head hv
        // A fragments of V^T (RS form): fragment row g = dim 16*warp + 2g, row g + 8 = dim 16*warp + 2g + 1
        uint32_t wv[2][2][4];
        {
            const uint8_t* vtile = Vs + slot * 8192;
#pragma unroll
            for (int hv = 0; hv < 2; ++hv) {
                const int c = 4 * hv + warp;
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const int key = blk * 32 + lane;
                    uint32_t r0_, r1_, r2_, r3_;
                    ldsm_x4_t(smem_u32(vtile + key * 128 + ((c ^ (key & 7)) << 4)), r0_, r1_, r2_, r3_);
                    wv[hv][blk][0] = __byte_perm(r0_, r1_, 0x6420); wv[hv][blk][1] = __byte_perm(r0_, r1_, 0x7531);
                    wv[hv][blk][2] = __byte_perm(r2_, r3_, 0x6420); wv[hv][blk][3] = __byte_perm(r2_, r3_, 0x7531);
                }
            }
        }
        wg_wait<0>();
        reg_fence4(sacc[0]);
        reg_fence4(sacc[1]);
        // mask (keys of this tile at rows r0, r0 + 8)
        const int tb = kstart + it * TK;
        const bool need_mask = (tb + TK > kend) || (win && tb <= seq - win);
        if (need_mask) {
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int kp = tb + r0 + 8 * rr;
                const bool ok = (kp < kend) && (!win || kp > seq - win);
                if (!ok) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) { sacc[h][2 * rr] = -INFINITY; sacc[h][2 * rr + 1] = -INFINITY; }
                }
            }
        }
        // column (q head) max over the tile's 64 keys: 2 rows, 8 lanes (g), 4 warps
        float mx[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v = fmaxf(sacc[h][j], sacc[h][2 + j]);
                v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
                v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
                v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
                mx[h][j] = v;
            }
        if (g == 0) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int j = 0; j < 2; ++j) red[warp * 16 + h * 8 + 2 * t + j] = mx[h][j];
        }
        named_bar(1, 128);
        float al[2][2];
        uint32_t pkv[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int cidx = h * 8 + 2 * t + j;
                const float tm = fmaxf(fmaxf(red[cidx], red[16 + cidx]), fmaxf(red[32 + cidx], red[48 + cidx]));
                const float mn = fmaxf(m[h][j], tm * sc);
                al[h][j] = (m[h][j] == -INFINITY) ? 0.f : ex2(m[h][j] - mn);
                m[h][j] = mn;
                const float bias = (mn == -INFINITY) ? 0.f : 8.f - mn;
                const float p0 = ex2(fmaf(sacc[h][j], sc, bias));
                const float p1 = ex2(fmaf(sacc[h][2 + j], sc, bias));
                l[h][j] = l[h][j] * al[h][j] + p0 + p1;
                pkv[h][j] = pack_e4m3x2(p0, p1);   // low byte: key r0, high byte: key r0 + 8
            }
        // V^T holds the keys of each 16-key group in the ldmatrix.trans order: key kk -> 4*((kk&7)>>1) + (kk&1) + 2*(kk>>3)
        // lanes g = 2u, 2u + 1 fill the word at positions 4u .. 4u + 3: even lane column 2t (j 0), odd lane 2t + 1 (j 1)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t odd = g & 1;
            const uint32_t snd = odd ? pkv[h][0] : pkv[h][1];
            const uint32_t rcv = __shfl_xor_sync(0xffffffff, snd, 4);
            const uint32_t word = odd ? __byte_perm(rcv, pkv[h][1], 0x5140) : __byte_perm(pkv[h][0], rcv, 0x5140);
            const int col = 2 * t + (int)odd;
            const int sw = (col >> 1) & 3;
            *reinterpret_cast<uint32_t*>(Pt + h * 512 + col * 64 + (((r0 >> 4) ^ sw) << 4) + 4 * (g >> 1)) = word;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            o[h][0] *= al[h][0]; o[h][1] *= al[h][1]; o[h][2] *= al[h][0]; o[h][3] *= al[h][1];
        }
        fence_async_smem();
        named_bar(1, 128);
        wg_fence();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            wgmma_n8rs(o[h], wv[h][0][0], wv[h][0][1], wv[h][0][2], wv[h][0][3], dpt + h * 32);
            wgmma_n8rs(o[h], wv[h][1][0], wv[h][1][1], wv[h][1][2], wv[h][1][3], dpt + h * 32 + 2);
        }
        wg_commit();
        wg_wait<0>();
        reg_fence4(o[0]);
        reg_fence4(o[1]);
    }
    cp_wait<0>();
    // l: sum over the 8 lanes of a column and the 4 warps
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v = l[h][j];
            v += __shfl_xor_sync(0xffffffff, v, 4);
            v += __shfl_xor_sync(0xffffffff, v, 8);
            v += __shfl_xor_sync(0xffffffff, v, 16);
            l[h][j] = v;
        }
    __syncthreads();
    if (g == 0) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 2; ++j) red[warp * 16 + h * 8 + 2 * t + j] = l[h][j];
    }
    __syncthreads();
    const int NSP = p.nsplit;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = 2 * t + j;
            const int R = b * hq + hp * 16 + h * 8 + col;
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.ws_o) + ((size_t)R * NSP + s) * 64;
            *reinterpret_cast<uint32_t*>(dst + 16 * warp + 2 * g) = pack_bf2(o[h][j], o[h][2 + j]);
            if (warp == 0 && g == 0) {
                const int cidx = h * 8 + col;
                p.ws_ml[((size_t)(R >> 3) * NSP + s) * 8 + (R & 7)] = make_float2(m[h][j], red[cidx] + red[16 + cidx] + red[32 + cidx] + red[48 + cidx]);
            }
        }
}


// d1sl (C == 16, one row per owner): each warpgroup pushes its own partial (slot 2*rank + wg), no CTA barrier first
DEVI void cluster_epi_w(const Params& p, __nv_bfloat16* outp, const float* part, float* recv, int b, int hp, int gwarp, int lane,
                        int tid, int wg, __nv_bfloat162 g2, float vsc, uint32_t cmb, int redoff) {
    const int rank = (int)cluster_rank();
    const uint32_t rbase = smem_u32(recv);
    if (threadIdx.x == 0) cmb_expect(cmb, 32u * 144u);
    cl_wait();
    for (int i = tid; i < 16 * 9; i += 128) {
        const int r = i / 9, q = i - r * 9;
        const int slot = 2 * rank + wg;
        const uint32_t ra = mapa(rbase + (slot * 36 + q * 4) * 4, r);
        const uint32_t mb = mapa(cmb, r);
        const float* pr = part + r * 68;
        if (q == 0) {
            const float* rd = part + redoff + r;
            st_async4f(ra, mb, make_float4(pr[0], (rd[0] + rd[16]) + (rd[32] + rd[48]), 0.f, 0.f));
        } else {
            const float4 x0 = reinterpret_cast<const float4*>(pr + 4)[2 * q - 2];
            const float4 x1 = reinterpret_cast<const float4*>(pr + 4)[2 * q - 1];
            st_async4u(ra, mb, pack_bf2(x0.x, x0.y), pack_bf2(x0.z, x0.w), pack_bf2(x1.x, x1.y), pack_bf2(x1.z, x1.w));
        }
    }
    cmb_wait0(cmb);
    const float* rv = recv;
    float* tmp = recv + 32 * 36;
    float M = -INFINITY;
#pragma unroll
    for (int c = 0; c < 32; ++c) M = fmaxf(M, rv[c * 36]);
    float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = 4 * gwarp + k;
        const float mc = rv[c * 36];
        const float w = (mc == -INFINITY) ? 0.f : ex2(mc - M);
        const float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rv + c * 36 + 4 + lane));
        l += w * rv[c * 36 + 1]; a0 += w * ov.x; a1 += w * ov.y;
    }
    *reinterpret_cast<float2*>(tmp + gwarp * 68 + 4 + 2 * lane) = make_float2(a0, a1);
    if (lane == 0) tmp[gwarp * 68] = l;
    __syncthreads();
    if (gwarp == 0) {
        float A0 = 0.f, A1 = 0.f, Ls = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float2 v = *reinterpret_cast<const float2*>(tmp + w * 68 + 4 + 2 * lane);
            A0 += v.x; A1 += v.y; Ls += tmp[w * 68];
        }
        const int R = b * p.hq + hp * 16 + rank;
        const float inv = __fdividef(vsc, Ls);
        A0 *= inv; A1 *= inv;
        float ss = A0 * A0 + A1 * A1;
#pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
        const float g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
        __nv_bfloat162 res;
        res.x = __float2bfloat16(A0 * rn * g0);
        res.y = __float2bfloat16(A1 * rn * g1);
        *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)R * 64 + 2 * lane) = res;
    }
}

DEVI void cluster_epi_h(const Params& p, __nv_bfloat16* outp, const float* part, float* recv, int b, int hp, int gwarp, int lane,
                        int tid, int wg, __nv_bfloat162 g2, float vsc, uint32_t cmb, int redoff, int hs) {
    const int rank = (int)cluster_rank();
    const uint32_t rbase = smem_u32(recv);
    if (threadIdx.x < 8 && rank < 8) cmb_expect(cmb + 8 * threadIdx.x, 4u * 144u);   // one barrier per owner warp (its 2 senders)
    cl_wait();
    for (int i = tid; i < 8 * 9; i += 128) {
        const int r = i / 9, q = i - r * 9;
        const int slot = 2 * rank + wg;
        const uint32_t ra = mapa(rbase + (slot * 36 + q * 4) * 4, r);
        const uint32_t mb = mapa(cmb + 8 * (slot >> 2), r);
        const float* pr = part + r * 68;
        if (q == 0) {
            const float* rd = part + redoff + r;
            st_async4f(ra, mb, make_float4(pr[0], (rd[0] + rd[16]) + (rd[32] + rd[48]), 0.f, 0.f));
        } else {
            const float4 x0 = reinterpret_cast<const float4*>(pr + 4)[2 * q - 2];
            const float4 x1 = reinterpret_cast<const float4*>(pr + 4)[2 * q - 1];
            st_async4u(ra, mb, pack_bf2(x0.x, x0.y), pack_bf2(x0.z, x0.w), pack_bf2(x1.x, x1.y), pack_bf2(x1.z, x1.w));
        }
    }
    if (rank >= 8) return;
    cmb_wait0(cmb + 8 * gwarp);   // landing order: each warp merges its own senders as soon as they land
    const float* rv = recv;
    float* tmp = recv + 32 * 36;
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < 4; ++k) M = fmaxf(M, rv[(4 * gwarp + k) * 36]);
    float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = 4 * gwarp + k;
        const float mc = rv[c * 36];
        const float w = (mc == -INFINITY) ? 0.f : ex2(mc - M);
        const float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rv + c * 36 + 4 + lane));
        l += w * rv[c * 36 + 1]; a0 += w * ov.x; a1 += w * ov.y;
    }
    *reinterpret_cast<float2*>(tmp + gwarp * 68 + 4 + 2 * lane) = make_float2(a0, a1);
    if (lane == 0) { tmp[gwarp * 68] = l; tmp[gwarp * 68 + 1] = M; }
    __syncthreads();
    if (gwarp == 0) {
        float A0 = 0.f, A1 = 0.f, Ls = 0.f, MM = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w) MM = fmaxf(MM, tmp[w * 68 + 1]);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float mw = tmp[w * 68 + 1];
            const float sw = (mw == -INFINITY) ? 0.f : ex2(mw - MM);
            const float2 v = *reinterpret_cast<const float2*>(tmp + w * 68 + 4 + 2 * lane);
            A0 += sw * v.x; A1 += sw * v.y; Ls += sw * tmp[w * 68];
        }
        const int R = b * p.hq + hp * 16 + hs * 8 + rank;
        const float inv = __fdividef(vsc, Ls);
        A0 *= inv; A1 *= inv;
        float ss = A0 * A0 + A1 * A1;
#pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
        const float g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
        __nv_bfloat162 res;
        res.x = __float2bfloat16(A0 * rn * g0);
        res.y = __float2bfloat16(A1 * rn * g1);
        *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)R * 64 + 2 * lane) = res;
    }
}

template <int STAGES, int MINB, bool HS = false>
__global__ void __launch_bounds__(256, MINB) attn_dc2(Params p, int csize, __nv_bfloat16* outp) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    __shared__ __align__(8) unsigned long long c_mbar_[8];
    const uint32_t cmb_ = smem_u32(&c_mbar_[0]);
    if (threadIdx.x < (HS ? 8 : 1)) cmb_init(cmb_ + 8 * threadIdx.x);
    cl_arrive_relaxed();
    const float kscl = *p.k_scale, vscl = *p.v_scale;
    constexpr int TK = 64;
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw_u32 = smem_u32(smem_raw);
    uint8_t* smem0 = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
    constexpr size_t WGB = ((smem_d_bytes<STAGES>() - 1024) + 1023) / 1024 * 1024;
    const int wg = __shfl_sync(0xffffffff, (int)threadIdx.x >> 7, 0);
    float* recv2 = reinterpret_cast<float*>(smem0 + 2 * WGB);
    uint8_t* smem = smem0 + wg * WGB;
    uint8_t* Ks = smem;                       // [STAGES][64 keys][128B] SW128
    uint8_t* Vs = Ks + STAGES * 8192;         // [STAGES][64 keys][128B] SW128
    uint8_t* Vt = Vs + STAGES * 8192;         // [2 heads][64 dims][64 keys] SW64
    uint8_t* Qs = Vt + 8192;                  // [2 heads][8 q heads][64B] SW64
    uint8_t* Pt = Qs + 1024;                  // [2 heads][8 q heads][64 keys] SW64
    float* red = (float*)(Pt + 1024);         // [4 warps][16 cols]
    float* cs_tab = red + 64;                 // [32]
    float* sn_tab = cs_tab + 32;              // [32]
    uint8_t* stg = (uint8_t*)(sn_tab + 32);   // new token: K row [128], V row [128]

    const int tid = threadIdx.x & 127, warp = __shfl_sync(0xffffffff, tid >> 5, 0), lane = tid & 31, gwarp = __shfl_sync(0xffffffff, (int)threadIdx.x >> 5, 0);
    const int s = 2 * blockIdx.x + wg, hp = HS ? (int)(blockIdx.y >> 1) : (int)blockIdx.y, b = blockIdx.z;
    const int hs = HS ? (int)(blockIdx.y & 1) : 0;
    constexpr int NH = HS ? 1 : 2;
    const int NSV = 2 * p.nsplit;
    const int hq = p.hq, hkv = p.hkv;
    const int qkv_stride = (2 * hq + 2 * hkv) * 64;
    const int row_bytes = hkv * 64;

    __nv_bfloat162 gate;
    if constexpr (HS) {
        gate = __floats2bfloat162_rn(0.f, 0.f);
        const int rk_ = (int)cluster_rank();
        if (gwarp == 0 && rk_ < 8)
            gate = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)b * (2 * p.hq + 2 * p.hkv) * 64 + (p.hq + 2 * p.hkv) * 64 + (hp * 16 + hs * 8 + rk_) * 64 + 2 * lane);
    } else {
        gate = load_gate<16, 1>(p, csize, b, hp, gwarp, lane);
    }
    const int seq = p.seq_lens[b];

    if (gridDim.z == 1) {   // speculative L2 prefetch of this request's page-table row
        const int nthr_ = gridDim.x * gridDim.y * blockDim.x;
        const int gt_ = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
        const uintptr_t r0_ = (uintptr_t)(p.page_table + (size_t)b * p.pt_stride);
        const uintptr_t ra_ = r0_ & ~(uintptr_t)127;
        const int nl_ = (int)((r0_ + (uintptr_t)p.pt_stride * 4 - ra_ + 127) >> 7);
        for (int i_ = gt_; i_ < nl_; i_ += nthr_) asm volatile("prefetch.global.L2 [%0];" :: "l"(ra_ + ((uintptr_t)i_ << 7)));
    }
    const bool last = (s == NSV - 1);
    // independent loads first
    __nv_bfloat162 qpre[4];
#pragma unroll
    for (int k = 0; k < 2 * NH; ++k) {
        const int r = warp + 4 * k;   // q head within the pair (0..15)
        qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)b * qkv_stride + (hp * 16 + hs * 8 + r) * 64 + 2 * lane);
    }
    float angp = 0.f;
    if (p.inv_freq && tid < 32) angp = (float)p.positions[b] * p.inv_freq[tid];
    __nv_bfloat162 kpre, vpre;
    int64_t locpre = 0;
    if (last && warp < 2) {
        const __nv_bfloat16* base = p.qkv + (size_t)b * qkv_stride;
        kpre = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + (hp * 2 + warp) * 64 + 2 * lane);
        vpre = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + (hp * 2 + warp) * 64 + 2 * lane);
        locpre = p.cache_loc[b];
    }
    const int lo = p.window ? max(0, seq - p.window + 1) : 0;
    const int ncached = seq - lo;
    const int chunk = (((ncached + NSV - 1) / NSV) + TK - 1) / TK * TK;
    const int kstart = min(lo + s * chunk, seq);
    const int kend = last ? seq + 1 : min(lo + (s + 1) * chunk, seq);
    const int nkeys = max(kend - kstart, 0);
    const int ntiles = (nkeys + TK - 1) / TK;
    const int stage_from = last ? seq : 0x7fffffff;

    // ---- loader: each cp.async of a warp covers 4 whole 128B rows (8 lanes per row): lane chunk c = lane & 7,
    // keys 4*warp + (lane >> 3) + 16*j (j < 4); lanes 0..15 hold the page-table entries of the warp's 16 keys ----
    const int* ptab = p.page_table + (size_t)b * p.pt_stride;
    const int kl = 4 * warp + (lane & 3) + 16 * (lane >> 2);   // key whose entry this lane loads (lane < 16)
    auto load_idx = [&](int tile) -> int {
        const int t64 = tile * TK;
        if (lane >= 16 || t64 + kl >= nkeys) return -1;
        const int pos = kstart + t64 + kl;
        if (p.page_size == 1) return __ldg(ptab + pos);
        const int pg = ptab[pos / p.page_size];
        return pg < 0 ? -1 : pg * p.page_size + pos % p.page_size;
    };
    const uint32_t ks_u = smem_u32(Ks), vs_u = smem_u32(Vs);
    const int cch = lane & 7, kr = 4 * warp + (lane >> 3);
    const uint8_t* kbase = p.k_cache + hp * 128 + cch * 16;
    const ptrdiff_t vdiff = p.v_cache - p.k_cache;
    auto issue = [&](int tile, int r, bool staged) {
        if (tile < ntiles) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = kr + 16 * j;
                const int row = __shfl_sync(0xffffffff, r, (lane >> 3) + 4 * j);
                const uint32_t d = (tile % STAGES) * 8192 + key * 128 + ((cch ^ (key & 7)) << 4);
                const int pos = kstart + tile * TK + key;
                if (pos >= stage_from && pos < kend) {
                    if (staged) {
                        *reinterpret_cast<uint4*>(Ks + d) = *reinterpret_cast<const uint4*>(stg + cch * 16);
                        *reinterpret_cast<uint4*>(Vs + d) = *reinterpret_cast<const uint4*>(stg + 128 + cch * 16);
                    }
                } else {
                    const uint8_t* src = kbase + (size_t)(uint32_t)max(row, 0) * row_bytes;
                    const int z = row >= 0 ? 16 : 0;
                    cp_async16(ks_u + d, src, z);
                    cp_async16(vs_u + d, src + vdiff, z);
                }
            }
        }
    };

    int ia_[STAGES];
#pragma unroll
    for (int st = 0; st < STAGES; ++st) ia_[st] = load_idx(st);
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        issue(st, ia_[st], false);
        cp_commit();
    }
    int ia = ia_[STAGES - 1];
    if (p.inv_freq && tid < 32) {
        float sv, cv;
        sincosf(angp, &sv, &cv);
        cs_tab[tid] = cv; sn_tab[tid] = sv;
    }
    named_bar(2 + wg, 128);
#pragma unroll
    for (int k = 0; k < 2 * NH; ++k) {
        const int r = warp + 4 * k;
        const int h = r >> 3, qh = r & 7;
        float x0 = __bfloat162float(qpre[k].x), x1 = __bfloat162float(qpre[k].y);
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        x0 *= rn; x1 *= rn;
        if (p.inv_freq) {
            const float cc = cs_tab[lane], sn = sn_tab[lane];
            const float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
            x0 = y0; x1 = y1;
        }
        *reinterpret_cast<uint16_t*>(Qs + h * 512 + qh * 64 + ((((lane >> 3) ^ ((qh >> 1) & 3))) << 4) + (lane & 7) * 2) = pack_e4m3x2(x0, x1);
    }
    if (last) {
        if (warp < 2) {
            float x0 = __bfloat162float(kpre.x), x1 = __bfloat162float(kpre.y);
            float ss = x0 * x0 + x1 * x1;
#pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if (p.inv_freq) {
                const float cc = cs_tab[lane], sn = sn_tab[lane];
                const float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                x0 = y0; x1 = y1;
            }
            const float ksc = __frcp_rn(kscl), vsc = __frcp_rn(vscl);
            const uint16_t k8 = pack_e4m3x2(x0 * ksc, x1 * ksc);
            const uint16_t v8 = pack_e4m3x2(__bfloat162float(vpre.x) * vsc, __bfloat162float(vpre.y) * vsc);
            const int hh = hp * 2 + warp;
            *reinterpret_cast<uint16_t*>(p.k_cache + locpre * row_bytes + hh * 64 + 2 * lane) = k8;
            *reinterpret_cast<uint16_t*>(p.v_cache + locpre * row_bytes + hh * 64 + 2 * lane) = v8;
            *reinterpret_cast<uint16_t*>(stg + warp * 64 + 2 * lane) = k8;
            *reinterpret_cast<uint16_t*>(stg + 128 + warp * 64 + 2 * lane) = v8;
        }
        named_bar(2 + wg, 128);
        // the new token's rows in tiles already issued
        if (tid < 16) {
            const int c = tid & 7, isv = tid >> 3;
            const int rel = seq - kstart, tile = rel >> 6;
            if (tile < STAGES - 1 && tile < ntiles) {
                const int key = rel & 63;
                uint8_t* dst = (isv ? Vs : Ks) + (tile % STAGES) * 8192 + key * 128 + ((c ^ (key & 7)) << 4);
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(stg + isv * 128 + c * 16);
            }
        }
    }
    fence_async_smem();
    named_bar(2 + wg, 128);

    const int g = lane >> 2, t = lane & 3;
    const int win = p.window;
    const float sc = p.score_scale * kscl;
    const uint64_t dq = make_desc(smem_u32(Qs), 512, 2);
    const uint64_t dvt = make_desc(smem_u32(Vt), 512, 2);
    const uint64_t dpt = make_desc(smem_u32(Pt), 512, 2);
    float o[2][4];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[h][i] = 0.f;
    float m[2][2], l[2][2];
#pragma unroll
    for (int h = 0; h < NH; ++h) { m[h][0] = m[h][1] = -INFINITY; l[h][0] = l[h][1] = 0.f; }
    const int r0 = 16 * warp + g;   // this thread's rows (keys of S^T, dims of O^T): r0, r0 + 8

    for (int it = 0; it < ntiles; ++it) {
        cp_wait<STAGES - 2>();
        fence_async_smem();
        named_bar(2 + wg, 128);
        const int slot = it % STAGES;
        float sacc[2][4];
        wg_fence();
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const uint32_t kb = ks_u + slot * 8192 + (HS ? hs : h) * 64;
            wgmma_n8(sacc[h], make_desc(kb, 1024, 1), dq + h * 32, 0);
            wgmma_n8(sacc[h], make_desc(kb + 32, 1024, 1), dq + h * 32 + 2, 1);
        }
        wg_commit();
        // next loads after the wgmma issue: wgmma.fence would wait for an in-flight page-table load
        issue(it + STAGES - 1, ia, true);
        cp_commit();
        ia = load_idx(it + STAGES);
        // V^T: warp handles 16B chunk (4*hv + warp) of each 128B row = dims 16*warp .. +15 of kv head hv
        // A fragments of V^T (RS form): fragment row g = dim 16*warp + 2g, row g + 8 = dim 16*warp + 2g + 1
        uint32_t wv[2][2][4];
        {
            const uint8_t* vtile = Vs + slot * 8192;
#pragma unroll
            for (int hv = 0; hv < NH; ++hv) {
                const int c = 4 * (HS ? hs : hv) + warp;
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const int key = blk * 32 + lane;
                    uint32_t r0_, r1_, r2_, r3_;
                    ldsm_x4_t(smem_u32(vtile + key * 128 + ((c ^ (key & 7)) << 4)), r0_, r1_, r2_, r3_);
                    wv[hv][blk][0] = __byte_perm(r0_, r1_, 0x6420); wv[hv][blk][1] = __byte_perm(r0_, r1_, 0x7531);
                    wv[hv][blk][2] = __byte_perm(r2_, r3_, 0x6420); wv[hv][blk][3] = __byte_perm(r2_, r3_, 0x7531);
                }
            }
        }
        wg_wait<0>();
        reg_fence4(sacc[0]);
        reg_fence4(sacc[1]);
        // mask (keys of this tile at rows r0, r0 + 8)
        const int tb = kstart + it * TK;
        const bool need_mask = (tb + TK > kend) || (win && tb <= seq - win);
        if (need_mask) {
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int kp = tb + r0 + 8 * rr;
                const bool ok = (kp < kend) && (!win || kp > seq - win);
                if (!ok) {
#pragma unroll
                    for (int h = 0; h < NH; ++h) { sacc[h][2 * rr] = -INFINITY; sacc[h][2 * rr + 1] = -INFINITY; }
                }
            }
        }
        // column (q head) max over the tile's 64 keys: 2 rows, 8 lanes (g), 4 warps
        float mx[2][2];
#pragma unroll
        for (int h = 0; h < NH; ++h)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v = fmaxf(sacc[h][j], sacc[h][2 + j]);
                v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
                v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
                v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
                mx[h][j] = v;
            }
        if (g == 0) {
#pragma unroll
            for (int h = 0; h < NH; ++h)
#pragma unroll
                for (int j = 0; j < 2; ++j) red[warp * 16 + h * 8 + 2 * t + j] = mx[h][j];
        }
        named_bar(4 + wg, 128);
        float al[2][2];
        uint32_t pkv[2][2];
#pragma unroll
        for (int h = 0; h < NH; ++h)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int cidx = h * 8 + 2 * t + j;
                const float tm = fmaxf(fmaxf(red[cidx], red[16 + cidx]), fmaxf(red[32 + cidx], red[48 + cidx]));
                const float mn = fmaxf(m[h][j], tm * sc);
                al[h][j] = (m[h][j] == -INFINITY) ? 0.f : ex2(m[h][j] - mn);
                m[h][j] = mn;
                const float bias = (mn == -INFINITY) ? 0.f : 8.f - mn;
                const float p0 = ex2(fmaf(sacc[h][j], sc, bias));
                const float p1 = ex2(fmaf(sacc[h][2 + j], sc, bias));
                l[h][j] = l[h][j] * al[h][j] + p0 + p1;
                pkv[h][j] = pack_e4m3x2(p0, p1);   // low byte: key r0, high byte: key r0 + 8
            }
        // V^T holds the keys of each 16-key group in the ldmatrix.trans order: key kk -> 4*((kk&7)>>1) + (kk&1) + 2*(kk>>3)
        // lanes g = 2u, 2u + 1 fill the word at positions 4u .. 4u + 3: even lane column 2t (j 0), odd lane 2t + 1 (j 1)
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const uint32_t odd = g & 1;
            const uint32_t snd = odd ? pkv[h][0] : pkv[h][1];
            const uint32_t rcv = __shfl_xor_sync(0xffffffff, snd, 4);
            const uint32_t word = odd ? __byte_perm(rcv, pkv[h][1], 0x5140) : __byte_perm(pkv[h][0], rcv, 0x5140);
            const int col = 2 * t + (int)odd;
            const int sw = (col >> 1) & 3;
            *reinterpret_cast<uint32_t*>(Pt + h * 512 + col * 64 + (((r0 >> 4) ^ sw) << 4) + 4 * (g >> 1)) = word;
        }
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            o[h][0] *= al[h][0]; o[h][1] *= al[h][1]; o[h][2] *= al[h][0]; o[h][3] *= al[h][1];
        }
        fence_async_smem();
        named_bar(4 + wg, 128);
        wg_fence();
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            wgmma_n8rs(o[h], wv[h][0][0], wv[h][0][1], wv[h][0][2], wv[h][0][3], dpt + h * 32);
            wgmma_n8rs(o[h], wv[h][1][0], wv[h][1][1], wv[h][1][2], wv[h][1][3], dpt + h * 32 + 2);
        }
        wg_commit();
        wg_wait<0>();
        reg_fence4(o[0]);
        reg_fence4(o[1]);
    }
    cp_wait<0>();
    // l: sum over the 8 lanes of a column and the 4 warps
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v = l[h][j];
            v += __shfl_xor_sync(0xffffffff, v, 4);
            v += __shfl_xor_sync(0xffffffff, v, 8);
            v += __shfl_xor_sync(0xffffffff, v, 16);
            l[h][j] = v;
        }
    if (g == 0) {
#pragma unroll
        for (int h = 0; h < NH; ++h)
#pragma unroll
            for (int j = 0; j < 2; ++j) red[warp * 16 + h * 8 + 2 * t + j] = l[h][j];
    }
    // partial of this CTA -> part[16][68] = {m, l, -, -, o[64]} (row = h * 8 + q head), aliased on the K stages
    float* part = reinterpret_cast<float*>(Ks);
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = 2 * t + j;
            float* pr = part + (h * 8 + col) * 68;
            pr[4 + 16 * warp + 2 * g] = o[h][j];
            pr[4 + 16 * warp + 2 * g + 1] = o[h][2 + j];
            if (warp == 0 && g == 0) pr[0] = m[h][j];
        }
    if (csize == 16 && p.nsplit == 16) {
        named_bar(2 + wg, 128);
        if constexpr (HS) cluster_epi_h(p, outp, part, recv2, b, hp, gwarp, lane, tid, wg, gate, vscl, cmb_, (int)((red - reinterpret_cast<float*>(Ks))), hs);
        else cluster_epi_w(p, outp, part, recv2, b, hp, gwarp, lane, tid, wg, gate, vscl, cmb_, (int)((red - reinterpret_cast<float*>(Ks))));
        return;
    }
    __syncthreads();
    cluster_epi_n<16, 1, 8>(p, csize, outp, reinterpret_cast<const float*>(smem0), recv2, b, hp, blockIdx.x, gwarp, lane, gate, vscl, cmb_, reinterpret_cast<const float*>(smem0 + WGB), (int)((red - reinterpret_cast<float*>(Ks))));
}

// WPR warps per output row (token, head): merge split partials, rmsnorm, gate
__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ ws_o, const float2* __restrict__ ws_ml,
                                                      const __nv_bfloat16* __restrict__ qkv, const float* v_scale,
                                                      __nv_bfloat16* __restrict__ out, int nrows, int NSP, int hq, int hkv,
                                                      int WPR) {
    __shared__ float red[8][66];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rpb = 8 / WPR;
    const int R = blockIdx.x * rpb + warp / WPR;
    const int sub = warp % WPR;
    const bool valid = R < nrows;
    const int Rv = valid ? R : 0;
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(
        qkv + (size_t)(Rv / hq) * (2 * hq + 2 * hkv) * 64 + (hq + 2 * hkv) * 64 + (Rv % hq) * 64 + 2 * lane);
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    const float2* ml = ws_ml + (size_t)(valid ? R : 0) * NSP;
    float M = -INFINITY;
    for (int i = lane; i < NSP; i += 32) M = fmaxf(M, ml[i].x);
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o));
    float l = 0.f, a0 = 0.f, a1 = 0.f;
    const float* op = ws_o + (size_t)(valid ? R : 0) * NSP * 64 + 2 * lane;
#pragma unroll 4
    for (int i = sub; i < NSP; i += WPR) {
        float2 v = ml[i];
        float w = (v.x == -INFINITY) ? 0.f : ex2(v.x - M);
        float2 x = *reinterpret_cast<const float2*>(op + (size_t)i * 64);
        l += w * v.y;
        a0 += w * x.x; a1 += w * x.y;
    }
    if (WPR > 1) {
        red[warp][2 * lane] = a0; red[warp][2 * lane + 1] = a1;
        if (lane == 0) red[warp][64] = l;
        __syncthreads();
        if (sub != 0) return;
        for (int k = 1; k < WPR; ++k) {
            a0 += red[warp + k][2 * lane]; a1 += red[warp + k][2 * lane + 1]; l += red[warp + k][64];
        }
    }
    if (!valid) return;
    float inv = *v_scale / l;
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    int token = R / hq, head = R % hq;
    (void)token; (void)head;
    float g0 = 1.f / (1.f + __expf(-__bfloat162float(g2.x)));
    float g1 = 1.f / (1.f + __expf(-__bfloat162float(g2.y)));
    __nv_bfloat162 r;
    r.x = __float2bfloat16(a0 * rn * g0);
    r.y = __float2bfloat16(a1 * rn * g1);
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)R * 64 + 2 * lane) = r;
}

// 16 threads per (row, partial group): each thread owns 4 dims, PG partial groups per row; every load of a
// chunk of CH partials is issued before any is used (online max per group), then groups merge in smem.

DEVI uint2 ldv_u2nc(const void* p) { uint2 r; asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
DEVI float ldv_f1nc(const void* p) { float r; asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(r) : "l"(p)); return r; }
DEVI float2 ldv_f2(const void* p) { float2 r; asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p)); return r; }
DEVI uint2 ldv_u2(const void* p) { uint2 r; asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
DEVI float4 ldv_f4(const void* p) { float4 r; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p)); return r; }
template <int PG, int CH, bool BF = false, bool SEM = false, int NT = 256>
__global__ void __launch_bounds__(NT) combine2_kernel(const float* __restrict__ ws_o, const float2* __restrict__ ws_ml,
                                                       const __nv_bfloat16* __restrict__ qkv, const float* v_scale,
                                                       __nv_bfloat16* __restrict__ out, int nrows, int NSP, int hq, int hkv) {
    constexpr int RPB = NT / (16 * PG);
    static_assert(RPB >= 1, "rows per block");
    __shared__ float4 red[RPB][PG][16];
    __shared__ float2 sml[RPB][PG];
    const int tid = threadIdx.x;
    const int c = tid & 15, pg = (tid >> 4) % PG, rl = tid / (16 * PG);
    const int R = blockIdx.x * RPB + rl;
    const bool valid = R < nrows;
    const int Rv = valid ? R : 0;
    const uint2 graw = ldv_u2nc(
        qkv + (size_t)(Rv / hq) * (2 * hq + 2 * hkv) * 64 + (hq + 2 * hkv) * 64 + (Rv % hq) * 64 + 4 * c);
    const float vsc = ldv_f1nc(v_scale);
    float sg0_, sg1_, sg2_, sg3_;
    {
        const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&graw.x);
        const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&graw.y);
        sg0_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g01.x)));
        sg1_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g01.y)));
        sg2_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g23.x)));
        sg3_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g23.y)));
    }
    __shared__ float4 sgs_[RPB][16];
    if (pg == 0) sgs_[rl][c] = make_float4(sg0_, sg1_, sg2_, sg3_);
    unsigned gid = 0, sold_ = 0;
    if constexpr (SEM) {   // verify full only: rows (b*8+tok)*hq + hp*16 + .., group (b, hp)
        const int R0 = blockIdx.x * RPB;
        gid = (unsigned)((R0 / (8 * hq)) * (hkv / 2) + (R0 % hq) / 16);
        if (tid == 0) { while (ld_acq_gpu(&g_cnt[0][gid]) < (unsigned)NSP) __nanosleep(128); }
        __syncthreads();
        if (tid == 0) sold_ = atomicAdd(&g_cnt[1][gid], 1u);   // all blocks of the group passed the poll before the last increment
    } else {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
    const float2* ml = BF ? ws_ml + (size_t)(Rv >> 3) * NSP * 8 + (Rv & 7) : ws_ml + (size_t)Rv * NSP;
    constexpr int MLS = BF ? 8 : 1;
    const float* op = ws_o + (size_t)Rv * NSP * 64 + 4 * c;
    float m = -INFINITY, l = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int base = pg; base < NSP; base += PG * CH) {
        float2 v[CH];
        float4 x[CH];
        uint2 xb[CH];
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            const int i = base + j * PG;
            if (i < NSP) {
                v[j] = ldv_f2(ml + (size_t)i * MLS);
                if constexpr (BF && PG > 1) xb[j] = ldv_u2(reinterpret_cast<const __nv_bfloat16*>(ws_o) + ((size_t)Rv * NSP + i) * 64 + 4 * c);
                else if constexpr (BF) {
                    const uint2 u = ldv_u2(reinterpret_cast<const __nv_bfloat16*>(ws_o) + ((size_t)Rv * NSP + i) * 64 + 4 * c);
                    const float2 lo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 hi2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    x[j] = make_float4(lo2.x, lo2.y, hi2.x, hi2.y);
                }
                else x[j] = ldv_f4(op + (size_t)i * 64);
            } else {
                v[j] = make_float2(-INFINITY, 0.f);
                if constexpr (BF && PG > 1) xb[j] = make_uint2(0u, 0u);
                else x[j] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        if constexpr (BF && PG > 1) {
#pragma unroll
            for (int j = 0; j < CH; ++j) {
                const float2 lo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb[j].x));
                const float2 hi2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb[j].y));
                x[j] = make_float4(lo2.x, lo2.y, hi2.x, hi2.y);
            }
        }
        float mc = m;
#pragma unroll
        for (int j = 0; j < CH; ++j) mc = fmaxf(mc, fmaf(0.f, x[j].x, v[j].x));   // the max waits for the O loads: all loads issue first
        const float sc = (m == -INFINITY) ? 0.f : ex2(m - mc);
        l *= sc; acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            if (v[j].x != -INFINITY) {
                const float w = ex2(v[j].x - mc);
                l += w * v[j].y;
                acc.x += w * x[j].x; acc.y += w * x[j].y; acc.z += w * x[j].z; acc.w += w * x[j].w;
            }
        }
        m = mc;
    }
    float L;
    float4 a;
    if constexpr (PG == 1) {
        L = l; a = acc;
    } else {
    if (c == 0) sml[rl][pg] = make_float2(m, l);
    red[rl][pg][c] = acc;
    __syncthreads();
    float M = -INFINITY;
#pragma unroll
    for (int g = 0; g < PG; ++g) M = fmaxf(M, sml[rl][g].x);
    L = 0.f;
    a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int g = 0; g < PG; ++g) {
        const float2 q = sml[rl][g];
        if (q.x != -INFINITY) {
            const float f = ex2(q.x - M);
            const float4 r = red[rl][g][c];
            L += f * q.y;
            a.x += f * r.x; a.y += f * r.y; a.z += f * r.z; a.w += f * r.w;
        }
    }
    }
    const float inv = __fdividef(vsc, L);
    a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
    for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float4 sgv_ = sgs_[rl][c];
    const float s0 = sgv_.x, s1 = sgv_.y, s2 = sgv_.z, s3 = sgv_.w;
    __nv_bfloat162 r01, r23;
    r01.x = __float2bfloat16(a.x * rn * s0); r01.y = __float2bfloat16(a.y * rn * s1);
    r23.x = __float2bfloat16(a.z * rn * s2); r23.y = __float2bfloat16(a.w * rn * s3);
    if (valid && pg == 0) {
        uint2 w;
        w.x = *reinterpret_cast<uint32_t*>(&r01); w.y = *reinterpret_cast<uint32_t*>(&r23);
        *reinterpret_cast<uint2*>(out + (size_t)R * 64 + 4 * c) = w;
    }
    if constexpr (SEM) {
        if (tid == 0 && sold_ == (unsigned)(8 * 16 / RPB) - 1) { g_cnt[0][gid] = 0u; g_cnt[1][gid] = 0u; }
    }
}

template <int PG, int CH, bool BF = false>
__global__ void __launch_bounds__(PG * 16) combine3_kernel(const float* __restrict__ ws_o, const float2* __restrict__ ws_ml,
                                                       const __nv_bfloat16* __restrict__ qkv, const float* v_scale,
                                                       __nv_bfloat16* __restrict__ out, int nrows, int NSP, int hq, int hkv) {
    constexpr int RPB = 1;
    __shared__ float4 red[RPB][PG][16];
    __shared__ float2 sml[RPB][PG];
    const int tid = threadIdx.x;
    const int c = tid & 15, pg = (tid >> 4) % PG, rl = tid / (16 * PG);
    const int R = blockIdx.x * RPB + rl;
    const bool valid = R < nrows;
    const int Rv = valid ? R : 0;
    const uint2 graw = ldv_u2nc(
        qkv + (size_t)(Rv / hq) * (2 * hq + 2 * hkv) * 64 + (hq + 2 * hkv) * 64 + (Rv % hq) * 64 + 4 * c);
    const float vsc = ldv_f1nc(v_scale);
    float sg0_, sg1_, sg2_, sg3_;
    {
        const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&graw.x);
        const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&graw.y);
        sg0_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g01.x)));
        sg1_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g01.y)));
        sg2_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g23.x)));
        sg3_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g23.y)));
    }
    __shared__ float4 sgs_[RPB][16];
    if (pg == 0) sgs_[rl][c] = make_float4(sg0_, sg1_, sg2_, sg3_);
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    const float2* ml = BF ? ws_ml + (size_t)(Rv >> 3) * NSP * 8 + (Rv & 7) : ws_ml + (size_t)Rv * NSP;
    constexpr int MLS = BF ? 8 : 1;
    const float* op = ws_o + (size_t)Rv * NSP * 64 + 4 * c;
    float m = -INFINITY, l = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int base = pg; base < NSP; base += PG * CH) {
        float2 v[CH];
        float4 x[CH];
        uint2 xb[CH];
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            const int i = base + j * PG;
            if (i < NSP) {
                v[j] = ldv_f2(ml + (size_t)i * MLS);
                if constexpr (BF && PG > 1) xb[j] = ldv_u2(reinterpret_cast<const __nv_bfloat16*>(ws_o) + ((size_t)Rv * NSP + i) * 64 + 4 * c);
                else if constexpr (BF) {
                    const uint2 u = ldv_u2(reinterpret_cast<const __nv_bfloat16*>(ws_o) + ((size_t)Rv * NSP + i) * 64 + 4 * c);
                    const float2 lo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 hi2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    x[j] = make_float4(lo2.x, lo2.y, hi2.x, hi2.y);
                }
                else x[j] = ldv_f4(op + (size_t)i * 64);
            } else {
                v[j] = make_float2(-INFINITY, 0.f);
                if constexpr (BF && PG > 1) xb[j] = make_uint2(0u, 0u);
                else x[j] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        if constexpr (BF && PG > 1) {
#pragma unroll
            for (int j = 0; j < CH; ++j) {
                const float2 lo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb[j].x));
                const float2 hi2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb[j].y));
                x[j] = make_float4(lo2.x, lo2.y, hi2.x, hi2.y);
            }
        }
        float mc = m;
#pragma unroll
        for (int j = 0; j < CH; ++j) mc = fmaxf(mc, fmaf(0.f, x[j].x, v[j].x));   // the max waits for the O loads: all loads issue first
        const float sc = (m == -INFINITY) ? 0.f : ex2(m - mc);
        l *= sc; acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            if (v[j].x != -INFINITY) {
                const float w = ex2(v[j].x - mc);
                l += w * v[j].y;
                acc.x += w * x[j].x; acc.y += w * x[j].y; acc.z += w * x[j].z; acc.w += w * x[j].w;
            }
        }
        m = mc;
    }
    static_assert(PG == 32 && RPB == 1, "combine3 layout");
    __shared__ float4 red2[16][16];
    __shared__ float2 sml2[16];
    {
        const float mo = __shfl_xor_sync(0xffffffff, m, 16);
        const float mp = fmaxf(m, mo);
        const float f = (m == -INFINITY) ? 0.f : ex2(m - mp);
        l *= f; acc.x *= f; acc.y *= f; acc.z *= f; acc.w *= f;
        l += __shfl_xor_sync(0xffffffff, l, 16);
        acc.x += __shfl_xor_sync(0xffffffff, acc.x, 16); acc.y += __shfl_xor_sync(0xffffffff, acc.y, 16);
        acc.z += __shfl_xor_sync(0xffffffff, acc.z, 16); acc.w += __shfl_xor_sync(0xffffffff, acc.w, 16);
        if ((tid & 31) < 16) { red2[tid >> 5][c] = acc; if (c == 0) sml2[tid >> 5] = make_float2(mp, l); }
    }
    __syncthreads();
    if (tid >= 32) return;
    const int half = tid >> 4;
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < 16; ++k) M = fmaxf(M, sml2[k].x);
    float L = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float2 q = sml2[half * 8 + k];
        if (q.x != -INFINITY) {
            const float f = ex2(q.x - M);
            const float4 r = red2[half * 8 + k][c];
            L += f * q.y;
            a.x += f * r.x; a.y += f * r.y; a.z += f * r.z; a.w += f * r.w;
        }
    }
    L += __shfl_xor_sync(0xffffffff, L, 16);
    a.x += __shfl_xor_sync(0xffffffff, a.x, 16); a.y += __shfl_xor_sync(0xffffffff, a.y, 16);
    a.z += __shfl_xor_sync(0xffffffff, a.z, 16); a.w += __shfl_xor_sync(0xffffffff, a.w, 16);
    const float inv = BF ? __fdividef(vsc, L) : vsc / L;
    a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
    for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float4 sgv_ = sgs_[rl][c];
    const float s0 = sgv_.x, s1 = sgv_.y, s2 = sgv_.z, s3 = sgv_.w;
    __nv_bfloat162 r01, r23;
    r01.x = __float2bfloat16(a.x * rn * s0); r01.y = __float2bfloat16(a.y * rn * s1);
    r23.x = __float2bfloat16(a.z * rn * s2); r23.y = __float2bfloat16(a.w * rn * s3);
    if (valid && pg == 0) {
        uint2 w;
        w.x = *reinterpret_cast<uint32_t*>(&r01); w.y = *reinterpret_cast<uint32_t*>(&r23);
        *reinterpret_cast<uint2*>(out + (size_t)R * 64 + 4 * c) = w;
    }
}

template <typename K, typename... A>
void launch_cluster(K kern, dim3 grid, int csize, size_t smem, cudaStream_t stream, A... args) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (csize == 1) {   // plain launch: no cluster scheduling constraints
        kern<<<grid, 256, smem, stream>>>(args...);
        return;
    }
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = csize; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, args...);
}
constexpr size_t SMEM_T = SMEM_RECV + 31 * 68 * 4;
constexpr size_t SMEM_WG = 1024 + (size_t)4 * 8192 * 2 + 8192 + 8192 + 8 * 32 * 2 * 4;
constexpr int H_STAGES = 4, H_MINB = 5;
constexpr int HS_STAGES = 2;
constexpr size_t SMEM_HC2S = 1024 + 2 * (((size_t)HS_STAGES * 9216 + 13312 + 8 * 128 + 1024 + 1023) / 1024 * 1024) + 64 * 68 * 4;
constexpr size_t SMEM_HC2 = 1024 + 2 * (((size_t)H_STAGES * 9216 + 13312 + 8 * 128 + 1024 + 1023) / 1024 * 1024) + 64 * 68 * 4;
constexpr int V_STAGES = 4;
constexpr int H2_STAGES = 2, H2_MINB = 4;
constexpr size_t SMEM_H2 = 1024 + (size_t)H2_STAGES * 16384 + 8192 + 4096 + 8 * 64 * 2;
constexpr int D_STAGES = 2, D_MINB = 5;
constexpr size_t SMEM_DC2 = 1024 + 2 * (((smem_d_bytes<D_STAGES>() - 1024) + 1023) / 1024 * 1024) + 31 * 68 * 4;
constexpr size_t SMEM_H = 1024 + (size_t)H_STAGES * 8192 + 4096 + 512 + 4096 + 8 * 64 * 2 + 4 * 64 * 4;

int64_t max_clusters(int64_t L, int64_t C) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(C * 64, 1, 1);
    cfg.blockDim = dim3(256);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int n = -1;
    if (L == 1) {
        auto kern = attn_kernel<1, 4, 32, 3>;
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_T);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cfg.dynamicSmemBytes = SMEM_T;
        cudaOccupancyMaxActiveClusters(&n, kern, &cfg);
    } else {
        auto kern = attn_wg<8, 4>;
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_WG);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cfg.dynamicSmemBytes = SMEM_WG;
        cudaOccupancyMaxActiveClusters(&n, kern, &cfg);
    }
    return n;
}

void run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
         torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
         torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor ws_o, torch::Tensor ws_ml, torch::Tensor out,
         int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page_size, int64_t window, int64_t nsplit,
         int64_t csize, double score_scale, bool rope, bool vh, bool dk, bool vv) {
    Params p;
    p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
    p.positions = positions.data_ptr<int64_t>();
    p.cache_loc = cache_loc.data_ptr<int64_t>();
    p.seq_lens = seq_lens.data_ptr<int>();
    p.page_table = page_table.data_ptr<int>();
    p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
    p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
    p.k_scale = k_scale.data_ptr<float>();
    p.v_scale = v_scale.data_ptr<float>();
    p.inv_freq = rope ? inv_freq.data_ptr<float>() : nullptr;
    p.ws_o = ws_o.data_ptr<float>();
    p.ws_ml = reinterpret_cast<float2*>(ws_ml.data_ptr<float>());
    p.pt_stride = page_table.size(1);
    p.page_size = page_size;
    p.window = window;
    p.hq = hq; p.hkv = hkv;
    p.nsplit = nsplit;
    p.score_scale = (float)score_scale;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid(nsplit, hkv / 2, B);
    const bool sem_on = vv && L == 8 && window == 0 && csize == 1 && nsplit < 128 && page_size == 1 && hq == 16 && hkv == 2 && B >= 16 && B * (hkv / 2) <= 4096;
    bool bfp = vv;   // the partials are bf16 (attn_v, attn_h)
    if (L == 1 && dk && csize > 1) {   // one cluster spans the splits: 2 warpgroups per CTA, DSMEM merge, direct output
        const bool hs_ = (csize == 16 && nsplit == 16);
        auto kern = hs_ ? attn_dc2<D_STAGES, 2, true> : attn_dc2<D_STAGES, 2>;
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_DC2);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = hs_ ? dim3(grid.x, 2 * grid.y, grid.z) : grid;
        cfg.blockDim = dim3(256);
        cfg.dynamicSmemBytes = SMEM_DC2;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = csize; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kern, p, (int)csize, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    }
    else if (L == 1 && dk) {
        TORCH_CHECK(csize == 1, "attn_d: no clusters");
        bfp = true;
        if (B * (hkv / 2) == 1 && window == 0) {
            auto kq = attn_d<3, 2>;
            constexpr size_t SQ = smem_d_bytes<3>();
            cudaFuncSetAttribute(kq, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SQ);
            kq<<<grid, 128, SQ, stream>>>(p);
        } else {
        auto kern = attn_d<D_STAGES, D_MINB>;
        constexpr size_t SMEM_D = smem_d_bytes<D_STAGES>();
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_D);
        if (window == 0 && B * (hkv / 2) >= 2 && page_size == 1) {
            auto ks = attn_d<D_STAGES, D_MINB, true>;
            cudaFuncSetAttribute(ks, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_D);
            ks<<<grid, 128, SMEM_D, stream>>>(p);
        } else
        kern<<<grid, 128, SMEM_D, stream>>>(p);
        }
    }
    else if (L == 1) launch_cluster(attn_kernel<1, 4, 32, 3>, grid, (int)csize, SMEM_T, stream, p, (int)csize,
                               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    else if (L == 8) {
        TORCH_CHECK(csize == 1 || vh, "verify: no clusters");
        if (vv) {   // full verify, page 1, no rope: warp-specialized pair kernel
            TORCH_CHECK(csize == 1 && page_size == 1 && (window == 0) == !rope && hq == 8 * hkv, "attn_v config");
            if (window && (int64_t)grid.x * grid.y * grid.z <= NUM_SMS_C) {   // one CTA per SM: pipelined consumer
                auto kp = attn_v<VP_STAGES, 1, true, false, true>;
                constexpr size_t SMEM_VP = smem_v_bytes<VP_STAGES>() + 1024 + 9216;
                cudaFuncSetAttribute(kp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_VP);
                kp<<<grid, 320, SMEM_VP, stream>>>(p);
            } else {
            auto kern = window ? (B >= 4 ? attn_v<V_STAGES, V_STAGES, true> : attn_v<V_STAGES, 1, true>)
                               : sem_on ? attn_v<V_STAGES, V_STAGES, false, true> : (B >= 4 ? attn_v<V_STAGES, V_STAGES, false> : attn_v<V_STAGES, 1, false>);   // unrolled loop for long splits
            const size_t SMEM_V = smem_v_bytes<V_STAGES>() + (window ? 64 + 1024 + (VNT - 1) * 9216 : (B >= 4 ? 1024 + 9216 + 12816 : 64 + 1024 + (VNT - 1) * 9216));   // XP: V^T ring; TWO: sorted list
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_V);
            kern<<<grid, 320, SMEM_V, stream>>>(p);
            }
        } else
        if (vh && csize > 1) {   // sliding verify, few groups: one 16-CTA cluster per (request, kv head)
            constexpr int NTS_ = 2;
            const bool ts_ = (page_size == 1 && B == 1);
            auto kern = ts_ ? attn_hc2<8, HS_STAGES, 2, true, true, NTS_> : (page_size == 1 ? attn_hc2<8, H_STAGES, 2, true, true> : attn_hc2<8, H_STAGES, 2, false, true>);
            const size_t smh_ = ts_ ? SMEM_HC2S : SMEM_HC2;
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smh_);
            cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            cudaLaunchConfig_t cfg = {};
            cfg.gridDim = dim3(nsplit, ts_ ? NTS_ * hkv : hkv, B);
            cfg.blockDim = dim3(256);
            cfg.dynamicSmemBytes = smh_;
            cfg.stream = stream;
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeClusterDimension;
            attr[0].val.clusterDim.x = csize; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            cudaLaunchKernelEx(&cfg, kern, p, (int)csize, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
        } else if (vh && window == 0 && B >= 2 && B <= 24) {   // mid batch full verify: 128-key tiles
            auto kern = attn_h2<8, H2_STAGES, H2_MINB>;
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_H2);
            kern<<<dim3(nsplit, hkv, B), 128, SMEM_H2, stream>>>(p);
        } else if (vh) {
            bfp = true;
            auto kern = window ? (page_size == 1 ? attn_h<8, H_STAGES, H_MINB, true, true> : attn_h<8, H_STAGES, H_MINB, false, true>)
                               : (page_size == 1 ? attn_h<8, H_STAGES, H_MINB, true, false> : attn_h<8, H_STAGES, H_MINB, false, false>);
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_H);
            kern<<<dim3(nsplit, hkv, B), 128, SMEM_H, stream>>>(p);
        } else {
            auto kern = attn_wg<8, 4>;
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_WG);
            kern<<<grid, 256, SMEM_WG, stream>>>(p);
        }
    }
    else TORCH_CHECK(false, "unsupported q_len");
    if (nsplit == csize && csize > 1) return;
    const int nsp = nsplit / csize;
    int nrows = B * L * hq;
    int pg = 1;
    while (pg < 16 && pg * 8 < nsp) pg *= 2;
    const bool big = nsp >= 128;
    if (big) pg = 32;
    const int cnt_ = (L == 8 && window != 0) ? 256 : (pg <= 4 ? 64 : ( (pg == 8 ? 128 : 256)));   // threads per combine2 block (non-semaphore path)
    const int rpb = big ? 1 : ((sem_on && pg == 2) ? 16 : (sem_on ? 16 / pg : cnt_ / (16 * pg)));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((nrows + rpb - 1) / rpb);
    cfg.blockDim = dim3(big ? 16 * pg : (sem_on ? 256 : cnt_));
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const float* wo = p.ws_o;
    const float2* wml = p.ws_ml;
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const int nr = nrows, ns2 = nsp, h1 = hq, h2 = hkv;
    const int spr_ = (L == 8 && window != 0) ? ((int64_t)nsplit * (hkv / 2) * B <= NUM_SMS_C ? 120000 : 100000) : (sem_on ? 0 : (L == 1 ? 0 : 0));
    if (sem_on) {
        switch (pg) {
            case 1: { auto k_ = combine2_kernel<1, 8, true, true>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
            case 2: { auto k_ = combine2_kernel<1, 16, true, true>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
            case 4: { auto k_ = combine2_kernel<4, 8, true, true>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
            case 8: { auto k_ = combine2_kernel<8, 8, true, true>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
            default: { auto k_ = combine2_kernel<16, 8, true, true>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); }
        }
        return;
    }
    if (big) {
        const int ch = (nsp + pg - 1) / pg;
        cudaFuncSetAttribute(combine3_kernel<32, 8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 120000);
        cudaFuncSetAttribute(combine3_kernel<32, 8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 120000);
        cfg.dynamicSmemBytes = (ch <= 8) ? 120000 : 0;
        if (ch <= 8) cudaLaunchKernelEx(&cfg, bfp ? combine3_kernel<32, 8, true> : combine3_kernel<32, 8, false>, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2);
        else cudaLaunchKernelEx(&cfg, bfp ? combine3_kernel<32, 12, true> : combine3_kernel<32, 12, false>, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2);
    } else
    switch (pg) {
        case 1: { auto k_ = bfp ? (cnt_ == 256 ? combine2_kernel<1, 8, true, false, 256> : combine2_kernel<1, 8, true, false, 64>) : (cnt_ == 256 ? combine2_kernel<1, 8, false, false, 256> : combine2_kernel<1, 8, false, false, 64>); if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
        case 2: { auto k_ = bfp ? (cnt_ == 256 ? combine2_kernel<2, 8, true, false, 256> : combine2_kernel<2, 8, true, false, 64>) : (cnt_ == 256 ? combine2_kernel<2, 8, false, false, 256> : combine2_kernel<2, 8, false, false, 64>); if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
        case 4: { auto k_ = bfp ? (cnt_ == 256 ? combine2_kernel<4, 8, true, false, 256> : combine2_kernel<4, 8, true, false, 64>) : (cnt_ == 256 ? combine2_kernel<4, 8, false, false, 256> : combine2_kernel<4, 8, false, false, 64>); if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
        case 8: { auto k_ = bfp ? (cnt_ == 256 ? combine2_kernel<8, 8, true, false, 256> : combine2_kernel<8, 8, true, false, 128>) : (cnt_ == 256 ? combine2_kernel<8, 8, false, false, 256> : combine2_kernel<8, 8, false, false, 128>); if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
        default:
            if (nsp > 128) { auto k_ = bfp ? combine2_kernel<16, 12, true> : combine2_kernel<16, 12, false>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); }
            else { auto k_ = bfp ? combine2_kernel<16, 8, true> : combine2_kernel<16, 8, false>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); }
    }
}
"""

CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
         torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
         torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor ws_o, torch::Tensor ws_ml, torch::Tensor out,
         int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page_size, int64_t window, int64_t nsplit,
         int64_t csize, double score_scale, bool rope, bool vh, bool dk, bool vv);
int64_t max_clusters(int64_t L, int64_t C);
"""

_mod = load_inline(
    name="muse_attn_vs9",
    cpp_sources=CPP_SRC,
    cuda_sources=CUDA_SRC,
    functions=["run", "max_clusters"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
    verbose=False,
)

LOG2E = 1.4426950408889634
_D_MINB = 5


def _use_d(q_len, window):
    return q_len == 1


def _nsplit_d(batch, hkv, cap, window):
    """splits per (request, kv-head pair) for attn_d: one wave of _D_MINB CTAs/SM; short (sliding) ranges a bit
    fewer so each split keeps 2+ tiles at large batch; a single long request at most 2 CTAs/SM (combine size)."""
    keys = min(window, cap) if window else cap   # window: window - 1 cached keys + the new token
    tiles = max(1, -(-keys // 64))
    wave = max(1, _D_MINB * NUM_SMS // (batch * (hkv // 2)))
    if window:
        return max(1, min(tiles, wave * 4 // 5))
    if batch * (hkv // 2) == 1:
        return min(tiles, 256)
    return max(1, min(tiles, wave, 2 * NUM_SMS))
NUM_SMS = 132
# The problem's RoPE frequencies (theta 5e5, head dim 64), built once at import from constants -- nothing from
# any call's data; other configs compute theirs per call.
_ROPE_THETA, _ROPE_D = 500000.0, 64
_INV_FREQ_CONST = ((1.0 / (_ROPE_THETA ** (torch.arange(0, _ROPE_D, 2, device="cuda").float() / _ROPE_D))).contiguous()
                   if torch.cuda.is_available() else None)


def _inv_freq(theta, d, device):
    if _INV_FREQ_CONST is not None and theta == _ROPE_THETA and d == _ROPE_D and device == _INV_FREQ_CONST.device:
        return _INV_FREQ_CONST
    return (1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))).contiguous()


# how many clusters of each size (1..16) fit on the GPU at once, per kernel (a property of the hardware)
_MAXC = {L: [0] + [int(_mod.max_clusters(L, c)) for c in range(1, 17)] for L in (1, 8)}


def _use_v(batch, q_len, window, rope, page, hq, hkv):
    if q_len != 8 or page != 1 or hq != 8 * hkv or hkv % 2:
        return False
    if window:   # sliding: window + RoPE in the same kernel; a single request keeps the cluster path
        return bool(rope) and batch * hkv >= 32   # (measured) B 16 / 32 tp8; smaller batches keep attn_h
    return not rope and batch >= 1


def _nsplit(batch, q_len, hkv, cap, window, rope=False, page=1, hq=16):
    """(nsplit, cluster size).  A cluster merges its splits through DSMEM: spanning every split it writes
    the final output (no combine kernel); clusters of 8 cut the combine's partials 8x."""
    keys = min(window + q_len, cap) if window else cap
    tk = 128 if q_len == 1 else 64
    ctas = batch * (hkv // 2)
    ns = max(1, 2 * NUM_SMS // ctas)
    ns = min(ns, max(1, -(-keys // tk)))
    maxc = _MAXC[q_len]
    if q_len != 1:   # verify kernel: one CTA per (split, kv head, request), up to 5 CTAs/SM
        tiles = max(1, -(-keys // tk))
        if window and _use_v(batch, q_len, window, rope, page, hq, hkv):
            # last split: one tile (newest cached keys + new tokens); the rest in balanced whole tiles
            k = max(1, 2 * NUM_SMS // (batch * (hkv // 2)) - 1)
            trest = max(1, -(-(keys - 64) // 64))
            per = -(-trest // k)
            if batch * hkv == 32:   # (measured) 1 CTA per SM: 7 x 5 tiles + the last split
                per = 5
            ns = -(-trest // per) + 1
        elif window:   # short ranges: fewer, longer splits (prologue and merge dominate)
            ns = min((tiles + 1) // 2, 3 * NUM_SMS // (batch * hkv))
            if 16 < batch * hkv <= 32:   # (measured) 7 longer splits beat 12 here: fewer partials, less SM sharing
                ns = min(ns, 7)
        elif _use_v(batch, q_len, window, rope, page, hq, hkv):   # attn_v: 2 CTAs/SM per kv-head pair
            ns = min(tiles, 2 * NUM_SMS // (batch * (hkv // 2)), 256)
        elif 2 <= batch <= 24:   # attn_h2: 128-key tiles, 4 CTAs/SM
            ns = min(-(-keys // 128), 4 * NUM_SMS // (batch * hkv))
        else:
            ns = min(tiles, 5 * NUM_SMS // (batch * hkv), 256)
        return max(1, ns), 1
    if window and q_len == 1 and ctas <= 16:
        # one cluster spans the splits: fewest tiles on the slowest split, then the fewest CTAs to merge
        ncached = keys - q_len - 1   # the kernel covers seq - window + 1 .. seq - 1 from the cache
        best = None
        for c in range(min(ns, 16), 1, -1):
            if ctas <= maxc[c]:
                chunk = -(-ncached // c)
                last = max(ncached - (c - 1) * chunk, 0) + q_len
                t = max(-(-chunk // tk), -(-last // tk))
                if best is None or t <= best[0]:
                    best = (t, c)
        if best:
            return best[1], best[1]
    if ns > 16 and not window:
        n8 = min(ns // 8, maxc[8] // ctas)
        if n8 >= 2:
            return n8 * 8, 8
    return ns, 1


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    window = cfg["window"]
    rope = bool(cfg["rope_theta"])
    inv_freq = _inv_freq(cfg["rope_theta"], d, device) if rope else data["k_scale"]
    cap = data["page_table"].shape[1] * page
    ns, cs = _nsplit(batch, length, hkv, cap, window, rope, page, hq)
    if length == 8 and window and batch * hkv <= 2 and hq // hkv == 8:   # one 16-CTA cluster per kv head
        ns, cs = 16, 16
    dk = _use_d(length, window)
    if dk:   # wgmma decode kernel: one warpgroup per (split, kv-head pair, request), _D_MINB CTAs/SM
        ns, cs = _nsplit_d(batch, hkv, cap, window), 1
        if window and batch * (hkv // 2) == 1:   # a single (request, kv pair): one 16-CTA cluster, 32 warpgroup splits
            ns, cs = 16, 16
    nsp = max(1, ns // cs)
    rows = batch * length * hq
    ws_o = torch.empty((rows, nsp, 64), dtype=torch.float32, device=device)
    ws_ml = torch.empty((rows, nsp, 2), dtype=torch.float32, device=device)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    _mod.run(qkv, data["positions"], data["cache_loc"], data["seq_lens"], data["page_table"],
             data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], inv_freq, ws_o, ws_ml, out,
             batch, length, hq, hkv, page, window, ns, cs, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, rope, length != 1, dk, _use_v(batch, length, window, rope, page, hq, hkv))
    return out
