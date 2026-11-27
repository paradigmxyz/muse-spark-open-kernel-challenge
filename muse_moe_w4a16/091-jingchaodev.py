# okc: problem=muse_moe_w4a16
"""Opus W1: decode_layer opus/dl/dl_v32_cand.py's MoE as the standalone routed-experts kernel.

Built by opus/w1/build_moe_board.py from opus/dl/dl_v32_cand.py (sha256 f202a86b1e750374). The sections below are that file's
own MoE code, copied verbatim: the v1 module (route, W13 + SwiGLU, W2 + (1 + w) + sums of squares,
finalize), opus_moe_cold (T 1-32 plan) and opus_moe_big2 (sb2, T 64-256 plan). Weights stay NVFP4:
prepare() only relays out the 32 local experts losslessly. Activations stay BF16.
"""
import math
import sys
import time
import hashlib

import torch

TOP_K = 8


# ---------------------------------------------------------------------------------------------
# opus_dl_v6 = dl v3 + PDL weight preload on the T=1 chain. opus_moe_v3: NVFP4 MoE for every token count (moe check a9ab4c8cdcab4e2d: 1.747x). Route,
# W13 + SwiGLU, W2 + (1 + w) + per-tile sums of squares, finalize; experts with >= 9 tokens at
# >= 64 tokens use the shared-activation hot kernels. Weights are relaid out losslessly in
# prepare(). For 1-32 tokens on the unfused path the route kernel runs on the router's stream.
# ---------------------------------------------------------------------------------------------
import hashlib
import time

_MOE_CPP = r"""
#include <torch/extension.h>
#include <cstdint>
int64_t okc_moe_forward(int64_t cfg, int64_t T, int64_t ids, int64_t tw, int64_t x,
                        int64_t w13, int64_t s13, int64_t g13, int64_t w2, int64_t s2, int64_t g2,
                        int64_t nw, int64_t meta, int64_t pair_tok, int64_t pair_of, int64_t inter,
                        int64_t zbuf, int64_t partial, int64_t out, int64_t grid13, int64_t grid2,
                        int64_t stream, int64_t nstages, int64_t gridh13, int64_t gridh2, int64_t hot_min,
                        int64_t first);
int64_t okc_moe_attr(int64_t cfg, int64_t which, int64_t what);
"""

_MOE_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace okcmoe {

constexpr int D = 4096;      // hidden width: W13's K, W2's N
constexpr int F = 4096;      // expert width: W13's N / 2, W2's K
constexpr int NE = 32;       // local experts (ep8 rank 0)
constexpr int TOPK = 8;
constexpr int KBW = 16;      // 64-wide K blocks per warp (4 warps split K = 4096)
constexpr int TILES = 256;   // per expert: W13 tiles of 16 gate + 16 up rows, W2 tiles of 16 rows
constexpr int WARPS = 4;
constexpr int META_INTS = 8 + 7 * NE;
// meta: [0] active experts, [1] cold units, [2] local pairs, [3] hot ranks, [4] hot units; then per
// rank r (most tokens first): expert, cold chunks, first cold unit, first pair row, pair count,
// hot chunks, first hot unit. Ranks [0, [3]) are hot, the rest cold.
constexpr int MT_E = 8, MT_NC = 8 + NE, MT_BASE = 8 + 2 * NE, MT_OFF = 8 + 3 * NE, MT_CNT = 8 + 4 * NE;
constexpr int MT_HNC = 8 + 5 * NE, MT_HBASE = 8 + 6 * NE;
constexpr int HNT = 32;          // tokens per hot chunk
constexpr int HROWB = TILES / 4; // hot row blocks per expert (4 tiles, one per warp)
constexpr int HS = 4;            // activation stages in the hot kernel
constexpr int XLD = 72;          // shared activation row (64 + 8 pad bf16): conflict-free LDS.128

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// Weights and scales are read once: no L1 allocation, 256 B L2 prefetch.
__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_stream_u32(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_stream_u16(const uint8_t* p) {
    unsigned short v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return static_cast<uint32_t>(v);
}
// Activations written before this grid started (x): read-only path.
__device__ __forceinline__ uint4 ld_act_nc(const __nv_bfloat16* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// Activations written by the previous grid under PDL (inter): L2 only.
__device__ __forceinline__ uint4 ld_act_cg(const __nv_bfloat16* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// 8 E2M1 codes (repacked bit layout) -> 4 BF16x2 values times s. A code's magnitude bits at BF16
// bits 8..6 give value * 2^-126 (code 1 = 0.5 is a BF16 subnormal); s holds block_scale * 2^119,
// so each product is value * block_scale * 2^-7, exact in BF16.
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t s, uint32_t (&p)[4]) {
    p[0] = bmul2(q & 0x81C081C0u, s);
    p[1] = bmul2((q << 3) & 0x81C081C0u, s);
    p[2] = bmul2((q << 6) & 0x81C081C0u, s);
    p[3] = bmul2(((q >> 4) & 0x00C000C0u) | ((q >> 6) & 0x01000100u) | ((q << 2) & 0x80008000u), s);
}

// Two E4M3 block scales (low byte: row g, high byte: row g + 8) -> BF16x2 of scale * 2^119.
__device__ __forceinline__ void scales2(uint32_t two, uint32_t& sg, uint32_t& sg8) {
    uint32_t h2;
    asm("{\n\t.reg .b16 t16;\n\tcvt.u16.u32 t16, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t16;\n\t}"
        : "=r"(h2) : "r"(two));
    const float fg = __half2float(__ushort_as_half(static_cast<unsigned short>(h2 & 0xFFFFu))) * 0x1p119f;
    const float fg8 = __half2float(__ushort_as_half(static_cast<unsigned short>(h2 >> 16))) * 0x1p119f;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(sg) : "f"(fg));
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(sg8) : "f"(fg8));
}

__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}

// One CTA. Pair rows are grouped by expert in rank order; the order inside an expert does not
// change any value (every token is its own MMA column).
template <int NT, int HNTOK>
__global__ void __launch_bounds__(1024) route_kernel(const int* ids, int n_entries, int hot_min, int* meta,
                                                     int* pair_tok, int* pair_of) {
    __shared__ int s_cnt[NE], s_fill[NE], s_off[NE], s_rank[NE];
    pdl_wait();
    const int tid = threadIdx.x;
    if (tid < NE) { s_cnt[tid] = 0; s_fill[tid] = 0; s_off[tid] = 0; }
    __syncthreads();
    for (int i = tid; i < n_entries; i += blockDim.x) {
        const int e = __ldcg(ids + i);
        if (static_cast<unsigned>(e) < static_cast<unsigned>(NE)) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid < NE) {
        const int c = s_cnt[tid];
        int r = 0;
        for (int j = 0; j < NE; ++j) {
            const int cj = s_cnt[j];
            r += (cj > c) || (cj == c && j < tid);
        }
        s_rank[tid] = r;
    }
    __syncthreads();
    if (tid == 0) {
        int order[NE];
        for (int e = 0; e < NE; ++e) order[s_rank[e]] = e;
        int n_act = 0, units = 0, pairs = 0, n_hot = 0, hunits = 0;
        for (int r = 0; r < NE; ++r) {
            const int e = order[r], c = s_cnt[e];
            if (c == 0) break;
            const bool hot = hot_min > 0 && c >= hot_min;  // ranks are sorted, so hot is a prefix
            meta[MT_E + r] = e;
            meta[MT_OFF + r] = pairs;
            meta[MT_CNT + r] = c;
            meta[MT_BASE + r] = units;
            meta[MT_HBASE + r] = hunits;
            if (hot) {
                const int hnc = (c + HNTOK - 1) / HNTOK;
                meta[MT_NC + r] = 0;
                meta[MT_HNC + r] = hnc;
                hunits += HROWB * hnc;
                ++n_hot;
            } else {
                const int nc = (c + NT - 1) / NT;
                meta[MT_NC + r] = nc;
                meta[MT_HNC + r] = 0;
                units += TILES * nc;
            }
            s_off[e] = pairs;
            pairs += c;
            ++n_act;
        }
        meta[0] = n_act;
        meta[1] = units;
        meta[2] = pairs;
        meta[3] = n_hot;
        meta[4] = hunits;
    }
    __syncthreads();
    for (int i = tid; i < n_entries; i += blockDim.x) {
        const int e = __ldcg(ids + i);
        int p = -1;
        if (static_cast<unsigned>(e) < static_cast<unsigned>(NE)) {
            p = s_off[e] + atomicAdd(&s_fill[e], 1);
            pair_tok[p] = i / TOPK;
        }
        pair_of[i] = p;
    }
    pdl_trigger();
}

// Persistent grid over work units (rank, tile, chunk), chunk innermost so the chunks of a hot
// expert read the same weight tile at the same time (L2 hits). W13: weights [e][tile][warp][blk]
// [gate|up][lane] uint4, scales [e][tile][warp][blk][lane][4 B]. W2: no gate/up split, 2 B scales.
// WM: 0 wait at start (after route), 1 wait before the first activation load (after W13),
// 2 no early wait (after a hot kernel that released only after its own wait), wait at the end.
template <bool W13, int NTILES, int U, int WM>
__global__ void __launch_bounds__(128) gemm_kernel(
    const uint4* __restrict__ wq, const uint8_t* __restrict__ wsf, const float* __restrict__ gs,
    const __nv_bfloat16* act, const int* meta, const int* pair_tok,
    const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* out, float* partial) {
    constexpr int HALVES = W13 ? 2 : 1;
    constexpr int NT = 8 * NTILES;
    constexpr int SB = 2 * HALVES;
    constexpr long long WE = (long long)TILES * WARPS * KBW * HALVES * 32;
    constexpr long long SE = (long long)TILES * WARPS * KBW * 32 * SB;
    constexpr int ACT_LD = W13 ? D : F;
    constexpr int OUT_LD = W13 ? F : D;
    static_assert(KBW % U == 0, "U must divide KBW");

    __shared__ int s_meta[META_INTS];
    __shared__ float s_red[WARPS][HALVES * NTILES * 4][32];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;

    if constexpr (WM == 0) pdl_wait();  // meta and pair_tok come from route_kernel
    for (int i = threadIdx.x; i < META_INTS; i += 128) s_meta[i] = __ldcg(meta + i);
    __syncthreads();
    const int n_act = s_meta[0], n_units = s_meta[1];
    bool waited = WM == 0;
    if (static_cast<int>(blockIdx.x) >= n_units) pdl_trigger();

    for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
        if (u + static_cast<int>(gridDim.x) >= n_units) pdl_trigger();  // last unit of this CTA
        int r = s_meta[3];  // first cold rank
        while (r + 1 < n_act && s_meta[MT_BASE + r + 1] <= u) ++r;
        const int e = s_meta[MT_E + r], nc = s_meta[MT_NC + r];
        const int o = u - s_meta[MT_BASE + r];
        const int tile = o / nc, chunk = o - tile * nc;
        const int row0 = s_meta[MT_OFF + r] + chunk * NT;
        const int n_c = min(NT, s_meta[MT_CNT + r] - chunk * NT);

        const uint4* wp = wq + (long long)e * WE + (long long)(tile * WARPS + warp) * (KBW * HALVES * 32) + lane;
        const uint8_t* sp = wsf + (long long)e * SE + ((long long)(tile * WARPS + warp) * (KBW * 32) + lane) * SB;

        uint4 wb[U][HALVES];
        uint32_t sb[U];
        uint4 xb[U][NTILES][2];
#pragma unroll
        for (int s = 0; s < U; ++s) {
#pragma unroll
            for (int h = 0; h < HALVES; ++h) wb[s][h] = ld_stream(wp + (s * HALVES + h) * 32);
            sb[s] = W13 ? ld_stream_u32(sp + s * 32 * SB) : ld_stream_u16(sp + s * 32 * SB);
        }
        if (WM == 1 && !waited) { pdl_wait(); waited = true; }  // W2: inter comes from the W13 grid

        const __nv_bfloat16* ap[NTILES];
        bool av[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int j = 8 * nt + g;
            av[nt] = j < n_c;
            int row = 0;
            if (av[nt]) row = W13 ? __ldcg(pair_tok + row0 + j) : (row0 + j);
            ap[nt] = act + (long long)row * ACT_LD + warp * (KBW * 64) + 16 * t;
        }
#pragma unroll
        for (int s = 0; s < U; ++s) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                if (av[nt]) {
                    xb[s][nt][0] = W13 ? ld_act_nc(ap[nt] + s * 64) : ld_act_cg(ap[nt] + s * 64);
                    xb[s][nt][1] = W13 ? ld_act_nc(ap[nt] + s * 64 + 8) : ld_act_cg(ap[nt] + s * 64 + 8);
                } else {
                    xb[s][nt][0] = make_uint4(0u, 0u, 0u, 0u);
                    xb[s][nt][1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        float acc[HALVES][NTILES][4];
#pragma unroll
        for (int h = 0; h < HALVES; ++h)
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[h][nt][i] = 0.f;

#pragma unroll 1
        for (int b0 = 0; b0 < KBW; b0 += U) {
#pragma unroll
            for (int s = 0; s < U; ++s) {
                const int nb = b0 + s + U;  // block loaded into this slot after it is used
#pragma unroll
                for (int h = 0; h < HALVES; ++h) {
                    uint32_t sg, sg8;
                    scales2(sb[s] >> (16 * h), sg, sg8);
                    uint32_t pg0[4], pg1[4], ph0[4], ph1[4];
                    dequant8(wb[s][h].x, sg, pg0);   // row g,     k 0..7 of the lane's 16
                    dequant8(wb[s][h].y, sg, pg1);   // row g,     k 8..15
                    dequant8(wb[s][h].z, sg8, ph0);  // row g + 8, k 0..7
                    dequant8(wb[s][h].w, sg8, ph1);  // row g + 8, k 8..15
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if (nt > 0 && 8 * nt >= n_c) continue;  // empty token tile (CTA-uniform)
                        mma16816(acc[h][nt], pg0[0], ph0[0], pg0[1], ph0[1], xb[s][nt][0].x, xb[s][nt][0].y);
                        mma16816(acc[h][nt], pg0[2], ph0[2], pg0[3], ph0[3], xb[s][nt][0].z, xb[s][nt][0].w);
                        mma16816(acc[h][nt], pg1[0], ph1[0], pg1[1], ph1[1], xb[s][nt][1].x, xb[s][nt][1].y);
                        mma16816(acc[h][nt], pg1[2], ph1[2], pg1[3], ph1[3], xb[s][nt][1].z, xb[s][nt][1].w);
                    }
                }
                if (nb < KBW) {
#pragma unroll
                    for (int h = 0; h < HALVES; ++h) wb[s][h] = ld_stream(wp + (nb * HALVES + h) * 32);
                    sb[s] = W13 ? ld_stream_u32(sp + nb * 32 * SB) : ld_stream_u16(sp + nb * 32 * SB);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if (av[nt]) {
                            xb[s][nt][0] = W13 ? ld_act_nc(ap[nt] + nb * 64) : ld_act_cg(ap[nt] + nb * 64);
                            xb[s][nt][1] = W13 ? ld_act_nc(ap[nt] + nb * 64 + 8) : ld_act_cg(ap[nt] + nb * 64 + 8);
                        }
                    }
                }
            }
        }

        // Split-K reduction over the 4 warps, then the epilogue.
#pragma unroll
        for (int h = 0; h < HALVES; ++h)
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) s_red[warp][(h * NTILES + nt) * 4 + i][lane] = acc[h][nt][i];
        __syncthreads();
        const float gsc = gs[e] * 128.0f;  // global scale, and the 2^-7 left in the fragments
        for (int nt = warp; nt < NTILES; nt += WARPS) {
            float v[HALVES][4];
#pragma unroll
            for (int h = 0; h < HALVES; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int q = (h * NTILES + nt) * 4 + i;
                    v[h][i] = (s_red[0][q][lane] + s_red[1][q][lane]) + (s_red[2][q][lane] + s_red[3][q][lane]);
                }
            const int ja = 8 * nt + 2 * t, jb = ja + 1;  // C columns 2t, 2t + 1
            const int f0 = 16 * tile + g;                 // C rows g, g + 8
            if constexpr (W13) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j = (i & 1) ? jb : ja;
                    const int f = f0 + ((i & 2) ? 8 : 0);
                    if (j < n_c) {
                        const float gt = v[0][i] * gsc, up = v[HALVES - 1][i] * gsc;
                        const float sv = gt / (1.0f + expf(-gt));
                        out[(long long)(row0 + j) * OUT_LD + f] = __float2bfloat16_rn(sv * up);
                    }
                }
            } else {
                float z[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int f = f0 + ((i & 2) ? 8 : 0);
                    z[i] = v[0][i] * gsc * (1.0f + __bfloat162float(nw[f]));
                    const int j = (i & 1) ? jb : ja;
                    if (j < n_c) out[(long long)(row0 + j) * OUT_LD + f] = __float2bfloat16_rn(z[i]);
                }
                float sa = z[0] * z[0] + z[2] * z[2];
                float sbb = z[1] * z[1] + z[3] * z[3];
#pragma unroll
                for (int m = 4; m < 32; m <<= 1) {
                    sa += __shfl_xor_sync(0xffffffffu, sa, m);
                    sbb += __shfl_xor_sync(0xffffffffu, sbb, m);
                }
                if (g == 0) {
                    if (ja < n_c) partial[(long long)(row0 + ja) * TILES + tile] = sa;
                    if (jb < n_c) partial[(long long)(row0 + jb) * TILES + tile] = sbb;
                }
            }
        }
        __syncthreads();
    }
    if (!waited) pdl_wait();  // so this grid completes only after the previous one
}

// Hot experts (>= hot_min tokens): unit = (hot rank, block of 4 tiles, chunk of <= 32 tokens),
// chunk innermost. Each warp owns one tile over the full K, so the 4 warps share the chunk's
// activations, which cp.async stages through shared memory (HS stages, padded rows).
template <bool W13, int U, int WM>
__global__ void __launch_bounds__(128) hot_kernel(
    const uint4* __restrict__ wq, const uint8_t* __restrict__ wsf, const float* __restrict__ gs,
    const __nv_bfloat16* act, const int* meta, const int* pair_tok,
    const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* out, float* partial) {
    constexpr int HALVES = W13 ? 2 : 1;
    constexpr int SB = 2 * HALVES;
    constexpr int NTL = HNT / 8;
    constexpr long long WE = (long long)TILES * WARPS * KBW * HALVES * 32;
    constexpr long long SE = (long long)TILES * WARPS * KBW * 32 * SB;
    constexpr int ACT_LD = W13 ? D : F;
    constexpr int OUT_LD = W13 ? F : D;
    constexpr int KB = WARPS * KBW;
    constexpr int STAGE_BYTES = HNT * XLD * 2;
    static_assert(KB % U == 0, "U must divide 64");

    __shared__ int s_meta[META_INTS];
    __shared__ __align__(16) __nv_bfloat16 s_x[HS * HNT * XLD];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;

    if constexpr (WM == 0) pdl_wait();
    for (int i = tid; i < META_INTS; i += 128) s_meta[i] = __ldcg(meta + i);
    __syncthreads();
    const int n_hot = s_meta[3], n_units = s_meta[4];
    bool waited = WM == 0;
    if (static_cast<int>(blockIdx.x) >= n_units) {
        if (!waited) pdl_wait();  // dependents may rely on this grid having waited
        pdl_trigger();
        return;
    }
    const uint32_t sx = static_cast<uint32_t>(__cvta_generic_to_shared(s_x));

    for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
        int r = 0;
        while (r + 1 < n_hot && s_meta[MT_HBASE + r + 1] <= u) ++r;
        const int e = s_meta[MT_E + r], hnc = s_meta[MT_HNC + r];
        const int o = u - s_meta[MT_HBASE + r];
        const int rb = o / hnc, chunk = o - rb * hnc;
        const int row0 = s_meta[MT_OFF + r] + chunk * HNT;
        const int n_c = min(HNT, s_meta[MT_CNT + r] - chunk * HNT);
        const int tile = rb * WARPS + warp;

        const uint4* wp = wq + (long long)e * WE + (long long)tile * (KB * HALVES * 32) + lane;
        const uint8_t* sp = wsf + (long long)e * SE + ((long long)tile * (KB * 32) + lane) * SB;

        uint4 wb[U][HALVES];
        uint32_t sb[U];
#pragma unroll
        for (int s = 0; s < U; ++s) {
#pragma unroll
            for (int h = 0; h < HALVES; ++h) wb[s][h] = ld_stream(wp + (s * HALVES + h) * 32);
            sb[s] = W13 ? ld_stream_u32(sp + s * 32 * SB) : ld_stream_u16(sp + s * 32 * SB);
        }
        if (!waited) { pdl_wait(); waited = true; }
        if (u + static_cast<int>(gridDim.x) >= n_units) pdl_trigger();

        // Activation copies: each thread moves 2 x 16 B per block (tokens tid/8 and tid/8 + 16).
        const int j0 = tid >> 3, j1 = j0 + 16, c16 = tid & 7;
        const bool v0 = j0 < n_c, v1 = j1 < n_c;
        int a0 = row0, a1 = row0;
        if constexpr (W13) {
            a0 = __ldcg(pair_tok + row0 + (v0 ? j0 : 0));
            a1 = __ldcg(pair_tok + row0 + (v1 ? j1 : 0));
        } else {
            a0 = row0 + (v0 ? j0 : 0);
            a1 = row0 + (v1 ? j1 : 0);
        }
        const __nv_bfloat16* src0 = act + (long long)a0 * ACT_LD + c16 * 8;
        const __nv_bfloat16* src1 = act + (long long)a1 * ACT_LD + c16 * 8;
        const uint32_t dst0 = sx + static_cast<uint32_t>((j0 * XLD + c16 * 8) * 2);
        const uint32_t dst1 = sx + static_cast<uint32_t>((j1 * XLD + c16 * 8) * 2);
#pragma unroll
        for (int s = 0; s < HS - 1; ++s) {
            cp_async16(dst0 + s * STAGE_BYTES, src0 + s * 64, v0 ? 16 : 0);
            cp_async16(dst1 + s * STAGE_BYTES, src1 + s * 64, v1 ? 16 : 0);
            cp_async_commit();
        }

        float acc[HALVES][NTL][4];
#pragma unroll
        for (int h = 0; h < HALVES; ++h)
#pragma unroll
            for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[h][nt][i] = 0.f;

#pragma unroll 1
        for (int b0 = 0; b0 < KB; b0 += U) {
#pragma unroll
            for (int s = 0; s < U; ++s) {
                const int b = b0 + s;
                cp_async_wait<HS - 2>();
                __syncthreads();  // block b is staged; every warp is done with block b - 1
                {
                    const int nb = b + HS - 1;
                    if (nb < KB) {
                        const int st = nb % HS;
                        cp_async16(dst0 + st * STAGE_BYTES, src0 + nb * 64, v0 ? 16 : 0);
                        cp_async16(dst1 + st * STAGE_BYTES, src1 + nb * 64, v1 ? 16 : 0);
                    }
                    cp_async_commit();
                }
                uint32_t pa[HALVES][4][4];
#pragma unroll
                for (int h = 0; h < HALVES; ++h) {
                    uint32_t sg, sg8;
                    scales2(sb[s] >> (16 * h), sg, sg8);
                    dequant8(wb[s][h].x, sg, pa[h][0]);
                    dequant8(wb[s][h].y, sg, pa[h][1]);
                    dequant8(wb[s][h].z, sg8, pa[h][2]);
                    dequant8(wb[s][h].w, sg8, pa[h][3]);
                }
                if (b + U < KB) {
#pragma unroll
                    for (int h = 0; h < HALVES; ++h) wb[s][h] = ld_stream(wp + ((b + U) * HALVES + h) * 32);
                    sb[s] = W13 ? ld_stream_u32(sp + (b + U) * 32 * SB) : ld_stream_u16(sp + (b + U) * 32 * SB);
                }
                const uint32_t xs = sx + static_cast<uint32_t>((b % HS) * STAGE_BYTES);
#pragma unroll
                for (int nt = 0; nt < NTL; ++nt) {
                    if (nt > 0 && 8 * nt >= n_c) continue;
                    const uint32_t xa = xs + static_cast<uint32_t>(((8 * nt + g) * XLD + 16 * t) * 2);
                    const uint4 x0 = lds128(xa);
                    const uint4 x1 = lds128(xa + 16);
#pragma unroll
                    for (int h = 0; h < HALVES; ++h) {
                        mma16816(acc[h][nt], pa[h][0][0], pa[h][2][0], pa[h][0][1], pa[h][2][1], x0.x, x0.y);
                        mma16816(acc[h][nt], pa[h][0][2], pa[h][2][2], pa[h][0][3], pa[h][2][3], x0.z, x0.w);
                        mma16816(acc[h][nt], pa[h][1][0], pa[h][3][0], pa[h][1][1], pa[h][3][1], x1.x, x1.y);
                        mma16816(acc[h][nt], pa[h][1][2], pa[h][3][2], pa[h][1][3], pa[h][3][3], x1.z, x1.w);
                    }
                }
            }
        }
        cp_async_wait<0>();

        const float gsc = gs[e] * 128.0f;
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) {
            if (8 * nt >= n_c) continue;
            const int ja = 8 * nt + 2 * t, jb = ja + 1;
            const int f0 = 16 * tile + g;
            if constexpr (W13) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j = (i & 1) ? jb : ja;
                    const int f = f0 + ((i & 2) ? 8 : 0);
                    if (j < n_c) {
                        const float gt = acc[0][nt][i] * gsc, up = acc[HALVES - 1][nt][i] * gsc;
                        const float sv = gt / (1.0f + expf(-gt));
                        out[(long long)(row0 + j) * OUT_LD + f] = __float2bfloat16_rn(sv * up);
                    }
                }
            } else {
                float z[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int f = f0 + ((i & 2) ? 8 : 0);
                    z[i] = acc[0][nt][i] * gsc * (1.0f + __bfloat162float(nw[f]));
                    const int j = (i & 1) ? jb : ja;
                    if (j < n_c) out[(long long)(row0 + j) * OUT_LD + f] = __float2bfloat16_rn(z[i]);
                }
                float sa = z[0] * z[0] + z[2] * z[2];
                float sbb = z[1] * z[1] + z[3] * z[3];
#pragma unroll
                for (int m = 4; m < 32; m <<= 1) {
                    sa += __shfl_xor_sync(0xffffffffu, sa, m);
                    sbb += __shfl_xor_sync(0xffffffffu, sbb, m);
                }
                if (g == 0) {
                    if (ja < n_c) partial[(long long)(row0 + ja) * TILES + tile] = sa;
                    if (jb < n_c) partial[(long long)(row0 + jb) * TILES + tile] = sbb;
                }
            }
        }
        __syncthreads();  // the next unit refills s_x
    }
}

// grid (T, 4), 128 threads x 8 columns.
__global__ void __launch_bounds__(128) finalize_kernel(const __nv_bfloat16* zbuf, const float* partial,
                                                       const int* pair_of, const float* tw,
                                                       __nv_bfloat16* out) {
    __shared__ float s_coef[TOPK];
    __shared__ int s_pair[TOPK];
    const int tok = blockIdx.x, part = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    pdl_trigger();  // dependents only preload weights before their own wait
    pdl_wait();
    for (int s = warp; s < TOPK; s += WARPS) {
        const int p = __ldcg(pair_of + tok * TOPK + s);
        float coef = 0.f;
        if (p >= 0) {
            float sum = 0.f;
            for (int i = lane; i < TILES; i += 32) sum += __ldcg(partial + (long long)p * TILES + i);
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
            coef = __ldcg(tw + tok * TOPK + s) * rsqrtf(sum * (1.0f / D) + 1e-8f);
        }
        if (lane == 0) { s_coef[s] = coef; s_pair[s] = p; }
    }
    __syncthreads();
    const int c = part * 1024 + threadIdx.x * 8;
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = 0.f;
    for (int s = 0; s < TOPK; ++s) {
        const int p = s_pair[s];
        if (p < 0) continue;
        const float cf = s_coef[s];
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(zbuf + (long long)p * D + c));
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[2 * i] += cf * __uint_as_float(w[i] << 16);
            a[2 * i + 1] += cf * __uint_as_float(w[i] & 0xFFFF0000u);
        }
    }
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 hv = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
        o[i] = *reinterpret_cast<const uint32_t*>(&hv);
    }
    *reinterpret_cast<uint4*>(out + (long long)tok * D + c) = make_uint4(o[0], o[1], o[2], o[3]);
}

template <int NTILES, int U, int U2, bool HOT, int HU, int HU2>
int64_t forward_t(int T, const int* ids, const float* tw, const __nv_bfloat16* x,
                  const uint4* w13, const uint8_t* s13, const float* g13,
                  const uint4* w2, const uint8_t* s2, const float* g2, const __nv_bfloat16* nw,
                  int* meta, int* pair_tok, int* pair_of, __nv_bfloat16* inter,
                  __nv_bfloat16* zbuf, float* partial, __nv_bfloat16* out,
                  int grid13, int grid2, cudaStream_t st, int nstages,
                  int gridh13, int gridh2, int hot_min, int first) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.stream = st;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cfg.dynamicSmemBytes = 0;

    cudaError_t e = cudaSuccess;
    if (first <= 1) {  // first == 2: route_kernel already ran (e.g. on the router's stream)
        cfg.gridDim = dim3(1u, 1u, 1u);
        cfg.blockDim = dim3(1024u, 1u, 1u);
        e = cudaLaunchKernelEx(&cfg, route_kernel<8 * NTILES, HNT>, (const int*)ids, T * TOPK,
                               HOT ? hot_min : 0, meta, pair_tok, pair_of);
        if (e != cudaSuccess) { cudaGetLastError(); return 1000 + (int64_t)e; }
    }
    if (nstages < 2) return 0;

    cfg.blockDim = dim3(128u, 1u, 1u);
    if (HOT) {
        cfg.gridDim = dim3((unsigned)gridh13, 1u, 1u);
        e = cudaLaunchKernelEx(&cfg, hot_kernel<true, HU, 0>, w13, s13, g13, x, (const int*)meta,
                               (const int*)pair_tok, nw, inter, partial);
        if (e != cudaSuccess) { cudaGetLastError(); return 1500 + (int64_t)e; }
    }
    cfg.gridDim = dim3((unsigned)grid13, 1u, 1u);
    if (first == 2 && !HOT) {  // meta is complete (stream edge): preload weights, then wait
        e = cudaLaunchKernelEx(&cfg, gemm_kernel<true, NTILES, U, 1>, w13, s13, g13, x, (const int*)meta,
                               (const int*)pair_tok, nw, inter, partial);
    } else {
        e = cudaLaunchKernelEx(&cfg, gemm_kernel<true, NTILES, U, HOT ? 2 : 0>, w13, s13, g13, x, (const int*)meta,
                               (const int*)pair_tok, nw, inter, partial);
    }
    if (e != cudaSuccess) { cudaGetLastError(); return 2000 + (int64_t)e; }
    if (nstages < 3) return 0;

    if (HOT) {
        cfg.gridDim = dim3((unsigned)gridh2, 1u, 1u);
        e = cudaLaunchKernelEx(&cfg, hot_kernel<false, HU2, 1>, w2, s2, g2, (const __nv_bfloat16*)inter,
                               (const int*)meta, (const int*)pair_tok, nw, zbuf, partial);
        if (e != cudaSuccess) { cudaGetLastError(); return 2500 + (int64_t)e; }
    }
    cfg.gridDim = dim3((unsigned)grid2, 1u, 1u);
    e = cudaLaunchKernelEx(&cfg, gemm_kernel<false, NTILES, U2, HOT ? 2 : 1>, w2, s2, g2, (const __nv_bfloat16*)inter,
                           (const int*)meta, (const int*)pair_tok, nw, zbuf, partial);
    if (e != cudaSuccess) { cudaGetLastError(); return 3000 + (int64_t)e; }
    if (nstages < 4) return 0;

    cfg.gridDim = dim3((unsigned)T, 4u, 1u);
    e = cudaLaunchKernelEx(&cfg, finalize_kernel, (const __nv_bfloat16*)zbuf, (const float*)partial,
                           (const int*)pair_of, tw, out);
    if (e != cudaSuccess) { cudaGetLastError(); return 4000 + (int64_t)e; }
    return 0;
}

template <typename K>
int64_t attr_of(K* kern, int64_t what) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, kern) != cudaSuccess) { cudaGetLastError(); return -2; }
    if (what == 0) return a.numRegs;
    if (what == 1) return (int64_t)a.localSizeBytes;
    if (what == 2) {
        int occ = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 128, 0) != cudaSuccess) {
            cudaGetLastError();
            return -3;
        }
        return occ;
    }
    if (what == 3) return (int64_t)a.sharedSizeBytes;
    return -1;
}

}  // namespace okcmoe

#define OKC_ARGS (int)T, reinterpret_cast<const int*>(ids), reinterpret_cast<const float*>(tw), \
    reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint4*>(w13), \
    reinterpret_cast<const uint8_t*>(s13), reinterpret_cast<const float*>(g13), \
    reinterpret_cast<const uint4*>(w2), reinterpret_cast<const uint8_t*>(s2), \
    reinterpret_cast<const float*>(g2), reinterpret_cast<const __nv_bfloat16*>(nw), \
    reinterpret_cast<int*>(meta), reinterpret_cast<int*>(pair_tok), reinterpret_cast<int*>(pair_of), \
    reinterpret_cast<__nv_bfloat16*>(inter), reinterpret_cast<__nv_bfloat16*>(zbuf), \
    reinterpret_cast<float*>(partial), reinterpret_cast<__nv_bfloat16*>(out), (int)grid13, (int)grid2, \
    reinterpret_cast<cudaStream_t>(stream), (int)nstages, (int)gridh13, (int)gridh2, (int)hot_min, (int)first

int64_t okc_moe_forward(int64_t cfg, int64_t T, int64_t ids, int64_t tw, int64_t x,
                        int64_t w13, int64_t s13, int64_t g13, int64_t w2, int64_t s2, int64_t g2,
                        int64_t nw, int64_t meta, int64_t pair_tok, int64_t pair_of, int64_t inter,
                        int64_t zbuf, int64_t partial, int64_t out, int64_t grid13, int64_t grid2,
                        int64_t stream, int64_t nstages, int64_t gridh13, int64_t gridh2,
                        int64_t hot_min, int64_t first) {
    if (T <= 0 || grid13 <= 0 || grid2 <= 0 || gridh13 <= 0 || gridh2 <= 0) return 9;
    switch (cfg) {  // <NTILES, U13, U2, HOT, hot U13, hot U2>
        case 0: return okcmoe::forward_t<1, 2, 2, false, 2, 2>(OKC_ARGS);
        case 1: return okcmoe::forward_t<1, 4, 4, false, 2, 2>(OKC_ARGS);
        case 2: return okcmoe::forward_t<1, 4, 8, false, 2, 2>(OKC_ARGS);
        case 3: return okcmoe::forward_t<1, 2, 2, true, 2, 2>(OKC_ARGS);
        case 4: return okcmoe::forward_t<1, 2, 4, true, 2, 4>(OKC_ARGS);
        case 5: return okcmoe::forward_t<1, 2, 4, true, 4, 4>(OKC_ARGS);
        case 6: return okcmoe::forward_t<1, 2, 4, false, 2, 2>(OKC_ARGS);
        default: return -1;
    }
}

// which: 0 cold W13, 1 cold W2, 2 hot W13, 3 hot W2 (of that cfg).
int64_t okc_moe_attr(int64_t cfg, int64_t which, int64_t what) {
    using namespace okcmoe;
    switch (cfg * 4 + which) {
        case 0: return attr_of(gemm_kernel<true, 1, 2, 0>, what);
        case 1: return attr_of(gemm_kernel<false, 1, 2, 1>, what);
        case 4: return attr_of(gemm_kernel<true, 1, 4, 0>, what);
        case 5: return attr_of(gemm_kernel<false, 1, 4, 1>, what);
        case 8: return attr_of(gemm_kernel<true, 1, 4, 0>, what);
        case 9: return attr_of(gemm_kernel<false, 1, 8, 1>, what);
        case 12: return attr_of(gemm_kernel<true, 1, 2, 2>, what);
        case 13: return attr_of(gemm_kernel<false, 1, 2, 2>, what);
        case 14: return attr_of(hot_kernel<true, 2, 0>, what);
        case 15: return attr_of(hot_kernel<false, 2, 1>, what);
        case 16: return attr_of(gemm_kernel<true, 1, 2, 2>, what);
        case 17: return attr_of(gemm_kernel<false, 1, 4, 2>, what);
        case 18: return attr_of(hot_kernel<true, 2, 0>, what);
        case 19: return attr_of(hot_kernel<false, 4, 1>, what);
        case 20: return attr_of(gemm_kernel<true, 1, 2, 2>, what);
        case 21: return attr_of(gemm_kernel<false, 1, 4, 2>, what);
        case 22: return attr_of(hot_kernel<true, 4, 0>, what);
        case 23: return attr_of(hot_kernel<false, 4, 1>, what);
        case 24: return attr_of(gemm_kernel<true, 1, 2, 0>, what);
        case 25: return attr_of(gemm_kernel<false, 1, 4, 1>, what);
        default: return -1;  // no hot kernel in this cfg
    }
}
"""

_CFG_NAMES = {0: "c22", 1: "c44", 2: "c48", 3: "h22_22", 4: "h24_24", 5: "h24_44", 6: "c24"}
_META_INTS = 8 + 7 * 32
_MOE_MOD = None
_MOE_ERR = ""


def _moe_compile():
    global _MOE_MOD, _MOE_ERR
    from torch.utils.cpp_extension import load_inline

    name = "okc_moe_v6dl_" + hashlib.sha256((_MOE_CPP + _MOE_CUDA).encode()).hexdigest()[:12]
    t0 = time.time()
    try:
        _MOE_MOD = load_inline(
            name=name, cpp_sources=_MOE_CPP, cuda_sources=_MOE_CUDA,
            functions=["okc_moe_forward", "okc_moe_attr"],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr",
                               "-gencode=arch=compute_90a,code=sm_90a"],
            with_cuda=True, no_implicit_headers=True, verbose=False,
        )
    except Exception as exc:
        import re

        text = str(exc)
        hits = re.findall(r"(?:cuda\.cu|main\.cpp)\(\d+\): (?:error|warning)[^\n]{0,220}", text)
        hits += re.findall(r"ptxas[^\n]{0,220}", text)
        _MOE_ERR = (type(exc).__name__ + ": " + " | ".join(hits[:14]))[:2400] if hits else text[-2400:]
    return time.time() - t0


# Bit positions (sign, e1, e0, m) of the 8 codes in a 32-bit word: code 2i -> low half of
# BF16x2 output i, code 2i + 1 -> high half. Must match dequant8.
_POS = ((15, 8, 7, 6), (31, 24, 23, 22), (12, 5, 4, 3), (28, 21, 20, 19),
        (9, 2, 1, 0), (25, 18, 17, 16), (13, 14, 11, 10), (29, 30, 27, 26))


def _words(packed):
    """[N, 2048] uint8 NVFP4 (code k in byte k // 2, low nibble first) -> [N, 512] int32 words."""
    n = packed.shape[0]
    p = packed.to(torch.int64)
    c = torch.stack((p & 15, p >> 4), dim=-1).reshape(n, 512, 8)
    w = torch.zeros((n, 512), dtype=torch.int64, device=packed.device)
    for vv, (ps, p1, p0, pm) in enumerate(_POS):
        cv = c[..., vv]
        w |= (((cv >> 3) & 1) << ps) | (((cv >> 2) & 1) << p1) | (((cv >> 1) & 1) << p0) | ((cv & 1) << pm)
    w = torch.where(w >= 2 ** 31, w - 2 ** 32, w)
    return w.to(torch.int32)


def _repack(weights, norm_key="post_norm_w"):
    """Lossless relayout of the 32 local experts for the v1 kernels (same bytes, same values)."""
    dev = weights["w13"].device
    E = 32
    w13 = torch.empty((E, 8192 * 512), dtype=torch.int32, device=dev)
    s13 = torch.empty((E, 8192 * 256), dtype=torch.uint8, device=dev)
    w2 = torch.empty((E, 4096 * 512), dtype=torch.int32, device=dev)
    s2 = torch.empty((E, 4096 * 256), dtype=torch.uint8, device=dev)
    for e in range(E):
        wd = _words(weights["w13"][e])  # rows h*4096 + 16i + 8rh + g; words 128w + 8b' + 2t + word
        w13[e] = wd.view(2, 256, 2, 8, 4, 16, 4, 2).permute(1, 4, 5, 0, 3, 6, 2, 7).reshape(-1)
        sf = weights["w13_sf"][e].view(torch.uint8)  # 16-blocks 64w + 4b' + t
        s13[e] = sf.view(2, 256, 2, 8, 4, 16, 4).permute(1, 4, 5, 3, 6, 0, 2).reshape(-1)
        wd = _words(weights["w2"][e])
        w2[e] = wd.view(256, 2, 8, 4, 16, 4, 2).permute(0, 3, 4, 2, 5, 1, 6).reshape(-1)
        sf = weights["w2_sf"][e].view(torch.uint8)
        s2[e] = sf.view(256, 2, 8, 4, 16, 4).permute(0, 3, 4, 2, 5, 1).reshape(-1)
    return {
        "w13": w13, "s13": s13, "g13": weights["w13_gs"][:E].float().contiguous(),
        "w2": w2, "s2": s2, "g2": weights["w2_gs"][:E].float().contiguous(),
        "nw": weights[norm_key].contiguous(),
    }


def _moe_bufs(T, dev):
    P = T * TOP_K
    return {
        "meta": torch.zeros(_META_INTS, dtype=torch.int32, device=dev),
        "pair_tok": torch.zeros(P, dtype=torch.int32, device=dev),
        "pair_of": torch.zeros(P, dtype=torch.int32, device=dev),
        "inter": torch.zeros((P, 4096), dtype=torch.bfloat16, device=dev),
        "zbuf": torch.zeros((P, 4096), dtype=torch.bfloat16, device=dev),
        "partial": torch.zeros((P, 256), dtype=torch.float32, device=dev),
        "out": torch.zeros((T, 4096), dtype=torch.bfloat16, device=dev),
    }


def _moe_run(data, rw, bufs, cfg, grids, nstages=4, hot_min=0, first=1):
    x = data["hidden_states"]
    rc = _MOE_MOD.okc_moe_forward(
        cfg, x.shape[0], data["topk_ids"].data_ptr(), data["topk_weights"].data_ptr(), x.data_ptr(),
        rw["w13"].data_ptr(), rw["s13"].data_ptr(), rw["g13"].data_ptr(),
        rw["w2"].data_ptr(), rw["s2"].data_ptr(), rw["g2"].data_ptr(), rw["nw"].data_ptr(),
        bufs["meta"].data_ptr(), bufs["pair_tok"].data_ptr(), bufs["pair_of"].data_ptr(),
        bufs["inter"].data_ptr(), bufs["zbuf"].data_ptr(), bufs["partial"].data_ptr(),
        bufs["out"].data_ptr(), grids[cfg][0], grids[cfg][1], torch.cuda.current_stream().cuda_stream,
        nstages, grids[cfg][2], grids[cfg][3], hot_min, first)
    if rc != 0:
        raise RuntimeError("okc_moe_forward rc=%d" % rc)
    return bufs["out"]


def _v1_plan(m):
    if m == 1:
        return 1, 0
    if m < 64:
        return 0, 0
    return (3, 9) if m <= 128 else (4, 9)


def _v1_prepare(state, weights):
    state['v1'] = None
    if tuple(weights['w13'].shape) != (32, 8192, 2048) or tuple(weights['w2'].shape) != (32, 4096, 2048):
        return 'disabled: weight shapes'
    cs = _moe_compile()
    if _MOE_MOD is None:
        return 'disabled: compile ' + _MOE_ERR[:400]
    sms = torch.cuda.get_device_properties(weights['w13'].device).multi_processor_count
    grids = {cfg: tuple(sms * max(1, int(_MOE_MOD.okc_moe_attr(cfg, w, 2))) for w in range(4))
             for cfg in _CFG_NAMES}
    state['v1'] = dict(rw=_repack(weights, 'post_expert_norm'), grids=grids)
    torch.cuda.synchronize()
    return 'active 1<=tokens<=256 compile_s=%.1f grids=%s' % (cs, grids)


def _v1_ok(x, gates, local_ids, state):
    m = x.shape[0] if x.dim() == 2 else 0
    return (state.get('v1') is not None and 1 <= m <= 256 and x.shape[1] == 4096
            and x.dtype == torch.bfloat16 and tuple(local_ids.shape) == (m, 8)
            and tuple(gates.shape) == (m, 8))


def _v1_bufs(m, dev):
    return {
        "meta": torch.empty(_META_INTS, dtype=torch.int32, device=dev),
        "pair_tok": torch.empty(m * 8, dtype=torch.int32, device=dev),
        "pair_of": torch.empty(m * 8, dtype=torch.int32, device=dev),
        "inter": torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=dev),
        "zbuf": torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=dev),
        "partial": torch.empty((m * 8, 256), dtype=torch.float32, device=dev),
        "out": torch.empty((m, 4096), dtype=torch.bfloat16, device=dev),
    }


def _v1_launch(x, gates, local_ids, bufs, state, nstages, first):
    c = state['v1']
    cfg, hot_min = _v1_plan(x.shape[0])
    data = {"hidden_states": x, "topk_ids": local_ids.to(torch.int32).contiguous(),
            "topk_weights": gates.to(torch.float32).contiguous()}
    return _moe_run(data, c['rw'], bufs, cfg, c['grids'], nstages, hot_min, first)


def _v1_experts(x, gates, local_ids, state):
    bufs = _v1_bufs(x.shape[0], x.device)
    return _v1_launch(x.contiguous(), gates, local_ids, bufs, state, 4, 1)



# ---------------------------------------------------------------------------------------------
# opus prepfix: compile the MoE v1 module at import so prepare() (300 s limit) skips that ~18 s.
# A failed import-time compile falls back to the compile in prepare(), as before.
# ---------------------------------------------------------------------------------------------
_moe_compile_prepfix = _moe_compile


def _moe_compile():
    if _MOE_MOD is not None:
        return 0.0
    return _moe_compile_prepfix()


try:
    _moe_compile_prepfix()
except Exception:
    pass





# ---------------------------------------------------------------------------------------------
# opus_w1_board_prepare: the base prepare() for this problem. ep8 rank 0 holds experts 0-31; the
# v1 relayout reads only those 32 (views, no copy). post_norm_w is the dl's post_expert_norm (the
# kernels apply 1 + w, as both references do).
# ---------------------------------------------------------------------------------------------
def prepare(weights):
    t0 = time.time()
    w = {k: weights[k][:32] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
    w["post_expert_norm"] = weights["post_norm_w"]
    state = {}
    status = _v1_prepare(state, w)
    print("OPUS_V1 %s prep_s=%.1f" % (status, time.time() - t0), file=sys.stderr, flush=True)
    if state.get("v1") is None:
        raise RuntimeError("OPUS_V1 " + status)
    return state


# ---------------------------------------------------------------------------------------------
# opus_moe_cold (worker A, opus/moe_cold/NOTES.md): the v1 cold MoE kernels with OV (W2 units wait
# for their own expert's W13 units through per-rank counters, not for the whole W13 grid) and CS
# block scales (re-encoded losslessly in prepare(): one PRMT + one IMAD per BF16x2 scale) for
# 1-1:9:0,2-32:8:0 (LO-HI:CFG:HOT_MIN). The module is the candidate's own v1 source with these edits,
# compiled at import. Other token counts keep the previous _v1_launch.
# ---------------------------------------------------------------------------------------------
import hashlib as _mc1_hashlib
import time as _mc1_time

# opus_mc1_ovfix (worker F): the OV W13 launch with first == 2 uses WM 4 (wait before meta), see
# opus/glue_big/build_dl_mc1_ovfix.py.
# opus_mc_r5 (worker A3): route_kernel fences before its PDL trigger; cfgs 12 / 13 / 18 / 19 = OV with the W13 at WM 5
# and the W2 inter via ld.global.ca, own register builds; plan 1-1:19:0,2-8:12:0,9-32:14:0. See opus/moe_cold/r5/build_dl_mc_r5.py.
# opus_mc_dqx (worker A3): cold cfgs 40,41,42 decode a relaid w13 / w2 copy with dequant8x; plan 1-1:40:0,2-8:41:0,9-32:42:0.
# opus_mc_x2 (worker A4): cold cfgs 55,56,57 = SS (shared scale register) and / or DQX2 (word-pair layout); plan 1-1:55:0,2-8:56:0,9-32:57:0.
# opus_mc_ft1 (worker A6): T = 1 cfgs 77 run W13 and W2 in one grid (ft1_kernel, full-unit W2 preload); plan 1-1:77:0,2-8:56:0,9-32:57:0.
# opus_mc_xj (worker A7): cold cfgs 151 = 8-token units, W13 U 2 (x U blocks ahead), W2 U 4 (x one block ahead), W2 unit queue; 196 = 8-token units, W13 U 2 (x U blocks ahead), W2 U 4 (x one block ahead), W13 + W2 unit queues (opus/moe_cold/a7/xj.py); plan 1-1:77:0,2-8:56:0,9-16:196:0,17-32:151:0.
_MC1_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace okcmoe {

constexpr int D = 4096;      // hidden width: W13's K, W2's N
constexpr int F = 4096;      // expert width: W13's N / 2, W2's K
constexpr int NE = 32;       // local experts (ep8 rank 0)
constexpr int TOPK = 8;
constexpr int KBW = 16;      // 64-wide K blocks per warp (4 warps split K = 4096)
constexpr int TILES = 256;   // per expert: W13 tiles of 16 gate + 16 up rows, W2 tiles of 16 rows
constexpr int WARPS = 4;
constexpr int META_INTS = 8 + 7 * NE;
// meta: [0] active experts, [1] cold units, [2] local pairs, [3] hot ranks, [4] hot units; then per
// rank r (most tokens first): expert, cold chunks, first cold unit, first pair row, pair count,
// hot chunks, first hot unit. Ranks [0, [3]) are hot, the rest cold.
constexpr int MT_E = 8, MT_NC = 8 + NE, MT_BASE = 8 + 2 * NE, MT_OFF = 8 + 3 * NE, MT_CNT = 8 + 4 * NE;
constexpr int MT_HNC = 8 + 5 * NE, MT_HBASE = 8 + 6 * NE;
constexpr int HNT = 32;          // tokens per hot chunk
constexpr int HROWB = TILES / 4; // hot row blocks per expert (4 tiles, one per warp)
constexpr int HS = 4;            // activation stages in the hot kernel
constexpr int XLD = 72;          // shared activation row (64 + 8 pad bf16): conflict-free LDS.128

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// Weights and scales are read once: no L1 allocation, 256 B L2 prefetch.
__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_stream_u32(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_stream_u16(const uint8_t* p) {
    unsigned short v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return static_cast<uint32_t>(v);
}
// Activations written before this grid started (x): read-only path.
__device__ __forceinline__ uint4 ld_act_nc(const __nv_bfloat16* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// Inter through L1 (A2's r2): an OV W2 unit reads rank r's rows only after the acquire on rank r's
// counter, so no SM holds a line of them from before it was written.
__device__ __forceinline__ uint4 ld_act_ca(const __nv_bfloat16* p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// Activations written by the previous grid under PDL (inter): L2 only.
__device__ __forceinline__ uint4 ld_act_cg(const __nv_bfloat16* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// A7 XJ: pull an activation line into L1 ahead of its just-in-time load.
__device__ __forceinline__ void pf_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];" :: "l"(p)); }

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// 8 E2M1 codes (repacked bit layout) -> 4 BF16x2 values times s. A code's magnitude bits at BF16
// bits 8..6 give value * 2^-126 (code 1 = 0.5 is a BF16 subnormal); s holds block_scale * 2^119,
// so each product is value * block_scale * 2^-7, exact in BF16.
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t s, uint32_t (&p)[4]) {
    p[0] = bmul2(q & 0x81C081C0u, s);
    p[1] = bmul2((q << 3) & 0x81C081C0u, s);
    p[2] = bmul2((q << 6) & 0x81C081C0u, s);
    p[3] = bmul2(((q >> 4) & 0x00C000C0u) | ((q >> 6) & 0x01000100u) | ((q << 2) & 0x80008000u), s);
}

// DQX (A3): the same 4 BF16x2 outputs from the relaid word n = F(q) (opus/moe_cold/a3/dqx_layout.py),
// 4 LOP3 + 2 SHF + 2 IMAD.SHL instead of 8 INT + 3 IMAD.SHL.
__device__ __forceinline__ void dequant8x(uint32_t n, uint32_t s, uint32_t (&p)[4]) {
    p[0] = bmul2((n << 2) & 0x81C081C0u, s);
    p[1] = bmul2((n << 6) & 0x81C081C0u, s);
    p[2] = bmul2(__funnelshift_l(n, n, 12) & 0x81C081C0u, s);
    p[3] = bmul2((n ^ (n >> 8)) & 0x81C081C0u, s);
}
template <bool X>
__device__ __forceinline__ void dq8sel(uint32_t q, uint32_t s, uint32_t (&p)[4]) {
    if constexpr (X) dequant8x(q, s, p);
    else dequant8(q, s, p);
}

// Two E4M3 block scales (low byte: row g, high byte: row g + 8) -> BF16x2 of scale * 2^119.
__device__ __forceinline__ void scales2(uint32_t two, uint32_t& sg, uint32_t& sg8) {
    uint32_t h2;
    asm("{\n\t.reg .b16 t16;\n\tcvt.u16.u32 t16, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t16;\n\t}"
        : "=r"(h2) : "r"(two));
    const float fg = __half2float(__ushort_as_half(static_cast<unsigned short>(h2 & 0xFFFFu))) * 0x1p119f;
    const float fg8 = __half2float(__ushort_as_half(static_cast<unsigned short>(h2 >> 16))) * 0x1p119f;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(sg) : "f"(fg));
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(sg8) : "f"(fg8));
}

template <int SEL>
    __device__ __forceinline__ uint32_t cs_scale(uint32_t w) {
        uint32_t d;
        asm("prmt.b32 %0, %1, 0, %2;" : "=r"(d) : "r"(w), "n"(SEL));
        return d * 16u + 0x76007600u;
    }
    __device__ __forceinline__ void cs_pair(uint32_t two, uint32_t& sg, uint32_t& sg8) {
        sg = cs_scale<0x4040>(two);
        sg8 = cs_scale<0x4141>(two);
    }

// x2 (A4): masked BF16x2 patterns without the scale multiply. dq8m<X> = dequant8 (X false) / dequant8x (X true);
// dq2m = DQX2 on a word pair (n_lo, n_hi) relaid by F2 (opus/moe_cold/a4/dqx2_layout.py): ma = dequant8(q_lo),
// mb = dequant8(q_hi) patterns, 8 LOP3 + 3 IMAD.SHL + 3 SHF + 1 PRMT per 16 codes.
template <bool X>
__device__ __forceinline__ void dq8m(uint32_t q, uint32_t (&m)[4]) {
    if constexpr (X) {
        m[0] = (q << 2) & 0x81C081C0u;
        m[1] = (q << 6) & 0x81C081C0u;
        m[2] = __funnelshift_l(q, q, 12) & 0x81C081C0u;
        m[3] = (q ^ (q >> 8)) & 0x81C081C0u;
    } else {
        m[0] = q & 0x81C081C0u;
        m[1] = (q << 3) & 0x81C081C0u;
        m[2] = (q << 6) & 0x81C081C0u;
        m[3] = ((q >> 4) & 0x00C000C0u) | ((q >> 6) & 0x01000100u) | ((q << 2) & 0x80008000u);
    }
}
__device__ __forceinline__ void dq2m(uint32_t lo, uint32_t hi, uint32_t (&ma)[4], uint32_t (&mb)[4]) {
    uint32_t pr;
    asm("prmt.b32 %0, %1, %2, 0x0725;" : "=r"(pr) : "r"(lo), "r"(hi));
    ma[0] = (hi << 2) & 0x81C081C0u;
    ma[1] = (hi << 6) & 0x81C081C0u;
    ma[2] = (lo << 4) & 0x81C081C0u;
    ma[3] = pr & 0x81C081C0u;
    mb[0] = __funnelshift_r(hi, hi, 20) & 0x81C081C0u;
    mb[1] = __funnelshift_r(lo, lo, 2) & 0x81C081C0u;
    mb[2] = __funnelshift_r(lo, lo, 22) & 0x81C081C0u;
    mb[3] = (lo ^ hi) & 0x81C081C0u;
}
// a * (half H of s2, broadcast to both halves).
template <int H>
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t s2) {
    uint32_t d;
    if constexpr (H == 0)
        asm("{\n\t.reg .b16 xl, xh;\n\t.reg .b32 xb;\n\tmov.b32 {xl, xh}, %2;\n\tmov.b32 xb, {xl, xl};\n\t"
            "mul.rn.bf16x2 %0, %1, xb;\n\t}" : "=r"(d) : "r"(a), "r"(s2));
    else
        asm("{\n\t.reg .b16 xl, xh;\n\t.reg .b32 xb;\n\tmov.b32 {xl, xh}, %2;\n\tmov.b32 xb, {xh, xh};\n\t"
            "mul.rn.bf16x2 %0, %1, xb;\n\t}" : "=r"(d) : "r"(a), "r"(s2));
    return d;
}
// CS scales of rows g (low half) and g + 8 (high half) of one half (H) of the lane's scale word.
template <int H>
__device__ __forceinline__ uint32_t cs_two(uint32_t w) {
    uint32_t d;
    if constexpr (H == 0) asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(d) : "r"(w));
    else asm("prmt.b32 %0, %1, 0, 0x4342;" : "=r"(d) : "r"(w));
    return d * 16u + 0x76007600u;
}
// One K block's A fragments of the lane: XV bit 1 = SS (shared scale register), bit 2 = DQX2 words.
template <bool DQX, int XV>
__device__ __forceinline__ void dq_xv(const uint4& w, uint32_t sbw, int h, uint32_t (&pg0)[4], uint32_t (&pg1)[4],
                                      uint32_t (&ph0)[4], uint32_t (&ph1)[4]) {
    static_assert(!(DQX && (XV & 2) != 0), "DQX2 words replace the DQX words");
    uint32_t mg0[4], mg1[4], mh0[4], mh1[4];
    if constexpr ((XV & 2) != 0) {
        dq2m(w.x, w.y, mg0, mg1);   // row g,     k 0..15 of the lane's 16
        dq2m(w.z, w.w, mh0, mh1);   // row g + 8
    } else {
        dq8m<DQX>(w.x, mg0);
        dq8m<DQX>(w.y, mg1);
        dq8m<DQX>(w.z, mh0);
        dq8m<DQX>(w.w, mh1);
    }
    if constexpr ((XV & 1) != 0) {
        const uint32_t s2 = h == 0 ? cs_two<0>(sbw) : cs_two<1>(sbw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            pg0[i] = bmul2h<0>(mg0[i], s2);
            pg1[i] = bmul2h<0>(mg1[i], s2);
            ph0[i] = bmul2h<1>(mh0[i], s2);
            ph1[i] = bmul2h<1>(mh1[i], s2);
        }
    } else {
        uint32_t sg, sg8;
        cs_pair(sbw >> (16 * h), sg, sg8);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            pg0[i] = bmul2(mg0[i], sg);
            pg1[i] = bmul2(mg1[i], sg);
            ph0[i] = bmul2(mh0[i], sg8);
            ph1[i] = bmul2(mh1[i], sg8);
        }
    }
}

    __device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}

// One CTA. Pair rows are grouped by expert in rank order; the order inside an expert does not
// change any value (every token is its own MMA column).
template <int NT, int HNTOK, bool OVZ = false>
__global__ void __launch_bounds__(1024) route_kernel(const int* ids, int n_entries, int hot_min, int* meta,
                                                     int* pair_tok, int* pair_of) {
    __shared__ int s_cnt[NE], s_fill[NE], s_off[NE], s_rank[NE];
    pdl_wait();
    const int tid = threadIdx.x;
    if (tid < NE) { s_cnt[tid] = 0; s_fill[tid] = 0; s_off[tid] = 0; }
    if (OVZ && tid < NE) meta[META_INTS + tid] = 0;
    if (OVZ && tid == 0) { meta[5] = 0; meta[7] = 0; }  // A7 DQ: the W13 / W2 unit queues
    __syncthreads();
    for (int i = tid; i < n_entries; i += blockDim.x) {
        const int e = __ldcg(ids + i);
        if (static_cast<unsigned>(e) < static_cast<unsigned>(NE)) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid < NE) {
        const int c = s_cnt[tid];
        int r = 0;
        for (int j = 0; j < NE; ++j) {
            const int cj = s_cnt[j];
            r += (cj > c) || (cj == c && j < tid);
        }
        s_rank[tid] = r;
    }
    __syncthreads();
    if (tid == 0) {
        int order[NE];
        for (int e = 0; e < NE; ++e) order[s_rank[e]] = e;
        int n_act = 0, units = 0, pairs = 0, n_hot = 0, hunits = 0;
        for (int r = 0; r < NE; ++r) {
            const int e = order[r], c = s_cnt[e];
            if (c == 0) break;
            const bool hot = hot_min > 0 && c >= hot_min;  // ranks are sorted, so hot is a prefix
            meta[MT_E + r] = e;
            meta[MT_OFF + r] = pairs;
            meta[MT_CNT + r] = c;
            meta[MT_BASE + r] = units;
            meta[MT_HBASE + r] = hunits;
            if (hot) {
                const int hnc = (c + HNTOK - 1) / HNTOK;
                meta[MT_NC + r] = 0;
                meta[MT_HNC + r] = hnc;
                hunits += HROWB * hnc;
                ++n_hot;
            } else {
                const int nc = (c + NT - 1) / NT;
                meta[MT_NC + r] = nc;
                meta[MT_HNC + r] = 0;
                units += TILES * nc;
            }
            s_off[e] = pairs;
            pairs += c;
            ++n_act;
        }
        meta[0] = n_act;
        meta[1] = units;
        meta[2] = pairs;
        meta[3] = n_hot;
        meta[4] = hunits;
    }
    __syncthreads();
    for (int i = tid; i < n_entries; i += blockDim.x) {
        const int e = __ldcg(ids + i);
        int p = -1;
        if (static_cast<unsigned>(e) < static_cast<unsigned>(NE)) {
            p = s_off[e] + atomicAdd(&s_fill[e], 1);
            pair_tok[p] = i / TOPK;
        }
        pair_of[i] = p;
    }
    __threadfence();  // r5: meta, OV counters and pairs at L2 before any dependent grid can launch
    __syncthreads();
    pdl_trigger();
}

// Persistent grid over work units (rank, tile, chunk), chunk innermost so the chunks of a hot
// expert read the same weight tile at the same time (L2 hits). W13: weights [e][tile][warp][blk]
// [gate|up][lane] uint4, scales [e][tile][warp][blk][lane][4 B]. W2: no gate/up split, 2 B scales.
// WM: 0 wait at start (after route), 1 wait before the first activation load (after W13),
// 2 no early wait (after a hot kernel that released only after its own wait), wait at the end.
template <bool W13, int NTILES, int U, int WM, bool CA = false, bool DQX = false, int XV = 0, int XJ = 0>
__global__ void __launch_bounds__(128) gemm_kernel(
    const uint4* __restrict__ wq, const uint8_t* __restrict__ wsf, const float* __restrict__ gs,
    const __nv_bfloat16* act, const int* meta, const int* pair_tok,
    const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* out, float* partial) {
    constexpr bool DQON = (XV & 32) != 0 || (!W13 && (XV & 64) != 0);  // A7 DQ: queue-fed units
    constexpr int TP = (!W13 && (XV & 4) != 0) ? 2 : 1;  // W2T (A4): a W2 unit covers TP adjacent tiles
    constexpr int HM = W13 ? 2 : 1;                         // weight halves per block in memory
    constexpr int HALVES = W13 ? 2 : TP;                    // A tiles per block in the K loop
    constexpr int NT = 8 * NTILES;
    constexpr int SB = 2 * HM;
    constexpr long long WE = (long long)TILES * WARPS * KBW * HM * 32;
    constexpr int WTS = WARPS * KBW * HM * 32;              // uint4 per tile (next tile's words)
    constexpr int STS = WARPS * KBW * 32 * SB;              // scale bytes per tile
    constexpr long long SE = (long long)TILES * WARPS * KBW * 32 * SB;
    constexpr int ACT_LD = W13 ? D : F;
    constexpr int OUT_LD = W13 ? F : D;
    static_assert(KBW % U == 0, "U must divide KBW");

    __shared__ int s_meta[META_INTS];
    __shared__ int s_nxt;  // A7 DQ: the next unit of this CTA
    __shared__ float s_red[WARPS][HALVES * NTILES * 4][32];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;

    if constexpr (WM == 0 || WM == 4) pdl_wait();  // meta and pair_tok come from route_kernel
    if constexpr (WM == 4 || WM == 5) pdl_trigger();  // OV: W2 may start as soon as SM slots free up
    for (int i = threadIdx.x; i < META_INTS; i += 128) s_meta[i] = __ldcg(meta + i);
    __syncthreads();
    const int n_act = s_meta[0], n_units = s_meta[1] / TP;
    bool waited = WM == 0 || WM == 3 || WM == 4;
    if (WM < 4 && static_cast<int>(blockIdx.x) >= n_units) pdl_trigger();

    int u_nx = 0;  // A7 DQ
    for (int u = blockIdx.x; u < n_units; u = DQON ? u_nx : u + static_cast<int>(gridDim.x)) {
        if (WM < 4 && !DQON && u + static_cast<int>(gridDim.x) >= n_units) pdl_trigger();  // last unit of this CTA
        int r = s_meta[3];  // first cold rank
        while (r + 1 < n_act && s_meta[MT_BASE + r + 1] / TP <= u) ++r;
        const int e = s_meta[MT_E + r], nc = s_meta[MT_NC + r];
        const int o = u - s_meta[MT_BASE + r] / TP;
        const int tq = o / nc, chunk = o - tq * nc;
        const int tile = tq * TP;
        const int row0 = s_meta[MT_OFF + r] + chunk * NT;
        const int n_c = min(NT, s_meta[MT_CNT + r] - chunk * NT);

        const uint4* wp = wq + (long long)e * WE + (long long)(tile * WARPS + warp) * (KBW * HM * 32) + lane;
        const uint8_t* sp = wsf + (long long)e * SE + ((long long)(tile * WARPS + warp) * (KBW * 32) + lane) * SB;

        uint4 wb[U][HALVES];
        uint32_t sb[U];
        constexpr int XS = XJ == 0 ? U : (XJ == 3 ? 2 : 1);  // A7 XJ: x register sets
        constexpr int XL = XJ == 0 ? U : (XJ == 3 ? 1 : 0);  // x blocks loaded before the K loop
        static_assert(XJ != 3 || U % 2 == 0, "XJ 3 alternates two x sets per slot");
        uint4 xb[XS][NTILES][2];
#pragma unroll
        for (int s = 0; s < U; ++s) {
#pragma unroll
            for (int h = 0; h < HALVES; ++h) wb[s][h] = ld_stream(wp + (W13 ? (s * HALVES + h) * 32 : s * 32 + h * WTS));
            sb[s] = W13 ? ld_stream_u32(sp + s * 32 * SB) : (TP == 1 ? ld_stream_u16(sp + s * 32 * SB) :
                    (ld_stream_u16(sp + s * 32 * SB) | (ld_stream_u16(sp + s * 32 * SB + STS) << 16)));
        }
        if ((WM == 1 || WM == 5) && !waited) { pdl_wait(); waited = true; }  // W2: inter comes from the W13 grid
        if constexpr (WM == 3) {  // OV: wait for this rank's W13 units only
            if (threadIdx.x == 0) {
                const int need = TILES * nc;
                const int* cp = meta + META_INTS + r;
                for (unsigned it = 0;; ++it) {
                    int v;
                    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cp) : "memory");
                    if (v >= need) break;
                    if (it > (1u << 24)) __trap();  // a counter that never fills: fail fast, never hang
                    __nanosleep(128);
                }
            }
            __syncthreads();
        }

        const __nv_bfloat16* ap[NTILES];
        bool av[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int j = 8 * nt + g;
            av[nt] = j < n_c;
            int row = 0;
            if (av[nt]) row = W13 ? __ldcg(pair_tok + row0 + j) : (row0 + j);
            ap[nt] = act + (long long)row * ACT_LD + warp * (KBW * 64) + 16 * t;
        }
#pragma unroll
        for (int s = 0; s < XS; ++s) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                if (av[nt] && s < XL) {
                    xb[s][nt][0] = W13 ? ld_act_nc(ap[nt] + s * 64) : (CA ? ld_act_ca(ap[nt] + s * 64) : ld_act_cg(ap[nt] + s * 64));
                    xb[s][nt][1] = W13 ? ld_act_nc(ap[nt] + s * 64 + 8) : (CA ? ld_act_ca(ap[nt] + s * 64 + 8) : ld_act_cg(ap[nt] + s * 64 + 8));
                } else {
                    xb[s][nt][0] = make_uint4(0u, 0u, 0u, 0u);
                    xb[s][nt][1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        float acc[HALVES][NTILES][4];
#pragma unroll
        for (int h = 0; h < HALVES; ++h)
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[h][nt][i] = 0.f;

#pragma unroll 1
        for (int b0 = 0; b0 < KBW; b0 += U) {
#pragma unroll
            for (int s = 0; s < U; ++s) {
                const int nb = b0 + s + U;  // block loaded into this slot after it is used
                const int xi = XJ == 0 ? s : (XJ == 3 ? (s & 1) : 0);  // A7 XJ: x set of this block
                if constexpr (XJ == 1 || XJ == 2) {  // this block's x, just before its dequant
                    const int bb = b0 + s;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if (av[nt]) {
                            xb[0][nt][0] = W13 ? ld_act_nc(ap[nt] + bb * 64) : (CA ? ld_act_ca(ap[nt] + bb * 64) : ld_act_cg(ap[nt] + bb * 64));
                            xb[0][nt][1] = W13 ? ld_act_nc(ap[nt] + bb * 64 + 8) : (CA ? ld_act_ca(ap[nt] + bb * 64 + 8) : ld_act_cg(ap[nt] + bb * 64 + 8));
                            if constexpr (XJ == 2) {
                                if (t == 0 && bb + 1 < KBW) pf_l1(ap[nt] + (bb + 1) * 64);
                            }
                        }
                    }
                }
                if constexpr (XJ == 3) {  // the next block's x into the other set
                    const int bb = b0 + s + 1;
                    if (bb < KBW) {
#pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt) {
                            if (av[nt]) {
                                xb[(s + 1) & 1][nt][0] = W13 ? ld_act_nc(ap[nt] + bb * 64) : (CA ? ld_act_ca(ap[nt] + bb * 64) : ld_act_cg(ap[nt] + bb * 64));
                                xb[(s + 1) & 1][nt][1] = W13 ? ld_act_nc(ap[nt] + bb * 64 + 8) : (CA ? ld_act_ca(ap[nt] + bb * 64 + 8) : ld_act_cg(ap[nt] + bb * 64 + 8));
                            }
                        }
                    }
                }
#pragma unroll
                for (int h = 0; h < HALVES; ++h) {
                    uint32_t pg0[4], pg1[4], ph0[4], ph1[4];
                    if constexpr ((XV & 3) != 0) {
                        dq_xv<DQX, XV>(wb[s][h], sb[s], h, pg0, pg1, ph0, ph1);
                    } else {
                    uint32_t sg, sg8;
                    cs_pair(sb[s] >> (16 * h), sg, sg8);
                    dq8sel<DQX>(wb[s][h].x, sg, pg0);   // row g,     k 0..7 of the lane's 16
                    dq8sel<DQX>(wb[s][h].y, sg, pg1);   // row g,     k 8..15
                    dq8sel<DQX>(wb[s][h].z, sg8, ph0);  // row g + 8, k 0..7
                    dq8sel<DQX>(wb[s][h].w, sg8, ph1);  // row g + 8, k 8..15
                    }
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if (nt > 0 && 8 * nt >= n_c) continue;  // empty token tile (CTA-uniform)
                        mma16816(acc[h][nt], pg0[0], ph0[0], pg0[1], ph0[1], xb[xi][nt][0].x, xb[xi][nt][0].y);
                        mma16816(acc[h][nt], pg0[2], ph0[2], pg0[3], ph0[3], xb[xi][nt][0].z, xb[xi][nt][0].w);
                        mma16816(acc[h][nt], pg1[0], ph1[0], pg1[1], ph1[1], xb[xi][nt][1].x, xb[xi][nt][1].y);
                        mma16816(acc[h][nt], pg1[2], ph1[2], pg1[3], ph1[3], xb[xi][nt][1].z, xb[xi][nt][1].w);
                    }
                }
                if (nb < KBW) {
#pragma unroll
                    for (int h = 0; h < HALVES; ++h) wb[s][h] = ld_stream(wp + (W13 ? (nb * HALVES + h) * 32 : nb * 32 + h * WTS));
                    sb[s] = W13 ? ld_stream_u32(sp + nb * 32 * SB) : (TP == 1 ? ld_stream_u16(sp + nb * 32 * SB) :
                            (ld_stream_u16(sp + nb * 32 * SB) | (ld_stream_u16(sp + nb * 32 * SB + STS) << 16)));
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if constexpr (XJ == 0) if (av[nt]) {  // A7 XJ: XJ > 0 loads x in the loop head
                            xb[s][nt][0] = W13 ? ld_act_nc(ap[nt] + nb * 64) : (CA ? ld_act_ca(ap[nt] + nb * 64) : ld_act_cg(ap[nt] + nb * 64));
                            xb[s][nt][1] = W13 ? ld_act_nc(ap[nt] + nb * 64 + 8) : (CA ? ld_act_ca(ap[nt] + nb * 64 + 8) : ld_act_cg(ap[nt] + nb * 64 + 8));
                        }
                    }
                }
            }
        }

        if constexpr (DQON) {  // A7 DQ: claim the next unit; the reduction barrier publishes it
            if (threadIdx.x == 0)
                s_nxt = static_cast<int>(gridDim.x) + atomicAdd(const_cast<int*>(meta) + (W13 ? 5 : 7), 1);
        }
        // Split-K reduction over the 4 warps, then the epilogue.
#pragma unroll
        for (int h = 0; h < HALVES; ++h)
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) s_red[warp][(h * NTILES + nt) * 4 + i][lane] = acc[h][nt][i];
        __syncthreads();
        if constexpr (DQON) {
            u_nx = s_nxt;
            if (WM < 4 && u_nx >= n_units) pdl_trigger();  // this CTA's last unit
        }
        const float gsc = gs[e] * 128.0f;  // global scale, and the 2^-7 left in the fragments
        for (int nt = warp; nt < NTILES; nt += WARPS) {
            float v[HALVES][4];
#pragma unroll
            for (int h = 0; h < HALVES; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int q = (h * NTILES + nt) * 4 + i;
                    v[h][i] = (s_red[0][q][lane] + s_red[1][q][lane]) + (s_red[2][q][lane] + s_red[3][q][lane]);
                }
            const int ja = 8 * nt + 2 * t, jb = ja + 1;  // C columns 2t, 2t + 1
            const int f0 = 16 * tile + g;                 // C rows g, g + 8
            if constexpr (W13) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j = (i & 1) ? jb : ja;
                    const int f = f0 + ((i & 2) ? 8 : 0);
                    if (j < n_c) {
                        const float gt = v[0][i] * gsc, up = v[HALVES - 1][i] * gsc;
                        const float sv = gt / (1.0f + expf(-gt));
                        out[(long long)(row0 + j) * OUT_LD + f] = __float2bfloat16_rn(sv * up);
                    }
                }
            } else {
#pragma unroll
              for (int h = 0; h < HALVES; ++h) {  // W2T: tile + h
                float z[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int f = f0 + 16 * h + ((i & 2) ? 8 : 0);
                    z[i] = v[h][i] * gsc * (1.0f + __bfloat162float(nw[f]));
                    const int j = (i & 1) ? jb : ja;
                    if (j < n_c) out[(long long)(row0 + j) * OUT_LD + f] = __float2bfloat16_rn(z[i]);
                }
                float sa = z[0] * z[0] + z[2] * z[2];
                float sbb = z[1] * z[1] + z[3] * z[3];
#pragma unroll
                for (int m = 4; m < 32; m <<= 1) {
                    sa += __shfl_xor_sync(0xffffffffu, sa, m);
                    sbb += __shfl_xor_sync(0xffffffffu, sbb, m);
                }
                if (g == 0) {
                    if (ja < n_c) partial[(long long)(row0 + ja) * TILES + tile + h] = sa;
                    if (jb < n_c) partial[(long long)(row0 + jb) * TILES + tile + h] = sbb;
                }
              }
            }
        }
        if constexpr (WM >= 4) __threadfence();
        __syncthreads();
        if (WM >= 4 && threadIdx.x == 0) atomicAdd(const_cast<int*>(meta) + META_INTS + r, 1);
    }
    if (!waited) pdl_wait();  // so this grid completes only after the previous one
}

// r5: gemm_kernel with __launch_bounds__(128, MINB) (register build) and CA (W2 inter via L1).
template <bool W13, int NTILES, int U, int WM, bool CA, int MINB, bool DQX = false, int XV = 0, int XJ = 0>
__global__ void __launch_bounds__(128, MINB) gemm_kernel_mb(
    const uint4* __restrict__ wq, const uint8_t* __restrict__ wsf, const float* __restrict__ gs,
    const __nv_bfloat16* act, const int* meta, const int* pair_tok,
    const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* out, float* partial) {
    constexpr bool DQON = (XV & 32) != 0 || (!W13 && (XV & 64) != 0);  // A7 DQ: queue-fed units
    constexpr int TP = (!W13 && (XV & 4) != 0) ? 2 : 1;  // W2T (A4): a W2 unit covers TP adjacent tiles
    constexpr int HM = W13 ? 2 : 1;                         // weight halves per block in memory
    constexpr int HALVES = W13 ? 2 : TP;                    // A tiles per block in the K loop
    constexpr int NT = 8 * NTILES;
    constexpr int SB = 2 * HM;
    constexpr long long WE = (long long)TILES * WARPS * KBW * HM * 32;
    constexpr int WTS = WARPS * KBW * HM * 32;              // uint4 per tile (next tile's words)
    constexpr int STS = WARPS * KBW * 32 * SB;              // scale bytes per tile
    constexpr long long SE = (long long)TILES * WARPS * KBW * 32 * SB;
    constexpr int ACT_LD = W13 ? D : F;
    constexpr int OUT_LD = W13 ? F : D;
    static_assert(KBW % U == 0, "U must divide KBW");

    __shared__ int s_meta[META_INTS];
    __shared__ int s_nxt;  // A7 DQ: the next unit of this CTA
    __shared__ float s_red[WARPS][HALVES * NTILES * 4][32];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;

    if constexpr (WM == 0 || WM == 4) pdl_wait();  // meta and pair_tok come from route_kernel
    if constexpr (WM == 4 || WM == 5) pdl_trigger();  // OV: W2 may start as soon as SM slots free up
    for (int i = threadIdx.x; i < META_INTS; i += 128) s_meta[i] = __ldcg(meta + i);
    __syncthreads();
    const int n_act = s_meta[0], n_units = s_meta[1] / TP;
    bool waited = WM == 0 || WM == 3 || WM == 4;
    if (WM < 4 && static_cast<int>(blockIdx.x) >= n_units) pdl_trigger();

    int u_nx = 0;  // A7 DQ
    for (int u = blockIdx.x; u < n_units; u = DQON ? u_nx : u + static_cast<int>(gridDim.x)) {
        if (WM < 4 && !DQON && u + static_cast<int>(gridDim.x) >= n_units) pdl_trigger();  // last unit of this CTA
        int r = s_meta[3];  // first cold rank
        while (r + 1 < n_act && s_meta[MT_BASE + r + 1] / TP <= u) ++r;
        const int e = s_meta[MT_E + r], nc = s_meta[MT_NC + r];
        const int o = u - s_meta[MT_BASE + r] / TP;
        const int tq = o / nc, chunk = o - tq * nc;
        const int tile = tq * TP;
        const int row0 = s_meta[MT_OFF + r] + chunk * NT;
        const int n_c = min(NT, s_meta[MT_CNT + r] - chunk * NT);

        const uint4* wp = wq + (long long)e * WE + (long long)(tile * WARPS + warp) * (KBW * HM * 32) + lane;
        const uint8_t* sp = wsf + (long long)e * SE + ((long long)(tile * WARPS + warp) * (KBW * 32) + lane) * SB;

        uint4 wb[U][HALVES];
        uint32_t sb[U];
        constexpr int XS = XJ == 0 ? U : (XJ == 3 ? 2 : 1);  // A7 XJ: x register sets
        constexpr int XL = XJ == 0 ? U : (XJ == 3 ? 1 : 0);  // x blocks loaded before the K loop
        static_assert(XJ != 3 || U % 2 == 0, "XJ 3 alternates two x sets per slot");
        uint4 xb[XS][NTILES][2];
#pragma unroll
        for (int s = 0; s < U; ++s) {
#pragma unroll
            for (int h = 0; h < HALVES; ++h) wb[s][h] = ld_stream(wp + (W13 ? (s * HALVES + h) * 32 : s * 32 + h * WTS));
            sb[s] = W13 ? ld_stream_u32(sp + s * 32 * SB) : (TP == 1 ? ld_stream_u16(sp + s * 32 * SB) :
                    (ld_stream_u16(sp + s * 32 * SB) | (ld_stream_u16(sp + s * 32 * SB + STS) << 16)));
        }
        if ((WM == 1 || WM == 5) && !waited) { pdl_wait(); waited = true; }  // W2: inter comes from the W13 grid
        if constexpr (WM == 3) {  // OV: wait for this rank's W13 units only
            if (threadIdx.x == 0) {
                const int need = TILES * nc;
                const int* cp = meta + META_INTS + r;
                for (unsigned it = 0;; ++it) {
                    int v;
                    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cp) : "memory");
                    if (v >= need) break;
                    if (it > (1u << 24)) __trap();  // a counter that never fills: fail fast, never hang
                    __nanosleep(128);
                }
            }
            __syncthreads();
        }

        const __nv_bfloat16* ap[NTILES];
        bool av[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int j = 8 * nt + g;
            av[nt] = j < n_c;
            int row = 0;
            if (av[nt]) row = W13 ? __ldcg(pair_tok + row0 + j) : (row0 + j);
            ap[nt] = act + (long long)row * ACT_LD + warp * (KBW * 64) + 16 * t;
        }
#pragma unroll
        for (int s = 0; s < XS; ++s) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                if (av[nt] && s < XL) {
                    xb[s][nt][0] = W13 ? ld_act_nc(ap[nt] + s * 64) : (CA ? ld_act_ca(ap[nt] + s * 64) : ld_act_cg(ap[nt] + s * 64));
                    xb[s][nt][1] = W13 ? ld_act_nc(ap[nt] + s * 64 + 8) : (CA ? ld_act_ca(ap[nt] + s * 64 + 8) : ld_act_cg(ap[nt] + s * 64 + 8));
                } else {
                    xb[s][nt][0] = make_uint4(0u, 0u, 0u, 0u);
                    xb[s][nt][1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        float acc[HALVES][NTILES][4];
#pragma unroll
        for (int h = 0; h < HALVES; ++h)
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[h][nt][i] = 0.f;

#pragma unroll 1
        for (int b0 = 0; b0 < KBW; b0 += U) {
#pragma unroll
            for (int s = 0; s < U; ++s) {
                const int nb = b0 + s + U;  // block loaded into this slot after it is used
                const int xi = XJ == 0 ? s : (XJ == 3 ? (s & 1) : 0);  // A7 XJ: x set of this block
                if constexpr (XJ == 1 || XJ == 2) {  // this block's x, just before its dequant
                    const int bb = b0 + s;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if (av[nt]) {
                            xb[0][nt][0] = W13 ? ld_act_nc(ap[nt] + bb * 64) : (CA ? ld_act_ca(ap[nt] + bb * 64) : ld_act_cg(ap[nt] + bb * 64));
                            xb[0][nt][1] = W13 ? ld_act_nc(ap[nt] + bb * 64 + 8) : (CA ? ld_act_ca(ap[nt] + bb * 64 + 8) : ld_act_cg(ap[nt] + bb * 64 + 8));
                            if constexpr (XJ == 2) {
                                if (t == 0 && bb + 1 < KBW) pf_l1(ap[nt] + (bb + 1) * 64);
                            }
                        }
                    }
                }
                if constexpr (XJ == 3) {  // the next block's x into the other set
                    const int bb = b0 + s + 1;
                    if (bb < KBW) {
#pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt) {
                            if (av[nt]) {
                                xb[(s + 1) & 1][nt][0] = W13 ? ld_act_nc(ap[nt] + bb * 64) : (CA ? ld_act_ca(ap[nt] + bb * 64) : ld_act_cg(ap[nt] + bb * 64));
                                xb[(s + 1) & 1][nt][1] = W13 ? ld_act_nc(ap[nt] + bb * 64 + 8) : (CA ? ld_act_ca(ap[nt] + bb * 64 + 8) : ld_act_cg(ap[nt] + bb * 64 + 8));
                            }
                        }
                    }
                }
#pragma unroll
                for (int h = 0; h < HALVES; ++h) {
                    uint32_t pg0[4], pg1[4], ph0[4], ph1[4];
                    if constexpr ((XV & 3) != 0) {
                        dq_xv<DQX, XV>(wb[s][h], sb[s], h, pg0, pg1, ph0, ph1);
                    } else {
                    uint32_t sg, sg8;
                    cs_pair(sb[s] >> (16 * h), sg, sg8);
                    dq8sel<DQX>(wb[s][h].x, sg, pg0);   // row g,     k 0..7 of the lane's 16
                    dq8sel<DQX>(wb[s][h].y, sg, pg1);   // row g,     k 8..15
                    dq8sel<DQX>(wb[s][h].z, sg8, ph0);  // row g + 8, k 0..7
                    dq8sel<DQX>(wb[s][h].w, sg8, ph1);  // row g + 8, k 8..15
                    }
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if (nt > 0 && 8 * nt >= n_c) continue;  // empty token tile (CTA-uniform)
                        mma16816(acc[h][nt], pg0[0], ph0[0], pg0[1], ph0[1], xb[xi][nt][0].x, xb[xi][nt][0].y);
                        mma16816(acc[h][nt], pg0[2], ph0[2], pg0[3], ph0[3], xb[xi][nt][0].z, xb[xi][nt][0].w);
                        mma16816(acc[h][nt], pg1[0], ph1[0], pg1[1], ph1[1], xb[xi][nt][1].x, xb[xi][nt][1].y);
                        mma16816(acc[h][nt], pg1[2], ph1[2], pg1[3], ph1[3], xb[xi][nt][1].z, xb[xi][nt][1].w);
                    }
                }
                if (nb < KBW) {
#pragma unroll
                    for (int h = 0; h < HALVES; ++h) wb[s][h] = ld_stream(wp + (W13 ? (nb * HALVES + h) * 32 : nb * 32 + h * WTS));
                    sb[s] = W13 ? ld_stream_u32(sp + nb * 32 * SB) : (TP == 1 ? ld_stream_u16(sp + nb * 32 * SB) :
                            (ld_stream_u16(sp + nb * 32 * SB) | (ld_stream_u16(sp + nb * 32 * SB + STS) << 16)));
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        if constexpr (XJ == 0) if (av[nt]) {  // A7 XJ: XJ > 0 loads x in the loop head
                            xb[s][nt][0] = W13 ? ld_act_nc(ap[nt] + nb * 64) : (CA ? ld_act_ca(ap[nt] + nb * 64) : ld_act_cg(ap[nt] + nb * 64));
                            xb[s][nt][1] = W13 ? ld_act_nc(ap[nt] + nb * 64 + 8) : (CA ? ld_act_ca(ap[nt] + nb * 64 + 8) : ld_act_cg(ap[nt] + nb * 64 + 8));
                        }
                    }
                }
            }
        }

        if constexpr (DQON) {  // A7 DQ: claim the next unit; the reduction barrier publishes it
            if (threadIdx.x == 0)
                s_nxt = static_cast<int>(gridDim.x) + atomicAdd(const_cast<int*>(meta) + (W13 ? 5 : 7), 1);
        }
        // Split-K reduction over the 4 warps, then the epilogue.
#pragma unroll
        for (int h = 0; h < HALVES; ++h)
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) s_red[warp][(h * NTILES + nt) * 4 + i][lane] = acc[h][nt][i];
        __syncthreads();
        if constexpr (DQON) {
            u_nx = s_nxt;
            if (WM < 4 && u_nx >= n_units) pdl_trigger();  // this CTA's last unit
        }
        const float gsc = gs[e] * 128.0f;  // global scale, and the 2^-7 left in the fragments
        for (int nt = warp; nt < NTILES; nt += WARPS) {
            float v[HALVES][4];
#pragma unroll
            for (int h = 0; h < HALVES; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int q = (h * NTILES + nt) * 4 + i;
                    v[h][i] = (s_red[0][q][lane] + s_red[1][q][lane]) + (s_red[2][q][lane] + s_red[3][q][lane]);
                }
            const int ja = 8 * nt + 2 * t, jb = ja + 1;  // C columns 2t, 2t + 1
            const int f0 = 16 * tile + g;                 // C rows g, g + 8
            if constexpr (W13) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j = (i & 1) ? jb : ja;
                    const int f = f0 + ((i & 2) ? 8 : 0);
                    if (j < n_c) {
                        const float gt = v[0][i] * gsc, up = v[HALVES - 1][i] * gsc;
                        const float sv = gt / (1.0f + expf(-gt));
                        out[(long long)(row0 + j) * OUT_LD + f] = __float2bfloat16_rn(sv * up);
                    }
                }
            } else {
#pragma unroll
              for (int h = 0; h < HALVES; ++h) {  // W2T: tile + h
                float z[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int f = f0 + 16 * h + ((i & 2) ? 8 : 0);
                    z[i] = v[h][i] * gsc * (1.0f + __bfloat162float(nw[f]));
                    const int j = (i & 1) ? jb : ja;
                    if (j < n_c) out[(long long)(row0 + j) * OUT_LD + f] = __float2bfloat16_rn(z[i]);
                }
                float sa = z[0] * z[0] + z[2] * z[2];
                float sbb = z[1] * z[1] + z[3] * z[3];
#pragma unroll
                for (int m = 4; m < 32; m <<= 1) {
                    sa += __shfl_xor_sync(0xffffffffu, sa, m);
                    sbb += __shfl_xor_sync(0xffffffffu, sbb, m);
                }
                if (g == 0) {
                    if (ja < n_c) partial[(long long)(row0 + ja) * TILES + tile + h] = sa;
                    if (jb < n_c) partial[(long long)(row0 + jb) * TILES + tile + h] = sbb;
                }
              }
            }
        }
        if constexpr (WM >= 4) __threadfence();
        __syncthreads();
        if (WM >= 4 && threadIdx.x == 0) atomicAdd(const_cast<int*>(meta) + META_INTS + r, 1);
    }
    if (!waited) pdl_wait();  // so this grid completes only after the previous one
}

// ===== opus_mc_ft1 (worker A6): T = 1 cold MoE, W13 and W2 units in one persistent grid =====
#ifndef FT_MARK
#define FT_MARK(kind, k, which)
#endif
// Each CTA runs its W13 units (cfg 55's gemm_kernel_mb body: NTILES 1, U 4), then the W2 units of the same unit
// list. A W2 unit loads P2 of its 16 K blocks of words and scales into registers BEFORE it waits on its rank's W13
// counter; after the wait each warp copies its 1024-wide slice of the expert's inter row (T = 1: one token per
// expert, so n_c is 1) to shared memory. Dequant, MMA order and split-K sums are cfg 55's, so every output bit
// matches. A CTA waits only after all of its own W13 units, and the grid is sized to be co-resident.
// REV: CTA c takes the W2 units G-1-c, 2G-1-c, ... (G = grid), so the CTAs that ran fewer W13 units (the last ones)
// take the first W2 units, whose ranks finish first.
template <int MINB, int XV, bool EARLY, int P2, bool REV>
__global__ void __launch_bounds__(128, MINB) ft1_kernel(
    const uint4* __restrict__ w13, const uint8_t* __restrict__ s13, const float* __restrict__ g13,
    const uint4* __restrict__ w2, const uint8_t* __restrict__ s2, const float* __restrict__ g2,
    const __nv_bfloat16* x, const int* meta, const int* pair_tok, const __nv_bfloat16* __restrict__ nw,
    __nv_bfloat16* inter, __nv_bfloat16* zbuf, float* partial) {
    constexpr int U = 4;
    constexpr long long WE13 = (long long)TILES * WARPS * KBW * 2 * 32;  // uint4 per expert
    constexpr long long SE13 = (long long)TILES * WARPS * KBW * 32 * 4;  // scale bytes per expert
    constexpr long long WE2 = (long long)TILES * WARPS * KBW * 32;
    constexpr long long SE2 = (long long)TILES * WARPS * KBW * 32 * 2;
    static_assert(KBW % U == 0 && P2 >= 2 && P2 <= KBW && KBW % P2 == 0 && P2 % 2 == 0, "K blocks");

    __shared__ int s_meta[META_INTS];
    __shared__ __align__(16) float s_buf[WARPS * KBW * 64 / 2];  // split-K sums, or the W2 inter slices (bf16)
    float (*s_red)[8][32] = reinterpret_cast<float (*)[8][32]>(s_buf);

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;

    if constexpr (!EARLY) pdl_wait();  // meta comes from route_kernel in this stream
    for (int i = threadIdx.x; i < META_INTS; i += 128) s_meta[i] = __ldcg(meta + i);
    __syncthreads();
    const int n_act = s_meta[0], n_units = s_meta[1];
    bool waited = !EARLY;
    if (static_cast<int>(blockIdx.x) >= n_units) pdl_trigger();
    int k_ = -1;

    for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
        ++k_;
        FT_MARK(0, k_, 0);
        int r = s_meta[3];  // first cold rank
        while (r + 1 < n_act && s_meta[MT_BASE + r + 1] <= u) ++r;
        const int e = s_meta[MT_E + r], nc = s_meta[MT_NC + r];
        const int o = u - s_meta[MT_BASE + r];
        const int tile = o / nc, chunk = o - tile * nc;
        const int row0 = s_meta[MT_OFF + r] + chunk * 8;
        const int n_c = min(8, s_meta[MT_CNT + r] - chunk * 8);
        const uint4* wp = w13 + (long long)e * WE13 + (long long)(tile * WARPS + warp) * (KBW * 2 * 32) + lane;
        const uint8_t* sp = s13 + (long long)e * SE13 + ((long long)(tile * WARPS + warp) * (KBW * 32) + lane) * 4;
        uint4 wb[U][2];
        uint32_t sb[U];
        uint4 xb[U][2];
#pragma unroll
        for (int s = 0; s < U; ++s) {
#pragma unroll
            for (int h = 0; h < 2; ++h) wb[s][h] = ld_stream(wp + (s * 2 + h) * 32);
            sb[s] = ld_stream_u32(sp + s * 32 * 4);
        }
        if (!waited) { pdl_wait(); waited = true; }  // x comes from the previous grid
        FT_MARK(0, k_, 1);
        const bool av = g < n_c;
        int row = 0;
        if (av) row = __ldcg(pair_tok + row0 + g);
        const __nv_bfloat16* ap = x + (long long)row * D + warp * (KBW * 64) + 16 * t;
#pragma unroll
        for (int s = 0; s < U; ++s) {
            if (av) {
                xb[s][0] = ld_act_nc(ap + s * 64);
                xb[s][1] = ld_act_nc(ap + s * 64 + 8);
            } else {
                xb[s][0] = make_uint4(0u, 0u, 0u, 0u);
                xb[s][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        float acc[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][i] = 0.f;
#pragma unroll 1
        for (int b0 = 0; b0 < KBW; b0 += U) {
#pragma unroll
            for (int s = 0; s < U; ++s) {
                const int nb = b0 + s + U;  // block loaded into this slot after it is used
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t pg0[4], pg1[4], ph0[4], ph1[4];
                    dq_xv<false, XV>(wb[s][h], sb[s], h, pg0, pg1, ph0, ph1);
                    mma16816(acc[h], pg0[0], ph0[0], pg0[1], ph0[1], xb[s][0].x, xb[s][0].y);
                    mma16816(acc[h], pg0[2], ph0[2], pg0[3], ph0[3], xb[s][0].z, xb[s][0].w);
                    mma16816(acc[h], pg1[0], ph1[0], pg1[1], ph1[1], xb[s][1].x, xb[s][1].y);
                    mma16816(acc[h], pg1[2], ph1[2], pg1[3], ph1[3], xb[s][1].z, xb[s][1].w);
                }
                if (nb < KBW) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) wb[s][h] = ld_stream(wp + (nb * 2 + h) * 32);
                    sb[s] = ld_stream_u32(sp + nb * 32 * 4);
                    if (av) {
                        xb[s][0] = ld_act_nc(ap + nb * 64);
                        xb[s][1] = ld_act_nc(ap + nb * 64 + 8);
                    }
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i) s_red[warp][h * 4 + i][lane] = acc[h][i];
        __syncthreads();
        const float gsc = g13[e] * 128.0f;  // global scale, and the 2^-7 left in the fragments
        if (warp == 0) {
            float v[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int q = h * 4 + i;
                    v[h][i] = (s_red[0][q][lane] + s_red[1][q][lane]) + (s_red[2][q][lane] + s_red[3][q][lane]);
                }
            const int ja = 2 * t, jb = ja + 1;  // C columns 2t, 2t + 1
            const int f0 = 16 * tile + g;        // C rows g, g + 8
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j = (i & 1) ? jb : ja;
                const int f = f0 + ((i & 2) ? 8 : 0);
                if (j < n_c) {
                    const float gt = v[0][i] * gsc, up = v[1][i] * gsc;
                    const float sv = gt / (1.0f + expf(-gt));
                    inter[(long long)(row0 + j) * F + f] = __float2bfloat16_rn(sv * up);
                }
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(const_cast<int*>(meta) + META_INTS + r, 1);
        FT_MARK(0, k_, 2);
    }

    int k2 = -1;
    const int u2 = REV ? static_cast<int>(gridDim.x - 1u - blockIdx.x) : static_cast<int>(blockIdx.x);
    if (REV && u2 >= n_units && static_cast<int>(blockIdx.x) < n_units) pdl_trigger();  // W13 units only
    for (int u = u2; u < n_units; u += gridDim.x) {
        ++k2;
        FT_MARK(1, k2, 0);
        if (u + static_cast<int>(gridDim.x) >= n_units) pdl_trigger();  // last unit of this CTA
        int r = s_meta[3];
        while (r + 1 < n_act && s_meta[MT_BASE + r + 1] <= u) ++r;
        const int e = s_meta[MT_E + r], nc = s_meta[MT_NC + r];
        const int o = u - s_meta[MT_BASE + r];
        const int tile = o / nc, chunk = o - tile * nc;
        const int row0 = s_meta[MT_OFF + r] + chunk * 8;
        const int n_c = min(8, s_meta[MT_CNT + r] - chunk * 8);
        const uint4* wp = w2 + (long long)e * WE2 + (long long)(tile * WARPS + warp) * (KBW * 32) + lane;
        const uint8_t* sp = s2 + (long long)e * SE2 + ((long long)(tile * WARPS + warp) * (KBW * 32) + lane) * 2;
        uint4 wb[P2];
        uint32_t sb[P2 / 2];  // scale pairs of blocks 2i (low half) and 2i + 1 (high half)
#pragma unroll
        for (int b = 0; b < P2; ++b) wb[b] = ld_stream(wp + b * 32);
#pragma unroll
        for (int b = 0; b < P2; b += 2) sb[b / 2] = ld_stream_u16(sp + b * 64) | (ld_stream_u16(sp + (b + 1) * 64) << 16);
        if (threadIdx.x == 0) {  // wait for this rank's W13 units
            const int need = TILES * nc;
            const int* cp = meta + META_INTS + r;
            for (unsigned it = 0;; ++it) {
                int v;
                asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cp) : "memory");
                if (v >= need) break;
                if (it > (1u << 24)) __trap();  // a counter that never fills: fail fast, never hang
                __nanosleep(128);
            }
        }
        __syncthreads();
        __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(s_buf) + warp * (KBW * 64);
        {
            const __nv_bfloat16* src = inter + (long long)row0 * F + warp * (KBW * 64);
#pragma unroll
            for (int q = 0; q < KBW * 64 / 256; ++q)
                *reinterpret_cast<uint4*>(xs + 8 * (lane + 32 * q)) = ld_act_cg(src + 8 * (lane + 32 * q));
        }
        __syncwarp();
        FT_MARK(1, k2, 1);
        const uint32_t xa = static_cast<uint32_t>(__cvta_generic_to_shared(xs + 16 * t));
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int b = 0; b < KBW; ++b) {
            uint32_t pg0[4], pg1[4], ph0[4], ph1[4];
            dq_xv<false, XV>(wb[b % P2], sb[(b % P2) / 2], b & 1, pg0, pg1, ph0, ph1);
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < n_c) {
                x0 = lds128(xa + b * 128);
                x1 = lds128(xa + b * 128 + 16);
            }
            mma16816(acc, pg0[0], ph0[0], pg0[1], ph0[1], x0.x, x0.y);
            mma16816(acc, pg0[2], ph0[2], pg0[3], ph0[3], x0.z, x0.w);
            mma16816(acc, pg1[0], ph1[0], pg1[1], ph1[1], x1.x, x1.y);
            mma16816(acc, pg1[2], ph1[2], pg1[3], ph1[3], x1.z, x1.w);
            if (b + P2 < KBW) {
                wb[b % P2] = ld_stream(wp + (b + P2) * 32);
                if (b & 1)
                    sb[(b % P2) / 2] = ld_stream_u16(sp + (b - 1 + P2) * 64) | (ld_stream_u16(sp + (b + P2) * 64) << 16);
            }
        }
        __syncthreads();  // every warp is done with its inter slice: s_buf holds the split-K sums next
#pragma unroll
        for (int i = 0; i < 4; ++i) s_red[warp][i][lane] = acc[i];
        __syncthreads();
        const float gsc = g2[e] * 128.0f;
        if (warp == 0) {
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = (s_red[0][i][lane] + s_red[1][i][lane]) + (s_red[2][i][lane] + s_red[3][i][lane]);
            const int ja = 2 * t, jb = ja + 1;
            const int f0 = 16 * tile + g;
            float z[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int f = f0 + ((i & 2) ? 8 : 0);
                z[i] = v[i] * gsc * (1.0f + __bfloat162float(nw[f]));
                const int j = (i & 1) ? jb : ja;
                if (j < n_c) zbuf[(long long)(row0 + j) * D + f] = __float2bfloat16_rn(z[i]);
            }
            float sa = z[0] * z[0] + z[2] * z[2];
            float sbb = z[1] * z[1] + z[3] * z[3];
#pragma unroll
            for (int m = 4; m < 32; m <<= 1) {
                sa += __shfl_xor_sync(0xffffffffu, sa, m);
                sbb += __shfl_xor_sync(0xffffffffu, sbb, m);
            }
            if (g == 0) {
                if (ja < n_c) partial[(long long)(row0 + ja) * TILES + tile] = sa;
                if (jb < n_c) partial[(long long)(row0 + jb) * TILES + tile] = sbb;
            }
        }
        __syncthreads();
        FT_MARK(1, k2, 2);
    }
    if (!waited) pdl_wait();  // so this grid completes only after the previous one
}

// Hot experts (>= hot_min tokens): unit = (hot rank, block of 4 tiles, chunk of <= 32 tokens),
// chunk innermost. Each warp owns one tile over the full K, so the 4 warps share the chunk's
// activations, which cp.async stages through shared memory (HS stages, padded rows).
template <bool W13, int U, int WM>
__global__ void __launch_bounds__(128) hot_kernel(
    const uint4* __restrict__ wq, const uint8_t* __restrict__ wsf, const float* __restrict__ gs,
    const __nv_bfloat16* act, const int* meta, const int* pair_tok,
    const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* out, float* partial) {
    constexpr int HALVES = W13 ? 2 : 1;
    constexpr int SB = 2 * HALVES;
    constexpr int NTL = HNT / 8;
    constexpr long long WE = (long long)TILES * WARPS * KBW * HALVES * 32;
    constexpr long long SE = (long long)TILES * WARPS * KBW * 32 * SB;
    constexpr int ACT_LD = W13 ? D : F;
    constexpr int OUT_LD = W13 ? F : D;
    constexpr int KB = WARPS * KBW;
    constexpr int STAGE_BYTES = HNT * XLD * 2;
    static_assert(KB % U == 0, "U must divide 64");

    __shared__ int s_meta[META_INTS];
    __shared__ __align__(16) __nv_bfloat16 s_x[HS * HNT * XLD];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;

    if constexpr (WM == 0) pdl_wait();
    for (int i = tid; i < META_INTS; i += 128) s_meta[i] = __ldcg(meta + i);
    __syncthreads();
    const int n_hot = s_meta[3], n_units = s_meta[4];
    bool waited = WM == 0;
    if (static_cast<int>(blockIdx.x) >= n_units) {
        if (!waited) pdl_wait();  // dependents may rely on this grid having waited
        pdl_trigger();
        return;
    }
    const uint32_t sx = static_cast<uint32_t>(__cvta_generic_to_shared(s_x));

    for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
        int r = 0;
        while (r + 1 < n_hot && s_meta[MT_HBASE + r + 1] <= u) ++r;
        const int e = s_meta[MT_E + r], hnc = s_meta[MT_HNC + r];
        const int o = u - s_meta[MT_HBASE + r];
        const int rb = o / hnc, chunk = o - rb * hnc;
        const int row0 = s_meta[MT_OFF + r] + chunk * HNT;
        const int n_c = min(HNT, s_meta[MT_CNT + r] - chunk * HNT);
        const int tile = rb * WARPS + warp;

        const uint4* wp = wq + (long long)e * WE + (long long)tile * (KB * HALVES * 32) + lane;
        const uint8_t* sp = wsf + (long long)e * SE + ((long long)tile * (KB * 32) + lane) * SB;

        uint4 wb[U][HALVES];
        uint32_t sb[U];
#pragma unroll
        for (int s = 0; s < U; ++s) {
#pragma unroll
            for (int h = 0; h < HALVES; ++h) wb[s][h] = ld_stream(wp + (s * HALVES + h) * 32);
            sb[s] = W13 ? ld_stream_u32(sp + s * 32 * SB) : ld_stream_u16(sp + s * 32 * SB);
        }
        if (!waited) { pdl_wait(); waited = true; }
        if (u + static_cast<int>(gridDim.x) >= n_units) pdl_trigger();

        // Activation copies: each thread moves 2 x 16 B per block (tokens tid/8 and tid/8 + 16).
        const int j0 = tid >> 3, j1 = j0 + 16, c16 = tid & 7;
        const bool v0 = j0 < n_c, v1 = j1 < n_c;
        int a0 = row0, a1 = row0;
        if constexpr (W13) {
            a0 = __ldcg(pair_tok + row0 + (v0 ? j0 : 0));
            a1 = __ldcg(pair_tok + row0 + (v1 ? j1 : 0));
        } else {
            a0 = row0 + (v0 ? j0 : 0);
            a1 = row0 + (v1 ? j1 : 0);
        }
        const __nv_bfloat16* src0 = act + (long long)a0 * ACT_LD + c16 * 8;
        const __nv_bfloat16* src1 = act + (long long)a1 * ACT_LD + c16 * 8;
        const uint32_t dst0 = sx + static_cast<uint32_t>((j0 * XLD + c16 * 8) * 2);
        const uint32_t dst1 = sx + static_cast<uint32_t>((j1 * XLD + c16 * 8) * 2);
#pragma unroll
        for (int s = 0; s < HS - 1; ++s) {
            cp_async16(dst0 + s * STAGE_BYTES, src0 + s * 64, v0 ? 16 : 0);
            cp_async16(dst1 + s * STAGE_BYTES, src1 + s * 64, v1 ? 16 : 0);
            cp_async_commit();
        }

        float acc[HALVES][NTL][4];
#pragma unroll
        for (int h = 0; h < HALVES; ++h)
#pragma unroll
            for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[h][nt][i] = 0.f;

#pragma unroll 1
        for (int b0 = 0; b0 < KB; b0 += U) {
#pragma unroll
            for (int s = 0; s < U; ++s) {
                const int b = b0 + s;
                cp_async_wait<HS - 2>();
                __syncthreads();  // block b is staged; every warp is done with block b - 1
                {
                    const int nb = b + HS - 1;
                    if (nb < KB) {
                        const int st = nb % HS;
                        cp_async16(dst0 + st * STAGE_BYTES, src0 + nb * 64, v0 ? 16 : 0);
                        cp_async16(dst1 + st * STAGE_BYTES, src1 + nb * 64, v1 ? 16 : 0);
                    }
                    cp_async_commit();
                }
                uint32_t pa[HALVES][4][4];
#pragma unroll
                for (int h = 0; h < HALVES; ++h) {
                    uint32_t sg, sg8;
                    cs_pair(sb[s] >> (16 * h), sg, sg8);
                    dequant8(wb[s][h].x, sg, pa[h][0]);
                    dequant8(wb[s][h].y, sg, pa[h][1]);
                    dequant8(wb[s][h].z, sg8, pa[h][2]);
                    dequant8(wb[s][h].w, sg8, pa[h][3]);
                }
                if (b + U < KB) {
#pragma unroll
                    for (int h = 0; h < HALVES; ++h) wb[s][h] = ld_stream(wp + ((b + U) * HALVES + h) * 32);
                    sb[s] = W13 ? ld_stream_u32(sp + (b + U) * 32 * SB) : ld_stream_u16(sp + (b + U) * 32 * SB);
                }
                const uint32_t xs = sx + static_cast<uint32_t>((b % HS) * STAGE_BYTES);
#pragma unroll
                for (int nt = 0; nt < NTL; ++nt) {
                    if (nt > 0 && 8 * nt >= n_c) continue;
                    const uint32_t xa = xs + static_cast<uint32_t>(((8 * nt + g) * XLD + 16 * t) * 2);
                    const uint4 x0 = lds128(xa);
                    const uint4 x1 = lds128(xa + 16);
#pragma unroll
                    for (int h = 0; h < HALVES; ++h) {
                        mma16816(acc[h][nt], pa[h][0][0], pa[h][2][0], pa[h][0][1], pa[h][2][1], x0.x, x0.y);
                        mma16816(acc[h][nt], pa[h][0][2], pa[h][2][2], pa[h][0][3], pa[h][2][3], x0.z, x0.w);
                        mma16816(acc[h][nt], pa[h][1][0], pa[h][3][0], pa[h][1][1], pa[h][3][1], x1.x, x1.y);
                        mma16816(acc[h][nt], pa[h][1][2], pa[h][3][2], pa[h][1][3], pa[h][3][3], x1.z, x1.w);
                    }
                }
            }
        }
        cp_async_wait<0>();

        const float gsc = gs[e] * 128.0f;
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) {
            if (8 * nt >= n_c) continue;
            const int ja = 8 * nt + 2 * t, jb = ja + 1;
            const int f0 = 16 * tile + g;
            if constexpr (W13) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j = (i & 1) ? jb : ja;
                    const int f = f0 + ((i & 2) ? 8 : 0);
                    if (j < n_c) {
                        const float gt = acc[0][nt][i] * gsc, up = acc[HALVES - 1][nt][i] * gsc;
                        const float sv = gt / (1.0f + expf(-gt));
                        out[(long long)(row0 + j) * OUT_LD + f] = __float2bfloat16_rn(sv * up);
                    }
                }
            } else {
                float z[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int f = f0 + ((i & 2) ? 8 : 0);
                    z[i] = acc[0][nt][i] * gsc * (1.0f + __bfloat162float(nw[f]));
                    const int j = (i & 1) ? jb : ja;
                    if (j < n_c) out[(long long)(row0 + j) * OUT_LD + f] = __float2bfloat16_rn(z[i]);
                }
                float sa = z[0] * z[0] + z[2] * z[2];
                float sbb = z[1] * z[1] + z[3] * z[3];
#pragma unroll
                for (int m = 4; m < 32; m <<= 1) {
                    sa += __shfl_xor_sync(0xffffffffu, sa, m);
                    sbb += __shfl_xor_sync(0xffffffffu, sbb, m);
                }
                if (g == 0) {
                    if (ja < n_c) partial[(long long)(row0 + ja) * TILES + tile] = sa;
                    if (jb < n_c) partial[(long long)(row0 + jb) * TILES + tile] = sbb;
                }
            }
        }
        __syncthreads();  // the next unit refills s_x
    }
}

// grid (T, 4), 128 threads x 8 columns.
__global__ void __launch_bounds__(128) finalize_kernel(const __nv_bfloat16* zbuf, const float* partial,
                                                       const int* pair_of, const float* tw,
                                                       __nv_bfloat16* out) {
    __shared__ float s_coef[TOPK];
    __shared__ int s_pair[TOPK];
    const int tok = blockIdx.x, part = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    pdl_trigger();  // dependents only preload weights before their own wait
    pdl_wait();
    for (int s = warp; s < TOPK; s += WARPS) {
        const int p = __ldcg(pair_of + tok * TOPK + s);
        float coef = 0.f;
        if (p >= 0) {
            float sum = 0.f;
            for (int i = lane; i < TILES; i += 32) sum += __ldcg(partial + (long long)p * TILES + i);
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
            coef = __ldcg(tw + tok * TOPK + s) * rsqrtf(sum * (1.0f / D) + 1e-8f);
        }
        if (lane == 0) { s_coef[s] = coef; s_pair[s] = p; }
    }
    __syncthreads();
    const int c = part * 1024 + threadIdx.x * 8;
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = 0.f;
    for (int s = 0; s < TOPK; ++s) {
        const int p = s_pair[s];
        if (p < 0) continue;
        const float cf = s_coef[s];
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(zbuf + (long long)p * D + c));
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[2 * i] += cf * __uint_as_float(w[i] << 16);
            a[2 * i + 1] += cf * __uint_as_float(w[i] & 0xFFFF0000u);
        }
    }
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 hv = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
        o[i] = *reinterpret_cast<const uint32_t*>(&hv);
    }
    *reinterpret_cast<uint4*>(out + (long long)tok * D + c) = make_uint4(o[0], o[1], o[2], o[3]);
}

// r5: W13K / W2K = 0: gemm_kernel's own build; > 0: gemm_kernel_mb with that many min blocks per SM.
// A7 XJ: per-grid x modes (XJ < 16: both grids; >= 16: W13 (XJ >> 2) & 3, W2 XJ & 3).
constexpr int xj13(int v) { return v < 16 ? v : ((v >> 2) & 3); }
constexpr int xj2(int v) { return v < 16 ? v : (v & 3); }

template <int NTILES, int U, int U2, bool HOT, int HU, int HU2, bool OV = false, int W13K = 0, int OVW = 4,
          bool CA = false, int W2K = 0, bool DQX = false, int XV = 0, int XJ = 0>
int64_t forward_t(int T, const int* ids, const float* tw, const __nv_bfloat16* x,
                  const uint4* w13, const uint8_t* s13, const float* g13,
                  const uint4* w2, const uint8_t* s2, const float* g2, const __nv_bfloat16* nw,
                  int* meta, int* pair_tok, int* pair_of, __nv_bfloat16* inter,
                  __nv_bfloat16* zbuf, float* partial, __nv_bfloat16* out,
                  int grid13, int grid2, cudaStream_t st, int nstages,
                  int gridh13, int gridh2, int hot_min, int first) {
    static_assert(!(DQX && HOT), "DQX words are read by the cold gemm kernels only");
    static_assert(!(XV != 0 && HOT), "x2 words / scales are read by the cold gemm kernels only");
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.stream = st;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cfg.dynamicSmemBytes = 0;

    cudaError_t e = cudaSuccess;
    if (first <= 1) {  // first == 2: route_kernel already ran (e.g. on the router's stream)
        cfg.gridDim = dim3(1u, 1u, 1u);
        cfg.blockDim = dim3(1024u, 1u, 1u);
        e = cudaLaunchKernelEx(&cfg, route_kernel<8 * NTILES, HNT, OV>, (const int*)ids, T * TOPK,
                               HOT ? hot_min : 0, meta, pair_tok, pair_of);
        if (e != cudaSuccess) { cudaGetLastError(); return 1000 + (int64_t)e; }
    }
    if (nstages < 2) return 0;

    cfg.blockDim = dim3(128u, 1u, 1u);
    if (HOT) {
        cfg.gridDim = dim3((unsigned)gridh13, 1u, 1u);
        e = cudaLaunchKernelEx(&cfg, hot_kernel<true, HU, 0>, w13, s13, g13, x, (const int*)meta,
                               (const int*)pair_tok, nw, inter, partial);
        if (e != cudaSuccess) { cudaGetLastError(); return 1500 + (int64_t)e; }
    }
    cfg.gridDim = dim3((unsigned)grid13, 1u, 1u);
    if constexpr (OV) {
        if (first == 2) {
            if constexpr (W13K > 0) e = cudaLaunchKernelEx(&cfg, gemm_kernel_mb<true, NTILES, U, OVW, false, W13K, DQX, XV, xj13(XJ)>, w13, s13,
                                                      g13, x, (const int*)meta, (const int*)pair_tok, nw, inter, partial);
            else e = cudaLaunchKernelEx(&cfg, gemm_kernel<true, NTILES, U, OVW, false, DQX, XV, xj13(XJ)>, w13, s13, g13, x, (const int*)meta,
                                        (const int*)pair_tok, nw, inter, partial);
        }
        else e = cudaLaunchKernelEx(&cfg, gemm_kernel<true, NTILES, U, 4, false, DQX, XV, xj13(XJ)>, w13, s13, g13, x, (const int*)meta,
                                    (const int*)pair_tok, nw, inter, partial);
    } else if (first == 2 && !HOT) {  // meta is complete (stream edge): preload weights, then wait
        e = cudaLaunchKernelEx(&cfg, gemm_kernel<true, NTILES, U, 1, false, DQX, XV, xj13(XJ)>, w13, s13, g13, x, (const int*)meta,
                               (const int*)pair_tok, nw, inter, partial);
    } else {
        e = cudaLaunchKernelEx(&cfg, gemm_kernel<true, NTILES, U, HOT ? 2 : 0, false, DQX, XV, xj13(XJ)>, w13, s13, g13, x, (const int*)meta,
                               (const int*)pair_tok, nw, inter, partial);
    }
    if (e != cudaSuccess) { cudaGetLastError(); return 2000 + (int64_t)e; }
    if (nstages < 3) return 0;

    if (HOT) {
        cfg.gridDim = dim3((unsigned)gridh2, 1u, 1u);
        e = cudaLaunchKernelEx(&cfg, hot_kernel<false, HU2, 1>, w2, s2, g2, (const __nv_bfloat16*)inter,
                               (const int*)meta, (const int*)pair_tok, nw, zbuf, partial);
        if (e != cudaSuccess) { cudaGetLastError(); return 2500 + (int64_t)e; }
    }
    cfg.gridDim = dim3((unsigned)grid2, 1u, 1u);
    if constexpr (OV && W2K > 0) e = cudaLaunchKernelEx(&cfg, gemm_kernel_mb<false, NTILES, U2, 3, CA, W2K, DQX, XV, xj2(XJ)>, w2, s2, g2,
                                                    (const __nv_bfloat16*)inter, (const int*)meta,
                                                    (const int*)pair_tok, nw, zbuf, partial);
    else
    e = cudaLaunchKernelEx(&cfg, gemm_kernel<false, NTILES, U2, OV ? 3 : (HOT ? 2 : 1), CA, DQX, XV, xj2(XJ)>, w2, s2, g2, (const __nv_bfloat16*)inter,
                           (const int*)meta, (const int*)pair_tok, nw, zbuf, partial);
    if (e != cudaSuccess) { cudaGetLastError(); return 3000 + (int64_t)e; }
    if (nstages < 4) return 0;

    cfg.gridDim = dim3((unsigned)T, 4u, 1u);
    e = cudaLaunchKernelEx(&cfg, finalize_kernel, (const __nv_bfloat16*)zbuf, (const float*)partial,
                           (const int*)pair_of, tw, out);
    if (e != cudaSuccess) { cudaGetLastError(); return 4000 + (int64_t)e; }
    return 0;
}

// opus_mc_ft1 (A6): T = 1 cold MoE: route_kernel (first <= 1), ft1_kernel (W13 + W2), finalize (nstages 4).
template <int MINB, int XV, int P2, bool REV>
int64_t forward_ft1(int T, const int* ids, const float* tw, const __nv_bfloat16* x,
                    const uint4* w13, const uint8_t* s13, const float* g13,
                    const uint4* w2, const uint8_t* s2, const float* g2, const __nv_bfloat16* nw,
                    int* meta, int* pair_tok, int* pair_of, __nv_bfloat16* inter,
                    __nv_bfloat16* zbuf, float* partial, __nv_bfloat16* out,
                    int grid13, int grid2, cudaStream_t st, int nstages,
                    int gridh13, int gridh2, int hot_min, int first) {
    (void)grid2;
    (void)gridh13;
    (void)gridh2;
    (void)hot_min;
    if (T != 1) return 8;  // ft1's W2 stage reads one inter row per unit: one token per expert
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.stream = st;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cfg.dynamicSmemBytes = 0;
    cudaError_t e = cudaSuccess;
    if (first <= 1) {  // first == 2: route_kernel already ran (on the router's stream)
        cfg.gridDim = dim3(1u, 1u, 1u);
        cfg.blockDim = dim3(1024u, 1u, 1u);
        e = cudaLaunchKernelEx(&cfg, route_kernel<8, HNT, true>, (const int*)ids, T * TOPK, 0, meta, pair_tok,
                               pair_of);
        if (e != cudaSuccess) { cudaGetLastError(); return 1000 + (int64_t)e; }
    }
    if (nstages < 2) return 0;
    cfg.gridDim = dim3((unsigned)grid13, 1u, 1u);
    cfg.blockDim = dim3(128u, 1u, 1u);
    if (first == 2)
        e = cudaLaunchKernelEx(&cfg, ft1_kernel<MINB, XV, true, P2, REV>, w13, s13, g13, w2, s2, g2, x,
                               (const int*)meta, (const int*)pair_tok, nw, inter, zbuf, partial);
    else
        e = cudaLaunchKernelEx(&cfg, ft1_kernel<MINB, XV, false, P2, REV>, w13, s13, g13, w2, s2, g2, x,
                               (const int*)meta, (const int*)pair_tok, nw, inter, zbuf, partial);
    if (e != cudaSuccess) { cudaGetLastError(); return 2000 + (int64_t)e; }
    if (nstages < 4) return 0;
    cfg.gridDim = dim3((unsigned)T, 4u, 1u);
    e = cudaLaunchKernelEx(&cfg, finalize_kernel, (const __nv_bfloat16*)zbuf, (const float*)partial,
                           (const int*)pair_of, tw, out);
    if (e != cudaSuccess) { cudaGetLastError(); return 4000 + (int64_t)e; }
    return 0;
}

template <typename K>
int64_t attr_of(K* kern, int64_t what) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, kern) != cudaSuccess) { cudaGetLastError(); return -2; }
    if (what == 0) return a.numRegs;
    if (what == 1) return (int64_t)a.localSizeBytes;
    if (what == 2) {
        int occ = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 128, 0) != cudaSuccess) {
            cudaGetLastError();
            return -3;
        }
        return occ;
    }
    if (what == 3) return (int64_t)a.sharedSizeBytes;
    return -1;
}

}  // namespace okcmoe

#define OKC_ARGS (int)T, reinterpret_cast<const int*>(ids), reinterpret_cast<const float*>(tw), \
    reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint4*>(w13), \
    reinterpret_cast<const uint8_t*>(s13), reinterpret_cast<const float*>(g13), \
    reinterpret_cast<const uint4*>(w2), reinterpret_cast<const uint8_t*>(s2), \
    reinterpret_cast<const float*>(g2), reinterpret_cast<const __nv_bfloat16*>(nw), \
    reinterpret_cast<int*>(meta), reinterpret_cast<int*>(pair_tok), reinterpret_cast<int*>(pair_of), \
    reinterpret_cast<__nv_bfloat16*>(inter), reinterpret_cast<__nv_bfloat16*>(zbuf), \
    reinterpret_cast<float*>(partial), reinterpret_cast<__nv_bfloat16*>(out), (int)grid13, (int)grid2, \
    reinterpret_cast<cudaStream_t>(stream), (int)nstages, (int)gridh13, (int)gridh2, (int)hot_min, (int)first

int64_t okc_moe_forward(int64_t cfg, int64_t T, int64_t ids, int64_t tw, int64_t x,
                        int64_t w13, int64_t s13, int64_t g13, int64_t w2, int64_t s2, int64_t g2,
                        int64_t nw, int64_t meta, int64_t pair_tok, int64_t pair_of, int64_t inter,
                        int64_t zbuf, int64_t partial, int64_t out, int64_t grid13, int64_t grid2,
                        int64_t stream, int64_t nstages, int64_t gridh13, int64_t gridh2,
                        int64_t hot_min, int64_t first) {
    if (T <= 0 || grid13 <= 0 || grid2 <= 0 || gridh13 <= 0 || gridh2 <= 0) return 9;
    switch (cfg) {  // <NTILES, U13, U2, HOT, hot U13, hot U2>
        case 0: return okcmoe::forward_t<1, 2, 2, false, 2, 2>(OKC_ARGS);
        case 1: return okcmoe::forward_t<1, 4, 4, false, 2, 2>(OKC_ARGS);
        case 2: return okcmoe::forward_t<1, 4, 8, false, 2, 2>(OKC_ARGS);
        case 3: return okcmoe::forward_t<1, 2, 2, true, 2, 2>(OKC_ARGS);
        case 4: return okcmoe::forward_t<1, 2, 4, true, 2, 4>(OKC_ARGS);
        case 5: return okcmoe::forward_t<1, 2, 4, true, 4, 4>(OKC_ARGS);
        case 6: return okcmoe::forward_t<1, 2, 4, false, 2, 2>(OKC_ARGS);
        case 7: return okcmoe::forward_t<2, 2, 2, false, 2, 2>(OKC_ARGS);
        case 8: return okcmoe::forward_t<1, 2, 2, false, 2, 2, true>(OKC_ARGS);
        case 9: return okcmoe::forward_t<1, 4, 4, false, 2, 2, true>(OKC_ARGS);
        case 12: return okcmoe::forward_t<1, 2, 2, false, 2, 2, true, 1, 5, true, 1>(OKC_ARGS);
        case 14: return okcmoe::forward_t<1, 2, 2, false, 2, 2, true, 0, 4, true, 0>(OKC_ARGS);
        case 19: return okcmoe::forward_t<1, 4, 4, false, 2, 2, true, 4, 5, true, 1>(OKC_ARGS);
        case 40: return okcmoe::forward_t<1, 4, 4, false, 2, 2, true, 4, 5, true, 1, true>(OKC_ARGS);
        case 41: return okcmoe::forward_t<1, 2, 2, false, 2, 2, true, 1, 5, true, 1, true>(OKC_ARGS);
        case 42: return okcmoe::forward_t<1, 2, 2, false, 2, 2, true, 0, 4, true, 0, true>(OKC_ARGS);
        case 55: return okcmoe::forward_t<1, 4, 4, false, 2, 2, true, 4, 5, true, 1, false, 3>(OKC_ARGS);
        case 56: return okcmoe::forward_t<1, 2, 2, false, 2, 2, true, 1, 5, true, 1, false, 3>(OKC_ARGS);
        case 57: return okcmoe::forward_t<1, 2, 2, false, 2, 2, true, 0, 4, true, 0, false, 3>(OKC_ARGS);
        case 77: return okcmoe::forward_ft1<4, 3, 8, true>(OKC_ARGS);
        case 151: return okcmoe::forward_t<1, 2, 4, false, 2, 2, true, 0, 4, true, 0, false, 67, 19>(OKC_ARGS);  // A7 XJ
        case 196: return okcmoe::forward_t<1, 2, 4, false, 2, 2, true, 0, 4, true, 0, false, 35, 19>(OKC_ARGS);  // A7 XJ
        default: return -1;
    }
}

// which: 0 cold W13, 1 cold W2, 2 hot W13, 3 hot W2 (of that cfg).
int64_t okc_moe_attr(int64_t cfg, int64_t which, int64_t what) {
    using namespace okcmoe;
    switch (cfg * 4 + which) {
        case 0: return attr_of(gemm_kernel<true, 1, 2, 0>, what);
        case 1: return attr_of(gemm_kernel<false, 1, 2, 1>, what);
        case 4: return attr_of(gemm_kernel<true, 1, 4, 0>, what);
        case 5: return attr_of(gemm_kernel<false, 1, 4, 1>, what);
        case 8: return attr_of(gemm_kernel<true, 1, 4, 0>, what);
        case 9: return attr_of(gemm_kernel<false, 1, 8, 1>, what);
        case 12: return attr_of(gemm_kernel<true, 1, 2, 2>, what);
        case 13: return attr_of(gemm_kernel<false, 1, 2, 2>, what);
        case 14: return attr_of(hot_kernel<true, 2, 0>, what);
        case 15: return attr_of(hot_kernel<false, 2, 1>, what);
        case 16: return attr_of(gemm_kernel<true, 1, 2, 2>, what);
        case 17: return attr_of(gemm_kernel<false, 1, 4, 2>, what);
        case 18: return attr_of(hot_kernel<true, 2, 0>, what);
        case 19: return attr_of(hot_kernel<false, 4, 1>, what);
        case 20: return attr_of(gemm_kernel<true, 1, 2, 2>, what);
        case 21: return attr_of(gemm_kernel<false, 1, 4, 2>, what);
        case 22: return attr_of(hot_kernel<true, 4, 0>, what);
        case 23: return attr_of(hot_kernel<false, 4, 1>, what);
        case 24: return attr_of(gemm_kernel<true, 1, 2, 0>, what);
        case 25: return attr_of(gemm_kernel<false, 1, 4, 1>, what);
        case 28: return attr_of(gemm_kernel<true, 2, 2, 0>, what);
        case 29: return attr_of(gemm_kernel<false, 2, 2, 1>, what);
        case 32: return attr_of(gemm_kernel<true, 1, 2, 4>, what);
        case 33: return attr_of(gemm_kernel<false, 1, 2, 3>, what);
        case 36: return attr_of(gemm_kernel<true, 1, 4, 4>, what);
        case 37: return attr_of(gemm_kernel<false, 1, 4, 3>, what);
        case 48: return attr_of(gemm_kernel_mb<true, 1, 2, 5, false, 1>, what);
        case 49: return attr_of(gemm_kernel_mb<false, 1, 2, 3, true, 1>, what);
        case 56: return attr_of(gemm_kernel<true, 1, 2, 4>, what);
        case 57: return attr_of(gemm_kernel<false, 1, 2, 3, true>, what);
        case 76: return attr_of(gemm_kernel_mb<true, 1, 4, 5, false, 4>, what);
        case 77: return attr_of(gemm_kernel_mb<false, 1, 4, 3, true, 1>, what);
        case 160: return attr_of(gemm_kernel_mb<true, 1, 4, 5, false, 4, true>, what);
        case 161: return attr_of(gemm_kernel_mb<false, 1, 4, 3, true, 1, true>, what);
        case 164: return attr_of(gemm_kernel_mb<true, 1, 2, 5, false, 1, true>, what);
        case 165: return attr_of(gemm_kernel_mb<false, 1, 2, 3, true, 1, true>, what);
        case 168: return attr_of(gemm_kernel<true, 1, 2, 4, false, true>, what);
        case 169: return attr_of(gemm_kernel<false, 1, 2, 3, true, true>, what);
        case 220: return attr_of(gemm_kernel_mb<true, 1, 4, 5, false, 4, false, 3>, what);
        case 221: return attr_of(gemm_kernel_mb<false, 1, 4, 3, true, 1, false, 3>, what);
        case 224: return attr_of(gemm_kernel_mb<true, 1, 2, 5, false, 1, false, 3>, what);
        case 225: return attr_of(gemm_kernel_mb<false, 1, 2, 3, true, 1, false, 3>, what);
        case 228: return attr_of(gemm_kernel<true, 1, 2, 4, false, false, 3>, what);
        case 229: return attr_of(gemm_kernel<false, 1, 2, 3, true, false, 3>, what);
        case 308: return attr_of(ft1_kernel<4, 3, true, 8, true>, what);
        case 309: return attr_of(ft1_kernel<4, 3, true, 8, true>, what);
        case 604: return attr_of(gemm_kernel<true, 1, 2, 4, false, false, 67, 0>, what);  // A7 XJ cfg 151
        case 605: return attr_of(gemm_kernel<false, 1, 4, 3, true, false, 67, 3>, what);
        case 784: return attr_of(gemm_kernel<true, 1, 2, 4, false, false, 35, 0>, what);  // A7 XJ cfg 196
        case 785: return attr_of(gemm_kernel<false, 1, 4, 3, true, false, 35, 3>, what);
        default: return -1;  // no hot kernel in this cfg
    }
}
"""

# opus_mc_dqx (worker A3): DQX word layout for the cold cfgs 40,41,42 (opus/moe_cold/dqx/build_dl_mc_dqx.py,
# layout and CPU check: opus/moe_cold/a3/dqx_layout.py). _mc6_relayout(q) = F(q) = XOR of _MC6_FCOLS[b] over set bits b.
_MC6_DQX = frozenset((40, 41, 42))
_MC6_FCOLS = (0x04000000, 0x08000000, 0x10000000, 0x00000001, 0x00000002, 0x00000004, 0x00000010, 0x00000020, 0x00004040, 0x00000008, 0x00004000, 0x00000080, 0x00000200, 0x00008080, 0x00000100, 0x00002000, 0x00000400, 0x00000800, 0x00001000, 0x00010100, 0x00020000, 0x00040000, 0x00100000, 0x00200000, 0x40400000, 0x00080000, 0x40000000, 0x00808080, 0x02000000, 0x80808080, 0x01000000, 0x20000000)


def _mc6_relayout(w):
    """Old-layout int32 words (any shape) -> DQX words, same shape and device."""
    out = torch.zeros_like(w)
    tmp = torch.empty_like(w)
    for b, col in enumerate(_MC6_FCOLS):
        torch.bitwise_right_shift(w, b, out=tmp)
        tmp.bitwise_and_(1)
        tmp.neg_()
        tmp.bitwise_and_(col - (1 << 32) if col >= (1 << 31) else col)
        out.bitwise_xor_(tmp)
    del tmp
    return out


# opus_mc_x2 (worker A4): x2 cfgs 55,56,57 (opus/moe_cold/a4/build_dl_mc_x2.py; DQX2 layout and CPU check:
# opus/moe_cold/a4/dqx2_layout.py). _mc7_relayout2 maps each word pair (2i, 2i + 1) of a lane's uint4 to F2(pair) =
# XOR of _MC7_F2COLS[b] over the set bits b of the 64-bit pair. The SS cfgs on DQX words read the DQX copy.
_MC6_DQX = _MC6_DQX | frozenset(())
_MC7_X2 = frozenset((55, 56, 57, 77, 151, 196,))
_MC7_F2COLS = (0x0000000000000004, 0x0000000000000008, 0x0000000000000010, 0x0000000100000000, 0x0000000200000000, 0x0000000400000000, 0x0000001000000000, 0x0000002000000000, 0x0000004000000040, 0x0000000000000800, 0x0000400000000000, 0x0000800000008000, 0x0000020000000000, 0x0080000000800000, 0x0000000000010000, 0x0000200000000000, 0x0000000000040000, 0x0000000000080000, 0x0000000000100000, 0x0001000000000000, 0x0002000000000000, 0x0004000000000000, 0x0010000000000000, 0x0020000000000000, 0x0040000000400000, 0x0000000008000000, 0x4000000000000000, 0x8000000080000000, 0x0200000000000000, 0x0000008000000080, 0x0000000000000001, 0x2000000000000000, 0x0000000010000000, 0x0000000020000000, 0x0000000040000000, 0x0000010000000100, 0x0000000000000200, 0x0000000000000400, 0x0400000000000000, 0x0800000000000000, 0x1000000000000000, 0x0000000000000020, 0x0000000000000040, 0x0000008000000000, 0x0000000000020000, 0x0000000000008000, 0x0000010000000000, 0x0000000800000000, 0x0000000000001000, 0x0000000000002000, 0x0000000000004000, 0x0100000001000000, 0x0000000002000000, 0x0000000004000000, 0x0000040000000000, 0x0000080000000000, 0x0000100000000000, 0x0000000000200000, 0x0000000000400000, 0x0080000000000000, 0x0000000000000002, 0x0000000080000000, 0x0100000000000000, 0x0008000000000000)


def _mc7_relayout2(w):
    """Old-layout int32 words (contiguous, even last dim) -> DQX2 words, same shape and device."""
    q = w.contiguous().view(torch.int64)
    out = torch.zeros_like(q)
    tmp = torch.empty_like(q)
    for b, col in enumerate(_MC7_F2COLS):
        torch.bitwise_right_shift(q, b, out=tmp)
        tmp.bitwise_and_(1)
        tmp.neg_()
        tmp.bitwise_and_(col - (1 << 64) if col >= (1 << 63) else col)
        out.bitwise_xor_(tmp)
    del tmp
    return out.view(torch.int32).view(w.shape)


_MC1_PLAN = ((1, 1, 77, 0), (2, 8, 56, 0), (9, 16, 196, 0), (17, 32, 151, 0),)
_MC1_LAB_ON = False
_MC1_MOD = None
_MC1_ERR = ''
_MC1_COMPILE_S = 0.0


def _mc1_compile():
    global _MC1_MOD, _MC1_ERR, _MC1_COMPILE_S
    t0 = _mc1_time.time()
    try:
        from torch.utils.cpp_extension import load_inline
        name = "okc_moe_cold_" + _mc1_hashlib.sha256((_MOE_CPP + _MC1_CUDA).encode()).hexdigest()[:12]
        _MC1_MOD = load_inline(
            name=name, cpp_sources=_MOE_CPP, cuda_sources=_MC1_CUDA,
            functions=["okc_moe_forward", "okc_moe_attr"], extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", "-gencode=arch=compute_90a,code=sm_90a"],
            with_cuda=True, no_implicit_headers=True, verbose=False)
    except Exception as exc:
        import re
        text = str(exc)
        hits = re.findall(r"(?:cuda\.cu|main\.cpp)\(\d+\): (?:error|warning)[^\n]{0,200}", text)
        _MC1_MOD = None
        _MC1_ERR = (type(exc).__name__ + ": " + " | ".join(hits[:8]))[:1200] if hits else text[-1200:]
    _MC1_COMPILE_S = _mc1_time.time() - t0


try:
    _mc1_compile()
except BaseException as _mc1_exc:  # never break the import
    _MC1_MOD = None
    _MC1_ERR = 'compile raised %s' % type(_mc1_exc).__name__


def _mc1_lut(dev):
    """E4M3 byte -> c with bf16(scale * 2^119) == (c << 4) + 0x7600, exact for every positive finite scale."""
    lut = torch.zeros(256, dtype=torch.uint8)
    for b in range(1, 127):
        lut[b] = b + 24 if b >= 8 else {1: 8, 2: 16, 3: 20, 4: 24, 5: 26, 6: 28, 7: 30}[b]
    return lut.to(dev)


def _mc1_select(m, plan):
    for lo, hi, cfg, hot_min in plan:
        if lo <= m <= hi:
            return cfg, hot_min
    return None


def _mc1_run(x, gates, local_ids, bufs, c, sel, nstages, first):
    cfg, hot_min = sel
    rw, g = (c['rwy'] if cfg in _MC7_X2 else (c['rwx'] if cfg in _MC6_DQX else c['rw'])), c['grids'][cfg]
    ids = local_ids.to(torch.int32).contiguous()
    tw = gates.to(torch.float32).contiguous()
    rc = _MC1_MOD.okc_moe_forward(
        cfg, x.shape[0], ids.data_ptr(), tw.data_ptr(), x.data_ptr(),
        rw["w13"].data_ptr(), rw["s13"].data_ptr(), rw["g13"].data_ptr(),
        rw["w2"].data_ptr(), rw["s2"].data_ptr(), rw["g2"].data_ptr(), rw["nw"].data_ptr(),
        bufs["meta"].data_ptr(), bufs["pair_tok"].data_ptr(), bufs["pair_of"].data_ptr(),
        bufs["inter"].data_ptr(), bufs["zbuf"].data_ptr(), bufs["partial"].data_ptr(),
        bufs["out"].data_ptr(), g[0], g[1], torch.cuda.current_stream().cuda_stream,
        nstages, g[2], g[3], hot_min, first)
    if rc != 0:
        raise RuntimeError("opus_moe_cold rc=%d" % rc)
    return bufs["out"]


_mc1_bufs_base = _v1_bufs


def _v1_bufs(m, dev):
    bufs = _mc1_bufs_base(m, dev)
    if bufs["meta"].numel() < _META_INTS + 32:  # OV cfgs keep 32 per-rank W13 counters after meta
        bufs["meta"] = torch.empty(_META_INTS + 32, dtype=torch.int32, device=dev)
    return bufs


_mc1_launch_base = _v1_launch


def _v1_launch(x, gates, local_ids, bufs, state, nstages, first):
    # The route-only call (nstages 1) must take the same path as the W13 / W2 call of the same
    # tokens: only this route kernel zeroes the OV counters the W2 units wait on. So the choice
    # depends on the token count and the buffers only (the route call passes a strided view of h).
    c = state.get('moe_cold')
    if c is not None and x.dim() == 2 and bufs["meta"].numel() >= _META_INTS + 32:
        sel = _mc1_select(x.shape[0], c['plan'])
        if sel is not None:
            if nstages >= 2 and not x.is_contiguous():
                x = x.contiguous()
            return _mc1_run(x, gates, local_ids, bufs, c, sel, nstages, first)
    return _mc1_launch_base(x, gates, local_ids, bufs, state, nstages, first)


def _mc1_selfcheck(state, entry):
    """Worst relative L2 error of one plan entry against the previous path at the range ends
    (synthetic routes with crowded experts), in both launch modes (one call; route alone, then
    first == 2 as the layer does)."""
    c = state['moe_cold']
    lo, hi, cfg, hot_min = entry
    dev = c['rw']['w13'].device
    gen = torch.Generator(device=dev).manual_seed(13)
    worst = 0.0
    for m in sorted({lo, hi, min(max(lo, 8), hi), min(max(lo, 32), hi)}):
        x = torch.randn((m, 4096), generator=gen, device=dev).to(torch.bfloat16)
        scores = torch.rand((m, 256), generator=gen, device=dev)
        scores[: (2 * m + 2) // 3, 0] += 2.0
        scores[: (m + 3) // 4, 1] += 2.0
        ids = scores.topk(8, dim=-1).indices
        local = torch.where(ids < 32, ids, torch.full_like(ids, -1)).to(torch.int32)
        tw = torch.rand((m, 8), generator=gen, device=dev)
        tw = (tw / tw.sum(-1, keepdim=True)).float()
        ref = _mc1_launch_base(x, tw, local, _v1_bufs(m, dev), state, 4, 1).float()
        wide = torch.zeros((m, 8192), dtype=torch.bfloat16, device=dev)
        wide[:, :4096] = x
        for two in (False, True):
            bufs = _v1_bufs(m, dev)
            bufs["meta"].fill_(-7)  # stale OV counters: the route call must reset them
            if two:  # as the layer does: route alone on a strided view of h, then first == 2
                _v1_launch(wide[:, :4096], tw, local, bufs, state, 1, 1)
                torch.cuda.synchronize()
                out = _v1_launch(x, tw, local, bufs, state, 4, 2).float()
            else:
                out = _v1_launch(x, tw, local, bufs, state, 4, 1).float()
            torch.cuda.synchronize()
            err = float((out - ref).norm() / ref.norm().clamp(min=1e-12))
            worst = max(worst, err if err == err else float('inf'))
    return worst


def _mc1_prepare(state, weights):
    state['moe_cold'] = None
    if _MC1_MOD is None:
        return 'disabled: compile ' + _MC1_ERR[:600]
    v1 = state.get('v1')
    if v1 is None:
        return 'disabled: no v1 state'
    rw = v1['rw']
    for k in ('s13', 's2'):
        v = rw[k].view(torch.uint8)
        if bool(((v == 0) | (v >= 127)).any()):
            return 'disabled: %s has zero / negative / NaN block scales' % k
    lut = _mc1_lut(rw['w13'].device)
    rw_cs = dict(rw, s13=lut[rw['s13'].view(torch.uint8).long()], s2=lut[rw['s2'].view(torch.uint8).long()])
    sms = torch.cuda.get_device_properties(rw['w13'].device).multi_processor_count
    cfgs = sorted({e[2] for e in _MC1_PLAN} | ({0, 1, 8, 9} if _MC1_LAB_ON else set()))
    grids = {cfg: tuple(sms * max(1, int(_MC1_MOD.okc_moe_attr(cfg, w, 2))) for w in range(4)) for cfg in cfgs}
    res = {cfg: tuple(int(_MC1_MOD.okc_moe_attr(cfg, w, q)) for w in range(2) for q in (0, 1)) for cfg in cfgs}
    c = dict(rw=rw_cs, grids=grids, plan=())
    if _MC6_DQX & set(cfgs):  # DQX: the relaid copy of w13 / w2 for the DQX cfgs
        c['rwx'] = dict(rw_cs, w13=_mc6_relayout(rw_cs['w13']), w2=_mc6_relayout(rw_cs['w2']))
    if _MC7_X2 & set(cfgs):  # DQX2: the relaid word-pair copy of w13 / w2 for the DQX2 cfgs
        c['rwy'] = dict(rw_cs, w13=_mc7_relayout2(rw_cs['w13']), w2=_mc7_relayout2(rw_cs['w2']))
    state['moe_cold'] = c
    torch.cuda.synchronize()
    active, checks = [], []
    for entry in _MC1_PLAN:
        c['plan'] = (entry,)
        try:
            err = _mc1_selfcheck(state, entry)
        except Exception as exc:
            err = float('inf')
            checks.append('%d-%d raised %s' % (entry[0], entry[1], str(exc)[:160]))
        checks.append('%d-%d err %.1e' % (entry[0], entry[1], err))
        if err < 1e-6:
            active.append(entry)
    c['plan'] = tuple(active)
    c['ship'] = tuple(active)
    if not active:
        state['moe_cold'] = None
        return 'disabled: selfcheck %s' % '; '.join(checks)
    return 'active %s of %s | %s | compile_s %.1f grids %s res(regs,local) %s' % (
        ','.join('%d-%d:%d:%d' % e for e in active), '1-1:77:0,2-8:56:0,9-16:196:0,17-32:151:0', '; '.join(checks), _MC1_COMPILE_S, grids, res)


# Same-node A/B lab: kernel_fn with each plan (the old path first), paired interleaved CUDA graph
# replays after a read flush larger than L2, as the judge times them.
_MC1_LAB_SHAPES = (('decode1', 1, 1, 'sliding'), ('verify1', 1, 8, 'sliding'),
                   ('decode32', 32, 1, 'sliding'), ('decode16', 16, 1, 'sliding'))
_MC1_LAB_VARIANTS = {
    1: (('base', ()), ('ov9', ((1, 1, 9, 0),)), ('ov8', ((1, 1, 8, 0),)), ('cs1', ((1, 1, 1, 0),))),
    8: (('base', ()), ('ov8', ((8, 8, 8, 0),)), ('ov9', ((8, 8, 9, 0),)), ('cs0', ((8, 8, 0, 0),))),
    16: (('base', ()), ('ov8', ((16, 16, 8, 0),)), ('ov9', ((16, 16, 9, 0),)), ('cs0', ((16, 16, 0, 0),))),
    32: (('base', ()), ('ov8', ((32, 32, 8, 0),)), ('ov9', ((32, 32, 9, 0),)), ('cs0', ((32, 32, 0, 0),))),
}


def _mc1_lab(state, t_start, deadline_s):
    c = state['moe_cold']
    dev = state['o'].device
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
    sink = torch.zeros((), dtype=torch.int64, device=dev)
    for si, (lname, batch, q_len, layer) in enumerate(_MC1_LAB_SHAPES):
        if _mc1_time.time() - t_start > deadline_s - 7.0:
            print('LAB stream=MC1 skip=%s.%s reason=budget t=%.1f' % (lname, layer, _mc1_time.time() - t_start),
                  flush=True)
            continue
        t0 = _mc1_time.time()
        variants = _MC1_LAB_VARIANTS.get(batch * q_len, ())
        if len(variants) < 2:
            continue
        data = _gl_lab_data(state, batch, 80000, layer, q_len, 9500 + si)
        c['plan'] = variants[0][1]
        _gl_set_local_start(data, state)
        graphs, outs = [], []
        side = torch.cuda.Stream()
        for vname, plan in variants:
            if _mc1_time.time() - t_start > deadline_s:
                break
            c['plan'] = plan
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    out = kernel_fn(data, state)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            outs.append([tt.clone() for tt in out])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                kernel_fn(data, state)
            graphs.append(graph)
        c['plan'] = c['ship']
        variants = variants[:len(graphs)]
        if len(variants) < 2:
            print('LAB stream=MC1 skip=%s.%s reason=budget_in_shape' % (lname, layer), flush=True)
            del graphs
            continue
        reps = 21
        ev = [[(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
               for _ in range(reps)] for _ in variants]
        for r in range(reps):
            order = range(len(variants)) if r % 2 == 0 else range(len(variants) - 1, -1, -1)
            for vi in order:
                torch.sum(flush, dim=0, dtype=torch.int64, out=sink)
                ev[vi][r][0].record()
                graphs[vi].replay()
                ev[vi][r][1].record()
        torch.cuda.synchronize()
        base_us = None
        for vi, (vname, plan) in enumerate(variants):
            us = sorted(a.elapsed_time(b) * 1000.0 for a, b in ev[vi])
            med, p10 = us[len(us) // 2], us[len(us) // 10]
            if vi == 0:
                base_us, e, mism = med, 0.0, 0
            else:
                o0, o1 = outs[0], outs[vi]
                e = max(float((o1[1] - o0[1]).double().norm() / o0[1].double().norm().clamp(min=1e-30)),
                        float((o1[0].double() - o0[0].double()).norm() / o0[0].double().norm().clamp(min=1e-30)))
                mism = int((o1[2] != o0[2]).sum())
            print('LAB stream=MC1 v=%s s=%s.%s us=%.2f p10=%.2f d=%.2f err=%.1e ids=%d' % (
                vname, lname, layer, med, p10, med - base_us, e, mism), flush=True)
        del graphs
        print('LAB stream=MC1 s=%s.%s wall_s=%.1f t=%.1f' % (lname, layer, _mc1_time.time() - t0,
                                                             _mc1_time.time() - t_start), flush=True)
        del data
        torch.cuda.synchronize()
    c['plan'] = c['ship']


_mc1_prepare_base = prepare


def prepare(weights):
    t_start = _mc1_time.time()
    state = _mc1_prepare_base(weights)
    t0 = _mc1_time.time()
    try:
        status = _mc1_prepare(state, weights)
    except Exception as exc:
        state['moe_cold'] = None
        status = 'disabled: %s: %s' % (type(exc).__name__, str(exc)[:300])
    if isinstance(state.get('winner29'), dict):
        state['winner29']['moe_cold'] = state['moe_cold']
    print('OPUS_MOE_COLD %s prep_s=%.1f base_s=%.1f' % (status, _mc1_time.time() - t0, t0 - t_start),
          file=sys.stderr, flush=True)
    if _MC1_LAB_ON and state['moe_cold'] is not None and '_gl_lab_data' in globals():
        try:
            _mc1_lab(state, t_start, 284.0)
        except Exception as exc:
            import traceback
            print('LAB stream=MC1 error=%s: %s | %s' % (type(exc).__name__, str(exc)[:300],
                                                         traceback.format_exc()[-900:].replace('\n', ' / ')),
                  flush=True)
        if state['moe_cold'] is not None:
            state['moe_cold']['plan'] = state['moe_cold']['ship']
        torch.cuda.synchronize()
        print('LAB stream=MC1 prepare_s=%.1f' % (_mc1_time.time() - t_start), flush=True)
    return state




# ---------------------------------------------------------------------------------------------
# opus_moe_big2 (B2, opus/moe_big/NOTES.md): sb2 ip MoE kernels for 64-128:j56k2vhclgenuyszrpk,64-128:j56k2vhclgenuyszrp,64-128:j48k2vhclgenuyszrpk,64-128:j48k2vhclgenuyszrp,64-128:j48k2vhclgenuysz,64-128:j48k2vhl,129-256:j56k2vhclgenuyszrpk2,129-256:j56k2vhclgenuyszrpk,129-256:j56k2vhclgenuyszrp,129-256:j48k2vhclgenuyszrpk,129-256:j48k2vhclgenuyszrp,129-256:j48k2vhclgenuysz,129-256:j48k2vhl (LO-HI tokens:
# cfg). Persistent, one CTA per SM, 2-3 consumer warpgroups with their own TMA rings (weight
# records + activation slabs); RS-wgmma units run the PRS K loop (two wgmma groups per K block,
# the next group's dequant overlaps the group in flight); units with <= 16 tokens use mma.sync.
# W2 starts per W13 pass (OV). Weights: the sb record layout of the v1 weights (lossless).
# ---------------------------------------------------------------------------------------------
import hashlib
import sys
import time

_SB2_CPP = r"""
#include <torch/extension.h>
#include <cstdint>
int64_t okc_sb2_forward(int64_t cfg, int64_t T, int64_t ids, int64_t tw, int64_t x,
                       int64_t w13r, int64_t g13, int64_t w2r, int64_t g2, int64_t nw,
                       int64_t meta, int64_t pair_tok, int64_t pair_of, int64_t inter,
                       int64_t zbuf, int64_t partial, int64_t out, int64_t xs, int64_t grid,
                       int64_t stream, int64_t nstages, int64_t first, int64_t ksp);
int64_t okc_sb2_attr(int64_t cfg, int64_t which, int64_t what);
"""

_SB2_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace okcsb2 {

constexpr int D = 4096;
constexpr int F = 4096;
constexpr int NE = 32;
constexpr int TOPK = 8;
constexpr int TILES = 256;
constexpr int META_INTS = 8 + 7 * NE;
constexpr int MT_E = 8, MT_OFF = 8 + 3 * NE, MT_CNT = 8 + 4 * NE, MT_NP = 8 + 5 * NE, MT_PB = 8 + 6 * NE;
constexpr int MT_UB = 8 + 1 * NE, MT_KS = 8 + 2 * NE;
constexpr int KSP_RANKS = 32;
constexpr int KSP_SLOTS = KSP_RANKS * 64 * 4 + KSP_RANKS * 32 * 4;
constexpr int MT_DONE = META_INTS;
constexpr int OV_N = 128;
constexpr int KB = 64;
constexpr int REC = 4608;
constexpr int ABUF = 16384;
constexpr int THREADS = 288;

__host__ __device__ constexpr int sb_rbn(bool w13) { return w13 ? 64 : 32; }
__host__ __device__ constexpr int sb_stage(int nmax, int ks) {
    return (ks * (nmax * 128 + REC) + 1023) / 1024 * 1024;
}
__host__ __device__ constexpr int sb_smem(int nmax, int ks, int s, int na) {
    return sb_stage(nmax, ks) * s + na * ABUF + 1024;
}

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ void dequant8(uint32_t q, uint32_t s, uint32_t (&p)[4]) {
    p[0] = bmul2(q & 0x81C081C0u, s);
    p[1] = bmul2((q << 3) & 0x81C081C0u, s);
    p[2] = bmul2((q << 6) & 0x81C081C0u, s);
    p[3] = bmul2(((q >> 4) & 0x00C000C0u) | ((q >> 6) & 0x01000100u) | ((q << 2) & 0x80008000u), s);
}

__device__ __forceinline__ void dequant8_d7(uint32_t q, uint32_t s, uint32_t (&p)[4]) {
    p[0] = bmul2(q & 0x81C081C0u, s);
    p[1] = bmul2(((q << 1) & 0x80008000u) | ((q >> 5) & 0x01C001C0u), s);
    p[2] = bmul2(((q << 5) & 0x80008000u) | ((q << 3) & 0x01C001C0u), s);
    p[3] = bmul2((q << 6) & 0x81C081C0u, s);
}
__device__ __forceinline__ void dequant8x(uint32_t n, uint32_t s, uint32_t (&p)[4]) {
    p[0] = bmul2((n << 2) & 0x81C081C0u, s);
    p[1] = bmul2((n << 6) & 0x81C081C0u, s);
    p[2] = bmul2(__funnelshift_l(n, n, 12) & 0x81C081C0u, s);
    p[3] = bmul2((n ^ (n >> 8)) & 0x81C081C0u, s);
}
__device__ __forceinline__ uint32_t hmul2_f16(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ void dequant8_f16(uint32_t q, uint32_t s, uint32_t (&p)[4]) {
    p[0] = hmul2_f16(q & 0x81C081C0u, s);
    p[1] = hmul2_f16((q << 3) & 0x81C081C0u, s);
    p[2] = hmul2_f16((q << 6) & 0x81C081C0u, s);
    p[3] = hmul2_f16(((q >> 4) & 0x00C000C0u) | ((q >> 6) & 0x01000100u) | ((q << 2) & 0x80008000u), s);
}
template <int XF, int PROBE>
__device__ __forceinline__ void dq8(uint32_t q, uint32_t s, uint32_t (&p)[4]) {
    if constexpr (PROBE == 8) {
        p[0] = q; p[1] = q ^ s; p[2] = q + s; p[3] = s;
    } else if constexpr (PROBE == 10) {
        dequant8_f16(q, s, p);
    } else if constexpr ((XF & 131072) != 0) {
        dequant8x(q, s, p);
    } else if constexpr ((XF & 4) != 0) {
        dequant8_d7(q, s, p);
    } else {
        dequant8(q, s, p);
    }
}

__device__ __forceinline__ void scales2(uint32_t two, uint32_t& sg, uint32_t& sg8) {
    uint32_t h2;
    asm("{\n\t.reg .b16 t16;\n\tcvt.u16.u32 t16, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t16;\n\t}"
        : "=r"(h2) : "r"(two));
    const float fg = __half2float(__ushort_as_half(static_cast<unsigned short>(h2 & 0xFFFFu))) * 0x1p119f;
    const float fg8 = __half2float(__ushort_as_half(static_cast<unsigned short>(h2 >> 16))) * 0x1p119f;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(sg) : "f"(fg));
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(sg8) : "f"(fg8));
}

__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint32_t mbar_try(uint32_t a, uint32_t parity) {
    uint32_t ok;
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(ok) : "r"(a), "r"(parity) : "memory");
    return ok;
}
__device__ __forceinline__ uint32_t mbar_test(uint32_t a, uint32_t parity) {
    uint32_t ok;
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(ok) : "r"(a), "r"(parity) : "memory");
    return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
    uint32_t spins = 0;
    while (mbar_try(a, parity) == 0u) {
        if (++spins > (1u << 24)) __trap();
    }
}
__device__ __forceinline__ void fence_mbar_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
template <int SEL>
__device__ __forceinline__ uint32_t cs_scale(uint32_t w) {
    uint32_t d;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(d) : "r"(w), "n"(SEL));
    return d * 16u + 0x76007600u;
}
template <int CS>
__device__ __forceinline__ void lane_scales(uint32_t scv, uint32_t& s0, uint32_t& s08, uint32_t& s1, uint32_t& s18) {
    if constexpr (CS != 0) {
        s0 = cs_scale<0x4040>(scv);
        s08 = cs_scale<0x4141>(scv);
        s1 = cs_scale<0x4242>(scv);
        s18 = cs_scale<0x4343>(scv);
    } else {
        scales2(scv, s0, s08);
        scales2(scv >> 16, s1, s18);
    }
}
__host__ __device__ constexpr bool ip_xs(int xf) { return (xf & (2097152 | 33554432)) != 0; }
template <int XF>
__device__ __forceinline__ void dq8m(uint32_t q, uint32_t (&m)[4]) {
    if constexpr ((XF & 131072) != 0) {
        m[0] = (q << 2) & 0x81C081C0u;
        m[1] = (q << 6) & 0x81C081C0u;
        m[2] = __funnelshift_l(q, q, 12) & 0x81C081C0u;
        m[3] = (q ^ (q >> 8)) & 0x81C081C0u;
    } else {
        m[0] = q & 0x81C081C0u;
        m[1] = (q << 3) & 0x81C081C0u;
        m[2] = (q << 6) & 0x81C081C0u;
        m[3] = ((q >> 4) & 0x00C000C0u) | ((q >> 6) & 0x01000100u) | ((q << 2) & 0x80008000u);
    }
}
__device__ __forceinline__ void dq2m(uint32_t lo, uint32_t hi, uint32_t (&ma)[4], uint32_t (&mb)[4]) {
    uint32_t pr;
    asm("prmt.b32 %0, %1, %2, 0x0725;" : "=r"(pr) : "r"(lo), "r"(hi));
    ma[0] = (hi << 2) & 0x81C081C0u;
    ma[1] = (hi << 6) & 0x81C081C0u;
    ma[2] = (lo << 4) & 0x81C081C0u;
    ma[3] = pr & 0x81C081C0u;
    mb[0] = __funnelshift_r(hi, hi, 20) & 0x81C081C0u;
    mb[1] = __funnelshift_r(lo, lo, 2) & 0x81C081C0u;
    mb[2] = __funnelshift_r(lo, lo, 22) & 0x81C081C0u;
    mb[3] = (lo ^ hi) & 0x81C081C0u;
}
template <int H>
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t s2) {
    uint32_t d;
    if constexpr (H == 0)
        asm("{\n\t.reg .b16 xl, xh;\n\t.reg .b32 xb;\n\tmov.b32 {xl, xh}, %2;\n\tmov.b32 xb, {xl, xl};\n\t"
            "mul.rn.bf16x2 %0, %1, xb;\n\t}" : "=r"(d) : "r"(a), "r"(s2));
    else
        asm("{\n\t.reg .b16 xl, xh;\n\t.reg .b32 xb;\n\tmov.b32 {xl, xh}, %2;\n\tmov.b32 xb, {xh, xh};\n\t"
            "mul.rn.bf16x2 %0, %1, xb;\n\t}" : "=r"(d) : "r"(a), "r"(s2));
    return d;
}
template <int H>
__device__ __forceinline__ uint32_t cs_two(uint32_t w) {
    uint32_t d;
    if constexpr (H == 0) asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(d) : "r"(w));
    else asm("prmt.b32 %0, %1, 0, 0x4342;" : "=r"(d) : "r"(w));
    return d * 16u + 0x76007600u;
}
template <int XF, int H>
__device__ __forceinline__ void dq_slice(const uint4& v, uint32_t scv, uint32_t (&a)[4][4]) {
    static_assert((XF & 4) == 0 && ((XF & 33554432) == 0 || (XF & 131072) == 0), "SS / DQX2: no D7; DQX2 replaces DQX");
    static_assert((XF & 2097152) == 0 || (XF & 1) != 0, "SS needs CS");
    uint32_t mx[4], my[4], mz[4], mw[4];
    if constexpr ((XF & 33554432) != 0) {
        dq2m(v.x, v.y, mx, my);
        dq2m(v.z, v.w, mz, mw);
    } else {
        dq8m<XF>(v.x, mx);
        dq8m<XF>(v.y, my);
        dq8m<XF>(v.z, mz);
        dq8m<XF>(v.w, mw);
    }
    if constexpr ((XF & 2097152) != 0) {
        const uint32_t s2 = cs_two<H>(scv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[0][i] = bmul2h<0>(mx[i], s2);
            a[1][i] = bmul2h<1>(mz[i], s2);
            a[2][i] = bmul2h<0>(my[i], s2);
            a[3][i] = bmul2h<1>(mw[i], s2);
        }
    } else {
        uint32_t sg, sg8;
        if constexpr ((XF & 1) != 0) {
            sg = cs_scale<H ? 0x4242 : 0x4040>(scv);
            sg8 = cs_scale<H ? 0x4343 : 0x4141>(scv);
        } else {
            scales2(H ? scv >> 16 : scv, sg, sg8);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[0][i] = bmul2(mx[i], sg);
            a[1][i] = bmul2(mz[i], sg8);
            a[2][i] = bmul2(my[i], sg);
            a[3][i] = bmul2(mw[i], sg8);
        }
    }
}
template <int XF>
__device__ __forceinline__ void dq_kb(const uint4& v0, const uint4& v1, uint32_t scv, uint32_t (&a)[2][4][4]) {
    dq_slice<XF, 0>(v0, scv, a[0]);
    dq_slice<XF, 1>(v1, scv, a[1]);
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t lds16(uint32_t a) {
    unsigned short v;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
    return static_cast<uint32_t>(v);
}
__device__ __forceinline__ void sts128(uint32_t a, const uint32_t (&p)[4]) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void keep_f(float& f) { asm volatile("" : "+f"(f) :: "memory"); }

__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
    return (1ull << 62) | (64ull << 32) | static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4);
}
__device__ __forceinline__ uint32_t sw_off(int r, int c) {
    return static_cast<uint32_t>((r >> 3) * 1024 + (r & 7) * 128 + ((c ^ (r & 7)) << 4));
}


template <int PT, int OVZ = 0, int KSP = 0, int FIN = 0>
__global__ void __launch_bounds__(1024) sb_route_kernel(const int* ids, int n_entries, int* meta,
                                                        int* pair_tok, int* pair_of, int pcap,
                                                        float* pss) {
    __shared__ int s_cnt[NE], s_fill[NE], s_off[NE], s_rank[NE];
    pdl_wait();
    const int tid = threadIdx.x;
    if (tid < NE) { s_cnt[tid] = 0; s_fill[tid] = 0; s_off[tid] = 0; }
    __syncthreads();
    for (int i = tid; i < n_entries; i += blockDim.x) {
        const int e = __ldcg(ids + i);
        if (static_cast<unsigned>(e) < static_cast<unsigned>(NE)) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid < NE) {
        const int c = s_cnt[tid];
        int r = 0;
        for (int j = 0; j < NE; ++j) {
            const int cj = s_cnt[j];
            r += (cj > c) || (cj == c && j < tid);
        }
        s_rank[tid] = r;
    }
    __syncthreads();
    if (tid == 0) {
        int order[NE];
        for (int e = 0; e < NE; ++e) order[s_rank[e]] = e;
        int n_act = 0, passes = 0, rows = 0, ub = 0, nsr = 0;
        for (int r = 0; r < NE; ++r) {
            const int e = order[r], c = s_cnt[e];
            if (c == 0) break;
            const int np = (c + PT - 1) / PT;
            const int ks = (KSP > 0 && c <= KSP && np == 1 && nsr < KSP_RANKS) ? 2 : 1;
            meta[MT_E + r] = e;
            meta[MT_OFF + r] = rows;
            meta[MT_CNT + r] = c;
            meta[MT_NP + r] = np;
            meta[MT_PB + r] = passes;
            meta[MT_UB + r] = ub;
            meta[MT_KS + r] = ks | (nsr << 8);
            nsr += ks > 1;
            passes += np;
            ub += np * ks;
            s_off[e] = rows;
            rows += (c + 7) & ~7;
            ++n_act;
        }
        meta[0] = n_act;
        meta[1] = 0;
        meta[2] = rows;
        meta[3] = n_act;
        meta[4] = ub;
        meta[5] = 0;
        meta[6] = 0;
        meta[7] = passes;
    }
    __syncthreads();
    for (int i = tid; i < pcap; i += blockDim.x) {
        pair_tok[i] = -1;
        if constexpr (FIN != 0) pss[i] = 0.f;
    }
    if constexpr (OVZ != 0) {
        if (tid < OV_N) meta[MT_DONE + tid] = 0;
    }
    __syncthreads();
    for (int i = tid; i < n_entries; i += blockDim.x) {
        const int e = __ldcg(ids + i);
        int p = -1;
        if (static_cast<unsigned>(e) < static_cast<unsigned>(NE)) {
            p = s_off[e] + atomicAdd(&s_fill[e], 1);
            pair_tok[p] = i / TOPK;
        }
        pair_of[i] = p;
    }
    pdl_trigger();
}


struct SBUnit {
    int e, rb, row0, n_c, gp;
    int ks, kh, sr;
    int big = 0;
};

__device__ __forceinline__ int ilv_unit(int u, int n_units) {
    return (u & 1) ? (n_units - 1 - (u >> 1)) : (u >> 1);
}

__device__ __forceinline__ SBUnit sb_unit_of(const int* s_meta, int u, int n_act, int pt, int rbn,
                                             bool split = true) {
    const int base = split ? MT_UB : MT_PB;
    int r = 0;
    while (r + 1 < n_act && rbn * s_meta[base + r + 1] <= u) ++r;
    const int np = s_meta[MT_NP + r];
    const int ksw = split ? s_meta[MT_KS + r] : 1;
    const int ks = ksw & 0xFF;
    const int o = u - rbn * s_meta[base + r];
    SBUnit h;
    h.ks = ks;
    h.sr = ksw >> 8;
    h.rb = o / (np * ks);
    const int rem = o - h.rb * np * ks;
    const int pass = rem / ks;
    h.kh = rem - pass * ks;
    h.e = s_meta[MT_E + r];
    h.row0 = s_meta[MT_OFF + r] + pass * pt;
    h.n_c = min(pt, s_meta[MT_CNT + r] - pass * pt);
    h.gp = s_meta[MT_PB + r] + pass;
    return h;
}

constexpr int BG_NB = 96;
constexpr int BG_REC = 2304;
__host__ __device__ constexpr int bg_ksb(int nmax, int ks) {
    return sb_stage(nmax, ks) / (BG_NB * 128 + BG_REC) >= 4 ? 4 : (sb_stage(nmax, ks) / (BG_NB * 128 + BG_REC) >= 2 ? 2 : 1);
}
__device__ __forceinline__ SBUnit bg_unit_of(const int* s_meta, int u, int n_act, int pt, int rbn) {
    int r = 0;
    while (r + 1 < n_act && rbn * s_meta[MT_UB + r + 1] <= u) ++r;
    const int big = (s_meta[MT_KS + r] >> 16) & 1;
    const int np = s_meta[MT_NP + r];
    const int o = u - rbn * s_meta[MT_UB + r];
    SBUnit h;
    h.ks = 1;
    h.kh = 0;
    h.sr = 0;
    h.big = big;
    h.rb = o / np;
    const int pass = o - h.rb * np;
    const int pp = big ? BG_NB : pt;
    h.e = s_meta[MT_E + r];
    h.row0 = s_meta[MT_OFF + r] + pass * pp;
    h.n_c = min(pp, s_meta[MT_CNT + r] - pass * pp);
    h.gp = s_meta[MT_PB + r] + pass;
    return h;
}


__global__ void __launch_bounds__(128) sb_finalize_kernel(const __nv_bfloat16* zbuf, const float* partial,
                                                          const int* pair_of, const float* tw,
                                                          __nv_bfloat16* out) {
    __shared__ float s_coef[TOPK];
    __shared__ int s_pair[TOPK];
    const int tok = blockIdx.x, part = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    pdl_wait();
    for (int s = warp; s < TOPK; s += 4) {
        const int p = __ldcg(pair_of + tok * TOPK + s);
        float coef = 0.f;
        if (p >= 0) {
            float sum = 0.f;
            for (int i = lane; i < TILES; i += 32) sum += __ldcg(partial + (long long)p * TILES + i);
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
            coef = __ldcg(tw + tok * TOPK + s) * rsqrtf(sum * (1.0f / D) + 1e-8f);
        }
        if (lane == 0) { s_coef[s] = coef; s_pair[s] = p; }
    }
    __syncthreads();
    const int c = part * 1024 + threadIdx.x * 8;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int s = 0; s < TOPK; ++s) {
        const int p = s_pair[s];
        if (p < 0) continue;
        const float cf = s_coef[s];
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(zbuf + (long long)p * D + c));
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i] += cf * __uint_as_float(w[i] << 16);
            acc[2 * i + 1] += cf * __uint_as_float(w[i] & 0xFFFF0000u);
        }
    }
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 hv = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        o[i] = *reinterpret_cast<const uint32_t*>(&hv);
    }
    *reinterpret_cast<uint4*>(out + (long long)tok * D + c) = make_uint4(o[0], o[1], o[2], o[3]);
    pdl_trigger();
}

__global__ void __launch_bounds__(128) sb_finalize2_kernel(const __nv_bfloat16* zbuf, const float* pss,
                                                           const int* pair_of, const float* tw,
                                                           __nv_bfloat16* out) {
    __shared__ float s_coef[TOPK];
    __shared__ int s_pair[TOPK];
    const int tok = blockIdx.x, part = blockIdx.y;
    pdl_wait();
    if (threadIdx.x < TOPK) {
        const int s = threadIdx.x;
        const int p = __ldcg(pair_of + tok * TOPK + s);
        float coef = 0.f;
        if (p >= 0) coef = __ldcg(tw + tok * TOPK + s) * rsqrtf(__ldcg(pss + p) * (1.0f / D) + 1e-8f);
        s_coef[s] = coef;
        s_pair[s] = p;
    }
    __syncthreads();
    const int c = part * 1024 + threadIdx.x * 8;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    uint4 v[TOPK];
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
        const int p = s_pair[s];
        v[s] = p >= 0 ? __ldcg(reinterpret_cast<const uint4*>(zbuf + (long long)p * D + c)) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
        const float cf = s_coef[s];
        const uint32_t w[4] = {v[s].x, v[s].y, v[s].z, v[s].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i] += cf * __uint_as_float(w[i] << 16);
            acc[2 * i + 1] += cf * __uint_as_float(w[i] & 0xFFFF0000u);
        }
    }
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 hv = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        o[i] = *reinterpret_cast<const uint32_t*>(&hv);
    }
    *reinterpret_cast<uint4*>(out + (long long)tok * D + c) = make_uint4(o[0], o[1], o[2], o[3]);
    pdl_trigger();
}

template <bool FDR = false>
__global__ void __launch_bounds__(128) sb_finalize3_kernel(const __nv_bfloat16* zbuf, const float* partial,
                                                           const int* pair_of, const float* tw,
                                                           __nv_bfloat16* out, int* fdc) {
    __shared__ float s_coef[TOPK];
    __shared__ int s_pair[TOPK];
    const int tok = blockIdx.x, part = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x < TOPK) s_pair[threadIdx.x] = __ldcg(pair_of + tok * TOPK + threadIdx.x);
    const float tw0 = __ldcg(tw + tok * TOPK + warp), tw1 = __ldcg(tw + tok * TOPK + warp + 4);
    __syncthreads();
    int ps[TOPK];
#pragma unroll
    for (int s = 0; s < TOPK; ++s) ps[s] = s_pair[s];
    const int p0 = s_pair[warp], p1 = s_pair[warp + 4];
    pdl_wait();
    if constexpr (FDR) {
        if (blockIdx.x == 0 && blockIdx.y == 0) {
            for (int i = threadIdx.x; i < MT_DONE + 2 * OV_N; i += 128) fdc[i] = 0;
        }
    }
    const int c = part * 1024 + threadIdx.x * 8;
    uint4 v[TOPK];
#pragma unroll
    for (int s = 0; s < TOPK; ++s)
        v[s] = ps[s] >= 0 ? __ldcg(reinterpret_cast<const uint4*>(zbuf + (long long)ps[s] * D + c)) : make_uint4(0u, 0u, 0u, 0u);
    float pa[TILES / 32], pb[TILES / 32];
#pragma unroll
    for (int i = 0; i < TILES / 32; ++i) {
        pa[i] = p0 >= 0 ? __ldcg(partial + (long long)p0 * TILES + lane + 32 * i) : 0.f;
        pb[i] = p1 >= 0 ? __ldcg(partial + (long long)p1 * TILES + lane + 32 * i) : 0.f;
    }
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int i = 0; i < TILES / 32; ++i) {
        sum0 += pa[i];
        sum1 += pb[i];
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, m);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, m);
    }
    if (lane == 0) {
        s_coef[warp] = p0 >= 0 ? tw0 * rsqrtf(sum0 * (1.0f / D) + 1e-8f) : 0.f;
        s_coef[warp + 4] = p1 >= 0 ? tw1 * rsqrtf(sum1 * (1.0f / D) + 1e-8f) : 0.f;
    }
    __syncthreads();
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
        if (ps[s] < 0) continue;
        const float cf = s_coef[s];
        const uint32_t w[4] = {v[s].x, v[s].y, v[s].z, v[s].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i] += cf * __uint_as_float(w[i] << 16);
            acc[2 * i + 1] += cf * __uint_as_float(w[i] & 0xFFFF0000u);
        }
    }
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 hv = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        o[i] = *reinterpret_cast<const uint32_t*>(&hv);
    }
    *reinterpret_cast<uint4*>(out + (long long)tok * D + c) = make_uint4(o[0], o[1], o[2], o[3]);
    pdl_trigger();
}

__host__ __device__ constexpr int sb_pcap(int T) { return 8 * T + 256; }



__host__ __device__ __forceinline__ int perm_col(int f) {
    const int r = f & 63;
    return (f & ~63) | (16 * ((r >> 2) & 3) + 8 * ((r >> 1) & 1) + 2 * (r >> 4) + (r & 1));
}

__global__ void __launch_bounds__(256) ip_gather_kernel(const __nv_bfloat16* x, const int* pair_tok,
                                                        const int* meta, __nv_bfloat16* xs, int pcap) {
    pdl_wait();
    const int rows = __ldcg(meta + 2);
    const int n = rows * 512;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const int p = i >> 9, kb = (i >> 3) & 63, c = i & 7;
        const int tok = __ldcg(pair_tok + p);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tok >= 0) {
            const int* src = reinterpret_cast<const int*>(x + (long long)tok * D + kb * 64);
            v.x = static_cast<unsigned>(__ldcg(src + c));
            v.y = static_cast<unsigned>(__ldcg(src + c + 8));
            v.z = static_cast<unsigned>(__ldcg(src + c + 16));
            v.w = static_cast<unsigned>(__ldcg(src + c + 24));
        }
        *reinterpret_cast<uint4*>(xs + ((long long)kb * pcap + p) * 64 + ((c ^ (p & 7)) << 3)) = v;
    }
    pdl_trigger();
}

template <int PT, int NTH, int NB = 0>
__device__ __forceinline__ void fd_route(const int* __restrict__ ids, int T, int* s_meta, int* meta, int* pair_tok,
                                         int* pair_of, int pcap, int* s_tok, int* scr, int tid, int* s_ptok = nullptr) {
    constexpr int NW = NTH / 32, GPW = (8 + NW - 1) / NW;
    const int lane = tid & 31, warp = tid >> 5;
    const bool lead = blockIdx.x == 0;
    const int G = static_cast<int>(gridDim.x), b = static_cast<int>(blockIdx.x);
    uint32_t* s_bal = reinterpret_cast<uint32_t*>(scr);
    int* s_wc = scr + 8 * NE;
    int* s_off = scr + 16 * NE;
    int* s_ord = scr + 17 * NE;
    const int ng = (T + 31) >> 5;
    if (tid < 24) s_tok[tid] = -1;
    if (lead) {
        for (int i = tid; i < pcap; i += NTH) pair_tok[i] = -1;
    }
    if (s_ptok != nullptr) {
        for (int i = tid; i < pcap; i += NTH) s_ptok[i] = -1;
    }
    int e8[GPW][TOPK];
#pragma unroll
    for (int j = 0; j < GPW; ++j) {
        const int gr = warp + j * NW, tok = 32 * gr + lane;
        uint32_t m = 0u;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
            int e = (gr < ng && tok < T) ? __ldcg(ids + tok * TOPK + s) : -1;
            if (static_cast<unsigned>(e) < static_cast<unsigned>(NE)) m |= 1u << e;
            else e = -1;
            e8[j][s] = e;
        }
        if (gr < ng) {
            uint32_t mine = 0u;
#pragma unroll 4
            for (int e = 0; e < NE; ++e) {
                const uint32_t bb = __ballot_sync(0xffffffffu, (m >> e) & 1u);
                if (lane == e) mine = bb;
            }
            s_bal[gr * NE + lane] = mine;
        }
    }
    __syncthreads();
    if (warp == 0) {
        int acc = 0;
        for (int gr = 0; gr < ng; ++gr) {
            const int c = __popc(s_bal[gr * NE + lane]);
            s_wc[gr * NE + lane] = acc;
            acc += c;
        }
        const int cnt = acc;
        int r = 0;
#pragma unroll 4
        for (int j = 0; j < NE; ++j) {
            const int cj = __shfl_sync(0xffffffffu, cnt, j);
            r += (cj > cnt) || (cj == cnt && j < lane);
        }
        s_ord[r] = lane;
        __syncwarp();
        const int e = s_ord[lane];
        const int c = __shfl_sync(0xffffffffu, cnt, e);
        const bool big = NB > 0 && c > PT;
        const int np = big ? (c + NB - 1) / (NB > 0 ? NB : 1) : (c + PT - 1) / PT, r8 = (c + 7) & ~7;
        const int nu = big ? 2 * np : np;
        int inp = np, irw = r8, inu = nu;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int a1 = __shfl_up_sync(0xffffffffu, inp, d), a2 = __shfl_up_sync(0xffffffffu, irw, d);
            const int a3 = __shfl_up_sync(0xffffffffu, inu, d);
            if (lane >= d) {
                inp += a1;
                irw += a2;
                inu += a3;
            }
        }
        const int pb = inp - np, off = irw - r8, ub = inu - nu;
        const int n_act = __popc(__ballot_sync(0xffffffffu, c > 0));
        const int passes = __shfl_sync(0xffffffffu, inp, 31), rows = __shfl_sync(0xffffffffu, irw, 31);
        const int units = __shfl_sync(0xffffffffu, inu, 31);
        s_off[e] = off;
        const int fld[7] = {MT_E, MT_OFF, MT_CNT, MT_NP, MT_PB, MT_UB, MT_KS};
        const int val[7] = {e, off, c, np, pb, ub, 1 | (big ? 1 << 16 : 0)};
#pragma unroll
        for (int f = 0; f < 7; ++f) {
            s_meta[fld[f] + lane] = val[f];
            if (lead) meta[fld[f] + lane] = val[f];
        }
        if (lane < 8) {
            const int hv = (lane == 0 || lane == 3) ? n_act : (lane == 2 ? rows : (lane == 4 ? units : (lane == 7 ? passes : 0)));
            s_meta[lane] = hv;
            if (lead) meta[lane] = hv;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < GPW; ++j) {
        const int gr = warp + j * NW;
        if (gr >= ng) continue;
        const int tok = 32 * gr + lane;
        const uint32_t lt = (1u << lane) - 1u;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
            const int e = e8[j][s];
            int p = -1;
            if (e >= 0) {
                p = s_off[e] + s_wc[gr * NE + e] + __popc(s_bal[gr * NE + e] & lt);
                if (p % G == b) s_tok[p / G] = tok;
                if (lead) pair_tok[p] = tok;
                if (s_ptok != nullptr) s_ptok[p] = tok;
            }
            if (lead && tok < T) pair_of[tok * TOPK + s] = p;
        }
    }
    if (lead) __threadfence();
}

template <int NC>
__device__ __forceinline__ void fd_gather(const __nv_bfloat16* __restrict__ x, const int* s_tok, int rows,
                                          __nv_bfloat16* xs, int pcap, int ctid) {
    const int G = static_cast<int>(gridDim.x), b = static_cast<int>(blockIdx.x);
    const int nloc = rows > b ? (rows - 1 - b) / G + 1 : 0;
    const int n = nloc * 512;
    for (int i0 = ctid; i0 < n; i0 += 4 * NC) {
        uint4 v[4];
        long long dst[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = i0 + u * NC;
            v[u] = make_uint4(0u, 0u, 0u, 0u);
            dst[u] = -1;
            if (i < n) {
                const int k = i >> 9, kb = (i >> 3) & 63, c = i & 7, p = b + k * G;
                const int tok = s_tok[k];
                if (tok >= 0) {
                    const int* src = reinterpret_cast<const int*>(x + (long long)tok * D + kb * 64);
                    v[u].x = static_cast<unsigned>(__ldcg(src + c));
                    v[u].y = static_cast<unsigned>(__ldcg(src + c + 8));
                    v[u].z = static_cast<unsigned>(__ldcg(src + c + 16));
                    v[u].w = static_cast<unsigned>(__ldcg(src + c + 24));
                }
                dst[u] = ((long long)kb * pcap + p) * 64 + ((c ^ (p & 7)) << 3);
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if (dst[u] >= 0) *reinterpret_cast<uint4*>(xs + dst[u]) = v[u];
    }
}

constexpr int MT_GC = MT_DONE + OV_N;
constexpr int MT_SM = MT_DONE + OV_N;
__device__ __forceinline__ uint32_t fg_colbits(uint32_t m, int lane) {
#pragma unroll
    for (int j = 16; j >= 1; j >>= 1) {
        const uint32_t mk = j == 16 ? 0x0000FFFFu : (j == 8 ? 0x00FF00FFu : (j == 4 ? 0x0F0F0F0Fu : (j == 2 ? 0x33333333u : 0x55555555u)));
        const uint32_t t = __shfl_xor_sync(0xffffffffu, m, j);
        m = (lane & j) ? ((m & ~mk) | ((t >> j) & mk)) : ((m & mk) | ((t & mk) << j));
    }
    return m;
}
template <int NC>
__device__ __forceinline__ void fg_bal(const int* __restrict__ ids, int T, uint32_t* s_bal, int (&e8)[8 / (NC / 32)][TOPK],
                                       int tid) {
    constexpr int NW = NC / 32, GPW = 8 / NW;
    const int lane = tid & 31, warp = tid >> 5;
    const int ng = (T + 31) >> 5;
#pragma unroll
    for (int j = 0; j < GPW; ++j) {
        const int gr = warp + j * NW, tok = 32 * gr + lane;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) e8[j][s] = (gr < ng && tok < T) ? __ldcg(ids + tok * TOPK + s) : -1;
    }
#pragma unroll
    for (int j = 0; j < GPW; ++j) {
        const int gr = warp + j * NW;
        uint32_t m = 0u;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
            const int e = e8[j][s];
            if (static_cast<unsigned>(e) < static_cast<unsigned>(NE)) m |= 1u << e;
            else e8[j][s] = -1;
        }
        if (gr < ng) s_bal[gr * NE + lane] = fg_colbits(m, lane);
    }
}
template <int PT>
__device__ __forceinline__ void fg_meta(const uint32_t* s_bal, int* s_wc, int* s_off, int* s_ord, int T, int* s_meta,
                                        int* meta, bool lead, int lane) {
    const int ng = (T + 31) >> 5;
    int acc = 0;
    for (int gr = 0; gr < ng; ++gr) {
        const int c = __popc(s_bal[gr * NE + lane]);
        s_wc[gr * NE + lane] = acc;
        acc += c;
    }
    const int cnt = acc;
    int r = 0;
#pragma unroll 4
    for (int j = 0; j < NE; ++j) {
        const int cj = __shfl_sync(0xffffffffu, cnt, j);
        r += (cj > cnt) || (cj == cnt && j < lane);
    }
    s_ord[r] = lane;
    __syncwarp();
    const int e = s_ord[lane];
    const int c = __shfl_sync(0xffffffffu, cnt, e);
    const int np = (c + PT - 1) / PT, r8 = (c + 7) & ~7;
    int inp = np, irw = r8;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int a1 = __shfl_up_sync(0xffffffffu, inp, d), a2 = __shfl_up_sync(0xffffffffu, irw, d);
        if (lane >= d) {
            inp += a1;
            irw += a2;
        }
    }
    const int pb = inp - np, off = irw - r8;
    const int n_act = __popc(__ballot_sync(0xffffffffu, c > 0));
    const int passes = __shfl_sync(0xffffffffu, inp, 31), rows = __shfl_sync(0xffffffffu, irw, 31);
    s_off[e] = off;
    const int fld[7] = {MT_E, MT_OFF, MT_CNT, MT_NP, MT_PB, MT_UB, MT_KS};
    const int val[7] = {e, off, c, np, pb, pb, 1};
#pragma unroll
    for (int f = 0; f < 7; ++f) {
        s_meta[fld[f] + lane] = val[f];
        if (lead) meta[fld[f] + lane] = val[f];
    }
    if (lane < 8) {
        const int hv = (lane == 0 || lane == 3) ? n_act : (lane == 2 ? rows : ((lane == 4 || lane == 7) ? passes : 0));
        s_meta[lane] = hv;
        if (lead) meta[lane] = hv;
    }
}
template <int NC, int MODE = 0>
__device__ __forceinline__ void fg_pairs(const uint32_t* s_bal, const int* s_wc, const int* s_off, int T,
                                         const int (&e8)[8 / (NC / 32)][TOPK], int* s_tok, bool lead, int* pair_tok,
                                         int* pair_of, int tid, int* s_ptok = nullptr) {
    constexpr int NW = NC / 32, GPW = 8 / NW;
    const int lane = tid & 31, warp = tid >> 5;
    const int G = static_cast<int>(gridDim.x), b = static_cast<int>(blockIdx.x);
    const float inv = 1.0f / static_cast<float>(G);
    const int ng = (T + 31) >> 5;
    const uint32_t lt = (1u << lane) - 1u;
#pragma unroll
    for (int j = 0; j < GPW; ++j) {
        const int gr = warp + j * NW;
        if (gr >= ng) continue;
        const int tok = 32 * gr + lane;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
            const int e = e8[j][s];
            int p = -1;
            if (e >= 0) {
                p = s_off[e] + s_wc[gr * NE + e] + __popc(s_bal[gr * NE + e] & lt);
                if constexpr (MODE == 1) {
                    s_ptok[p] = tok;
                } else {
                    const int d = p - b;
                    if (d >= 0) {
                        const int k = __float2int_rn(static_cast<float>(d) * inv);
                        if (k * G == d) s_tok[k] = tok;
                    }
                    if (lead) pair_tok[p] = tok;
                }
            }
            if (lead && tok < T) pair_of[tok * TOPK + s] = p;
        }
    }
}
template <int PT, bool AR = false>
__device__ __forceinline__ void fg_count(const int* s_meta, int* cb, int lane) {
    const int G = static_cast<int>(gridDim.x), b = static_cast<int>(blockIdx.x);
    const int rows = s_meta[2], n_act = s_meta[0];
    const int nloc = rows > b ? (rows - 1 - b) / G + 1 : 0;
    const int lo = lane < n_act ? s_meta[MT_OFF + lane] : 0x7fffffff;
    const int hi = lane < n_act ? lo + ((s_meta[MT_CNT + lane] + 7) & ~7) : 0;
    const int pbr = lane < n_act ? s_meta[MT_PB + lane] : 0;
    if (lane == 0) {
        if constexpr (AR) asm volatile("fence.acq_rel.gpu;" ::: "memory");
        else __threadfence();
    }
    for (int k = 0; k < nloc; ++k) {
        const int p = b + k * G;
        const uint32_t hit = __ballot_sync(0xffffffffu, lo <= p && p < hi);
        const int r = __ffs(hit) - 1;
        const int lor = __shfl_sync(0xffffffffu, lo, r & 31), pbx = __shfl_sync(0xffffffffu, pbr, r & 31);
        if (lane == 0 && r >= 0) atomicAdd(cb + MT_GC + pbx + (p - lor) / PT, 1);
    }
    if (lane == 0) atomicAdd(cb + 1, 1);
}

template <int PT, int OVZ, bool ETR = false, bool NOP = false, int NB = 0, bool RG2 = false, int RP = 0,
          bool RG3 = false, bool QZ = false, int RGPB = 0>
__global__ void __launch_bounds__(1024) rg_kernel(const int* ids, int T, int* meta, int* pair_tok, int* pair_of,
                                                  int pcap, const __nv_bfloat16* x, __nv_bfloat16* xs,
                                                  const uint8_t* w13r, int npf) {
    __shared__ int s_wc[32][NE];
    __shared__ int s_cnt[NE], s_off[NE], s_rank[NE];
    __shared__ int s_rows;
    __shared__ int s_ptok[8 * 256 + 256];
    pdl_wait();
    if constexpr (ETR) pdl_trigger();
    if constexpr (NOP) {
        if (blockIdx.x == 0) {
            if (threadIdx.x == 0) {
                meta[1] = 0;
                meta[5] = 0;
                meta[6] = 0;
            }
            if constexpr (OVZ != 0) {
                if (threadIdx.x < OV_N) meta[MT_DONE + threadIdx.x] = 0;
            }
        }
        if constexpr (!ETR) pdl_trigger();
        return;
    }
    if constexpr (RG2) {
        __shared__ int s_meta2[META_INTS];
        __shared__ int s_scr[18 * NE];
        __shared__ int s_tok2[24];
        if constexpr (RP == 2) {
            for (int i = threadIdx.x; i < pcap; i += blockDim.x) s_ptok[i] = __ldcg(pair_tok + i);
            if (threadIdx.x == 0) s_meta2[2] = __ldcg(meta + 2);
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                meta[1] = 0;
                meta[5] = 0;
                meta[6] = 0;
            }
        } else if constexpr (RG3) {
            static_assert(NB == 0 && RP == 0, "RG3: no BG / probes");
            const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
            const bool lead = blockIdx.x == 0;
            uint32_t* s_bal3 = reinterpret_cast<uint32_t*>(s_scr);
            int e8r[1][TOPK];
            for (int i = tid; i < pcap; i += 1024) s_ptok[i] = -1;
            if (warp < 8) fg_bal<256>(ids, T, s_bal3, e8r, tid);
            __syncthreads();
            if (warp == 0)
                fg_meta<PT>(s_bal3, s_scr + 8 * NE, s_scr + 16 * NE, s_scr + 17 * NE, T, s_meta2, meta, lead, lane);
            __syncthreads();
            if (warp < 8)
                fg_pairs<256, 1>(s_bal3, s_scr + 8 * NE, s_scr + 16 * NE, T, e8r, nullptr, lead, nullptr, pair_of, tid,
                                 s_ptok);
        } else {
            fd_route<PT, 1024, NB>(ids, T, s_meta2, meta, pair_tok, pair_of, pcap, s_tok2, s_scr,
                                   static_cast<int>(threadIdx.x), s_ptok);
        }
        if constexpr (OVZ != 0) {
            if (blockIdx.x == 0 && threadIdx.x < OV_N) meta[MT_DONE + threadIdx.x] = 0;
        }
        if constexpr (QZ) {
            if (blockIdx.x == 0 && threadIdx.x < 256) meta[MT_SM + threadIdx.x] = 0;
        }
        if constexpr (RGPB > 0) {
            static_assert(NB == 0, "RGP: no BG");
            if (threadIdx.x < 3) {
                const int u = static_cast<int>(blockIdx.x + threadIdx.x * gridDim.x);
                if (u < npf && u < 64 * s_meta2[4]) {
                    const SBUnit h = sb_unit_of(s_meta2, u, s_meta2[0], PT, 64, true);
                    const int kbh = KB / h.ks;
                    const int nkb = kbh < RGPB ? kbh : RGPB;
                    const uint8_t* src = w13r + ((long long)h.e * 64 + h.rb) * (long long)(KB * REC)
                                         + (long long)h.kh * kbh * REC;
                    for (int k = 0; k < nkb; k += 2)
                        prefetch_l2(src + (long long)k * REC, static_cast<uint32_t>((nkb - k < 2 ? nkb - k : 2) * REC));
                }
            }
        }
        __syncthreads();
        if constexpr (RP == 1) {
            pdl_trigger();
            return;
        }
        const int rows2 = s_meta2[2];
        const int n2 = rows2 * 512;
        const int stride = static_cast<int>(gridDim.x * blockDim.x);
        for (int i0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i0 < n2; i0 += 2 * stride) {
            uint4 v[2];
            long long dst[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int i = i0 + u * stride;
                v[u] = make_uint4(0u, 0u, 0u, 0u);
                dst[u] = -1;
                if (i < n2) {
                    const int p = i >> 9, kb = (i >> 3) & 63, c = i & 7;
                    const int tok = s_ptok[p];
                    if (tok >= 0) {
                        const int* src = reinterpret_cast<const int*>(x + (long long)tok * D + kb * 64);
                        v[u].x = static_cast<unsigned>(__ldcg(src + c));
                        v[u].y = static_cast<unsigned>(__ldcg(src + c + 8));
                        v[u].z = static_cast<unsigned>(__ldcg(src + c + 16));
                        v[u].w = static_cast<unsigned>(__ldcg(src + c + 24));
                    }
                    dst[u] = ((long long)kb * pcap + p) * 64 + ((c ^ (p & 7)) << 3);
                }
            }
#pragma unroll
            for (int u = 0; u < 2; ++u)
                if (dst[u] >= 0) *reinterpret_cast<uint4*>(xs + dst[u]) = v[u];
        }
        pdl_trigger();
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool lead = blockIdx.x == 0;
    int e8[TOPK], rk[TOPK];
    uint32_t m = 0u;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
        int e = tid < T ? __ldcg(ids + tid * TOPK + s) : -1;
        if (static_cast<unsigned>(e) < static_cast<unsigned>(NE)) m |= 1u << e;
        else e = -1;
        e8[s] = e;
        rk[s] = 0;
    }
    const int nw = (T + 31) >> 5;
    if (warp < nw) {
        const uint32_t lt = (1u << lane) - 1u;
#pragma unroll 4
        for (int e = 0; e < NE; ++e) {
            const uint32_t b = __ballot_sync(0xffffffffu, (m >> e) & 1u);
            const int r = __popc(b & lt);
#pragma unroll
            for (int s = 0; s < TOPK; ++s) rk[s] = (e8[s] == e) ? r : rk[s];
            if (lane == 0) s_wc[warp][e] = __popc(b);
        }
    }
    __syncthreads();
    if (tid < NE) {
        int acc = 0;
        for (int w = 0; w < nw; ++w) {
            const int c = s_wc[w][tid];
            s_wc[w][tid] = acc;
            acc += c;
        }
        s_cnt[tid] = acc;
    }
    __syncthreads();
    if (tid < NE) {
        const int c = s_cnt[tid];
        int r = 0;
        for (int j = 0; j < NE; ++j) {
            const int cj = s_cnt[j];
            r += (cj > c) || (cj == c && j < tid);
        }
        s_rank[tid] = r;
    }
    __syncthreads();
    if (tid == 0) {
        int order[NE];
        for (int e = 0; e < NE; ++e) order[s_rank[e]] = e;
        int n_act = 0, passes = 0, rows = 0, ub = 0;
        for (int r = 0; r < NE; ++r) {
            const int e = order[r], c = s_cnt[e];
            if (c == 0) break;
            const bool big = NB > 0 && c > PT;
            const int np = big ? (c + NB - 1) / (NB > 0 ? NB : 1) : (c + PT - 1) / PT;
            if (lead) {
                meta[MT_E + r] = e;
                meta[MT_OFF + r] = rows;
                meta[MT_CNT + r] = c;
                meta[MT_NP + r] = np;
                meta[MT_PB + r] = passes;
                meta[MT_UB + r] = ub;
                meta[MT_KS + r] = 1 | (big ? 1 << 16 : 0);
            }
            passes += np;
            ub += big ? 2 * np : np;
            s_off[e] = rows;
            rows += (c + 7) & ~7;
            ++n_act;
        }
        if (lead) {
            meta[0] = n_act;
            meta[1] = 0;
            meta[2] = rows;
            meta[3] = n_act;
            meta[4] = ub;
            meta[5] = 0;
            meta[6] = 0;
            meta[7] = passes;
        }
        s_rows = rows;
    }
    __syncthreads();
    const int rows = s_rows;
    for (int i = tid; i < rows; i += blockDim.x) s_ptok[i] = -1;
    if constexpr (OVZ != 0) {
        if (lead && tid < OV_N) meta[MT_DONE + tid] = 0;
    }
    __syncthreads();
    if (tid < T) {
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
            int p = -1;
            if (e8[s] >= 0) {
                p = s_off[e8[s]] + s_wc[warp][e8[s]] + rk[s];
                s_ptok[p] = tid;
            }
            if (lead) pair_of[tid * TOPK + s] = p;
        }
    }
    __syncthreads();
    if (lead) {
        for (int i = tid; i < pcap; i += blockDim.x) pair_tok[i] = i < rows ? s_ptok[i] : -1;
    }
    const int n = rows * 512;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        const int p = i >> 9, kb = (i >> 3) & 63, c = i & 7;
        const int tok = s_ptok[p];
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tok >= 0) {
            const int* src = reinterpret_cast<const int*>(x + (long long)tok * D + kb * 64);
            v.x = static_cast<unsigned>(__ldcg(src + c));
            v.y = static_cast<unsigned>(__ldcg(src + c + 8));
            v.z = static_cast<unsigned>(__ldcg(src + c + 16));
            v.w = static_cast<unsigned>(__ldcg(src + c + 24));
        }
        *reinterpret_cast<uint4*>(xs + ((long long)kb * pcap + p) * 64 + ((c ^ (p & 7)) << 3)) = v;
    }
    pdl_trigger();
}

template <int N>
__device__ __forceinline__ void wgmma_rsi(float (&d)[N / 2], uint32_t a0, uint32_t a1, uint32_t a2,
                                          uint32_t a3, uint64_t desc);
template <>
__device__ __forceinline__ void wgmma_rsi<8>(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                             uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rsi<16>(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2,
                                             uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rsi<24>(float (&d)[12], uint32_t a0, uint32_t a1, uint32_t a2,
                                             uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rsi<32>(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2,
                                             uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rsi<40>(float (&d)[20], uint32_t a0, uint32_t a1, uint32_t a2,
                                             uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rsi<48>(float (&d)[24], uint32_t a0, uint32_t a1, uint32_t a2,
                                             uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rsi<56>(float (&d)[28], uint32_t a0, uint32_t a1, uint32_t a2,
                                             uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}

__device__ __forceinline__ void wgmma_fence_kb1(const uint32_t (&a)[4][4], const uint64_t (&d)[4]) {
    asm volatile("wgmma.fence.sync.aligned;"
                 :: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]),
                    "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]),
                    "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]),
                    "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]),
                    "l"(d[0]), "l"(d[1]), "l"(d[2]), "l"(d[3])
                 : "memory");
}
__device__ __forceinline__ void wgmma_fence_kb2(const uint32_t (&a)[2][4][4], const uint64_t (&d)[4]) {
    asm volatile("wgmma.fence.sync.aligned;"
                 :: "r"(a[0][0][0]), "r"(a[0][0][1]), "r"(a[0][0][2]), "r"(a[0][0][3]),
                    "r"(a[0][1][0]), "r"(a[0][1][1]), "r"(a[0][1][2]), "r"(a[0][1][3]),
                    "r"(a[0][2][0]), "r"(a[0][2][1]), "r"(a[0][2][2]), "r"(a[0][2][3]),
                    "r"(a[0][3][0]), "r"(a[0][3][1]), "r"(a[0][3][2]), "r"(a[0][3][3]),
                    "r"(a[1][0][0]), "r"(a[1][0][1]), "r"(a[1][0][2]), "r"(a[1][0][3]),
                    "r"(a[1][1][0]), "r"(a[1][1][1]), "r"(a[1][1][2]), "r"(a[1][1][3]),
                    "r"(a[1][2][0]), "r"(a[1][2][1]), "r"(a[1][2][2]), "r"(a[1][2][3]),
                    "r"(a[1][3][0]), "r"(a[1][3][1]), "r"(a[1][3][2]), "r"(a[1][3][3]),
                    "l"(d[0]), "l"(d[1]), "l"(d[2]), "l"(d[3])
                 : "memory");
}
__device__ __forceinline__ void named_bar_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void named_bar_arrive(int id, int threads) {
    asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int ld_acq(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

template <bool W13, int KS, int NMAX>
__device__ __forceinline__ void ip_load_words(uint32_t sd, int w, int lane, uint4 (&v0)[KS], uint4 (&v1)[KS],
                                              uint32_t (&scv)[KS]) {
    constexpr int SLAB = NMAX * 128;
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        const uint32_t rd = sd + static_cast<uint32_t>(KS * SLAB + kk * REC);
        if constexpr (W13) {
            v0[kk] = lds128(rd + static_cast<uint32_t>(w * 1024 + lane * 16));
            v1[kk] = lds128(rd + static_cast<uint32_t>(w * 1024 + 512 + lane * 16));
            scv[kk] = lds32(rd + static_cast<uint32_t>(4096 + w * 128 + lane * 4));
        } else {
            v0[kk] = lds128(rd + static_cast<uint32_t>(w * 512 + lane * 16));
            v1[kk] = lds128(rd + static_cast<uint32_t>((w + 4) * 512 + lane * 16));
            scv[kk] = lds16(rd + static_cast<uint32_t>(4096 + w * 64 + lane * 2)) |
                      (lds16(rd + static_cast<uint32_t>(4096 + (w + 4) * 64 + lane * 2)) << 16);
        }
    }
}

__device__ __forceinline__ void wgmma_fence_g(const uint32_t (&a)[2][2][4], const uint64_t (&d)[2]) {
    asm volatile("wgmma.fence.sync.aligned;"
                 :: "r"(a[0][0][0]), "r"(a[0][0][1]), "r"(a[0][0][2]), "r"(a[0][0][3]),
                    "r"(a[0][1][0]), "r"(a[0][1][1]), "r"(a[0][1][2]), "r"(a[0][1][3]),
                    "r"(a[1][0][0]), "r"(a[1][0][1]), "r"(a[1][0][2]), "r"(a[1][0][3]),
                    "r"(a[1][1][0]), "r"(a[1][1][1]), "r"(a[1][1][2]), "r"(a[1][1][3]),
                    "l"(d[0]), "l"(d[1])
                 : "memory");
}
__device__ __forceinline__ void wgmma_wait0_after(const uint32_t (&a)[2][2][4]) {
    asm volatile("wgmma.wait_group.sync.aligned 0;"
                 :: "r"(a[0][0][0]), "r"(a[0][0][1]), "r"(a[0][0][2]), "r"(a[0][0][3]),
                    "r"(a[0][1][0]), "r"(a[0][1][1]), "r"(a[0][1][2]), "r"(a[0][1][3]),
                    "r"(a[1][0][0]), "r"(a[1][0][1]), "r"(a[1][0][2]), "r"(a[1][0][3]),
                    "r"(a[1][1][0]), "r"(a[1][1][1]), "r"(a[1][1][2]), "r"(a[1][1][3])
                 : "memory");
}
template <bool LO, int XF = 0>
__device__ __forceinline__ void prs_dequant(const uint4& v0, const uint4& v1, uint32_t s0, uint32_t s08,
                                            uint32_t s1, uint32_t s18, uint32_t (&a)[2][2][4]) {
    static_assert(!ip_xs(XF), "SS / DQX2: not with PRS / G2 (the two words of a pair dequantize at different times)");
    dq8<XF, 0>(LO ? v0.x : v0.y, s0, a[0][0]);
    dq8<XF, 0>(LO ? v0.z : v0.w, s08, a[0][1]);
    dq8<XF, 0>(LO ? v1.x : v1.y, s1, a[1][0]);
    dq8<XF, 0>(LO ? v1.z : v1.w, s18, a[1][1]);
}
template <int N>
__device__ __forceinline__ void prs_issue(float (&acc)[2][N / 2], const uint32_t (&a)[2][2][4], const uint64_t (&d)[2]) {
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int h = 0; h < 2; ++h)
            wgmma_rsi<N>(acc[h], a[h][0][2 * s], a[h][1][2 * s], a[h][0][2 * s + 1], a[h][1][2 * s + 1], d[s]);
}

template <bool W13, int N, int NMAX, int S, int KS, int XF = 0>
__device__ __forceinline__ void ip_kloop_prs(float (&acc)[2][N / 2], int nq, uint32_t& q, uint32_t sbase,
                                             uint32_t fullb, uint32_t emptyb, int w, int lane) {
    constexpr int STAGE = sb_stage(NMAX, KS);
    constexpr int SLAB = NMAX * 128;
    uint32_t st = q % static_cast<uint32_t>(S);
    uint32_t sd = sbase + st * static_cast<uint32_t>(STAGE);
    uint4 v0[KS], v1[KS];
    uint32_t scv[KS];
    ip_load_words<W13, KS, NMAX>(sd, w, lane, v0, v1, scv);
    uint32_t s0, s08, s1, s18;
    lane_scales<XF & 1>(scv[0], s0, s08, s1, s18);
    uint32_t ra[2][2][4], rb[2][2][4];
    prs_dequant<true, XF>(v0[0], v1[0], s0, s08, s1, s18, ra);
#pragma unroll 1
    for (int kq = 0; kq < nq; ++kq) {
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            const uint64_t dslab = desc_sw128(sd + static_cast<uint32_t>(kk * SLAB));
            const uint64_t da[2] = {dslab, dslab + 2ull};
            const uint64_t db[2] = {dslab + 4ull, dslab + 6ull};
            wgmma_fence_g(ra, da);
            prs_issue<N>(acc, ra, da);
            wgmma_commit();
            prs_dequant<false, XF>(v0[kk], v1[kk], s0, s08, s1, s18, rb);
            wgmma_wait0_after(rb);
            wgmma_fence_g(rb, db);
            prs_issue<N>(acc, rb, db);
            wgmma_commit();
            if (kk + 1 < KS) {
                lane_scales<XF & 1>(scv[kk + 1], s0, s08, s1, s18);
                prs_dequant<true, XF>(v0[kk + 1], v1[kk + 1], s0, s08, s1, s18, ra);
                wgmma_wait0_after(ra);
            } else {
                const uint32_t st2 = (q + 1u) % static_cast<uint32_t>(S);
                const uint32_t sd2 = sbase + st2 * static_cast<uint32_t>(STAGE);
                if (kq + 1 < nq) {
                    mbar_wait(fullb + 8u * st2, ((q + 1u) / static_cast<uint32_t>(S)) & 1u);
                    ip_load_words<W13, KS, NMAX>(sd2, w, lane, v0, v1, scv);
                    lane_scales<XF & 1>(scv[0], s0, s08, s1, s18);
                    prs_dequant<true, XF>(v0[0], v1[0], s0, s08, s1, s18, ra);
                }
                wgmma_wait0_after(ra);
                __syncwarp();
                if (lane == 0) mbar_arrive(emptyb + 8u * st);
                ++q;
                st = st2;
                sd = sd2;
            }
        }
    }
}

__device__ __forceinline__ int lds_acq(uint32_t a) {
    int v;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
    return v;
}
__device__ __forceinline__ void hq_post(uint32_t hq, int gp) {
    const int n = lds_acq(hq);
    for (uint32_t it = 0; n - lds_acq(hq + 4) >= 4; ++it) {
        if (it > (1u << 24)) __trap();
        __nanosleep(128);
    }
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(hq + 8u + 4u * static_cast<uint32_t>(n & 3)), "r"(gp) : "memory");
    asm volatile("red.release.cta.shared.add.s32 [%0], 1;" :: "r"(hq) : "memory");
}
template <int NWG>
__device__ __forceinline__ void hq_helper(uint32_t hq0, int* meta_done) {
    int hc[NWG];
#pragma unroll
    for (int c = 0; c < NWG; ++c) hc[c] = 0;
    int stops = 0;
    for (uint32_t it = 0; stops < NWG; ++it) {
        bool any = false;
#pragma unroll
        for (int c = 0; c < NWG; ++c) {
            const uint32_t hq = hq0 + 24u * c;
            const int uc = lds_acq(hq);
            if (hc[c] < uc) {
                any = true;
                __threadfence();
                for (; hc[c] < uc; ++hc[c]) {
                    int gp;
                    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(gp) : "r"(hq + 8u + 4u * static_cast<uint32_t>(hc[c] & 3)) : "memory");
                    if (gp < 0) ++stops;
                    else atomicAdd(meta_done + gp, 4);
                }
                asm volatile("st.release.cta.shared.b32 [%0], %1;" :: "r"(hq + 4u), "r"(hc[c]) : "memory");
            }
        }
        if (!any) __nanosleep(200);
        if (it > (1u << 26)) __trap();
    }
}

__host__ __device__ constexpr int ip_ksu(int nt, int stage) {
    return stage / (REC + nt * 1024) > 8 ? 8 : stage / (REC + nt * 1024);
}
__host__ __device__ constexpr int ip_ntb(int nt) {
    return nt <= 4 ? nt : (nt <= 6 ? 6 : (nt <= 8 ? 8 : (nt <= 12 ? 12 : 16)));
}
__host__ __device__ constexpr int ip_sa(int xf) { return (xf & 8388608) ? 3 : ((xf & 16777216) ? 2 : 0); }
__host__ __device__ constexpr int ip_stw(int ks) { return ks * REC; }
__host__ __device__ constexpr int ip_sta(int nmax, int ks) { return ks * nmax * 128; }
__host__ __device__ constexpr bool ip_p4(int xf) { return xf < 0; }
__host__ __device__ constexpr bool ip_p4c(int xf) { return xf < 0 && (xf & 524288) != 0; }
__host__ __device__ constexpr bool ip_pk3x(int xf) { return xf >= 0 && (xf & 524288) != 0; }
__host__ __device__ constexpr int ip_p4s(int xf) { return ip_p4c(xf) ? 23552 : (ip_p4(xf) ? sb_stage(8, 4) : 0); }
__host__ __device__ constexpr int ip_p4k(int xf, int nt) {
    return !ip_p4(xf) ? 0 : (nt == 1 ? 4 : (ip_p4c(xf) && nt <= 3 ? 3 : 0));
}
__host__ __device__ constexpr int ip_stage(int nmax, int ks, int xf) {
    return sb_stage(nmax, ks) < ip_p4s(xf) ? ip_p4s(xf) : sb_stage(nmax, ks);
}
__host__ __device__ constexpr int ip_p4lvl(int xf) { return ip_p4c(xf) ? 2 : (ip_p4(xf) ? 1 : 0); }
__host__ __device__ constexpr int ip_p4xf(int lvl) {
    return lvl == 0 ? 0 : (lvl == 1 ? (-2147483647 - 1) : ((-2147483647 - 1) | 524288));
}
__host__ __device__ constexpr int ip_ring(int nmax, int s, int ks, int xf) {
    return ip_sa(xf) > 0 ? s * ip_stw(ks) + ip_sa(xf) * ip_sta(nmax, ks) : s * ip_stage(nmax, ks, xf);
}

template <bool REL = false, bool NF = false, bool AR = false>
__device__ __forceinline__ void ip_ov_flush(int& pend, int* meta_done, int lane) {
    if (pend >= 0) {
        if constexpr (NF) {
            __syncwarp();
            if (lane == 0) atomicAdd(meta_done + pend, 1);
        } else if constexpr (AR) {
            __syncwarp();
            if (lane == 0) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                atomicAdd(meta_done + pend, 1);
            }
        } else if constexpr (REL) {
            __syncwarp();
            if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(meta_done + pend) : "memory");
        } else {
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(meta_done + pend, 1);
        }
        pend = -1;
    }
}
__device__ __forceinline__ void ip_ov_flush2(int& pend, int* meta_done, int lane, bool force) {
    if (pend >= 0 && (force || pend >= 65536)) {
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            atomicAdd(meta_done + (pend & 0xFFFF), 1);
            if (pend >= 65536) atomicAdd(meta_done + ((pend >> 16) - 1), 1);
        }
        pend = -1;
    }
}
__device__ __forceinline__ bool ovp_drain(uint32_t hq, int* meta_done, int& hc, bool& stop) {
    const int uc = lds_acq(hq);
    if (hc >= uc) return false;
    __threadfence();
    for (; hc < uc; ++hc) {
        int gp;
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(gp) : "r"(hq + 8u + 4u * static_cast<uint32_t>(hc & 3)) : "memory");
        if (gp < 0) stop = true;
        else atomicAdd(meta_done + gp, 4);
    }
    asm volatile("st.release.cta.shared.b32 [%0], %1;" :: "r"(hq + 4u), "r"(hc) : "memory");
    return true;
}

template <bool W13>
__device__ __forceinline__ void ip_words(uint32_t rd, int w, int lane, uint4& v0, uint4& v1, uint32_t& scv) {
    if constexpr (W13) {
        v0 = lds128(rd + static_cast<uint32_t>(w * 1024 + lane * 16));
        v1 = lds128(rd + static_cast<uint32_t>(w * 1024 + 512 + lane * 16));
        scv = lds32(rd + static_cast<uint32_t>(4096 + w * 128 + lane * 4));
    } else {
        v0 = lds128(rd + static_cast<uint32_t>(w * 512 + lane * 16));
        v1 = lds128(rd + static_cast<uint32_t>((w + 4) * 512 + lane * 16));
        scv = lds16(rd + static_cast<uint32_t>(4096 + w * 64 + lane * 2)) |
              (lds16(rd + static_cast<uint32_t>(4096 + (w + 4) * 64 + lane * 2)) << 16);
    }
}

template <bool W13, int NT, int NMAX, int S, int KS, int NTS, int PROBE, int XF>
__device__ __forceinline__ void ip_kloop_pack(float (&acc)[2][4 * NT], uint32_t& q, uint32_t sbase, uint32_t fullb,
                                              uint32_t emptyb, int w, int lane, long long& t_full, long long& t_wg) {
    static_assert(!ip_xs(XF), "SS / DQX2: not with PACK");
    constexpr int STAGE = sb_stage(NMAX, KS);
    constexpr int SLAB = NT * 1024;
    constexpr int KSU = ip_ksu(NT, STAGE);
    constexpr int RECOFF = KSU * SLAB;
    constexpr int N = 8 * NT;
    const int nst = (KB + KSU - 1) / KSU;
    const uint32_t lrow = static_cast<uint32_t>((lane & 7) * 128);
    const uint32_t loff0 = static_cast<uint32_t>((((lane >> 3)) ^ (lane & 7)) << 4);
    const uint32_t loff1 = static_cast<uint32_t>((((lane >> 3) + 4) ^ (lane & 7)) << 4);
#pragma unroll 1
    for (int kq = 0; kq < nst; ++kq) {
        const uint32_t st = q % static_cast<uint32_t>(S);
        if (kq > 0) {
            [[maybe_unused]] long long a14 = 0;
            if constexpr (PROBE == 14) a14 = clock64();
            mbar_wait(fullb + 8u * st, (q / static_cast<uint32_t>(S)) & 1u);
            if constexpr (PROBE == 14) t_full += clock64() - a14;
        }
        const uint32_t sd = sbase + st * static_cast<uint32_t>(STAGE);
        const int kbs = KB - kq * KSU < KSU ? KB - kq * KSU : KSU;
        uint4 v0, v1;
        uint32_t scv;
        ip_words<W13>(sd + RECOFF, w, lane, v0, v1, scv);
#pragma unroll 1
        for (int kk = 0; kk < kbs; ++kk) {
            uint4 n0 = v0, n1 = v1;
            uint32_t nsc = scv;
            if (kk + 1 < kbs) ip_words<W13>(sd + static_cast<uint32_t>(RECOFF + (kk + 1) * REC), w, lane, n0, n1, nsc);
            uint32_t s0, s08, s1, s18;
            lane_scales<XF & 1>(scv, s0, s08, s1, s18);
            uint32_t a[2][4][4];
            dq8<XF, PROBE>(v0.x, s0, a[0][0]);
            dq8<XF, PROBE>(v0.z, s08, a[0][1]);
            dq8<XF, PROBE>(v0.y, s0, a[0][2]);
            dq8<XF, PROBE>(v0.w, s08, a[0][3]);
            dq8<XF, PROBE>(v1.x, s1, a[1][0]);
            dq8<XF, PROBE>(v1.z, s18, a[1][1]);
            dq8<XF, PROBE>(v1.y, s1, a[1][2]);
            dq8<XF, PROBE>(v1.w, s18, a[1][3]);
            const uint32_t slab = sd + static_cast<uint32_t>(kk * SLAB);
            if constexpr (NT <= NTS) {
                const uint32_t sl = slab + lrow;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
#pragma unroll
                    for (int qq = 0; qq < 2; ++qq) {
                        uint32_t bf[4];
                        ldsm_x4(sl + static_cast<uint32_t>(j * 1024) + (qq ? loff1 : loff0), bf[0], bf[1], bf[2], bf[3]);
#pragma unroll
                        for (int s2 = 0; s2 < 2; ++s2) {
                            const int s = 2 * qq + s2, p = s >> 1, k2 = s & 1;
#pragma unroll
                            for (int h = 0; h < 2; ++h)
                                mma16816(&acc[h][4 * j], a[h][2 * p][2 * k2], a[h][2 * p + 1][2 * k2],
                                         a[h][2 * p][2 * k2 + 1], a[h][2 * p + 1][2 * k2 + 1], bf[2 * s2], bf[2 * s2 + 1]);
                        }
                    }
                }
            } else {
                const uint64_t dslab = desc_sw128(slab);
                const uint64_t dk[4] = {dslab, dslab + 2ull, dslab + 4ull, dslab + 6ull};
                wgmma_fence_kb2(a, dk);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int p = s >> 1, k2 = s & 1;
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        wgmma_rsi<N>(acc[h], a[h][2 * p][2 * k2], a[h][2 * p + 1][2 * k2], a[h][2 * p][2 * k2 + 1],
                                     a[h][2 * p + 1][2 * k2 + 1], dk[s]);
                }
                wgmma_commit();
                [[maybe_unused]] long long b14 = 0;
                if constexpr (PROBE == 14) b14 = clock64();
                wgmma_wait<0>();
                if constexpr (PROBE == 14) t_wg += clock64() - b14;
            }
            v0 = n0;
            v1 = n1;
            scv = nsc;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(emptyb + 8u * st);
        ++q;
    }
}

__host__ __device__ constexpr bool ip_pk3(int nt, int nts, int stage, int ks) {
    return nt <= nts && ip_ksu(nt, stage) > ks;
}
__host__ __device__ constexpr int ip_fk(int nmax, int ks, int xf) {
    return (xf & 65536) == 0 ? 1
        : ((xf & 524288) == 0 ? ks : (ip_ksu(1, sb_stage(nmax, ks)) > ks ? ip_ksu(1, sb_stage(nmax, ks)) : ks));
}
template <int NT, int XF, int PROBE>
__device__ __forceinline__ void pk3_kb(float (&acc)[2][4 * NT], const uint4& v0, const uint4& v1, uint32_t scv,
                                       uint32_t sl, uint32_t loff0, uint32_t loff1) {
    uint32_t s0, s08, s1, s18;
    lane_scales<XF & 1>(scv, s0, s08, s1, s18);
    uint32_t a[2][4][4];
    if constexpr (ip_xs(XF) && (PROBE == 0 || PROBE == 14 || PROBE == 15 || PROBE == 16 || PROBE == 17 || PROBE == 19 || PROBE == 20)) {
        dq_kb<XF>(v0, v1, scv, a);
    } else {
    dq8<XF, PROBE>(v0.x, s0, a[0][0]);
    dq8<XF, PROBE>(v0.z, s08, a[0][1]);
    dq8<XF, PROBE>(v0.y, s0, a[0][2]);
    dq8<XF, PROBE>(v0.w, s08, a[0][3]);
    dq8<XF, PROBE>(v1.x, s1, a[1][0]);
    dq8<XF, PROBE>(v1.z, s18, a[1][1]);
    dq8<XF, PROBE>(v1.y, s1, a[1][2]);
    dq8<XF, PROBE>(v1.w, s18, a[1][3]);
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int qq = 0; qq < 2; ++qq) {
            uint32_t bf[4];
            ldsm_x4(sl + static_cast<uint32_t>(j * 1024) + (qq ? loff1 : loff0), bf[0], bf[1], bf[2], bf[3]);
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                const int s = 2 * qq + s2, p = s >> 1, k2 = s & 1;
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    mma16816(&acc[h][4 * j], a[h][2 * p][2 * k2], a[h][2 * p + 1][2 * k2],
                             a[h][2 * p][2 * k2 + 1], a[h][2 * p + 1][2 * k2 + 1], bf[2 * s2], bf[2 * s2 + 1]);
            }
        }
    }
}
template <bool W13, int NT, int NMAX, int S, int KS, int PROBE, int XF>
__device__ __forceinline__ void ip_kloop_pk3(float (&acc)[2][4 * NT], uint32_t& q, uint32_t sbase, uint32_t fullb,
                                             uint32_t emptyb, int w, int lane, long long& t_full) {
    constexpr int STAGE = sb_stage(NMAX, KS);
    constexpr int SLAB = NT * 1024;
    constexpr int KSU = ip_ksu(NT, STAGE);
    constexpr int RECOFF = KSU * SLAB;
    constexpr int NST = (KB + KSU - 1) / KSU;
    constexpr int KLAST = KB - (NST - 1) * KSU;
    constexpr bool FKB = (XF & 65536) != 0;
    constexpr int FK = ip_fk(NMAX, KS, XF);
    static_assert(!FKB || FK >= KSU, "FK");
    static_assert((XF & 2) != 0, "PK3 needs LDM");
    const uint32_t lrow = static_cast<uint32_t>((lane & 7) * 128);
    const uint32_t loff0 = static_cast<uint32_t>((((lane >> 3)) ^ (lane & 7)) << 4);
    const uint32_t loff1 = static_cast<uint32_t>((((lane >> 3) + 4) ^ (lane & 7)) << 4);
#pragma unroll 1
    for (int kq = 0; kq < NST; ++kq) {
        const uint32_t st = q % static_cast<uint32_t>(S);
        const uint32_t par = (q / static_cast<uint32_t>(S)) & 1u;
        if (kq > 0) {
            [[maybe_unused]] long long a14 = 0;
            if constexpr (PROBE == 14) a14 = clock64();
            mbar_wait(fullb + 8u * (st * FK), par);
            if constexpr (PROBE == 14) t_full += clock64() - a14;
        }
        const uint32_t sd = sbase + st * static_cast<uint32_t>(STAGE);
        const int kbs = kq + 1 < NST ? KSU : KLAST;
        uint4 a0, a1, b0, b1;
        uint32_t sa, sb = 0u;
        ip_words<W13>(sd + RECOFF, w, lane, a0, a1, sa);
        uint32_t sl = sd + lrow;
        uint32_t rd = sd + static_cast<uint32_t>(RECOFF + REC);
        uint32_t fb = fullb + 8u * (st * FK + 1u);
#pragma unroll 1
        for (int kk = 0; kk < kbs; kk += 2) {
            const bool has1 = kk + 1 < kbs;
            if constexpr (FKB) {
                pk3_kb<NT, XF, PROBE>(acc, a0, a1, sa, sl, loff0, loff1);
                if (has1) {
                    [[maybe_unused]] long long f14 = 0;
                    if constexpr (PROBE == 14) f14 = clock64();
                    mbar_wait(fb, par);
                    if constexpr (PROBE == 14) t_full += clock64() - f14;
                    ip_words<W13>(rd, w, lane, b0, b1, sb);
                    pk3_kb<NT, XF, PROBE>(acc, b0, b1, sb, sl + static_cast<uint32_t>(SLAB), loff0, loff1);
                    if (kk + 2 < kbs) {
                        if constexpr (PROBE == 14) f14 = clock64();
                        mbar_wait(fb + 8u, par);
                        if constexpr (PROBE == 14) t_full += clock64() - f14;
                        ip_words<W13>(rd + static_cast<uint32_t>(REC), w, lane, a0, a1, sa);
                    }
                }
                fb += 16u;
            } else {
                if (has1) ip_words<W13>(rd, w, lane, b0, b1, sb);
                pk3_kb<NT, XF, PROBE>(acc, a0, a1, sa, sl, loff0, loff1);
                if (has1) {
                    if (kk + 2 < kbs) ip_words<W13>(rd + static_cast<uint32_t>(REC), w, lane, a0, a1, sa);
                    pk3_kb<NT, XF, PROBE>(acc, b0, b1, sb, sl + static_cast<uint32_t>(SLAB), loff0, loff1);
                }
            }
            sl += static_cast<uint32_t>(2 * SLAB);
            rd += static_cast<uint32_t>(2 * REC);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(emptyb + 8u * st);
        ++q;
    }
}

template <bool W13, int NT, int NMAX, int S, int KS, int PROBE, int OV, int NTS, int KSP, int PRS = 0, int XF = 0,
          int XG = 0>
__device__ __forceinline__ void ip_unit(const SBUnit& hu, uint32_t& q, uint32_t sbase, uint32_t fullb,
                                        uint32_t emptyb, int w, int lane, const float* __restrict__ gs,
                                        const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* out,
                                        float* partial, int pcap, bool& ofs, int* meta_done, int* ksp, int& pend,
                                        uint32_t stgb, int wgc, uint32_t hq) {
    constexpr bool HLP = W13 && OV != 0 && (XF & 32768) != 0;
    constexpr bool EPI = (XF & 512) != 0;
    constexpr bool OVW = W13 && OV != 0 && EPI && !HLP && (XG & 16) != 0;
    constexpr bool OVP = W13 && OV != 0 && EPI && !HLP && (XG & 128) != 0;
    constexpr bool OV2 = W13 && OV != 0 && EPI && !HLP && !OVP && (XG & 256) != 0;
    static_assert(!(OVW && (OVP || OV2)), "OVW: not with OVP / OV2");
    constexpr bool STG = W13 && (XF & 8192) != 0;
    static_assert(!STG || EPI, "STG needs EPI");
    static_assert(!EPI || (PRS == 0 && KSP == 0), "EPI: no PRS / KSP");
    [[maybe_unused]] float epi_gsc = 0.f, epi_n0 = 0.f, epi_n8 = 0.f, epi_m0 = 0.f, epi_m8 = 0.f;
    constexpr bool NWE = EPI && (W13 || NT < 7);
    if constexpr (EPI) {
        epi_gsc = ((XF & 262144) != 0 ? gs[hu.e] : __ldg(gs + hu.e)) * 128.0f;
        if constexpr (!W13 && NWE) {
            const int fa = 16 * (8 * hu.rb + w) + (lane >> 2), fb = fa + 64;
            epi_n0 = 1.0f + __bfloat162float(nw[fa]);
            epi_n8 = 1.0f + __bfloat162float(nw[fa + 8]);
            epi_m0 = 1.0f + __bfloat162float(nw[fb]);
            epi_m8 = 1.0f + __bfloat162float(nw[fb + 8]);
        }
    }
    constexpr int NQ = KB / KS;
    constexpr int STAGE = ip_stage(NMAX, KS, XF);
    constexpr bool PACK = (XF & 16384) != 0;
    constexpr int P4K = ip_p4k(XF, NT);
    static_assert(!ip_p4(XF) || (!PACK && (XF & 65536) == 0 && ip_sa(XF) == 0 && PRS == 0 && KSP == 0 &&
                                 P4K * (NT * 1024 + REC) <= STAGE && STAGE % 1024 == 0),
                  "P4: no PACK / FKB / SR / PRS / KSP");
    constexpr int SLAB = (PACK || P4K > 0) ? NT * 1024 : NMAX * 128;
    constexpr int KSU = PACK ? ip_ksu(NT, STAGE) : (P4K > 0 ? P4K : KS);
    constexpr bool PART = PACK || (P4K > 0 && KB % P4K != 0);
    constexpr int RECOFF = KSU * SLAB;
    constexpr bool JITW = (XF & 64) != 0 || PACK;
    constexpr bool FKB = (XF & 65536) != 0;
    constexpr int FK = ip_fk(NMAX, KS, XF);
    static_assert(!FKB || (!JITW && !PACK && PRS == 0), "FKB: no JIT / PACK / PRS");
    constexpr int N = 8 * NT;
    static_assert(KB % KS == 0, "KS must divide 64");
    static_assert(N <= NMAX, "N");
    static_assert(!PACK || (KSP == 0 && PRS == 0 && (XF & 32) == 0 && KSU >= KS), "PACK: no KSP / PRS / G2");
    constexpr bool PK3 = ip_pk3x(XF) && ip_pk3(NT, NTS, STAGE, KS);
    static_assert(!ip_pk3x(XF) || (!PACK && KSP == 0 && PRS == 0), "PK3: no PACK / KSP / PRS");
    const int g = lane >> 2, t = lane & 3;
    float acc[2][4 * NT];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4 * NT; ++i) acc[h][i] = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4 * NT; ++i) keep_f(acc[h][i]);
    const int nq = (PACK || P4K > 0) ? (KB + KSU - 1) / KSU : NQ / hu.ks;
    constexpr bool USE_PRS = PRS != 0 && NT > NTS && PROBE == 0;
    [[maybe_unused]] long long t14_0 = 0, t14_full = 0, t14_wg = 0, t14_1 = 0;
    if constexpr (PROBE == 14) t14_0 = clock64();
    if constexpr (USE_PRS) ip_kloop_prs<W13, N, NMAX, S, KS, XF>(acc, nq, q, sbase, fullb, emptyb, w, lane);
    if constexpr (PACK) ip_kloop_pack<W13, NT, NMAX, S, KS, NTS, PROBE, XF>(acc, q, sbase, fullb, emptyb, w, lane, t14_full, t14_wg);
    if constexpr (PK3) ip_kloop_pk3<W13, NT, NMAX, S, KS, PROBE, XF>(acc, q, sbase, fullb, emptyb, w, lane, t14_full);
    const uint32_t lrow = static_cast<uint32_t>((lane & 7) * 128);
    const uint32_t loff0 = static_cast<uint32_t>((((lane >> 3)) ^ (lane & 7)) << 4);
    const uint32_t loff1 = static_cast<uint32_t>((((lane >> 3) + 4) ^ (lane & 7)) << 4);
    constexpr int SA = ip_sa(XF);
    constexpr bool SR = SA > 0;
    static_assert(!SR || (!PACK && !PK3 && !FKB && PRS == 0 && KSP == 0), "SR: no PACK / PK3 / FKB / PRS / KSP");
#pragma unroll 1
    for (int kq = 0; kq < ((USE_PRS || PACK || PK3) ? 0 : nq); ++kq) {
        const uint32_t st = q % static_cast<uint32_t>(S);
        if (kq > 0) {
            [[maybe_unused]] long long a14 = 0;
            if constexpr (PROBE == 14) a14 = clock64();
            if constexpr (OVW) {
                if (pend >= 0 &&
                    __any_sync(0xffffffffu, mbar_test(fullb + 8u * (st * FK), (q / static_cast<uint32_t>(S)) & 1u) == 0u))
                    ip_ov_flush<(XF & 2048) != 0, PROBE == 19, PROBE == 20>(pend, meta_done, lane);
            }
            mbar_wait(fullb + 8u * (st * FK), (q / static_cast<uint32_t>(S)) & 1u);
            if constexpr (PROBE == 14) t14_full += clock64() - a14;
        }
        [[maybe_unused]] const uint32_t sta = SR ? q % static_cast<uint32_t>(SR ? SA : 1) : 0u;
        if constexpr (SR) {
            [[maybe_unused]] long long a14 = 0;
            if constexpr (PROBE == 14) a14 = clock64();
            mbar_wait(fullb + 8u * (S + sta), (q / static_cast<uint32_t>(SR ? SA : 1)) & 1u);
            if constexpr (PROBE == 14) t14_full += clock64() - a14;
        }
        const uint32_t sd = SR ? sbase + static_cast<uint32_t>(S * ip_stw(KS) + sta * ip_sta(NMAX, KS))
                               : sbase + st * static_cast<uint32_t>(STAGE);
        const uint32_t sdw = SR ? sbase + st * static_cast<uint32_t>(ip_stw(KS)) : sd + static_cast<uint32_t>(RECOFF);
        if constexpr (PROBE == 2) {
            __syncwarp();
            if (lane == 0) {
                mbar_arrive(emptyb + 8u * st);
                if constexpr (SR) mbar_arrive(emptyb + 8u * (S + sta));
            }
            ++q;
            continue;
        }
        const int kbs = PART ? (KB - kq * KSU < KSU ? KB - kq * KSU : KSU) : KSU;
        uint4 v0[KSU], v1[KSU];
        uint32_t scv[KSU];
#pragma unroll
        for (int kk = 0; kk < (JITW || FKB ? 1 : KSU); ++kk) {
            const uint32_t rd = sdw + static_cast<uint32_t>(kk * REC);
            if constexpr (W13) {
                v0[kk] = lds128(rd + static_cast<uint32_t>(w * 1024 + lane * 16));
                v1[kk] = lds128(rd + static_cast<uint32_t>(w * 1024 + 512 + lane * 16));
                scv[kk] = lds32(rd + static_cast<uint32_t>(4096 + w * 128 + lane * 4));
            } else {
                v0[kk] = lds128(rd + static_cast<uint32_t>(w * 512 + lane * 16));
                v1[kk] = lds128(rd + static_cast<uint32_t>((w + 4) * 512 + lane * 16));
                scv[kk] = lds16(rd + static_cast<uint32_t>(4096 + w * 64 + lane * 2)) |
                          (lds16(rd + static_cast<uint32_t>(4096 + (w + 4) * 64 + lane * 2)) << 16);
            }
        }
#pragma unroll
        for (int kk = 0; kk < KSU; ++kk) {
            if (PART && kk >= kbs) break;
            if constexpr (FKB) {
                if (kk > 0) {
                    [[maybe_unused]] long long f14 = 0;
                    if constexpr (PROBE == 14) f14 = clock64();
                    mbar_wait(fullb + 8u * (st * FK + kk), (q / static_cast<uint32_t>(S)) & 1u);
                    if constexpr (PROBE == 14) t14_full += clock64() - f14;
                    const uint32_t rd = sdw + static_cast<uint32_t>(kk * REC);
                    if constexpr (W13) {
                        v0[kk] = lds128(rd + static_cast<uint32_t>(w * 1024 + lane * 16));
                        v1[kk] = lds128(rd + static_cast<uint32_t>(w * 1024 + 512 + lane * 16));
                        scv[kk] = lds32(rd + static_cast<uint32_t>(4096 + w * 128 + lane * 4));
                    } else {
                        v0[kk] = lds128(rd + static_cast<uint32_t>(w * 512 + lane * 16));
                        v1[kk] = lds128(rd + static_cast<uint32_t>((w + 4) * 512 + lane * 16));
                        scv[kk] = lds16(rd + static_cast<uint32_t>(4096 + w * 64 + lane * 2)) |
                                  (lds16(rd + static_cast<uint32_t>(4096 + (w + 4) * 64 + lane * 2)) << 16);
                    }
                }
            }
            if constexpr (JITW) {
                if (kk + 1 < KSU && kk + 1 < kbs) {
                    const uint32_t rd = sdw + static_cast<uint32_t>((kk + 1) * REC);
                    if constexpr (W13) {
                        v0[kk + 1] = lds128(rd + static_cast<uint32_t>(w * 1024 + lane * 16));
                        v1[kk + 1] = lds128(rd + static_cast<uint32_t>(w * 1024 + 512 + lane * 16));
                        scv[kk + 1] = lds32(rd + static_cast<uint32_t>(4096 + w * 128 + lane * 4));
                    } else {
                        v0[kk + 1] = lds128(rd + static_cast<uint32_t>(w * 512 + lane * 16));
                        v1[kk + 1] = lds128(rd + static_cast<uint32_t>((w + 4) * 512 + lane * 16));
                        scv[kk + 1] = lds16(rd + static_cast<uint32_t>(4096 + w * 64 + lane * 2)) |
                                      (lds16(rd + static_cast<uint32_t>(4096 + (w + 4) * 64 + lane * 2)) << 16);
                    }
                }
            }
            uint32_t s0, s08, s1, s18;
            lane_scales<XF & 1>(scv[kk], s0, s08, s1, s18);
            if constexpr ((XF & 32) != 0 && NT > NTS && PROBE == 0) {
                const uint64_t dslab = desc_sw128(sd + static_cast<uint32_t>(kk * SLAB));
                const uint64_t da[2] = {dslab, dslab + 2ull};
                const uint64_t db[2] = {dslab + 4ull, dslab + 6ull};
                uint32_t ag[2][2][4];
                prs_dequant<true, XF>(v0[kk], v1[kk], s0, s08, s1, s18, ag);
                wgmma_fence_g(ag, da);
                prs_issue<N>(acc, ag, da);
                wgmma_commit();
                wgmma_wait<0>();
                prs_dequant<false, XF>(v0[kk], v1[kk], s0, s08, s1, s18, ag);
                wgmma_fence_g(ag, db);
                prs_issue<N>(acc, ag, db);
                wgmma_commit();
                wgmma_wait<0>();
                continue;
            }
            uint32_t a[2][4][4];
            if constexpr (ip_xs(XF) && (PROBE == 0 || PROBE == 14 || PROBE == 15 || PROBE == 16 || PROBE == 17 || PROBE == 19 || PROBE == 20)) {
                dq_kb<XF>(v0[kk], v1[kk], scv[kk], a);
            } else {
            dq8<XF, PROBE>(v0[kk].x, s0, a[0][0]);
            dq8<XF, PROBE>(v0[kk].z, s08, a[0][1]);
            dq8<XF, PROBE>(v0[kk].y, s0, a[0][2]);
            dq8<XF, PROBE>(v0[kk].w, s08, a[0][3]);
            dq8<XF, PROBE>(v1[kk].x, s1, a[1][0]);
            dq8<XF, PROBE>(v1[kk].z, s18, a[1][1]);
            dq8<XF, PROBE>(v1[kk].y, s1, a[1][2]);
            dq8<XF, PROBE>(v1[kk].w, s18, a[1][3]);
            }
            if constexpr (PROBE == 4) {
                uint32_t f = 0u;
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
#pragma unroll
                        for (int i = 0; i < 4; ++i) f ^= a[h][j][i];
                acc[0][0] += __uint_as_float(f & 0x007FFFFFu);
                continue;
            }
            if constexpr (NT <= NTS && (XF & 2) != 0) {
                const uint32_t sl = sd + static_cast<uint32_t>(kk * SLAB) + lrow;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
#pragma unroll
                    for (int qq = 0; qq < 2; ++qq) {
                        uint32_t bf[4];
                        ldsm_x4(sl + static_cast<uint32_t>(j * 1024) + (qq ? loff1 : loff0), bf[0], bf[1], bf[2], bf[3]);
#pragma unroll
                        for (int s2 = 0; s2 < 2; ++s2) {
                            const int s = 2 * qq + s2, p = s >> 1, k2 = s & 1;
#pragma unroll
                            for (int h = 0; h < 2; ++h)
                                mma16816(&acc[h][4 * j], a[h][2 * p][2 * k2], a[h][2 * p + 1][2 * k2],
                                         a[h][2 * p][2 * k2 + 1], a[h][2 * p + 1][2 * k2 + 1], bf[2 * s2], bf[2 * s2 + 1]);
                        }
                    }
                }
                continue;
            }
            if constexpr (NT <= NTS) {
                const uint32_t sl = sd + static_cast<uint32_t>(kk * SLAB + g * 128 + 4 * t);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int p = s >> 1, k2 = s & 1;
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const uint32_t rb0 = sl + static_cast<uint32_t>(j * 1024);
                        const uint32_t b0 = lds32(rb0 + static_cast<uint32_t>(((2 * s) ^ g) << 4));
                        const uint32_t b1 = lds32(rb0 + static_cast<uint32_t>(((2 * s + 1) ^ g) << 4));
#pragma unroll
                        for (int h = 0; h < 2; ++h)
                            mma16816(&acc[h][4 * j], a[h][2 * p][2 * k2], a[h][2 * p + 1][2 * k2],
                                     a[h][2 * p][2 * k2 + 1], a[h][2 * p + 1][2 * k2 + 1], b0, b1);
                    }
                }
                continue;
            }
            const uint64_t dslab = desc_sw128(sd + static_cast<uint32_t>(kk * SLAB));
            const uint64_t dk[4] = {dslab, dslab + 2ull, dslab + 4ull, dslab + 6ull};
            wgmma_fence_kb2(a, dk);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int p = s >> 1, k2 = s & 1;
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    wgmma_rsi<N>(acc[h], a[h][2 * p][2 * k2], a[h][2 * p + 1][2 * k2], a[h][2 * p][2 * k2 + 1],
                                 a[h][2 * p + 1][2 * k2 + 1], dk[s]);
            }
            wgmma_commit();
            {
                [[maybe_unused]] long long b14 = 0;
                if constexpr (PROBE == 14) b14 = clock64();
                wgmma_wait<0>();
                if constexpr (PROBE == 14) t14_wg += clock64() - b14;
            }
            if (ofs) {
                named_bar_arrive(1, 256);
                ofs = false;
            }
        }
        __syncwarp();
        if (lane == 0) {
            mbar_arrive(emptyb + 8u * st);
            if constexpr (SR) mbar_arrive(emptyb + 8u * (S + sta));
        }
        ++q;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4 * NT; ++i) keep_f(acc[h][i]);
    if constexpr (PROBE == 14) t14_1 = clock64();

    if constexpr (KSP > 0 && NT <= (KSP + 7) / 8) {
        if (hu.ks > 1) {
            constexpr int NV = 8 * ((KSP + 7) / 8);
            static_assert(NV <= 16, "KSP <= 16");
            const int slot = W13 ? (hu.sr * 64 + hu.rb) * 4 + w : KSP_RANKS * 64 * 4 + (hu.sr * 32 + hu.rb) * 4 + w;
            int* kcnt = ksp + slot;
            int* kflag = ksp + KSP_SLOTS + slot;
            float* kbuf = reinterpret_cast<float*>(ksp + 2 * KSP_SLOTS) + ((long long)slot * 32 + lane) * NV;
            int tk = 0;
            if (lane == 0) tk = atomicAdd(kcnt, 1);
            tk = __shfl_sync(0xffffffffu, tk, 0);
            if (tk == 0) {
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int i = 0; i < 4 * NT; ++i) kbuf[h * 4 * NT + i] = acc[h][i];
                __threadfence();
                __syncwarp();
                if (lane == 0) atomicExch(kflag, 1);
                return;
            }
            if (lane == 0) {
                for (uint32_t n = 0; ld_acq(kflag) == 0; ++n) {
                    if (n > (1u << 23)) __trap();
                    __nanosleep(32);
                }
            }
            __syncwarp();
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 4 * NT; ++i) acc[h][i] += __ldcg(kbuf + h * 4 * NT + i);
            if (lane == 0) {
                *kflag = 0;
                *kcnt = 0;
            }
        }
    }

    const float gsc = EPI ? epi_gsc : gs[hu.e] * 128.0f;
    if constexpr (OV2) ip_ov_flush2(pend, meta_done, lane, false);
    else if constexpr (EPI && W13 && OV != 0 && !HLP && !OVP) ip_ov_flush<(XF & 2048) != 0, PROBE == 19, PROBE == 20>(pend, meta_done, lane);
    if constexpr (W13) {
        const int f0 = 16 * (4 * hu.rb + w) + g;
        const int l0 = perm_col(f0), l8 = perm_col(f0 + 8);
        if constexpr (STG) {
            named_bar_sync(2 + wgc, 128);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int tok = 8 * j + 2 * t + (i & 1);
                    if (tok < hu.n_c) {
                        const int L = (i & 2) ? l8 : l0;
                        const float gt = acc[0][4 * j + i] * gsc, up = acc[1][4 * j + i] * gsc;
                        const __nv_bfloat16 hv = __float2bfloat16_rn(__fdividef(gt, 1.0f + __expf(-gt)) * up);
                        const uint32_t a = stgb + static_cast<uint32_t>(tok * 128 + ((((L >> 3) & 7) ^ (tok & 7)) << 4) +
                                                                        (L & 7) * 2);
                        asm volatile("st.shared.b16 [%0], %1;" :: "r"(a), "h"(__bfloat16_as_ushort(hv)) : "memory");
                    }
                }
            }
            named_bar_sync(2 + wgc, 128);
            uint4* dst = reinterpret_cast<uint4*>(out + ((long long)hu.rb * pcap + hu.row0) * 64);
            const int nch = hu.n_c * 8;
            for (int ci = w * 32 + lane; ci < nch; ci += 128) dst[ci] = lds128(stgb + static_cast<uint32_t>(ci * 16));
        } else {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = 8 * j + 2 * t + (i & 1);
                if (tok < hu.n_c) {
                    const int p = hu.row0 + tok;
                    const int L = (i & 2) ? l8 : l0;
                    const float gt = acc[0][4 * j + i] * gsc, up = acc[1][4 * j + i] * gsc;
                    const float sv = EPI ? __fdividef(gt, 1.0f + __expf(-gt)) : gt / (1.0f + expf(-gt));
                    out[((long long)(L >> 6) * pcap + p) * 64 + ((((L >> 3) & 7) ^ (p & 7)) << 3) + (L & 7)] =
                        __float2bfloat16_rn(sv * up);
                }
            }
        }
        }
        if constexpr (HLP || OVP) {
            named_bar_sync(2 + wgc, 128);
            if (w == 0 && lane == 0) hq_post(hq, hu.gp);
        } else if constexpr (OV2) {
            pend = pend < 0 ? hu.gp : (pend | ((hu.gp + 1) << 16));
        } else if constexpr (OV != 0 && EPI) {
            pend = hu.gp;
        } else if constexpr (OV != 0) {
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(meta_done + hu.gp, 1);
        }
    } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tl = 8 * hu.rb + 4 * h + w;
            const int f0 = 16 * tl + g;
            const float n0 = NWE ? (h ? epi_m0 : epi_n0) : 1.0f + __bfloat162float(nw[f0]);
            const float n8 = NWE ? (h ? epi_m8 : epi_n8) : 1.0f + __bfloat162float(nw[f0 + 8]);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int ja = 8 * j + 2 * t, jb = ja + 1;
                const float z0 = acc[h][4 * j + 0] * gsc * n0;
                const float z1 = acc[h][4 * j + 1] * gsc * n0;
                const float z2 = acc[h][4 * j + 2] * gsc * n8;
                const float z3 = acc[h][4 * j + 3] * gsc * n8;
                if (ja < hu.n_c) {
                    out[(long long)(hu.row0 + ja) * D + f0] = __float2bfloat16_rn(z0);
                    out[(long long)(hu.row0 + ja) * D + f0 + 8] = __float2bfloat16_rn(z2);
                }
                if (jb < hu.n_c) {
                    out[(long long)(hu.row0 + jb) * D + f0] = __float2bfloat16_rn(z1);
                    out[(long long)(hu.row0 + jb) * D + f0 + 8] = __float2bfloat16_rn(z3);
                }
                float sa = z0 * z0 + z2 * z2;
                float sb = z1 * z1 + z3 * z3;
                sa += __shfl_xor_sync(0xffffffffu, sa, 4);
                sb += __shfl_xor_sync(0xffffffffu, sb, 4);
                sa += __shfl_xor_sync(0xffffffffu, sa, 8);
                sb += __shfl_xor_sync(0xffffffffu, sb, 8);
                sa += __shfl_xor_sync(0xffffffffu, sa, 16);
                sb += __shfl_xor_sync(0xffffffffu, sb, 16);
                if (g == 0) {
                    if constexpr ((XF & 16) != 0) {
                        if (ja < hu.n_c) atomicAdd(partial + hu.row0 + ja, sa);
                        if (jb < hu.n_c) atomicAdd(partial + hu.row0 + jb, sb);
                    } else {
                        if (ja < hu.n_c) partial[(long long)(hu.row0 + ja) * TILES + tl] = sa;
                        if (jb < hu.n_c) partial[(long long)(hu.row0 + jb) * TILES + tl] = sb;
                    }
                }
            }
        }
    }
    if constexpr (PROBE == 14) {
        const long long t2 = clock64();
        if (lane == 0) {
            unsigned long long* sp = reinterpret_cast<unsigned long long*>(ksp) + (W13 ? 0 : 16);
            atomicAdd(sp + 0, 1ull);
            atomicAdd(sp + 1, static_cast<unsigned long long>(PACK ? KB : nq * KS));
            atomicAdd(sp + 2, static_cast<unsigned long long>(t14_1 - t14_0));
            atomicAdd(sp + 3, static_cast<unsigned long long>(t14_full));
            atomicAdd(sp + 4, static_cast<unsigned long long>(t14_wg));
            atomicAdd(sp + 5, static_cast<unsigned long long>(t2 - t14_1));
            if (NT <= NTS) atomicAdd(sp + 7, 1ull);
        }
    }
}

template <bool W13, int NMAX, int S, int KS, int PROBE, int OV, int NTS, int KSP, int PRS, int XF, int XG = 0>
__device__ __forceinline__ void ip_dispatch(int nt, const SBUnit& hu, uint32_t& q, uint32_t sbase,
                                            uint32_t fullb, uint32_t emptyb, int w, int lane,
                                            const float* __restrict__ gs,
                                            const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* out,
                                            float* partial, int pcap, bool& ofs, int* meta_done,
                                            int* ksp, int& pend, uint32_t stgb, int wgc, uint32_t hq) {
    if constexpr (NMAX == 48) {
        if (nt <= 1) {
            ip_unit<W13, 1, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        } else if (nt <= 2) {
            ip_unit<W13, 2, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        } else if (nt <= 3) {
            ip_unit<W13, 3, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        } else if (nt <= 4) {
            ip_unit<W13, 4, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        } else {
            if constexpr ((XF & 4194304) != 0) {
                if (nt <= 5) { ip_unit<W13, 5, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq); return; }
            }
            ip_unit<W13, 6, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        }
    }
    if constexpr (NMAX == 56) {
        if (nt <= 1) {
            ip_unit<W13, 1, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        } else if (nt <= 2) {
            ip_unit<W13, 2, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        } else if (nt <= 3) {
            ip_unit<W13, 3, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        } else if (nt <= 4) {
            ip_unit<W13, 4, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        } else if (nt <= 6) {
            ip_unit<W13, 6, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        } else {
            ip_unit<W13, 7, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap, ofs, meta_done, ksp, pend, stgb, wgc, hq);
        }
    }
}

template <bool W13, int NT, int NMAX, int S, int KS, int OV, int XF>
__device__ __forceinline__ void ip_unit_big(const SBUnit& hu, uint32_t& q, uint32_t sbase, uint32_t fullb,
                                            uint32_t emptyb, int w, int lane, const float* __restrict__ gs,
                                            const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* out, float* partial,
                                            int pcap, int* meta_done, int& pend) {
    constexpr int N = 8 * NT;
    constexpr int BKS = bg_ksb(NMAX, KS);
    constexpr int NQB = KB / BKS;
    constexpr int STAGE = sb_stage(NMAX, KS);
    constexpr uint32_t BSLAB = static_cast<uint32_t>(BG_NB * 128);
    constexpr uint32_t BRECOFF = static_cast<uint32_t>(BKS) * BSLAB;
    static_assert(N <= BG_NB && BKS * (BG_NB * 128 + BG_REC) <= STAGE && KB % BKS == 0, "BG geometry");
    static_assert(ip_xs(XF) && (XF & 1) != 0 && (XF & 512) != 0, "BG: SS / DQX2 + CS + EPI");
    const int g = lane >> 2, t = lane & 3;
    const int hh = w & 1, lt = w >> 1;
    float acc[4 * NT];
#pragma unroll
    for (int i = 0; i < 4 * NT; ++i) acc[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 4 * NT; ++i) keep_f(acc[i]);
    const uint32_t wsel = hh ? 0x4431u : 0x4420u;
#pragma unroll 1
    for (int kq = 0; kq < NQB; ++kq) {
        const uint32_t st = q % static_cast<uint32_t>(S);
        if (kq > 0) mbar_wait(fullb + 8u * st, (q / static_cast<uint32_t>(S)) & 1u);
        const uint32_t sd = sbase + st * static_cast<uint32_t>(STAGE);
        uint4 v[BKS];
        uint32_t scv[BKS];
#pragma unroll
        for (int kk = 0; kk < BKS; ++kk) {
            const uint32_t rd = sd + BRECOFF + static_cast<uint32_t>(kk * BG_REC);
            if constexpr (W13) {
                const uint2 gq = lds64(rd + static_cast<uint32_t>(lt * 1024 + lane * 16 + hh * 8));
                const uint2 uq = lds64(rd + static_cast<uint32_t>(lt * 1024 + 512 + lane * 16 + hh * 8));
                v[kk] = make_uint4(gq.x, gq.y, uq.x, uq.y);
                const uint32_t sw = lds32(rd + static_cast<uint32_t>(2048 + lt * 128 + lane * 4));
                uint32_t s2;
                asm("prmt.b32 %0, %1, 0, %2;" : "=r"(s2) : "r"(sw), "r"(wsel));
                scv[kk] = s2;
            } else {
                v[kk] = lds128(rd + static_cast<uint32_t>(w * 512 + lane * 16));
                scv[kk] = lds16(rd + static_cast<uint32_t>(2048 + w * 64 + lane * 2));
            }
        }
#pragma unroll
        for (int kk = 0; kk < BKS; ++kk) {
            uint32_t a[4][4];
            dq_slice<XF, 0>(v[kk], scv[kk], a);
            const uint64_t dslab = desc_sw128(sd + static_cast<uint32_t>(kk) * BSLAB);
            const uint64_t dk[4] = {dslab, dslab + 2ull, dslab + 4ull, dslab + 6ull};
            wgmma_fence_kb1(a, dk);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int p = s >> 1, k2 = s & 1;
                wgmma_rsi<N>(acc, a[2 * p][2 * k2], a[2 * p + 1][2 * k2], a[2 * p][2 * k2 + 1], a[2 * p + 1][2 * k2 + 1],
                             dk[s]);
            }
            wgmma_commit();
            wgmma_wait<0>();
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(emptyb + 8u * st);
        ++q;
    }
#pragma unroll
    for (int i = 0; i < 4 * NT; ++i) keep_f(acc[i]);
    const float gsc = gs[hu.e] * 128.0f;
    if constexpr (W13) {
        if constexpr (OV != 0) ip_ov_flush<(XF & 2048) != 0>(pend, meta_done, lane);
        const int L = perm_col(32 * hu.rb + 8 * w + g);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int tok = 8 * j + 2 * t + e;
                if (tok < hu.n_c) {
                    const int p = hu.row0 + tok;
                    const float gt = acc[4 * j + e] * gsc, up = acc[4 * j + 2 + e] * gsc;
                    const float sv = __fdividef(gt, 1.0f + __expf(-gt));
                    out[((long long)(L >> 6) * pcap + p) * 64 + ((((L >> 3) & 7) ^ (p & 7)) << 3) + (L & 7)] =
                        __float2bfloat16_rn(sv * up);
                }
            }
        }
        if constexpr (OV != 0) pend = hu.gp;
    } else {
        const int tl = 8 * (hu.rb >> 1) + 4 * (hu.rb & 1) + w;
        const int f0 = 16 * tl + g;
        const float n0 = 1.0f + __bfloat162float(nw[f0]);
        const float n8 = 1.0f + __bfloat162float(nw[f0 + 8]);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int ja = 8 * j + 2 * t, jb = ja + 1;
            const float z0 = acc[4 * j + 0] * gsc * n0;
            const float z1 = acc[4 * j + 1] * gsc * n0;
            const float z2 = acc[4 * j + 2] * gsc * n8;
            const float z3 = acc[4 * j + 3] * gsc * n8;
            if (ja < hu.n_c) {
                out[(long long)(hu.row0 + ja) * D + f0] = __float2bfloat16_rn(z0);
                out[(long long)(hu.row0 + ja) * D + f0 + 8] = __float2bfloat16_rn(z2);
            }
            if (jb < hu.n_c) {
                out[(long long)(hu.row0 + jb) * D + f0] = __float2bfloat16_rn(z1);
                out[(long long)(hu.row0 + jb) * D + f0 + 8] = __float2bfloat16_rn(z3);
            }
            float sa = z0 * z0 + z2 * z2;
            float sb = z1 * z1 + z3 * z3;
            sa += __shfl_xor_sync(0xffffffffu, sa, 4);
            sb += __shfl_xor_sync(0xffffffffu, sb, 4);
            sa += __shfl_xor_sync(0xffffffffu, sa, 8);
            sb += __shfl_xor_sync(0xffffffffu, sb, 8);
            sa += __shfl_xor_sync(0xffffffffu, sa, 16);
            sb += __shfl_xor_sync(0xffffffffu, sb, 16);
            if (g == 0) {
                if (ja < hu.n_c) partial[(long long)(hu.row0 + ja) * TILES + tl] = sa;
                if (jb < hu.n_c) partial[(long long)(hu.row0 + jb) * TILES + tl] = sb;
            }
        }
    }
}

template <bool W13, int NMAX, int S, int KS, int OV, int XF>
__device__ __forceinline__ void ip_dispatch_big(int nt, const SBUnit& hu, uint32_t& q, uint32_t sbase, uint32_t fullb,
                                                uint32_t emptyb, int w, int lane, const float* __restrict__ gs,
                                                const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* out,
                                                float* partial, int pcap, int* meta_done, int& pend) {
    if (nt <= 6)
        ip_unit_big<W13, 6, NMAX, S, KS, OV, XF>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap,
                                                 meta_done, pend);
    else if (nt <= 8)
        ip_unit_big<W13, 8, NMAX, S, KS, OV, XF>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap,
                                                 meta_done, pend);
    else
        ip_unit_big<W13, 12, NMAX, S, KS, OV, XF>(hu, q, sbase, fullb, emptyb, w, lane, gs, nw, out, partial, pcap,
                                                  meta_done, pend);
}

__device__ __forceinline__ void ov_wait_pass(const int* c, int target = 4 * sb_rbn(true)) {
    for (uint32_t n = 0; ld_acq(c) < target; ++n) {
        if (n > (1u << 23)) __trap();
        __nanosleep(64);
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");  // generic stores -> TMA reads
}

template <bool BGS = false>
__device__ __forceinline__ void hu_store(int* h, const SBUnit& hu) {
    h[0] = hu.e; h[1] = hu.rb; h[2] = hu.row0; h[3] = hu.n_c; h[4] = hu.gp; h[5] = hu.ks; h[6] = hu.kh;
    h[7] = BGS ? (hu.sr | (hu.big << 8)) : hu.sr;
}
template <bool BGS = false>
__device__ __forceinline__ SBUnit hu_load(const int* h) {
    SBUnit hu;
    hu.e = h[0]; hu.rb = h[1]; hu.row0 = h[2]; hu.n_c = h[3]; hu.gp = h[4]; hu.ks = h[5]; hu.kh = h[6];
    hu.sr = BGS ? (h[7] & 0xFF) : h[7];
    if constexpr (BGS) hu.big = h[7] >> 8;
    return hu;
}
__device__ __forceinline__ int qs_next(int* meta, int n_big, int n_units, int& st) {
    while (true) {
        if (st & 1) {
            const int v = n_big + atomicAdd(meta + 1, 1);
            if (v < n_units) return v;
        } else {
            const int v = atomicAdd(meta + 5, 1);
            if (v < n_big) return v;
        }
        if (st & 2) return n_units;
        st = (st ^ 1) | 2;
    }
}
__device__ __forceinline__ void fd_wait_gather(const int* c, int target) {
    for (uint32_t n = 0; ld_acq(c) < target; ++n) {
        if (n > (1u << 24)) __trap();
        __nanosleep(32);
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");  // generic stores (the gather) -> TMA reads
}
__device__ __forceinline__ bool fg_ready(const int* c, int target) {
    if (ld_acq(c) < target) return false;
    asm volatile("fence.proxy.async.global;" ::: "memory");
    return true;
}
template <bool W13, int NMAX, int S, int KS, int OV, bool SPLIT = true, int PFD = 0, int PROBE = 0, int ILV = 0,
          bool NXT = false, bool NPF = false, bool PACK = false, bool FKB = false, bool TRN = false, int PK3NTS = 0,
          bool QS = false, bool FD = false, bool BGP = false, int P4 = 0, bool FG = false, bool FGL = false,
          bool OVP = false>
__device__ __forceinline__ void ip_produce(const int* s_meta, int n_act, int n_units, int* meta,
                                           const uint8_t* __restrict__ wr, const uint8_t* actb, uint32_t sbase,
                                           uint32_t fullb, uint32_t emptyb, int* hdr, int pcap,
                                           int slot0 = 0, int nslots = 0, int* hu8 = nullptr, bool qcls = false,
                                           int* cb = nullptr, uint32_t hqp = 0u) {
    [[maybe_unused]] int ovp_hc = 0;
    [[maybe_unused]] bool ovp_stop = false;
    constexpr int P4XF = ip_p4xf(P4);
    constexpr int STAGE = ip_stage(NMAX, KS, P4XF);
    constexpr int SLAB = NMAX * 128;
    static_assert(P4 == 0 || (!PACK && !FKB && PK3NTS == 0 && !BGP), "P4 producer: no PACK / FKB / PK3 / BG");
    constexpr int NQ = KB / KS;
    constexpr int RBN = sb_rbn(W13);
    constexpr int FK = ip_fk(NMAX, KS, (FKB ? 65536 : 0) | (PK3NTS > 0 ? 524288 : 0));
    constexpr bool QSW = QS && W13;
    constexpr bool SFA = TRN && W13 && !QSW;
    static_assert(!FKB || !PACK, "FKB: no PACK");
    static_assert(!QSW || ILV == 0, "QS: no ILV");
    static_assert(!FD || (!QS && !PACK && !FKB && PFD == 0 && ILV == 0 && PK3NTS == 0 && OV != 0), "FD producer");
    static_assert(!BGP || (!QS && !PACK && !FKB && PFD == 0 && ILV == 0 && PK3NTS == 0 && OV != 0 && SPLIT && TRN),
                  "BG producer");
    constexpr int BKS = bg_ksb(NMAX, KS);
    constexpr uint32_t BSLAB = static_cast<uint32_t>(BG_NB * 128);
    int* const cbs = FD ? cb : meta;
    static_assert(!FG || (FD && W13 && NXT), "FG: the W13 producer of an FD cfg with NXT");
    bool waited = W13 && !FD;
    [[maybe_unused]] bool gready = false;
    uint32_t q = 0;
    [[maybe_unused]] int qs_st = 0, qs_big = n_units;
    if constexpr (QSW) {
        int r = 0;
        while (r < n_act && s_meta[MT_CNT + r] > 16) ++r;
        qs_big = r < n_act ? RBN * s_meta[(SPLIT ? MT_UB : MT_PB) + r] : n_units;
        qs_st = qcls ? 1 : 0;
    }
    int u;
    if constexpr (QSW) u = qs_next(meta, qs_big, n_units, qs_st);
    else u = SFA ? slot0 : atomicAdd(cbs + (W13 ? 5 : 6), 1);
    while (u < n_units) {
        const SBUnit hu = BGP ? bg_unit_of(s_meta, u, n_act, NMAX, RBN)
                              : sb_unit_of(s_meta, ILV ? ilv_unit(u, n_units) : u, n_act, NMAX, RBN, SPLIT);
        const bool bgu = BGP && hu.big;
        const uint8_t* wsrc = wr + ((long long)hu.e * RBN + (bgu ? (hu.rb >> 1) : hu.rb)) * (long long)(KB * REC);
        const uint32_t hoff = bgu ? static_cast<uint32_t>(hu.rb & 1) : 0u;
        const uint32_t abytes = static_cast<uint32_t>(((hu.n_c + 7) & ~7) * 128);
        const int ntb = ip_ntb((hu.n_c + 7) >> 3);
        const bool pk = PACK || (PK3NTS > 0 && ip_pk3(ntb, PK3NTS, STAGE, KS));
        const int p4k = ip_p4k(P4XF, ntb);
        const int ksu = bgu ? BKS : (pk ? ip_ksu(ntb, STAGE) : (p4k > 0 ? p4k : KS));
        const uint32_t slabu = bgu ? BSLAB
                                   : ((pk || p4k > 0) ? static_cast<uint32_t>(ntb * 1024) : static_cast<uint32_t>(SLAB));
        const uint32_t recoff = static_cast<uint32_t>(ksu) * slabu;
        const uint32_t recb = bgu ? static_cast<uint32_t>(BG_REC) : static_cast<uint32_t>(REC);
        const int nq = bgu ? KB / BKS : ((pk || p4k > 0) ? (KB + ksu - 1) / ksu : NQ / hu.ks);
        const int kbeg = PACK ? 0 : hu.kh * nq, kend = kbeg + nq;
        int kq0 = kbeg;
        if constexpr (PFD > 0 && PROBE != 6) {
            const int pend = kbeg + PFD < kend ? kbeg + PFD : kend;
            for (int kq = kbeg; kq < pend; ++kq)
                prefetch_l2(wsrc + (long long)kq * (KS * REC), static_cast<uint32_t>(KS * REC));
        }
        if (!waited && PROBE == 6) {
            if constexpr (OV != 0) ov_wait_pass(cbs + MT_DONE + hu.gp);
            else pdl_wait();
            waited = true;
        }
        if (!waited) {
            if constexpr (FGL) fd_wait_gather(cbs + MT_GC + hu.gp, (hu.n_c + 7) & ~7);
            const int pre = S < nq ? S : nq;
            for (int i = 0; i < pre; ++i) {
                const int k0 = (kbeg + i) * ksu, kbs = KB - k0 < ksu ? KB - k0 : ksu;
                hdr[i] = u;
                if constexpr (TRN) hu_store<BGP>(hu8 + 8 * i, hu);
                if constexpr (FKB) {
                    for (int kk = 0; kk < kbs; ++kk) {
                        const uint32_t fbk = fullb + 8u * (i * FK + kk);
                        mbar_expect_tx(fbk, REC + abytes);
                        bulk_g2s(sbase + i * STAGE + recoff + kk * REC, wsrc + (long long)(k0 + kk) * REC, REC, fbk);
                    }
                    for (int kk = kbs; kk < FK; ++kk) mbar_arrive(fullb + 8u * (i * FK + kk));
                } else {
                    mbar_expect_tx(fullb + 8u * i, static_cast<uint32_t>(kbs) * (recb + abytes));
                    if (bgu) {
                        for (int kk = 0; kk < kbs; ++kk) {
                            const uint8_t* rs = wsrc + (long long)(k0 + kk) * REC;
                            const uint32_t rd = sbase + i * STAGE + recoff + kk * BG_REC;
                            bulk_g2s(rd, rs + 2048u * hoff, 2048u, fullb + 8u * i);
                            bulk_g2s(rd + 2048u, rs + 4096u + 256u * hoff, 256u, fullb + 8u * i);
                        }
                    } else {
                        bulk_g2s(sbase + i * STAGE + recoff, wsrc + (long long)k0 * REC,
                                 static_cast<uint32_t>(kbs * REC), fullb + 8u * i);
                    }
                }
            }
            if constexpr (FG) {
                if constexpr (!FGL) fd_wait_gather(cbs + MT_GC + hu.gp, (hu.n_c + 7) & ~7);
            } else if constexpr (FD && W13) {
                fd_wait_gather(cbs + 1, static_cast<int>(gridDim.x));
            } else if constexpr (OV != 0) {
                ov_wait_pass(cbs + MT_DONE + hu.gp, (bgu ? 8 : 4) * sb_rbn(true));
            } else {
                pdl_wait();
            }
            waited = true;
            for (int i = 0; i < pre; ++i) {
                const int k0 = (kbeg + i) * ksu, kbs = KB - k0 < ksu ? KB - k0 : ksu;
                for (int kk = 0; kk < kbs; ++kk)
                    bulk_g2s(sbase + i * STAGE + kk * slabu,
                             actb + ((long long)(k0 + kk) * pcap + hu.row0) * 128, abytes, fullb + 8u * (i * FK + (FKB ? kk : 0)));
            }
            q = static_cast<uint32_t>(pre);
            kq0 = kbeg + pre;
        } else if constexpr (!W13 && OV != 0) {
            ov_wait_pass(cbs + MT_DONE + hu.gp, (bgu ? 8 : 4) * sb_rbn(true));
        } else if constexpr (FG) {
            if (!gready) fd_wait_gather(cbs + MT_GC + hu.gp, (hu.n_c + 7) & ~7);
        }
        int un = -1;
        const int kq_nx = kend - 2 > kq0 ? kend - 2 : kq0;
        for (int kq = kq0; kq < kend; ++kq) {
            if constexpr (NXT) {
                if (kq == kq_nx) {
                    if constexpr (QSW) un = qs_next(meta, qs_big, n_units, qs_st);
                    else un = (SFA ? nslots : 0) + atomicAdd(cbs + (W13 ? 5 : 6), 1);
                    if constexpr (FG) {
                        if (!gready) gready = fg_ready(cbs + 1, static_cast<int>(gridDim.x));
                    }
                }
                if constexpr (NPF && PROBE != 6) {
                    if (kq == kq_nx + 1 && un >= 0 && un < n_units) {
                        const SBUnit hn = sb_unit_of(s_meta, un, n_act, NMAX, RBN, SPLIT);
                        const int nqn = NQ / hn.ks;
                        const uint8_t* wn = wr + ((long long)hn.e * RBN + hn.rb) * (long long)(KB * REC) +
                                            (long long)(hn.kh * nqn) * (KS * REC);
                        prefetch_l2(wn, static_cast<uint32_t>(KS * REC));
                        if (nqn > 1) prefetch_l2(wn + KS * REC, static_cast<uint32_t>(KS * REC));
                    }
                }
            }
            if constexpr (PFD > 0 && PROBE != 6) {
                if (kq + PFD < kend)
                    prefetch_l2(wsrc + (long long)(kq + PFD) * (KS * REC), static_cast<uint32_t>(KS * REC));
            }
            const uint32_t st = q % static_cast<uint32_t>(S);
            if constexpr (OVP) {
                if (mbar_test(emptyb + 8u * st, ((q / static_cast<uint32_t>(S)) & 1u) ^ 1u) == 0u)
                    ovp_drain(hqp, cbs + MT_DONE, ovp_hc, ovp_stop);
            }
            mbar_wait(emptyb + 8u * st, ((q / static_cast<uint32_t>(S)) & 1u) ^ 1u);
            const uint32_t sd = sbase + st * static_cast<uint32_t>(STAGE);
            const uint32_t fb = fullb + 8u * (st * FK);
            hdr[st] = u;
            if constexpr (TRN) hu_store<BGP>(hu8 + 8 * st, hu);
            if constexpr (PROBE == 6) {
                mbar_arrive(fb);
            } else {
                const int k0 = kq * ksu, kbs = KB - k0 < ksu ? KB - k0 : ksu;
                if constexpr (FKB) {
                    for (int kk = 0; kk < kbs; ++kk) {
                        mbar_expect_tx(fb + 8u * kk, REC + abytes);
                        bulk_g2s(sd + recoff + kk * REC, wsrc + (long long)(k0 + kk) * REC, REC, fb + 8u * kk);
                        bulk_g2s(sd + kk * slabu, actb + ((long long)(k0 + kk) * pcap + hu.row0) * 128, abytes, fb + 8u * kk);
                    }
                    for (int kk = kbs; kk < FK; ++kk) mbar_arrive(fb + 8u * kk);
                } else {
                    mbar_expect_tx(fb, static_cast<uint32_t>(kbs) * (recb + abytes));
                    if (bgu) {
                        for (int kk = 0; kk < kbs; ++kk) {
                            const uint8_t* rs = wsrc + (long long)(k0 + kk) * REC;
                            bulk_g2s(sd + recoff + kk * BG_REC, rs + 2048u * hoff, 2048u, fb);
                            bulk_g2s(sd + recoff + kk * BG_REC + 2048u, rs + 4096u + 256u * hoff, 256u, fb);
                        }
                    } else {
                        bulk_g2s(sd + recoff, wsrc + (long long)k0 * REC, static_cast<uint32_t>(kbs * REC), fb);
                    }
                    for (int kk = 0; kk < kbs; ++kk)
                        bulk_g2s(sd + kk * slabu, actb + ((long long)(k0 + kk) * pcap + hu.row0) * 128, abytes, fb);
                }
            }
            ++q;
        }
        if constexpr (QSW) u = (NXT && un >= 0) ? un : qs_next(meta, qs_big, n_units, qs_st);
        else u = (NXT && un >= 0) ? un : (SFA ? nslots : 0) + atomicAdd(cbs + (W13 ? 5 : 6), 1);
    }
    pdl_trigger();
    const uint32_t st = q % static_cast<uint32_t>(S);
    if constexpr (OVP) {
        for (uint32_t it = 0; mbar_test(emptyb + 8u * st, ((q / static_cast<uint32_t>(S)) & 1u) ^ 1u) == 0u; ++it) {
            if (!ovp_drain(hqp, cbs + MT_DONE, ovp_hc, ovp_stop)) __nanosleep(32);
            if (it > (1u << 26)) __trap();
        }
    }
    mbar_wait(emptyb + 8u * st, ((q / static_cast<uint32_t>(S)) & 1u) ^ 1u);
    hdr[st] = -1;
    mbar_arrive(fullb + 8u * (st * FK));
    if constexpr (OVP) {
        for (uint32_t it = 0; !ovp_stop; ++it) {
            if (!ovp_drain(hqp, cbs + MT_DONE, ovp_hc, ovp_stop)) __nanosleep(32);
            if (it > (1u << 26)) __trap();
        }
    }
    if (!waited || (!W13 && OV != 0)) pdl_wait();
}

template <bool W13, int NMAX, int S, int SA, int KS, int OV, bool NXT, bool TRN>
__device__ __forceinline__ void ip_produce_sr(const int* s_meta, int n_act, int n_units, int* meta,
                                              const uint8_t* __restrict__ wr, const uint8_t* actb, uint32_t sbase,
                                              uint32_t fullb, uint32_t emptyb, int* hdr, int pcap,
                                              int slot0, int nslots, int* hu8) {
    constexpr int STW = ip_stw(KS), STA = ip_sta(NMAX, KS), NQ = KB / KS, RBN = sb_rbn(W13);
    constexpr int L = S - SA;
    static_assert(SA >= 2 && L >= 0 && NQ > S, "SR: SA >= 2, S >= SA, a unit longer than the weight ring");
    constexpr bool SFA = TRN && W13;
    const uint32_t abase = sbase + static_cast<uint32_t>(S * STW);
    int uw = SFA ? slot0 : atomicAdd(meta + (W13 ? 5 : 6), 1);
    bool wdone = uw >= n_units;
    SBUnit hw{};
    if (!wdone) hw = sb_unit_of(s_meta, uw, n_act, NMAX, RBN, true);
    SBUnit ha = hw;
    bool wnext = false;
    int kw = 0, ka = 0, un = -1;
    uint32_t qw = 0, qa = 0;
    bool adone = wdone;
    while (!adone) {
        if (!wdone && qw - qa <= static_cast<uint32_t>(L)) {
            const uint32_t st = qw % static_cast<uint32_t>(S);
            mbar_wait(emptyb + 8u * st, ((qw / static_cast<uint32_t>(S)) & 1u) ^ 1u);
            hdr[st] = uw;
            if constexpr (TRN) hu_store(hu8 + 8 * st, hw);
            const uint32_t fw = fullb + 8u * st;
            mbar_expect_tx(fw, static_cast<uint32_t>(STW));
            bulk_g2s(sbase + st * static_cast<uint32_t>(STW),
                     wr + (((long long)hw.e * RBN + hw.rb) * KB + (long long)kw * KS) * REC, static_cast<uint32_t>(STW), fw);
            ++qw;
            ++kw;
            if constexpr (NXT) {
                if (kw == NQ - 2) un = (SFA ? nslots : 0) + atomicAdd(meta + (W13 ? 5 : 6), 1);
            }
            if (kw == NQ) {
                uw = (NXT && un >= 0) ? un : (SFA ? nslots : 0) + atomicAdd(meta + (W13 ? 5 : 6), 1);
                un = -1;
                kw = 0;
                if (uw < n_units) {
                    hw = sb_unit_of(s_meta, uw, n_act, NMAX, RBN, true);
                    wnext = true;
                } else {
                    wdone = true;
                }
            }
        } else {
            const uint32_t sa = qa % static_cast<uint32_t>(SA);
            mbar_wait(emptyb + 8u * (S + sa), ((qa / static_cast<uint32_t>(SA)) & 1u) ^ 1u);
            if (ka == 0) {
                if constexpr (!W13) {
                    if constexpr (OV != 0) ov_wait_pass(meta + MT_DONE + ha.gp);
                    else if (qa == 0) pdl_wait();
                }
            }
            const uint32_t abytes = static_cast<uint32_t>(((ha.n_c + 7) & ~7) * 128);
            const uint32_t fa = fullb + 8u * (S + sa);
            mbar_expect_tx(fa, static_cast<uint32_t>(KS) * abytes);
            const uint32_t ad = abase + sa * static_cast<uint32_t>(STA);
#pragma unroll
            for (int kk = 0; kk < KS; ++kk)
                bulk_g2s(ad + static_cast<uint32_t>(kk * NMAX * 128),
                         actb + ((long long)(ka * KS + kk) * pcap + ha.row0) * 128, abytes, fa);
            ++qa;
            ++ka;
            if (ka == NQ) {
                ka = 0;
                if (wnext) {
                    ha = hw;
                    wnext = false;
                } else {
                    adone = true;
                }
            }
            if (wdone && qa == qw) adone = true;
        }
    }
    pdl_trigger();
    const uint32_t st = qw % static_cast<uint32_t>(S);
    mbar_wait(emptyb + 8u * st, ((qw / static_cast<uint32_t>(S)) & 1u) ^ 1u);
    hdr[st] = -1;
    mbar_arrive(fullb + 8u * st);
    if constexpr (!W13) pdl_wait();
}

__host__ __device__ constexpr int ip_threads(int nwg, int xf) {
    return (xf & 256) ? 128 * (nwg + 1) : 160 * nwg + ((xf & 32768) ? 32 : 0);
}
__host__ __device__ constexpr int ip_cregs(int nwg) {
    return ((65536 - 128 * 40) / (128 * nwg)) / 8 * 8 > 240 ? 240 : ((65536 - 128 * 40) / (128 * nwg)) / 8 * 8;
}

__host__ __device__ constexpr int ip_lb(int nwg, int xf) { return nwg == 1 ? 3 * ip_threads(1, xf) : ip_threads(nwg, xf); }
template <bool W13, int NMAX, int S, int KS, int OFS, int PROBE, int NWG, int OV, int NTS, int KSP, int PRS = 0,
          int KW2 = 0, int PFD = 0, int XF = 0, int XG = 0>
__global__ void __launch_bounds__(ip_lb(NWG, XF), 1) ip_kernel(
    const uint8_t* __restrict__ wr, const float* __restrict__ gs, const __nv_bfloat16* act, int* meta,
    const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* out, float* partial, int pcap, int* ksp,
    const int* __restrict__ ids, int T, const __nv_bfloat16* __restrict__ xin, int* pair_tok, int* pair_of) {
    constexpr int STAGE = ip_stage(NMAX, KS, XF);
    constexpr bool FD = (XF & 134217728) != 0;
    constexpr bool FG = FD && (XF & 67108864) != 0;
    static_assert(!FD || ((XF & 128) != 0 && (XF & 1048576) != 0 && OV != 0 && KSP == 0 && PRS == 0 && KW2 == 0 &&
                          PFD == 0 && (XF & (8 | 16 | 32768)) == 0 && (PROBE == 0 || (PROBE == 15 && !FG))),
                  "FD: RG + FN2 + OV; no KSP / PRS / KW2 / PFD / ILV / FIN / HLP / probes but 15 (ksp holds the counters)");
    static_assert(!FG || NWG == 1, "FG: C3 (128 consumer threads)");
    constexpr bool BGK = (XF & 268435456) != 0;
    static_assert(!BGK || ((XF & 128) != 0 && (XF & 262144) != 0 && (XF & 512) != 0 && ip_xs(XF) && (XF & 1) != 0 &&
                           OV != 0 && KSP == 0 && PRS == 0 && KW2 == 0 && PFD == 0 && PROBE == 0 &&
                           (XF & (8 | 16 | 32 | 64 | 8192 | 16384 | 32768 | 65536 | 524288 | 67108864)) == 0 &&
                           ip_sa(XF) == 0),
                  "BG: RG + TRN + EPI + SS / DQX2 + CS + OV; no KSP / PRS / KW2 / PFD / probes / ILV / FIN / G2 / JIT / "
                  "STG / PACK / HLP / FKB / PK3 / QS / SR");
    constexpr int RBN = sb_rbn(W13);
    static_assert(S >= 2 && S <= 16, "stages");
    static_assert(NWG >= 1 && NWG <= 4 && (OFS == 0 || NWG == 2), "warpgroups");
    static_assert(NWG > 1 || (XF & (256 | 8192)) == 0, "C3: no SMR / STG");
    static_assert((XF & 524288) == 0 || NTS > 0, "PK3 needs NTS > 0");
    static_assert((XF & 4194304) == 0 || ((XF & 16384) == 0 && NTS < 5), "B5: no PACK, NTS < 5");
    constexpr int NTH = ip_threads(NWG, XF);
    constexpr int FK = ip_fk(NMAX, KS, XF);
    constexpr int SA = ip_sa(XF);
    constexpr int NBF = SA > 0 ? S + SA : S * FK, NBE = S + SA;
    static_assert(SA == 0 || (FK == 1 && (XF & (16384 | 524288 | 8192 | 32768 | 256)) == 0 && PRS == 0 && KSP == 0),
                  "SR: no FKB / PACK / PK3 / STG / HLP / SMR / PRS / KSP");
    static_assert(SA == 0 || (S * KS * REC) % 1024 == 0, "SR: the activation slots after S weight slots need 1024 B alignment");
    extern __shared__ __align__(1024) unsigned char sb_smem_raw[];
    __shared__ int s_meta[META_INTS];
    __shared__ __align__(8) unsigned long long s_full[NWG * NBF];
    __shared__ __align__(8) unsigned long long s_empty[NWG * NBE];
    __shared__ int s_hdr[NWG * S];
    __shared__ int s_hq[NWG * 6];
    constexpr bool TRN = (XF & 262144) != 0;
    __shared__ int s_hu8[TRN ? NWG * S * 8 : 1];
    __shared__ float s_gs[TRN ? NE : 1];
    __shared__ int s_fdtok[FD && W13 ? 24 : 1];
    __shared__ int s_fgscr[FG && W13 ? 18 * NE : 1];
    constexpr bool QS2 = (XG & 8) != 0;
    constexpr bool OVP = W13 && OV != 0 && (XF & 512) != 0 && (XF & 32768) == 0 && (XG & 128) != 0;
    constexpr bool OV2 = W13 && OV != 0 && (XF & 512) != 0 && (XF & 32768) == 0 && !OVP && (XG & 256) != 0;
    static_assert(!OVP || (NWG == 1 && (XF & 128) != 0 && !FD && (XG & 16) == 0), "OVP: C3 + RG, no FD / OVW");
    static_assert(!OV2 || (XG & 16) == 0, "OV2: no OVW");
    static_assert(!QS2 || (NWG == 1 && (XF & 128) != 0 && !FD && (XF & 8) == 0 && KSP == 0 && KW2 == 0 && ip_sa(XF) == 0),
                  "QS2: C3 + RG, no FD / ILV / K split / SR");
    __shared__ int s_qs2[QS2 && W13 ? 1 : 1];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < NWG * 6) s_hq[tid] = 0;
    if constexpr (TRN) {
        if (tid < NE) s_gs[tid] = gs[tid];
    }
    const uint32_t sbase0 = (static_cast<uint32_t>(__cvta_generic_to_shared(sb_smem_raw)) + 1023u) & ~1023u;
    const uint32_t fullb0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_full));
    const uint32_t emptyb0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_empty));
    if (tid == 0) {
        for (int s = 0; s < NWG * NBF; ++s) mbar_init(fullb0 + 8u * s, 1u);
        for (int s = 0; s < NWG * NBE; ++s) mbar_init(emptyb0 + 8u * s, 4u);
        fence_mbar_init();
    }
    if constexpr (W13) pdl_wait();
    [[maybe_unused]] int fg_e8[FG && W13 ? 2 : 1][TOPK];
    if constexpr (FG && W13) {
        const bool lead = blockIdx.x == gridDim.x - 1;
        uint32_t* s_bal = reinterpret_cast<uint32_t*>(s_fgscr);
        if (tid < 24) s_fdtok[tid] = -1;
        if (lead) {
            for (int i = tid; i < pcap; i += NTH) pair_tok[i] = -1;
        }
        if (warp < 4) fg_bal<128>(ids, T, s_bal, fg_e8, tid);
        __syncthreads();
        if (warp == 0)
            fg_meta<NMAX>(s_bal, s_fgscr + 8 * NE, s_fgscr + 16 * NE, s_fgscr + 17 * NE, T, s_meta, meta, lead, lane);
        __syncthreads();
        if (lead) {
            if (warp < 4)
                fg_pairs<128>(s_bal, s_fgscr + 8 * NE, s_fgscr + 16 * NE, T, fg_e8, s_fdtok, true, pair_tok, pair_of, tid);
            __threadfence();
        }
    } else if constexpr (FD && W13 && PROBE == 15) {
        for (int i = tid; i < META_INTS; i += NTH) s_meta[i] = __ldcg(meta + i);
    } else if constexpr (FD && W13) {
        fd_route<NMAX, NTH, BGK ? BG_NB : 0>(ids, T, s_meta, meta, pair_tok, pair_of, pcap, s_fdtok,
                            reinterpret_cast<int*>(sb_smem_raw), tid);
    } else {
        for (int i = tid; i < META_INTS; i += NTH) s_meta[i] = __ldcg(meta + i);
        if constexpr (QS2 && W13) {
            if (tid == NTH - 1) {
                uint32_t smid;
                asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
                s_qs2[0] = atomicAdd(meta + MT_SM + (smid & 255u), 1);
            }
        }
    }
    __syncthreads();
    if constexpr (W13 && OV != 0) pdl_trigger();
    if constexpr (!W13 && TRN) pdl_trigger();
    constexpr bool SPLIT = !(W13 && KW2 != 0);
    const int n_act = s_meta[0];
    const int n_units = RBN * s_meta[SPLIT ? 4 : 7];
    const int c = warp >= 4 * NWG ? warp - 4 * NWG : warp >> 2;
    const uint32_t sbase = sbase0 + static_cast<uint32_t>(c * ip_ring(NMAX, S, KS, XF));
    const uint32_t fullb = fullb0 + 8u * static_cast<uint32_t>(c * NBF);
    const uint32_t emptyb = emptyb0 + 8u * static_cast<uint32_t>(c * NBE);
    int* hdr = s_hdr + c * S;
    const uint32_t hq0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_hq));
    int* const cbase = FD ? ksp : meta;
    static_assert((XF & 32768) == 0 || (XF & 256) == 0, "HLP and SMR do not mix");
    if (warp >= 4 * NWG) {
        if constexpr ((XF & 32768) != 0) {
            if (warp == 5 * NWG) {
                if constexpr (W13 && OV != 0) {
                    if (lane == 0) hq_helper<NWG>(hq0, meta + MT_DONE);
                }
                __syncwarp();
                return;
            }
        }
        if constexpr ((XF & 256) != 0) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if constexpr (SA > 0) {
            static_assert(SPLIT && PFD == 0 && (XF & (8 | 4096)) == 0 && (PROBE == 0 || PROBE == 14), "SR producer");
            if (c < NWG && lane == 0)
                ip_produce_sr<W13, NMAX, S, (SA > 0 ? SA : 2), KS, OV, (XF & 1024) != 0, TRN>(
                    s_meta, n_act, n_units, meta, wr, reinterpret_cast<const uint8_t*>(act), sbase, fullb, emptyb, hdr,
                    pcap, static_cast<int>(blockIdx.x) * NWG + c, static_cast<int>(gridDim.x) * NWG,
                    s_hu8 + (TRN ? c * S * 8 : 0));
            __syncwarp();
            return;
        }
        static_assert((XF & 67108864) == 0 || ((XF & 128) != 0 && (XF & 8) == 0 && KSP == 0 && KW2 == 0 && SA == 0),
                      "QS: RG, no ILV / K split / SR");
        [[maybe_unused]] const bool qcls = QS2 ? (s_qs2[0] % 3 == 2)
            : (NWG == 1 ? static_cast<int>(blockIdx.x) >= static_cast<int>(gridDim.x) - static_cast<int>(gridDim.x) / 3
                        : c == NWG - 1);
        if (c < NWG && lane == 0)
            ip_produce<W13, NMAX, S, KS, OV, SPLIT, PFD, PROBE, (XF & 8) != 0, (XF & 1024) != 0, (XF & 4096) != 0,
                       (XF & 16384) != 0, (XF & 65536) != 0, TRN, (ip_pk3x(XF) ? NTS : 0),
                       ((XF & 67108864) != 0 && !FD) || QS2, FD, BGK, ip_p4lvl(XF), FG && W13,
                       FG && W13 && (XG & 2) != 0, OVP>(s_meta, n_act, n_units, meta, wr,
                                                    reinterpret_cast<const uint8_t*>(act), sbase, fullb, emptyb, hdr, pcap,
                                                    static_cast<int>(blockIdx.x) * NWG + c, static_cast<int>(gridDim.x) * NWG,
                                                    s_hu8 + (TRN ? c * S * 8 : 0), qcls, cbase,
                                                    hq0 + 24u * static_cast<uint32_t>(c));
        __syncwarp();
        return;
    }
    if constexpr ((XF & 256) != 0) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(ip_cregs(NWG)) : "memory");
    if constexpr (FG && W13) {
        if (blockIdx.x != gridDim.x - 1)
            fg_pairs<128>(reinterpret_cast<const uint32_t*>(s_fgscr), s_fgscr + 8 * NE, s_fgscr + 16 * NE, T, fg_e8,
                          s_fdtok, false, pair_tok, pair_of, tid);
        named_bar_sync(12, 128);
        fd_gather<128>(xin, s_fdtok, s_meta[2], const_cast<__nv_bfloat16*>(act), pcap, tid);
        named_bar_sync(12, 128);
        if (warp == 0) fg_count<NMAX, (XG & 4) != 0>(s_meta, cbase, lane);
    } else if constexpr (FD && W13) {
        if constexpr (PROBE != 15) fd_gather<128 * NWG>(xin, s_fdtok, s_meta[2], const_cast<__nv_bfloat16*>(act), pcap, tid);
        named_bar_sync(12, 128 * NWG);
        if (tid == 0) {
            __threadfence();
            atomicAdd(cbase + 1, 1);
        }
    }
    const int w = warp & 3;
    if (OFS && c == 1) named_bar_sync(1, 256);
    bool ofs = OFS && c == 0;
    uint32_t q = 0;
    [[maybe_unused]] long long t14_k0 = 0, t14_disp = 0;
    if constexpr (PROBE == 14) t14_k0 = clock64();
    int pend = -1;
    const uint32_t stgb = sbase0 + static_cast<uint32_t>(NWG * S * STAGE + c * NMAX * 128);
    while (true) {
        const uint32_t st = q % static_cast<uint32_t>(S);
        [[maybe_unused]] long long d14 = 0;
        if constexpr (PROBE == 14) d14 = clock64();
        if constexpr (W13 && OV != 0 && (XF & 512) != 0 && (XF & 32768) == 0 && (XG & 16) != 0) {
            if (pend >= 0 &&
                __any_sync(0xffffffffu, mbar_test(fullb + 8u * (st * FK), (q / static_cast<uint32_t>(S)) & 1u) == 0u))
                ip_ov_flush<(XF & 2048) != 0, PROBE == 19, PROBE == 20>(pend, cbase + MT_DONE, lane);
        }
        mbar_wait(fullb + 8u * (st * FK), (q / static_cast<uint32_t>(S)) & 1u);
        if constexpr (PROBE == 14) t14_disp += clock64() - d14;
        const int u = hdr[st];
        if (u < 0) break;
        const SBUnit hu = TRN ? hu_load<BGK>(s_hu8 + (c * S + static_cast<int>(st)) * 8)
                              : (BGK ? bg_unit_of(s_meta, u, n_act, NMAX, RBN)
                                     : sb_unit_of(s_meta, (XF & 8) ? ilv_unit(u, n_units) : u, n_act, NMAX, RBN, SPLIT));
        if constexpr (BGK) {
            if (hu.big) {
                ip_dispatch_big<W13, NMAX, S, KS, OV, XF>((hu.n_c + 7) >> 3, hu, q, sbase, fullb, emptyb, w, lane,
                                                          TRN ? s_gs : gs, nw, out, partial, pcap, cbase + MT_DONE, pend);
                continue;
            }
        }
        ip_dispatch<W13, NMAX, S, KS, PROBE, OV, NTS, KSP, PRS, XF, XG>((hu.n_c + 7) >> 3, hu, q, sbase, fullb, emptyb, w, lane,
                                                           TRN ? s_gs : gs, nw, out, partial, pcap, ofs, cbase + MT_DONE, ksp, pend,
                                                           stgb, c, hq0 + 24u * static_cast<uint32_t>(c));
    }
    if constexpr (((XF & 32768) != 0 || OVP) && W13 && OV != 0) {
        named_bar_sync(2 + c, 128);
        if (w == 0 && lane == 0) hq_post(hq0 + 24u * static_cast<uint32_t>(c), -1);
    } else if constexpr (OV2) {
        ip_ov_flush2(pend, cbase + MT_DONE, lane, true);
    } else if constexpr ((XF & 512) != 0 && W13 && OV != 0) {
        ip_ov_flush<(XF & 2048) != 0, PROBE == 19, PROBE == 20>(pend, cbase + MT_DONE, lane);
    }
    if constexpr (PROBE == 14) {
        const long long t1 = clock64();
        if (lane == 0) {
            unsigned long long* sp = reinterpret_cast<unsigned long long*>(ksp) + (W13 ? 0 : 16);
            atomicAdd(sp + 6, static_cast<unsigned long long>(t14_disp));
            atomicAdd(sp + 8, static_cast<unsigned long long>(t1 - t14_k0));
            atomicAdd(sp + 9, 1ull);
        }
    }
    if (ofs) named_bar_arrive(1, 256);
    pdl_trigger();
}


template <int NMAX, int S13, int KS13, int S2, int KS2, int OFS, int PROBE, int NWG, int OV, int NTS, int KSP,
          int PRS = 0, int KW2 = 0, int PFD = 0, int XF = 0, int XG = 0>
int64_t ip_forward(int T, const int* ids, const float* tw, const __nv_bfloat16* x,
                   const uint8_t* w13r, const float* g13, const uint8_t* w2r, const float* g2,
                   const __nv_bfloat16* nw, int* meta, int* pair_tok, int* pair_of,
                   __nv_bfloat16* inter, __nv_bfloat16* zbuf, float* partial, __nv_bfloat16* out,
                   __nv_bfloat16* xs, int grid, cudaStream_t st, int nstages, int first, int* ksp) {
    constexpr int SM13 = NWG * ip_ring(NMAX, S13, KS13, XF) + 1024 + ((XF & 8192) ? NWG * NMAX * 128 : 0);
    constexpr int SM2 = NWG * ip_ring(NMAX, S2, KS2, XF) + 1024;
    if (xs == nullptr) return 7100;
    if ((KSP > 0 || PROBE == 14) && ksp == nullptr) return 7200;
    static_assert((XF & 128) == 0 || (KSP == 0 && (XF & 16) == 0), "RG: no KSP / FIN");
    const int pcap = sb_pcap(T);
    if ((XF & 128) != 0 && T > 256) return 7300;
    static bool attr_set = false;
    if (!attr_set) {
        if (cudaFuncSetAttribute(ip_kernel<true, NMAX, S13, KS13, OFS, PROBE, NWG, OV, NTS, KSP, PRS, KW2, PFD, XF, XG>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM13) != cudaSuccess ||
            cudaFuncSetAttribute(ip_kernel<false, NMAX, S2, KS2, OFS, PROBE, NWG, OV, NTS, KSP, PRS, KW2, PFD, XF, XG>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM2) != cudaSuccess) {
            cudaGetLastError();
            return 7000;
        }
        if constexpr (NWG == 1) {
            if (cudaFuncSetAttribute(ip_kernel<true, NMAX, S13, KS13, OFS, PROBE, NWG, OV, NTS, KSP, PRS, KW2, PFD, XF, XG>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess ||
                cudaFuncSetAttribute(ip_kernel<false, NMAX, S2, KS2, OFS, PROBE, NWG, OV, NTS, KSP, PRS, KW2, PFD, XF, XG>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) {
                cudaGetLastError();
                return 7001;
            }
        }
        attr_set = true;
    }
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.stream = st;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cfg.dynamicSmemBytes = 0;
    cudaError_t e = cudaSuccess;
    constexpr bool FD = (XF & 134217728) != 0;
    static_assert((XF & 536870912) == 0 || (NWG == 1 && OV != 0), "SG: C3 + OV");
    const int grid13 = (XF & 536870912) != 0 ? (grid / 3) * 2 : grid;
    if constexpr (FD) {
        if (ksp == nullptr || pair_tok == nullptr || pair_of == nullptr) return 7400;
        if (nstages < 4) return 7401;
        if (grid13 * 24 < sb_pcap(T)) return 7402;
    } else if ((XF & 128) != 0 && first <= 1) {
        cfg.gridDim = dim3((unsigned)(NWG == 1 ? (grid + 2) / 3 : grid), 1u, 1u);
        cfg.blockDim = dim3(1024u, 1u, 1u);
        e = cudaLaunchKernelEx(&cfg, rg_kernel<NMAX, OV, (XF & 262144) != 0, PROBE == 15, (XF & 268435456) ? BG_NB : 0,
                                                (XF & 1073741824) != 0, PROBE == 16 ? 1 : (PROBE == 17 ? 2 : 0),
                                                (XG & 1) != 0, (XG & 8) != 0, 8 * ((XG >> 5) & 3)>,
                               ids, T, meta, pair_tok, pair_of, pcap, x, xs, w13r, grid13);
        if (e != cudaSuccess) { cudaGetLastError(); return 1100 + (int64_t)e; }
        if (nstages < 2) return 0;
    } else {
        if (first <= 1) {
            cfg.gridDim = dim3(1u, 1u, 1u);
            cfg.blockDim = dim3(1024u, 1u, 1u);
            e = cudaLaunchKernelEx(&cfg, sb_route_kernel<NMAX, OV, KSP, (XF & 16)>, ids, T * TOPK, meta, pair_tok, pair_of,
                                   pcap, partial);
            if (e != cudaSuccess) { cudaGetLastError(); return 1000 + (int64_t)e; }
        }
        if (nstages < 2) return 0;
        cfg.gridDim = dim3((unsigned)grid, 1u, 1u);
        cfg.blockDim = dim3(256u, 1u, 1u);
        if constexpr (PROBE != 12) {
            e = cudaLaunchKernelEx(&cfg, ip_gather_kernel, x, (const int*)pair_tok, (const int*)meta, xs, pcap);
            if (e != cudaSuccess) { cudaGetLastError(); return 1400 + (int64_t)e; }
        }
    }
    cfg.gridDim = dim3((unsigned)grid13, 1u, 1u);
    cfg.blockDim = dim3((unsigned)ip_threads(NWG, XF), 1u, 1u);
    cfg.dynamicSmemBytes = SM13;
    e = cudaLaunchKernelEx(&cfg, ip_kernel<true, NMAX, S13, KS13, OFS, PROBE, NWG, OV, NTS, KSP, PRS, KW2, PFD, XF, XG>, w13r, g13,
                           (const __nv_bfloat16*)xs, meta, nw, inter, partial, pcap, ksp, ids, T, x, pair_tok, pair_of);
    if (e != cudaSuccess) { cudaGetLastError(); return 1500 + (int64_t)e; }
    if (nstages < 3) return 0;
    cfg.gridDim = dim3((unsigned)grid, 1u, 1u);
    cfg.dynamicSmemBytes = SM2;
    e = cudaLaunchKernelEx(&cfg, ip_kernel<false, NMAX, S2, KS2, OFS, PROBE, NWG, OV, NTS, KSP, PRS, KW2, PFD, XF, XG>, w2r, g2,
                           (const __nv_bfloat16*)inter, meta, nw, zbuf, partial, pcap, ksp, (const int*)nullptr, 0,
                           (const __nv_bfloat16*)nullptr, (int*)nullptr, (int*)nullptr);
    if (e != cudaSuccess) { cudaGetLastError(); return 2500 + (int64_t)e; }
    if (nstages < 4) return 0;
    cfg.gridDim = dim3((unsigned)T, 4u, 1u);
    cfg.blockDim = dim3(128u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    if constexpr ((XF & 16) != 0)
        e = cudaLaunchKernelEx(&cfg, sb_finalize2_kernel, (const __nv_bfloat16*)zbuf, (const float*)partial,
                               (const int*)pair_of, tw, out);
    else if constexpr ((XF & 1048576) != 0)
        e = cudaLaunchKernelEx(&cfg, sb_finalize3_kernel<FD>, (const __nv_bfloat16*)zbuf, (const float*)partial,
                               (const int*)pair_of, tw, out, FD ? ksp : (int*)nullptr);
    else
        e = cudaLaunchKernelEx(&cfg, sb_finalize_kernel, (const __nv_bfloat16*)zbuf, (const float*)partial,
                           (const int*)pair_of, tw, out);
    if (e != cudaSuccess) { cudaGetLastError(); return 4000 + (int64_t)e; }
    return 0;
}


template <typename K>
int64_t sb_attr_of(K* kern, int64_t what, int threads, int dyn, int carve = 0) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, kern) != cudaSuccess) { cudaGetLastError(); return -2; }
    if (what == 0) return a.numRegs;
    if (what == 1) return (int64_t)a.localSizeBytes;
    if (what == 2) {
        int occ = 0;
        if (dyn > 0 && cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn) != cudaSuccess) {
            cudaGetLastError();
            return -4;
        }
        if (carve && cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) {
            cudaGetLastError();
            return -5;
        }
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, threads, dyn) != cudaSuccess) {
            cudaGetLastError();
            return -3;
        }
        return occ;
    }
    if (what == 3) return (int64_t)a.sharedSizeBytes;
    return -1;
}

}

#define OKC_SB2_ARGS (int)T, reinterpret_cast<const int*>(ids), reinterpret_cast<const float*>(tw), \
    reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w13r), \
    reinterpret_cast<const float*>(g13), reinterpret_cast<const uint8_t*>(w2r), \
    reinterpret_cast<const float*>(g2), reinterpret_cast<const __nv_bfloat16*>(nw), \
    reinterpret_cast<int*>(meta), reinterpret_cast<int*>(pair_tok), reinterpret_cast<int*>(pair_of), \
    reinterpret_cast<__nv_bfloat16*>(inter), reinterpret_cast<__nv_bfloat16*>(zbuf), \
    reinterpret_cast<float*>(partial), reinterpret_cast<__nv_bfloat16*>(out), \
    reinterpret_cast<__nv_bfloat16*>(xs), (int)grid, \
    reinterpret_cast<cudaStream_t>(stream), (int)nstages, (int)first, reinterpret_cast<int*>(ksp)

int64_t okc_sb2_forward(int64_t cfg, int64_t T, int64_t ids, int64_t tw, int64_t x,
                       int64_t w13r, int64_t g13, int64_t w2r, int64_t g2, int64_t nw,
                       int64_t meta, int64_t pair_tok, int64_t pair_of, int64_t inter,
                       int64_t zbuf, int64_t partial, int64_t out, int64_t xs, int64_t grid,
                       int64_t stream, int64_t nstages, int64_t first, int64_t ksp) {
    if (T <= 0 || T > 256 || grid <= 0) return 9;
    switch (cfg) {
        case 0: return okcsb2::ip_forward<48, 3, 2, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, 36963971>(OKC_SB2_ARGS);
        case 1: return okcsb2::ip_forward<48, 3, 2, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853>(OKC_SB2_ARGS);
        case 2: return okcsb2::ip_forward<48, 3, 2, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853, 1>(OKC_SB2_ARGS);
        case 3: return okcsb2::ip_forward<48, 3, 2, 3, 2, 0, 0, 3, 1, 2, 0, 0, 0, 0, 2>(OKC_SB2_ARGS);
        case 4: return okcsb2::ip_forward<56, 3, 2, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853>(OKC_SB2_ARGS);
        case 5: return okcsb2::ip_forward<56, 3, 2, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853, 1>(OKC_SB2_ARGS);
        case 6: return okcsb2::ip_forward<56, 3, 2, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853, 257>(OKC_SB2_ARGS);
        default: return -1;
    }
}

int64_t okc_sb2_attr(int64_t cfg, int64_t which, int64_t what) {
    using namespace okcsb2;
    switch (cfg * 2 + which) {
        case 0: return sb_attr_of(ip_kernel<true, 48, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, 36963971>, what, 160, 1 * ip_ring(48, 3, 2, 36963971) + 1024 + 0, 1);
        case 1: return sb_attr_of(ip_kernel<false, 48, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, 36963971>, what, 160, 1 * ip_ring(48, 3, 2, 36963971) + 1024, 1);
        case 2: return sb_attr_of(ip_kernel<true, 48, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853>, what, 160, 1 * ip_ring(48, 3, 2, -1036777853) + 1024 + 0, 1);
        case 3: return sb_attr_of(ip_kernel<false, 48, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853>, what, 160, 1 * ip_ring(48, 3, 2, -1036777853) + 1024, 1);
        case 4: return sb_attr_of(ip_kernel<true, 48, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853, 1>, what, 160, 1 * ip_ring(48, 3, 2, -1036777853) + 1024 + 0, 1);
        case 5: return sb_attr_of(ip_kernel<false, 48, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853, 1>, what, 160, 1 * ip_ring(48, 3, 2, -1036777853) + 1024, 1);
        case 6: return sb_attr_of(ip_kernel<true, 48, 3, 2, 0, 0, 3, 1, 2, 0, 0, 0, 0, 2>, what, 480, 3 * ip_ring(48, 3, 2, 2) + 1024 + 0);
        case 7: return sb_attr_of(ip_kernel<false, 48, 3, 2, 0, 0, 3, 1, 2, 0, 0, 0, 0, 2>, what, 480, 3 * ip_ring(48, 3, 2, 2) + 1024);
        case 8: return sb_attr_of(ip_kernel<true, 56, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853>, what, 160, 1 * ip_ring(56, 3, 2, -1036777853) + 1024 + 0, 1);
        case 9: return sb_attr_of(ip_kernel<false, 56, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853>, what, 160, 1 * ip_ring(56, 3, 2, -1036777853) + 1024, 1);
        case 10: return sb_attr_of(ip_kernel<true, 56, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853, 1>, what, 160, 1 * ip_ring(56, 3, 2, -1036777853) + 1024 + 0, 1);
        case 11: return sb_attr_of(ip_kernel<false, 56, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853, 1>, what, 160, 1 * ip_ring(56, 3, 2, -1036777853) + 1024, 1);
        case 12: return sb_attr_of(ip_kernel<true, 56, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853, 257>, what, 160, 1 * ip_ring(56, 3, 2, -1036777853) + 1024 + 0, 1);
        case 13: return sb_attr_of(ip_kernel<false, 56, 3, 2, 0, 0, 1, 1, 2, 0, 0, 0, 0, -1036777853, 257>, what, 160, 1 * ip_ring(56, 3, 2, -1036777853) + 1024, 1);
        default: return -1;
    }
}
"""

_SB2_PLAN = ((64, 128, 5), (64, 128, 4), (64, 128, 2), (64, 128, 1), (64, 128, 0), (64, 128, 3), (129, 256, 6), (129, 256, 5), (129, 256, 4), (129, 256, 2), (129, 256, 1), (129, 256, 0), (129, 256, 3))  # (lo, hi, module cfg)
_SB2_CFG_NAMES = ['j48k2vhclgenuysz', 'j48k2vhclgenuyszrp', 'j48k2vhclgenuyszrpk', 'j48k2vhl', 'j56k2vhclgenuyszrp', 'j56k2vhclgenuyszrpk', 'j56k2vhclgenuyszrpk2']
_SB2_USES_KSP = False
_SB2_TWIN = {1: 0, 2: 0, 4: 0, 5: 0, 6: 0}  # module cfg -> its bit-identical reference cfg (the self-check compares the bits)
_SB2_CFG_LAY = ((True, 3), (True, 3), (True, 3), (False, 0), (True, 3), (True, 3), (True, 3))  # per module cfg: record layout key (CS scales, words 0 v1 / 1 D7 / 2 DQX) -> c['lays'][key]

_SB2_KSP_INTS = 2 * 12288 + 12288 * 32 * 16  # KSP counters + flags + partial sums (12288 slots, KSP <= 16)
_SB2_MOD = None
_SB2_ERR = ""
_SB2_BUILD = []
_SB2_COMPILE_S = 0.0


def _sb2_capture(fn):
    """Run fn() with fds 1 and 2 sent to a temp file (ninja / nvcc output)."""
    import os as _os
    import tempfile as _tempfile
    f = _tempfile.TemporaryFile(mode="w+b")
    sys.stdout.flush()
    sys.stderr.flush()
    o1, o2 = _os.dup(1), _os.dup(2)
    res, err = None, None
    try:
        _os.dup2(f.fileno(), 1)
        _os.dup2(f.fileno(), 2)
        try:
            res = fn()
        except Exception as exc:
            err = exc
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        _os.dup2(o1, 1)
        _os.dup2(o2, 2)
        _os.close(o1)
        _os.close(o2)
    f.seek(0)
    text = f.read().decode("utf-8", "replace")
    f.close()
    return res, err, text


def _sb2_compile(verbose=True):
    global _SB2_MOD, _SB2_ERR, _SB2_BUILD, _SB2_COMPILE_S
    import re as _re
    from torch.utils.cpp_extension import load_inline
    t0 = time.time()
    name = "okc_sb2_" + hashlib.sha256((_SB2_CPP + _SB2_CUDA).encode()).hexdigest()[:12]

    def build():
        return load_inline(
            name=name, cpp_sources=_SB2_CPP, cuda_sources=_SB2_CUDA,
            functions=["okc_sb2_forward", "okc_sb2_attr"],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", "-Xptxas=-warn-spills",
                               "-gencode=arch=compute_90a,code=sm_90a"],
            with_cuda=True, no_implicit_headers=True, verbose=verbose)

    mod, err, text = _sb2_capture(build)
    keep = []
    for line in text.splitlines():
        low = line.lower()
        if ("warning" in low or "error" in low or "wgmma" in low or "serializ" in low or "spill" in low) \
                and "-gencode" not in line:
            line = (line.strip()
                    .replace("Potential Performance Loss: wgmma.mma_async instructions are serialized due to ", "SER ")
                    .replace("Registers are spilled to local memory", "SPILL"))
            keep.append(line[:300])
    msg = ""
    if mod is None:
        hits = _re.findall(r"(?:cuda\.cu|main\.cpp)\(\d+\): (?:error|warning)[^\n]{0,220}", text + str(err))
        hits += _re.findall(r"ptxas[^\n]{0,220}", text + str(err))
        msg = (type(err).__name__ + ": " + " | ".join(hits[:14]))[:2400] if hits else (str(err) + text)[-2400:]
    _SB2_BUILD = keep[:48]
    _SB2_MOD = mod
    _SB2_ERR = msg
    _SB2_COMPILE_S = time.time() - t0
    return _SB2_COMPILE_S


def _sb2_cs_lut(dev):
    """CS: E4M3 byte b -> c with bf16(scale * 2^119) == (c << 4) + 0x7600 (exact for every positive
    finite scale; A2's table, opus/moe_cold/build_dl_moe_cold.py)."""
    lut = torch.zeros(256, dtype=torch.uint8)
    for b in range(1, 127):
        lut[b] = b + 24 if b >= 8 else {1: 8, 2: 16, 3: 20, 4: 24, 5: 26, 6: 28, 7: 30}[b]
    return lut.to(dev)


_SB2_POS_V1 = ((15, 8, 7, 6), (31, 24, 23, 22), (12, 5, 4, 3), (28, 21, 20, 19),
               (9, 2, 1, 0), (25, 18, 17, 16), (13, 14, 11, 10), (29, 30, 27, 26))
_SB2_POS_D7 = ((15, 8, 7, 6), (31, 24, 23, 22), (14, 13, 12, 11), (30, 29, 28, 27),
               (10, 5, 4, 3), (26, 21, 20, 19), (9, 2, 1, 0), (25, 18, 17, 16))


def _sb2_words_d7(words):
    """v1 bit layout (dequant8) -> D7 bit layout (dequant8_d7), same codes in the same words."""
    w = words.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros_like(w)
    for p_old, p_new in zip(_SB2_POS_V1, _SB2_POS_D7):
        for a, b in zip(p_old, p_new):
            out |= ((w >> a) & 1) << b
    out = torch.where(out >= 2 ** 31, out - 2 ** 32, out)
    return out.to(torch.int32).view(torch.uint8).view(words.shape)


# DQX (B4; A3's layout and CPU check: opus/moe_cold/a3/dqx_layout.py): F(1 << b) per bit b of a v1 word.
_SB2_FCOLS = (0x04000000, 0x08000000, 0x10000000, 0x00000001, 0x00000002, 0x00000004, 0x00000010, 0x00000020,
              0x00004040, 0x00000008, 0x00004000, 0x00000080, 0x00000200, 0x00008080, 0x00000100, 0x00002000,
              0x00000400, 0x00000800, 0x00001000, 0x00010100, 0x00020000, 0x00040000, 0x00100000, 0x00200000,
              0x40400000, 0x00080000, 0x40000000, 0x00808080, 0x02000000, 0x80808080, 0x01000000, 0x20000000)


def _sb2_words_dqx(words):
    """v1 bit layout (dequant8) -> DQX layout (dequant8x): n = F(q) = XOR of _SB2_FCOLS[b] over the set bits b of
    each 32-bit word (the 4 BF16x2 outputs stay bit-identical)."""
    w = words.view(torch.int32)
    out = torch.zeros_like(w)
    tmp = torch.empty_like(w)
    for b, col in enumerate(_SB2_FCOLS):
        torch.bitwise_right_shift(w, b, out=tmp)
        tmp.bitwise_and_(1)
        tmp.neg_()
        tmp.bitwise_and_(col - (1 << 32) if col >= (1 << 31) else col)
        out.bitwise_xor_(tmp)
    del tmp
    return out.view(torch.uint8).view(words.shape)


# DQX2 (B4; A4's 2-word layout and CPU check: opus/moe_cold/a4/dqx2_layout.py, sha 40fb6d83...): F2(1 << b) per bit b
# of a v1 word pair (x, y) or (z, w) of a 16-B lane group (b < 32: the first word), as 64-bit columns.
_SB2_F2COLS = (0x0000000000000004, 0x0000000000000008, 0x0000000000000010, 0x0000000100000000,
               0x0000000200000000, 0x0000000400000000, 0x0000001000000000, 0x0000002000000000,
               0x0000004000000040, 0x0000000000000800, 0x0000400000000000, 0x0000800000008000,
               0x0000020000000000, 0x0080000000800000, 0x0000000000010000, 0x0000200000000000,
               0x0000000000040000, 0x0000000000080000, 0x0000000000100000, 0x0001000000000000,
               0x0002000000000000, 0x0004000000000000, 0x0010000000000000, 0x0020000000000000,
               0x0040000000400000, 0x0000000008000000, 0x4000000000000000, 0x8000000080000000,
               0x0200000000000000, 0x0000008000000080, 0x0000000000000001, 0x2000000000000000,
               0x0000000010000000, 0x0000000020000000, 0x0000000040000000, 0x0000010000000100,
               0x0000000000000200, 0x0000000000000400, 0x0400000000000000, 0x0800000000000000,
               0x1000000000000000, 0x0000000000000020, 0x0000000000000040, 0x0000008000000000,
               0x0000000000020000, 0x0000000000008000, 0x0000010000000000, 0x0000000800000000,
               0x0000000000001000, 0x0000000000002000, 0x0000000000004000, 0x0100000001000000,
               0x0000000002000000, 0x0000000004000000, 0x0000040000000000, 0x0000080000000000,
               0x0000100000000000, 0x0000000000200000, 0x0000000000400000, 0x0080000000000000,
               0x0000000000000002, 0x0000000080000000, 0x0100000000000000, 0x0008000000000000)


def _sb2_words_dqx2(words):
    """v1 bit layout (dequant8) -> DQX2 layout (dq2m): every 8-byte word pair (n_lo, n_hi) = F2(q_lo, q_hi), the XOR
    of _SB2_F2COLS[b] over the set bits b of the int64 view (the 8 BF16x2 outputs stay bit-identical)."""
    w = words.contiguous().view(torch.int64)
    out = torch.zeros_like(w)
    tmp = torch.empty_like(w)
    for b, col in enumerate(_SB2_F2COLS):
        torch.bitwise_right_shift(w, b, out=tmp)
        tmp.bitwise_and_(1)
        tmp.neg_()
        tmp.bitwise_and_(col - (1 << 64) if col >= (1 << 63) else col)
        out.bitwise_xor_(tmp)
    del tmp
    return out.view(torch.uint8).view(words.shape)


def _sb2_layouts(rw, cs=False, d7=False):
    """The v1 layout reordered per (expert, row block, K block) into one 4608 B record:
    W13 [4 tiles x 1024 B words][4 x 128 B scales] (64 F columns), W2 [8 x 512 B][8 x 64 B].
    cs: the scale bytes re-encoded for cs_scale (CS cfgs). d7: word layout 0 / False v1, 1 / True D7, 2 DQX,
    3 DQX2."""
    E = rw["w13"].shape[0]
    lut = _sb2_cs_lut(rw["w13"].device) if cs else None
    wl = int(d7)
    w = rw["w13"].view(torch.uint8).view(E, 64, 4, 64, 1024).permute(0, 1, 3, 2, 4).reshape(E, 64, 64, 4096)
    if wl == 1:
        w = _sb2_words_d7(w.contiguous())
    elif wl == 2:
        w = _sb2_words_dqx(w.contiguous())
    elif wl == 3:
        w = _sb2_words_dqx2(w.contiguous())
    s = rw["s13"].view(E, 64, 4, 64, 128).permute(0, 1, 3, 2, 4).reshape(E, 64, 64, 512)
    if cs:
        s = lut[s.long()]
    w13r = torch.cat((w, s), dim=-1).contiguous()
    del w, s
    w = rw["w2"].view(torch.uint8).view(E, 32, 8, 64, 512).permute(0, 1, 3, 2, 4).reshape(E, 32, 64, 4096)
    if wl == 1:
        w = _sb2_words_d7(w.contiguous())
    elif wl == 2:
        w = _sb2_words_dqx(w.contiguous())
    elif wl == 3:
        w = _sb2_words_dqx2(w.contiguous())
    s = rw["s2"].view(E, 32, 8, 64, 64).permute(0, 1, 3, 2, 4).reshape(E, 32, 64, 512)
    if cs:
        s = lut[s.long()]
    w2r = torch.cat((w, s), dim=-1).contiguous()
    return {"w13r": w13r, "w2r": w2r}


def _sb2_launch(cfg, x, ids, tw, rw, lay, bufs, grid, nstages=4, first=1, mod=None):
    rc = (_SB2_MOD if mod is None else mod).okc_sb2_forward(
        cfg, x.shape[0], ids.data_ptr(), tw.data_ptr(), x.data_ptr(),
        lay["w13r"].data_ptr(), rw["g13"].data_ptr(), lay["w2r"].data_ptr(), rw["g2"].data_ptr(),
        rw["nw"].data_ptr(), bufs["meta"].data_ptr(), bufs["pair_tok"].data_ptr(), bufs["pair_of"].data_ptr(),
        bufs["inter"].data_ptr(), bufs["zbuf"].data_ptr(), bufs["partial"].data_ptr(), bufs["out"].data_ptr(),
        bufs["xs"].data_ptr(), grid, torch.cuda.current_stream().cuda_stream, nstages, first,
        bufs["ksp"].data_ptr() if bufs.get("ksp") is not None else 0)
    if rc != 0:
        raise RuntimeError("okc_sb2_forward rc=%d" % rc)
    return bufs["out"]


def _sb2_bufs(T, dev):
    """Pair rows padded to 8 per expert: 8 T + 256 rows; xs = the gathered activation layout."""
    P = 8 * T + 256
    return {
        "meta": torch.zeros(8 + 7 * 32 + 128 + 256, dtype=torch.int32, device=dev),  # B8: + QS2 per-SM counters
        "pair_tok": torch.zeros(P, dtype=torch.int32, device=dev),
        "pair_of": torch.zeros(8 * T, dtype=torch.int32, device=dev),
        "inter": torch.zeros((P, 4096), dtype=torch.bfloat16, device=dev),
        "zbuf": torch.zeros((P, 4096), dtype=torch.bfloat16, device=dev),
        "partial": torch.zeros((P, 256), dtype=torch.float32, device=dev),
        "out": torch.zeros((T, 4096), dtype=torch.bfloat16, device=dev),
        "xs": torch.zeros((P, 4096), dtype=torch.bfloat16, device=dev),
        "ksp": torch.zeros(_SB2_KSP_INTS, dtype=torch.int32, device=dev),  # zero once; slots self-reset
    }


try:
    _sb2_compile(verbose=False)
    if _SB2_MOD is None:
        print('OPUS_SB2 compile failed: ' + _SB2_ERR[:600], file=sys.stderr, flush=True)
except BaseException as _sb2_exc:  # never break the import
    _SB2_MOD = None
    _SB2_ERR = 'compile raised %s' % type(_sb2_exc).__name__


def _sb2_select(m, plan):
    for lo, hi, cfg in plan:
        if lo <= m <= hi:
            return cfg
    return None


def _sb2_dl_launch(x, gates, local_ids, bufs, c, cfg, nstages, first):
    bufs["ksp"] = c['ksp']  # persistent K-split slots (zeroed once in prepare, reset by the kernels)
    ids = local_ids.to(torch.int32).contiguous()
    tw = gates.to(torch.float32).contiguous()
    return _sb2_launch(cfg, x, ids, tw, c['rw'], c['lays'][_SB2_CFG_LAY[cfg]], bufs, c['grids'][cfg], nstages, first)


_v1_bufs_sb2base = _v1_bufs


def _v1_bufs(m, dev):
    """For planned token counts: the sb2 scratch (pair rows padded to 8 per expert: 8 m + 256 rows,
    plus the gathered activation layout xs); it also serves the previous paths."""
    if _sb2_select(m, _SB2_PLAN) is None:
        return _v1_bufs_sb2base(m, dev)
    P = 8 * m + 256
    return {
        "meta": torch.empty(8 + 7 * 32 + 128 + 256, dtype=torch.int32, device=dev),  # + OV done, QS2 per-SM counters
        "pair_tok": torch.empty(P, dtype=torch.int32, device=dev),
        "pair_of": torch.empty(m * 8, dtype=torch.int32, device=dev),
        "inter": torch.empty((P, 4096), dtype=torch.bfloat16, device=dev),
        "zbuf": torch.empty((P, 4096), dtype=torch.bfloat16, device=dev),
        "partial": torch.empty((P, 256), dtype=torch.float32, device=dev),
        "out": torch.empty((m, 4096), dtype=torch.bfloat16, device=dev),
        "xs": torch.empty((P, 4096), dtype=torch.bfloat16, device=dev),
    }


_v1_launch_sb2base = _v1_launch


def _v1_launch(x, gates, local_ids, bufs, state, nstages, first):
    c = state.get('sb2')
    if c is not None and x.dim() == 2 and x.is_contiguous() and "xs" in bufs:
        cfg = _sb2_select(x.shape[0], c['plan'])
        if cfg is not None:
            return _sb2_dl_launch(x, gates, local_ids, bufs, c, cfg, nstages, first)
    return _v1_launch_sb2base(x, gates, local_ids, bufs, state, nstages, first)


def _sb2_selfcheck(state, entry):
    """Worst relative L2 error of one plan entry against the previous path on synthetic routes with
    hot experts (half and a quarter of the tokens), at the range's ends. A cfg with a bit-identical
    reference cfg (_SB2_TWIN) must also give that cfg's output bit for bit (inf otherwise)."""
    c = state['sb2']
    lo, hi, cfg = entry
    twin = _SB2_TWIN.get(cfg)
    dev = c['rw']['w13'].device
    gen = torch.Generator(device=dev).manual_seed(13)
    worst = 0.0
    for m in sorted({lo, hi}):
        x = torch.randn((m, 4096), generator=gen, device=dev).to(torch.bfloat16)
        scores = torch.rand((m, 256), generator=gen, device=dev)
        scores[: (m + 1) // 2, 0] += 2.0
        scores[: (m + 3) // 4, 1] += 2.0
        ids = scores.topk(8, dim=-1).indices
        local = torch.where(ids < 32, ids, torch.full_like(ids, -1)).to(torch.int32)
        tw = torch.rand((m, 8), generator=gen, device=dev)
        tw = (tw / tw.sum(-1, keepdim=True)).float()
        ref = _v1_launch_sb2base(x, tw, local, _v1_bufs_sb2base(m, dev), state, 4, 1).float()
        out = _sb2_dl_launch(x, tw, local, _v1_bufs(m, dev), c, cfg, 4, 1)
        if twin is not None:
            same = torch.equal(out, _sb2_dl_launch(x, tw, local, _v1_bufs(m, dev), c, twin, 4, 1))
            if not same:
                return float('inf')
        out = out.float()
        torch.cuda.synchronize()
        err = float((out - ref).norm() / ref.norm().clamp(min=1e-12))
        worst = max(worst, err if err == err else float('inf'))
    return worst


def _sb2_prepare(state):
    state['sb2'] = None
    if _SB2_MOD is None:
        return 'disabled: compile ' + _SB2_ERR[:600]
    v1 = state.get('v1')
    if v1 is None:
        return 'disabled: no v1 state'
    rw = v1['rw']
    dev = rw['w13'].device
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    grids, res = {}, []
    for cfg in range(len(_SB2_CFG_NAMES)):
        occ = [int(_SB2_MOD.okc_sb2_attr(cfg, w, 2)) for w in range(2)]
        regs = [int(_SB2_MOD.okc_sb2_attr(cfg, w, 0)) for w in range(2)]
        local = [int(_SB2_MOD.okc_sb2_attr(cfg, w, 1)) for w in range(2)]
        if min(occ) < 1:
            return 'disabled: occupancy %s cfg %d' % (occ, cfg)
        grids[cfg] = sms * min(occ)
        res.append('%s regs=%s local=%s occ=%s' % (_SB2_CFG_NAMES[cfg], regs, local, occ))
    sb = state.get('sb')  # the moe_big step's record layout of the same weights, if active
    cs_bad = 0
    if any(k[0] for k in _SB2_CFG_LAY):
        # CS cannot encode a zero / negative / NaN scale byte: count them; CS cfgs stay off if any
        for key in ('s13', 's2'):
            b = rw[key].view(torch.uint8)
            cs_bad += int(((b == 0) | (b >= 127)).sum())
    lays = {}
    for key in sorted(set(_SB2_CFG_LAY)):
        if key[0] and cs_bad:
            continue
        if key == (False, False) and isinstance(sb, dict) and sb.get('lay') is not None:
            lays[key] = sb['lay']
        else:
            lays[key] = _sb2_layouts(rw, cs=key[0], d7=key[1])
    lay = lays.get((False, False))
    ksp = torch.zeros(_SB2_KSP_INTS if _SB2_USES_KSP else 16, dtype=torch.int32, device=dev)
    c = dict(rw=rw, lays=lays, grids=grids, plan=(), ksp=ksp, ship=())
    state['sb2'] = c
    torch.cuda.synchronize()
    active, checks = [], []
    for entry in _SB2_PLAN:
        if _SB2_CFG_LAY[entry[2]] not in lays:
            checks.append('%d-%d off: %d scale bytes CS cannot encode' % (entry[0], entry[1], cs_bad))
            continue
        try:
            err = _sb2_selfcheck(state, entry)
        except Exception as exc:
            err = float('inf')
            checks.append('%d-%d raised %s' % (entry[0], entry[1], str(exc)[:160]))
        checks.append('%d-%d err %.2e' % (entry[0], entry[1], err))
        if err < 1.5e-2:
            active.append(entry)
    c['plan'] = tuple(active)
    c['ship'] = c['plan']
    if not active and not _SB2_LAB:
        state['sb2'] = None
        return 'disabled: selfcheck %s' % '; '.join(checks)
    return 'active %s of %s | %s | compile_s %.1f lay %s %s' % (
        ','.join('%d-%d' % (e[0], e[1]) for e in active), '64-128:j56k2vhclgenuyszrpk,64-128:j56k2vhclgenuyszrp,64-128:j48k2vhclgenuyszrpk,64-128:j48k2vhclgenuyszrp,64-128:j48k2vhclgenuysz,64-128:j48k2vhl,129-256:j56k2vhclgenuyszrpk2,129-256:j56k2vhclgenuyszrpk,129-256:j56k2vhclgenuyszrp,129-256:j48k2vhclgenuyszrpk,129-256:j48k2vhclgenuyszrp,129-256:j48k2vhclgenuysz,129-256:j48k2vhl', '; '.join(checks),
        _SB2_COMPILE_S, ('shared' if lay is not None and isinstance(sb, dict) and lay is sb.get('lay') else 'own')
        + ' lays=%s cs_bad=%d' % (sorted(lays), cs_bad),
        ' | '.join(res))


_SB2_LAB = ()


_prepare_sb2base = prepare


def prepare(weights):
    t_start = time.time()
    state = _prepare_sb2base(weights)
    t0 = time.time()
    try:
        status = _sb2_prepare(state)
    except Exception as exc:
        state['sb2'] = None
        status = 'disabled: %s: %s' % (type(exc).__name__, str(exc)[:300])
    if isinstance(state.get('winner29'), dict):
        state['winner29']['sb2'] = state['sb2']
    print('OPUS_SB2 %s prep_s=%.1f base_s=%.1f' % (status, time.time() - t0, t0 - t_start),
          file=sys.stderr, flush=True)
    return state



# ---------------------------------------------------------------------------------------------
# opus_w1_board_kernel: kernel_fn. Every token count runs the dl's MoE chain (_v1_experts: the sb2
# plan at 64-256, the cold plan at 1-32, the v1 module otherwise); more than 256 tokens (a test
# shape only) run in 256-token slices (each token's output depends on its own row only).
# ---------------------------------------------------------------------------------------------
_prepare_w1_inner = prepare


def prepare(weights):
    t0 = time.time()
    state = _prepare_w1_inner(weights)
    torch.cuda.synchronize()
    print("OPUS_W1 prepare_s=%.1f moe_cold=%s sb2=%s" % (
        time.time() - t0, "on" if state.get("moe_cold") is not None else "OFF",
        "on" if state.get("sb2") is not None else "OFF"), file=sys.stderr, flush=True)
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    if cfg["local_start"] != 0 or cfg["local_count"] != 32:
        raise ValueError("this kernel holds ep8 rank 0 (experts 0-31) only")
    x = data["hidden_states"]
    ids = data["topk_ids"]
    tw = data["topk_weights"]
    m = x.shape[0]
    if m <= 256:
        return _v1_experts(x, tw, ids, state)
    out = torch.empty_like(x)
    for i in range(0, m, 256):
        j = min(m, i + 256)
        out[i:j].copy_(_v1_experts(x[i:j], tw[i:j], ids[i:j], state))
    return out
