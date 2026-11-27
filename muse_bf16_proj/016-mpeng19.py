# okc: problem=muse_bf16_proj
"""Dense projections out = x @ W.T. For m <= 32 a split-K streaming kernel: weights repacked
in prepare() into mma.m16n8k16 A-fragment order and streamed with 128-bit non-caching loads
straight into registers (a rolling prefetch ring), the token rows of x staged in shared memory
and fed as the B operand (ldmatrix), FP32 accumulation on tensor cores. The warps of a block
interleave over k within a tile and are reduced in shared memory; split-K partials across
blocks go to an FP32 workspace with plain stores and are summed by the group's last block.
The router's FP32 weights run as an interleaved BF16 hi + lo pair. m > 32 goes to cuBLAS as
SGLang does; the router there is one split-K (4) batched GEMM against [hi; lo] with FP32 output,
summed over splits and halves by one small kernel.

The big BF16 layers (pooler, qkv_gate, unpooler) at m <= 32 run a second kernel (stream_kernel,
table STREAM_CFG): about one block per SM, a rolling register ring of weight fragments per warp,
x streamed through a cp.async ring in k chunks (instead of staging the whole x slice up front),
and split-K partials summed through distributed shared memory inside a thread block cluster of
the S split blocks (no global workspace, fence or counter). Row groups can start at different k
chunks so they do not all read the same x lines from L2 at once.

Pooler at m <= 16 and the unpooler at 8 < m <= 16 run the streaming kernel over losslessly compressed
weights (cstream_kernel, table CSTREAM_CFG, packed by pack_c in prepare()): each BF16 weight is a
sign+mantissa byte plus a 4-bit exponent code relative to its 16-row tile's base exponent, 12 bits
instead of 16. The kernel rebuilds the BF16 value in registers (one prmt and two lop3 per pair),
scaled by a power of two per tile that is undone exactly on the FP32 accumulators. The few weights
outside their tile's 16-exponent window (zeros, far tails, about 0.007%) are fixed up exactly with a
per-block list of FP32 corrections multiplied against x from the shared-memory x ring. prepare()
checks that decoding plus corrections reproduces every weight bit for bit, else the layer keeps the
uncompressed kernel.

The router (m <= 32) and the unpooler slice (n 1024) run a third, one-shot kernel (lat_kernel, table
LAT_CFG): 256 blocks of 8 warps, each thread's whole weight share (8 x 16 B) loaded at entry, x read
straight into mma fragments (the k order permuted inside each 32-column block), and split-K summed by
st.async pushes into the owning block of a 16-block cluster. o at m <= 16 runs it without split-K (256
blocks, 16 loads per thread, one wave), and qkv_gate at m <= 8 as several waves of small blocks.

At 16 < m <= 32 (and qkv_gate from m 9, the unpooler up to m 128) the TMA + wgmma swap-AB kernel (wg_kernel,
table WGS_CFG) runs with a token tile of 16 or 32 (wgmma n16 / n32) and a ring of about 9 stages (72 KB of
weights in flight per SM), which measured faster than the deepest ring that fits.

Pooler at 1 < m <= 16 runs cy_kernel over the same 12-bit codes, re-laid out so 8 weights decode in 1 shf + 2 lop3 +
4 prmt (pack_y): the weights stream by one bulk copy per stage into a shared-memory ring, x by each lane's own
cp.async into a per-warp ring a few stages ahead, and a separate warp sums the out-of-window corrections into its
own partial while the stream runs. The unpooler at 8 < m <= 16 runs cx_kernel / wgc_kernel (x read straight into
the mma B fragments, no shared-memory x ring). qkv_gate at m <= 4 reads NUMA-local duplicated weights
(each 4 KB chunk stored on both L2 partitions; prepare() measures which chunk is homed where). Pooler at
16 < m <= 32 and the unpooler at 8 < m <= 32 run wgc_kernel: wg_kernel's TMA pipeline over the 12-bit
weights (6 KB bulk copies per 64 x 64 tile), decoded straight into the A registers of wgmma, with 4
consumer warpgroups on alternate stages and the corrections added in the epilogue.

The router at 8 < m <= 256 runs rr_kernel (table RR_CFG): split-K blocks per token tile and output group
(token tiles fastest in the block order, so the blocks streaming one W slice launch side by side),
each a TMA + wgmma swap-AB ring over 64 outputs whose hi and lo tiles accumulate into the
same FP32 registers, reduced with red.global.add.v4 into an output the blocks zero themselves first
(ordered by an ever-growing per-tile arrival counter), in one kernel.

At m = 1 the router and the unpooler slice run rk_kernel (table RK_CFG): whole weight rows per block over all
of K (no split-K, no cluster), every thread's weight loads issued at entry, x read straight from global,
FP32 FMAs on CUDA cores (the router on its FP32 weights as given), a warp butterfly reduce-scatter and a
shared-memory sum over the warps. The unpooler slice at 1 < m <= 5 runs rt_kernel (table RT_CFG): the same
whole-rows-per-block layout (8 rows) on mma.m16n8k16 with the tokens as the M side; at 6 <= m <= 8 it runs fr_kernel
over its 12-bit weights (table FR_CFG, 128 blocks of 8 rows over all of K).

At m = 1, qkv_gate runs fr_kernel (weights as the mma A side, a 1-row x box) and o runs fk_kernel (exact-row x box). kq_kernel (table KQ_CFG, empty now) runs over a second lossless 12-bit format (pack_kq): one
16-exponent window per row, and for each 32 consecutive k of a row 48 B (two planes of (code & 1) << 7 | mantissa bytes
and one plane of sign / high code bits, laid out so 8 weights decode with 1 shf + 2 lop3 + 4 prmt into BF16 pairs scaled
by 2^(112 - window base)). Small blocks (64-128 threads, 2-8 whole rows over all of K, no split-K) issue all their
weight loads at entry, hold x for their k units in registers, use FP32 FMAs on CUDA cores, undo the per-row power of
two exactly on the sum and add exact FP32 corrections for the few out-of-window weights. Everything the epilogue
reads (row scale, corrections' x values) is fetched at entry, so no cold load follows the last weight byte.

At 32 < m <= 256, ranges of m run cuBLASLt with a pinned algorithm (ltmm, table LT_CFG): the sm90 kernel family
with its tile, custom option and a 1x1 cluster fixed, against W or its transposed copy. The heuristic behind
F.linear picks much slower kernels at these sizes, and an automatic cluster shape makes a pinned tile swing by up to
2x from one m to the next. The table comes from sweeping every m in 33..256 under cold-L2 graph replays; m where
no pinned algorithm beat the other paths keep them."""

from typing import TypedDict

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

// NUMA-local weight copies. H200's two L2 partitions each home every other 4 KB chunk of physical memory
// (an XOR hash of address bits; the two chunks of an aligned 8 KB pair are on opposite partitions).
// A dup buffer stores logical chunk j twice, at physical chunks 2j and 2j + 1, and each SM reads the
// copy homed on its own partition, so no weight byte crosses the link between the partitions. Both
// copies are identical, so a wrong guess costs only speed. prepare() measures, by latency: hmask (the
// hash bits within a 2 MB page, as chunk-index bits), pg (one bit per 2 MB page of the buffer, page 0 at
// chunk b0) and pm (SM -> partition). lab = 1: the chunk is homed on partition 0. hmask = 0: plain buffer.
struct NumaDup {
    unsigned long long b0, pg, pm0, pm1, pm2;
    unsigned hmask;
};
__device__ __forceinline__ uint32_t numa_part(const NumaDup& nd) {
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    const unsigned long long w = sm < 64 ? nd.pm0 : sm < 128 ? nd.pm1 : nd.pm2;
    return (uint32_t)(w >> (sm & 63)) & 1u;
}
// logical uint4 index -> physical uint4 index in the dup buffer
__device__ __forceinline__ uint32_t numa_idx(const NumaDup& nd, uint32_t part, uint32_t li) {
    const uint32_t j = li >> 8;  // logical 4 KB chunk (256 uint4)
    const unsigned long long ca = nd.b0 + 2ull * j;
    const uint32_t lab = (__popcll(ca & nd.hmask) ^ (uint32_t)(nd.pg >> ((ca >> 9) - (nd.b0 >> 9)))) & 1u;
    return li + ((j + (lab ^ 1u ^ part)) << 8);
}
static NumaDup numa_args(const std::vector<int64_t>& v) {
    TORCH_CHECK(v.size() == 6, "numa args");
    NumaDup nd;
    nd.b0 = (unsigned long long)v[0];
    nd.pg = (unsigned long long)v[1];
    nd.pm0 = (unsigned long long)v[2];
    nd.pm1 = (unsigned long long)v[3];
    nd.pm2 = (unsigned long long)v[4];
    nd.hmask = (unsigned)v[5];
    return nd;
}

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

// Same load, ordered against the cp.async wait so the prologue prefetch is issued before it.
__device__ __forceinline__ uint4 ldg_stream_pin(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}

__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template <bool F32>
__device__ __forceinline__ void store4(void* out, size_t o, float4 v) {
    if (F32) {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + o) = v;
    } else {
        __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + o) = u;
    }
}

// Grid: groups * S blocks. Block (group, s) handles row tiles [group*RT, +RT) (16 rows each) over
// k16-tiles [s*KC, min(KT, (s+1)*KC)). Warp w handles tile w / WK and every WK-th k-tile from
// w % WK, so consecutive warps read consecutive 512 B fragments. Partials are reduced across the
// WK warps of a tile in shared memory; with S > 1 each block stores its partial to ws[s] and the
// last block of the group (counter) sums them.
// Wp: [T][KT][NH][32 lanes] uint4 (NH = 2 for the router's hi/lo pair).
template <int MT, int NH, int U, bool OUT_F32>
__global__ void __launch_bounds__(512) gemv_kernel(
    const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x_, void* __restrict__ out_,
    float* __restrict__ ws_, int* __restrict__ cnt_, int m_, int N, int KT, int KC, int S, int RT) {
    // blockIdx.y picks a chunk of 32 token rows (m > 32); chunks share the weights through L2.
    const int chunk = blockIdx.y;
    const __nv_bfloat16* x = x_ + (size_t)chunk * 32 * KT * 16;
    void* out = OUT_F32 ? (void*)(reinterpret_cast<float*>(out_) + (size_t)chunk * 32 * N)
                        : (void*)(reinterpret_cast<__nv_bfloat16*>(out_) + (size_t)chunk * 32 * N);
    float* ws = ws_ + (size_t)chunk * S * 32 * N;
    int* cnt = cnt_ + chunk * (gridDim.x / S);
    const int m = min(32, m_ - chunk * 32);
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    float* red = reinterpret_cast<float*>(smem_raw);
    const int group = blockIdx.x / S;
    const int s = blockIdx.x - group * S;
    const int kt0 = s * KC;
    const int nkt = min(KT, kt0 + KC) - kt0;
    const int W = blockDim.x >> 5;
    const int WK = W / RT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tl = warp / WK, ks = warp - tl * WK;
    const int tile = group * RT + tl;
    const int K = KT * 16;
    const int ldx = KC * 16 + 8;  // smem row stride (bf16), padded by 16 B
    const int niter = nkt > ks ? (nkt - ks + WK - 1) / WK : 0;

    // Packed order: [s][tile][kt local] fragments, so each tile's k range is contiguous; the WK warps
    // of a tile take every WK-th fragment of it (with WK = 1 each warp streams one contiguous range).
    const size_t f0 = (size_t)kt0 * (N / 16) + (size_t)tile * nkt + ks;
    const uint4* wp = Wp + f0 * (32 * NH) + lane;
    const size_t wstep = (size_t)WK * 32 * NH;

    // Stage x[:, k range] (rows >= m zero-filled) with cp.async first, so its loads are not queued
    // behind the weight prefetch; wait for it only after the prefetch is issued.
    {
        const int cpr = nkt * 2;  // uint4 chunks per row
        const int total = MT * 8 * cpr;
        const uint32_t xs_s0 = static_cast<uint32_t>(__cvta_generic_to_shared(xs));
        for (int i = threadIdx.x; i < total; i += blockDim.x) {
            int r = i / cpr, c = i - r * cpr;
            const __nv_bfloat16* src = x + (size_t)(r < m ? r : 0) * K + kt0 * 16 + c * 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(xs_s0 + (r * ldx + c * 8) * 2), "l"(src), "r"(r < m ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    uint4 a[U][NH];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
        for (int h = 0; h < NH; ++h)
            if (u < niter) a[u][h] = ldg_stream_pin(wp + u * wstep + h * 32);

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float acc[MT][4];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;

    // ldmatrix: lane supplies row (lane & 7) of matrix (lane >> 3); matrices (tok tile, k half).
    const int lr = lane & 7, lm = lane >> 3;
    const uint32_t xs_s = static_cast<uint32_t>(__cvta_generic_to_shared(xs));
    const uint32_t xs_base = xs_s + ((((lm >> 1) * 8 + lr) * ldx + ks * 16 + (lm & 1) * 8) * 2);
    const uint32_t xs_base2 = xs_s + ((lr * ldx + ks * 16 + (lm & 1) * 8) * 2);

    for (int base = 0; base < niter; base += U) {
        uint4 nx[U][NH];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int h = 0; h < NH; ++h)
                if (base + U + u < niter) nx[u][h] = ldg_stream(wp + (base + U + u) * wstep + h * 32);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int it = base + u;
            if (it < niter) {
                const int koff = it * WK * 32;  // bytes along k in smem
                uint32_t b[MT][2];
#pragma unroll
                for (int t = 0; t < MT; t += 2) {
                    if (t + 1 < MT) {
                        uint32_t addr = xs_base + t * 8 * ldx * 2 + koff;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(b[t][0]), "=r"(b[t][1]), "=r"(b[t + 1][0]), "=r"(b[t + 1][1])
                                     : "r"(addr));
                    } else {
                        uint32_t addr = xs_base2 + t * 8 * ldx * 2 + koff;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                     : "=r"(b[t][0]), "=r"(b[t][1]) : "r"(addr));
                    }
                }
#pragma unroll
                for (int h = 0; h < NH; ++h)
#pragma unroll
                    for (int t = 0; t < MT; ++t) mma16816(acc[t], a[u][h], b[t][0], b[t][1]);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int h = 0; h < NH; ++h) a[u][h] = nx[u][h];
    }

    // Reduce over the WK warps of each tile in shared memory: red[warp][tok][20] (16 rows used).
    const int M8 = MT * 8;
    __syncthreads();  // x no longer needed
    {
        const int g = lane >> 2, q = lane & 3;
        float* rw = red + warp * M8 * 20;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const int tok = t * 8 + 2 * q;
            rw[tok * 20 + g] = acc[t][0];
            rw[(tok + 1) * 20 + g] = acc[t][1];
            rw[tok * 20 + g + 8] = acc[t][2];
            rw[(tok + 1) * 20 + g + 8] = acc[t][3];
        }
    }
    __syncthreads();
    // Each thread owns 4 adjacent rows of one token (float4 granularity).
    const int rows4 = RT * 4;
    const int rbase = group * RT * 16;
    const int nel = m * rows4;
    for (int e = threadIdx.x; e < nel; e += blockDim.x) {
        const int tok = e / rows4, r4 = e - tok * rows4;
        const int t2 = r4 >> 2, r = (r4 & 3) * 4;
        const float* p = red + (t2 * WK) * M8 * 20 + tok * 20 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k2 = 0; k2 < WK; ++k2) {
            float4 w = *reinterpret_cast<const float4*>(p + k2 * M8 * 20);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        const size_t o = (size_t)tok * N + rbase + r4 * 4;
        if (S == 1) store4<OUT_F32>(out, o, v);
        else __stcg(reinterpret_cast<float4*>(ws + (size_t)s * m * N + o), v);
    }
    if (S == 1) return;
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (threadIdx.x == 0) {
        int old = atomicAdd(cnt + group, 1);
        last = (old == S - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int e = threadIdx.x; e < nel; e += blockDim.x) {
        const int tok = e / rows4, r4 = e - tok * rows4;
        const size_t o = (size_t)tok * N + rbase + r4 * 4;
        const float4* p = reinterpret_cast<const float4*>(ws + o);
        const size_t st = (size_t)m * N / 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int s2 = 0; s2 < S; s2 += 8) {
            float4 w[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                w[j] = (s2 + j < S) ? __ldcg(p + (size_t)(s2 + j) * st) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int j = 0; j < 8; ++j) { v.x += w[j].x; v.y += w[j].y; v.z += w[j].z; v.w += w[j].w; }
        }
        store4<OUT_F32>(out, o, v);
    }
    if (threadIdx.x == 0) cnt[group] = 0;
}

template <int MT, int NH, int U, bool F32>
static void launch_t(const torch::Tensor& Wp, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws,
                     torch::Tensor& cnt, int m, int N, int KT, int KC, int S, int RT, int W) {
    const int T = N / 16;
    const int groups = T / RT;
    const size_t smem = std::max((size_t)MT * 8 * (KC * 16 + 8) * 2, (size_t)W * MT * 8 * 20 * 4);
    auto kern = gemv_kernel<MT, NH, U, F32>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
        attr_set = true;
    }
    kern<<<dim3(groups * S, (m + 31) / 32), W * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(Wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        out.data_ptr(), ws.data_ptr<float>(), cnt.data_ptr<int>(), m, N, KT, KC, S, RT);
}

#define DISPATCH_U(MT, NH, F32)                                                               \
    if (U == 4) return launch_t<MT, NH, 4, F32>(Wp, x, out, ws, cnt, m, N, KT, KC, S, RT, W); \
    if (U == 8) return launch_t<MT, NH, 8, F32>(Wp, x, out, ws, cnt, m, N, KT, KC, S, RT, W);

void gemv(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
          int64_t N, int64_t K, int64_t KC, int64_t S, int64_t W, int64_t RT, int64_t U, int64_t router) {
    const int m = x.size(0);
    const int KT = K / 16;
    const int MT = m > 32 ? 4 : (m + 7) / 8;
    if (router) {
        if (MT == 1) { DISPATCH_U(1, 2, true) }
        if (MT == 2) { DISPATCH_U(2, 2, true) }
        if (MT == 3 || MT == 4) { DISPATCH_U(4, 2, true) }
    } else {
        if (MT == 1) { DISPATCH_U(1, 1, false) }
        if (MT == 2) { DISPATCH_U(2, 1, false) }
        if (MT == 3 || MT == 4) { DISPATCH_U(4, 1, false) }
    }
    TORCH_CHECK(false, "gemv: unsupported config");
}

// Streaming kernel for the BF16 layers. Block (g, s): row tiles [g*RT, +RT) over k16 steps
// [s*KC, +KC); the S split blocks of a row group form one thread block cluster and sum their
// partials through distributed shared memory (no global workspace, fence or counter).
// Warp w owns TPW adjacent row tiles (tg = w / WK) and every WK-th k16 step from ks = w % WK, and
// keeps a rolling ring of U steps of weight fragments in registers. Weights are packed
// [s][g][kt local][tile local][32 lanes][8]. x is streamed in chunks of U*WK k16 steps (MT*8 rows,
// rows >= m zero-filled) through an XS-deep cp.async ring.
template <int MT, int TPW, int U, int XS, bool ROT>
__global__ void __launch_bounds__(512, 1) stream_kernel(
    const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
    int m, int N, int KT, int KC, int S, int RT) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int W = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int WK = W * TPW / RT;
    const int tg = warp / WK, ks = warp - tg * WK;
    const int group = blockIdx.x / S;
    const int s = blockIdx.x - group * S;
    const int kt0 = s * KC;
    const int K = KT * 16;
    const int XC = U * WK;          // k16 steps per x chunk
    const int nchunk = KC / XC;
    const int ldx = XC * 16 + 8;    // smem row stride (bf16), padded by 16 B
    const int ROWS = MT * 8;
    const int xstage = ROWS * ldx;  // bf16 elements per stage
    const uint32_t xs_s0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    // Each row group walks its k chunks starting at a different one, so the groups do not all read
    // the same x lines from L2 at the same time.
    const int rot = ROT ? group % nchunk : 0;
    auto phys = [&](int c) { int p = c + rot; return p >= nchunk ? p - nchunk : p; };

    auto load_x = [&](int c) {
        if (c < nchunk) {
            const int cpr = XC * 2;
            const int total = ROWS * cpr;
            const uint32_t base = xs_s0 + (c % XS) * xstage * 2;
            for (int i = threadIdx.x; i < total; i += blockDim.x) {
                int r = i / cpr, cc = i - r * cpr;
                const __nv_bfloat16* src = x + (size_t)(r < m ? r : 0) * K + (kt0 + phys(c) * XC) * 16 + cc * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(base + (r * ldx + cc * 8) * 2), "l"(src), "r"(r < m ? 16 : 0));
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const size_t blk0 = (size_t)s * (N / 16) * KC + (size_t)group * RT * KC;  // fragment index
    const uint4* wp = Wp + (blk0 + (size_t)ks * RT + tg * TPW) * 32 + lane;
    const size_t wstep = (size_t)WK * RT * 32;  // uint4 per step

    for (int c = 0; c < XS - 1; ++c) load_x(c);

    uint4 a[U][TPW];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
        for (int t = 0; t < TPW; ++t) a[u][t] = ldg_stream(wp + (phys(0) * U + u) * wstep + t * 32);

    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;

    const int lr = lane & 7, lm = lane >> 3;
    const uint32_t xb4 = ((((lm >> 1) * 8 + lr) * ldx + ks * 16 + (lm & 1) * 8) * 2);
    const uint32_t xb2 = ((lr * ldx + ks * 16 + (lm & 1) * 8) * 2);

    for (int c = 0; c < nchunk; ++c) {
        asm volatile("cp.async.wait_group %0;" :: "n"(XS - 2) : "memory");
        __syncthreads();
        load_x(c + XS - 1);
        const uint32_t sbase = xs_s0 + (c % XS) * xstage * 2;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int koff = u * WK * 32;
            uint32_t b[MT][2];
#pragma unroll
            for (int t = 0; t < MT; t += 2) {
                if (t + 1 < MT) {
                    uint32_t addr = sbase + xb4 + t * 8 * ldx * 2 + koff;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(b[t][0]), "=r"(b[t][1]), "=r"(b[t + 1][0]), "=r"(b[t + 1][1]) : "r"(addr));
                } else {
                    uint32_t addr = sbase + xb2 + t * 8 * ldx * 2 + koff;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b[t][0]), "=r"(b[t][1]) : "r"(addr));
                }
            }
#pragma unroll
            for (int t = 0; t < TPW; ++t)
#pragma unroll
                for (int j = 0; j < MT; ++j) mma16816(acc[t][j], a[u][t], b[j][0], b[j][1]);
            if (c + 1 < nchunk) {
                const int nxt = phys(c + 1) * U + u;
#pragma unroll
                for (int t = 0; t < TPW; ++t) a[u][t] = ldg_stream(wp + nxt * wstep + t * 32);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    // Reduce over the WK warps of each tile: red[tile local][ks][tok][20] (16 rows used).
    const int M8 = MT * 8;
    float* red = reinterpret_cast<float*>(smem_raw);
    __syncthreads();
    {
        const int g = lane >> 2, q = lane & 3;
#pragma unroll
        for (int t = 0; t < TPW; ++t) {
            float* rw = red + ((tg * TPW + t) * WK + ks) * M8 * 20;
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                const int tok = j * 8 + 2 * q;
                rw[tok * 20 + g] = acc[t][j][0];
                rw[(tok + 1) * 20 + g] = acc[t][j][1];
                rw[tok * 20 + g + 8] = acc[t][j][2];
                rw[(tok + 1) * 20 + g + 8] = acc[t][j][3];
            }
        }
    }
    __syncthreads();
    const int rows4 = RT * 4;
    const int rbase = group * RT * 16;
    const int nel = m * rows4;
    // The block's partial [tok][RT*16] (fp32) goes after red; each block of the cluster then sums
    // 1/S of the elements over the cluster's shared memory and writes them.
    float* part = red + RT * WK * M8 * 20;
    for (int e = threadIdx.x; e < nel; e += blockDim.x) {
        const int tok = e / rows4, r4 = e - tok * rows4;
        const int tl = r4 >> 2, r = (r4 & 3) * 4;
        const float* p = red + (tl * WK) * M8 * 20 + tok * 20 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k2 = 0; k2 < WK; ++k2) {
            float4 w = *reinterpret_cast<const float4*>(p + k2 * M8 * 20);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        if (S == 1) store4<false>(out, (size_t)tok * N + rbase + r4 * 4, v);
        else *reinterpret_cast<float4*>(part + e * 4) = v;
    }
    if (S == 1) return;
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    {
        const int per = (nel + S - 1) / S;
        const int e0 = s * per, e1 = min(nel, e0 + per);
        const uint32_t pl = static_cast<uint32_t>(__cvta_generic_to_shared(part));
        for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
            float4 w[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < S) {
                    uint32_t ra;
                    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(pl + e * 16), "r"(j));
                    asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                                 : "=f"(w[j].x), "=f"(w[j].y), "=f"(w[j].z), "=f"(w[j].w) : "r"(ra));
                }
            }
            float4 v = w[0];
#pragma unroll
            for (int j = 1; j < 8; ++j)
                if (j < S) { v.x += w[j].x; v.y += w[j].y; v.z += w[j].z; v.w += w[j].w; }
            const int tok = e / rows4, r4 = e - tok * rows4;
            store4<false>(out, (size_t)tok * N + rbase + r4 * 4, v);
        }
    }
    // No block may exit while the others still read its shared memory.
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template <int MT, int TPW, int U, int XS, bool ROT>
static void stream_t(const torch::Tensor& Wp, const torch::Tensor& x, torch::Tensor& out, int m, int N, int KT,
                     int KC, int S, int RT, int W) {
    const int WK = W * TPW / RT;
    const int XC = U * WK;
    const size_t smem = std::max((size_t)XS * MT * 8 * (XC * 16 + 8) * 2,
                                 (size_t)RT * WK * MT * 8 * 20 * 4 + (S > 1 ? (size_t)m * RT * 16 * 4 : 0));
    auto kern = stream_kernel<MT, TPW, U, XS, ROT>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 16 / RT) * S);
    lc.blockDim = dim3(W * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const uint4*>(Wp.data_ptr()),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                         reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, KT, KC, S, RT);
    TORCH_CHECK(err == cudaSuccess, "stream launch: ", cudaGetErrorString(err));
}

void stream(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t K, int64_t KC, int64_t W,
            int64_t RT, int64_t U, int64_t TPW, int64_t rotate) {
    const int m = x.size(0);
    const int KT = K / 16;
    const int S = KT / KC;
    const int mt = m > 16 ? 4 : (m > 8 ? 2 : 1);
    TORCH_CHECK(m <= 32 && S >= 1 && S <= 8 && KT % KC == 0, "stream: unsupported shape");
#define SD(MT_, TPW_, U_, R_)                                                                          \
    if (mt == MT_ && TPW == TPW_ && U == U_ && (rotate != 0) == R_)                                    \
        return stream_t<MT_, TPW_, U_, 3, R_>(Wp, x, out, m, N, KT, KC, S, RT, W);
    SD(1, 1, 8, true) SD(1, 2, 4, false) SD(2, 2, 4, false) SD(2, 2, 8, true) SD(4, 1, 4, true)
    SD(4, 2, 4, true)
#undef SD
    TORCH_CHECK(false, "stream: unsupported config");
}

__device__ __forceinline__ uint4 ldg_nc(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

// One-shot latency kernel for small layers (router, unpooler slice). Block b = group * S + s; the S
// k-split blocks of a row group form a cluster (up to 16, non-portable; with 8-warp blocks and three
// blocks per SM all clusters are resident at once, where 1 block/SM leaves a second wave).
// NW warps: warp w = tg * WKs + ks owns row tiles
// [group*RT + tg*TPW, +TPW) and k16 steps [s*KC + ks*KPW, +KPW). Every weight load of the block
// (KPW*TPW*NH per thread, the block's whole slice) is issued at entry. Inside each 32-column k block
// the k order is permuted in prepare() (on W), so a lane's B fragments for two k16 steps are 8
// contiguous x elements: x goes from global straight to registers, one 16 B load per token row.
// Wp: [G][S][WR][WKs][KPW][TPW][NH][32 lanes] uint4.
// The kernel is kept small (compile-time RT and S, no element loops: nel <= NW*32), since every
// replay fetches its code cold.
template <int NW, int MT, int NH, int TPW, int KPW, int RT, int S, bool F32, bool NM>
__global__ void __launch_bounds__(NW * 32, (KPW * TPW * NH > 8 ? 512 : 768) / (NW * 32)) lat_kernel(
    const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
    int m, int N, int K, NumaDup nd) {
    constexpr int NL = KPW * TPW * NH;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint4 a[NL];
    if constexpr (NM) {  // Wp is a NUMA dup buffer: read the copies homed on this SM's L2 partition
        const uint32_t wli = ((uint32_t)blockIdx.x * NW + warp) * (NL * 32) + lane;
        const uint32_t npart = numa_part(nd);
#pragma unroll
        for (int j = 0; j < NL; ++j) a[j] = ldg_stream(Wp + numa_idx(nd, npart, wli + j * 32));
    } else {
        const uint4* wp = Wp + ((size_t)blockIdx.x * NW + warp) * (NL * 32) + lane;
#pragma unroll
        for (int j = 0; j < NL; ++j) a[j] = ldg_stream(wp + j * 32);
    }
    const int WR = RT / TPW, WKs = NW / WR;
    const int tg = warp / WKs, ks = warp - tg * WKs;
    const int group = blockIdx.x / S, s = blockIdx.x - group * S;
    const int KC = WKs * KPW;
    const int g = lane >> 2, q = lane & 3;
    const __nv_bfloat16* xp = x + (size_t)(s * KC + ks * KPW) * 16 + q * 8;
    uint4 xv[KPW / 2][MT];
#pragma unroll
    for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            const int tok = j * 8 + g;
            xv[p][j] = tok < m ? ldg_nc(xp + (size_t)tok * K + p * 32) : make_uint4(0, 0, 0, 0);
        }
    // Split-K: block o of the cluster owns float4 elements [o*per, +per) of the partial; every block
    // pushes each owner its slice (st.async, counted on the owner's mbarrier). The mbarrier is set up
    // here, while the loads are in flight; the cluster barrier that publishes it is waited on only
    // just before the push.
    __shared__ __align__(8) unsigned long long mbar;
    const uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    const int nel = m * RT * 4;  // float4 elements of the block's partial [tok][RT*16 rows]
    const int per = (nel + S - 1) / S;
    const int own0 = min(nel, s * per), own1 = min(nel, own0 + per);
    if (F32 && S > 1) {
        // F32 (router): no DSMEM exchange. Each block zeroes the out elements it owns before the cluster
        // arrive (release); after the wait (acquire) every block adds its partial with red.global.
        const int rows4 = RT * 4, rbase = group * RT * 16;
        if (own0 + (int)threadIdx.x < own1) {
            const int e0 = own0 + threadIdx.x;
            const int tok = e0 / rows4, r4 = e0 - tok * rows4;
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + (size_t)tok * N + rbase + r4 * 4) =
                make_float4(0.f, 0.f, 0.f, 0.f);
        }
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    } else if (S > 1) {
        if (threadIdx.x == 0) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(mb), "r"(S * (own1 - own0) * 16) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    }
    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;
#pragma unroll
    for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int t = 0; t < TPW; ++t)
#pragma unroll
                for (int h = 0; h < NH; ++h)
#pragma unroll
                    for (int j = 0; j < MT; ++j)
                        mma16816(acc[t][j], a[((2 * p + e) * TPW + t) * NH + h], e ? xv[p][j].z : xv[p][j].x,
                                 e ? xv[p][j].w : xv[p][j].y);

    // Reduce over the WKs warps of each tile: red[tg][t][ks][tok][20] (16 rows used).
    const int M8 = MT * 8;
    float* red = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
        float* rw = red + ((tg * TPW + t) * WKs + ks) * M8 * 20;
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            const int tok = j * 8 + 2 * q;
            rw[tok * 20 + g] = acc[t][j][0];
            rw[(tok + 1) * 20 + g] = acc[t][j][1];
            rw[tok * 20 + g + 8] = acc[t][j][2];
            rw[(tok + 1) * 20 + g + 8] = acc[t][j][3];
        }
    }
    __syncthreads();
    const int rows4 = RT * 4;
    const int rbase = group * RT * 16;
    // recv[S][per] float4 after red.
    float* recv = red + RT * WKs * M8 * 20;
    const uint32_t recv_s = static_cast<uint32_t>(__cvta_generic_to_shared(recv));
    if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int e = threadIdx.x;
    if (e < nel) {
        const int tok = e / rows4, r4 = e - tok * rows4;
        const int tl = r4 >> 2, r = (r4 & 3) * 4;
        const float* p = red + (tl * WKs) * M8 * 20 + tok * 20 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k2 = 0; k2 < WKs; ++k2) {
            float4 w = *reinterpret_cast<const float4*>(p + k2 * M8 * 20);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        if (S == 1) {
            store4<F32>(out, (size_t)tok * N + rbase + r4 * 4, v);
            return;
        }
        if constexpr (F32) {
            float* dst = reinterpret_cast<float*>(out) + (size_t)tok * N + rbase + r4 * 4;
            asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
            return;
        }
        const int o = e / per, i = e - o * per;
        uint32_t rdst, rmb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(recv_s + (s * per + i) * 16), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(mb), "r"(o));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
                     :: "r"(rdst), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)),
                        "r"(__float_as_uint(v.z)), "r"(__float_as_uint(v.w)), "r"(rmb) : "memory");
    }
    // A block exits once its pushes are issued unless it owns elements: nothing reads its shared memory.
    if (F32 || S == 1 || own1 <= own0) return;
    asm volatile("{\n.reg .pred p;\nLAB_WAIT:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
                 "@!p bra LAB_WAIT;\n}" :: "r"(mb) : "memory");
    if (own0 + e < own1) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int j = 0; j < S; ++j) {
            float4 w = *reinterpret_cast<const float4*>(recv + (j * per + e) * 4);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        const int tok = (own0 + e) / rows4, r4 = (own0 + e) - tok * rows4;
        store4<F32>(out, (size_t)tok * N + rbase + r4 * 4, v);
    }
}

template <int NW, int MT, int NH, int TPW, int KPW, int RT, int S, bool F32, bool NM>
static void lat_t(const torch::Tensor& Wp, const torch::Tensor& x, torch::Tensor& out, int m, int N, int K,
                  NumaDup nd) {
    const int WKs = NW / (RT / TPW);
    TORCH_CHECK(m * RT * 4 <= NW * 32, "lat: partial larger than the block");
    const size_t smem = (size_t)RT * WKs * MT * 8 * 20 * 4 + (F32 ? 0 : (size_t)S * m * RT * 16 * 4);
    auto kern = lat_kernel<NW, MT, NH, TPW, KPW, RT, S, F32, NM>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 16 / RT) * S);
    lc.blockDim = dim3(NW * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const uint4*>(Wp.data_ptr()),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr(),
                                         m, N, K, nd);
    TORCH_CHECK(err == cudaSuccess, "lat launch: ", cudaGetErrorString(err));
}

void lat(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t K, int64_t NW, int64_t RT,
         int64_t TPW, int64_t KPW, int64_t router, std::vector<int64_t> numa) {
    const NumaDup nd = numa_args(numa);
    const int m = x.size(0);
    const int WKs = NW / (RT / TPW);
    const int S = K / 16 / (WKs * KPW);
    const int mt = m > 16 ? 4 : (m > 8 ? 2 : 1);
    TORCH_CHECK(m <= 32, "lat: unsupported shape");
    const bool nm = nd.hmask != 0;
#define LD(NW_, MT_, NH_, TPW_, KPW_, RT_, S_, F_, NM_)                                              \
    if (NW == NW_ && mt == MT_ && (router ? 2 : 1) == NH_ && TPW == TPW_ && KPW == KPW_ && RT == RT_ && \
        S == S_ && nm == NM_)                                                                      \
        return lat_t<NW_, MT_, NH_, TPW_, KPW_, RT_, S_, F_, NM_>(Wp, x, out, m, N, K, nd);
    LD(8, 1, 2, 1, 4, 1, 16, true, false) LD(8, 2, 2, 1, 4, 1, 16, true, false)
    LD(8, 4, 2, 1, 4, 1, 16, true, false)
    LD(8, 1, 1, 4, 2, 4, 16, false, false)
    LD(8, 1, 1, 2, 8, 2, 1, false, false) LD(8, 2, 1, 2, 8, 2, 1, false, false)
    LD(8, 1, 1, 1, 8, 1, 8, false, false) LD(8, 1, 1, 1, 8, 2, 16, false, false)
    LD(8, 2, 1, 1, 8, 2, 16, false, false)
    LD(8, 1, 2, 1, 8, 1, 8, true, false) LD(8, 1, 1, 1, 8, 1, 4, false, false)
    LD(8, 1, 1, 1, 8, 1, 1, false, false) LD(8, 2, 1, 1, 8, 1, 1, false, false)
    // qkv_gate on NUMA dup weights
    LD(8, 1, 1, 1, 8, 1, 8, false, true) LD(8, 1, 1, 1, 8, 2, 16, false, true)
    LD(8, 2, 1, 1, 8, 2, 16, false, true)
#undef LD
    TORCH_CHECK(false, "lat: unsupported config");
}

// Router above 32 tokens: y [S][m][2N] holds the split-K partials of x @ [hi; lo]^T; out = sum over
// the splits of the hi and lo halves.
__global__ void rsum_kernel(const float4* __restrict__ y, float4* __restrict__ out, int S, int m, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * n4) return;
    const int t = i / n4, c = i - t * n4;
    const float4* p = y + (size_t)t * 2 * n4 + c;
    const size_t st = (size_t)m * 2 * n4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (S == 4) {  // all loads in flight at once
        float4 a[8];
#pragma unroll
        for (int s = 0; s < 4; ++s) { a[2 * s] = __ldcg(p + s * st); a[2 * s + 1] = __ldcg(p + s * st + n4); }
#pragma unroll
        for (int s = 0; s < 8; ++s) { v.x += a[s].x; v.y += a[s].y; v.z += a[s].z; v.w += a[s].w; }
        out[i] = v;
        return;
    }
    for (int s = 0; s < S; ++s) {
        float4 a = __ldcg(p + s * st), b = __ldcg(p + s * st + n4);
        v.x += a.x + b.x; v.y += a.y + b.y; v.z += a.z + b.z; v.w += a.w + b.w;
    }
    out[i] = v;
}

void rsum(torch::Tensor y, torch::Tensor out) {
    const int S = y.size(0), m = y.size(1), n4 = y.size(2) / 8;
    const int total = m * n4;
    rsum_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()), reinterpret_cast<float4*>(out.data_ptr<float>()), S, m, n4);
}
"""

CS_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

__device__ __forceinline__ uint4 cs_ldg(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void cs_mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// One bf16x2 from two sign+mantissa bytes (selected from w with the sign replicated into the high
// byte) and two 4-bit exponent codes already at bits 7..10 / 23..26 of nsh: exponent 112 + code.
__device__ __forceinline__ uint32_t cs_dec2(uint32_t w, uint32_t sel, uint32_t nsh) {
    uint32_t h;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(h) : "r"(w), "r"(sel));
    return (h & 0x807F807Fu) | (nsh & 0x07800780u) | 0x38003800u;
}

__device__ __forceinline__ uint4 cs_decode(uint32_t wa, uint32_t wb, uint32_t nb) {
    uint4 r;
    r.x = cs_dec2(wa, 0x9180, nb);
    r.y = cs_dec2(wa, 0xB3A2, nb >> 4);
    r.z = cs_dec2(wb, 0x9180, nb << 4);
    r.w = cs_dec2(wb, 0xB3A2, __funnelshift_l(nb, nb, 8));
    return r;
}

// The same 8 weights in pack_y's planes (see cy_decode): 1 shf + 2 lop3 + 4 prmt.
__device__ __forceinline__ uint32_t cq_prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ uint4 cq_decode(uint32_t wa, uint32_t wb, uint32_t nb) {
    const uint32_t ha = (nb & 0x87878787u) | 0x38383838u;
    const uint32_t hb = (__funnelshift_r(nb, nb, 4) & 0x87878787u) | 0x38383838u;
    uint4 r;
    r.x = cq_prmt(wa, ha, 0x5140);
    r.y = cq_prmt(wa, ha, 0x7362);
    r.z = cq_prmt(wb, hb, 0x5140);
    r.w = cq_prmt(wb, hb, 0x7362);
    return r;
}

__device__ __forceinline__ void cs_store4(__nv_bfloat16* out, size_t o, float4 v) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&a);
    u.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(out + o) = u;
}

// Streaming kernel over losslessly compressed weights (layout and launch as stream_kernel). A warp's
// four consecutive k16 steps of one row tile (a "chunk", 4 A fragments) are 3 x 16 B per lane: the
// sign+mantissa bytes of fragments 0-1 and 2-3, and the 4-bit exponent codes of all four. Decoded
// weights are W * 2^(112 - Ebase[tile]) (exponent 112 + code); the tile's accumulators are scaled back
// by Scale[tile] (exact). The few weights outside their tile's 16-exponent window (zeros, tails) decode
// to a nearby value and are fixed up exactly from Ent (up to 64 entries per block, see below).
// Wc: [s][g][cs][3][ks][tile local][32] uint4. Ent: [block][64] int2.
template <int MT, int TPW, int U, int XS, bool ROT, int NT>
__global__ void __launch_bounds__(NT, 1) cstream_kernel(
    const uint4* __restrict__ Wc, const int2* __restrict__ Ent,
    const float* __restrict__ Scale, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
    int m, int N, int KT, int KC, int S, int RT) {
    constexpr int UC = U / 4;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int W = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int WK = W * TPW / RT;
    const int tg = warp / WK, ks = warp - tg * WK;
    const int G = N / 16 / RT;
    const int group = blockIdx.x / S;
    const int s = blockIdx.x - group * S;
    const int kt0 = s * KC;
    const int K = KT * 16;
    const int XC = U * WK;
    const int nchunk = KC / XC;
    const int NCS = KC / WK / 4;
    const int ldx = XC * 16 + 8;
    const int ROWS = MT * 8;
    const int xstage = ROWS * ldx;
    const uint32_t xs_s0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const int rot = ROT ? group % nchunk : 0;
    auto phys = [&](int c) { int p = c + rot; return p >= nchunk ? p - nchunk : p; };

    auto load_x = [&](int c) {
        if (c < nchunk) {
            const int cpr = XC * 2;
            const int total = ROWS * cpr;
            const uint32_t base = xs_s0 + (c % XS) * xstage * 2;
            for (int i = threadIdx.x; i < total; i += blockDim.x) {
                int r = i / cpr, cc = i - r * cpr;
                const __nv_bfloat16* src = x + (size_t)(r < m ? r : 0) * K + (kt0 + phys(c) * XC) * 16 + cc * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(base + (r * ldx + cc * 8) * 2), "l"(src), "r"(r < m ? 16 : 0));
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const size_t slot = (size_t)WK * RT * 32;      // uint4 per slot
    const size_t csstride = 3 * slot;
    const uint4* wp = Wc + (size_t)(s * G + group) * NCS * csstride + (size_t)(ks * RT + tg * TPW) * 32 + lane;

    // Corrections for the block's out-of-window weights (up to 64): lane l of every warp holds entries
    // l and l + 32 (k column within its x chunk | chunk << 11 | row local << 18, true minus decoded
    // value), and sums x * delta for tokens warp, warp + W, ... while that x chunk is in shared memory.
    // Padding entries have chunk 127.
    const int M8 = MT * 8;
    int2 cen[2];
    float cv[2][MT];
#pragma unroll
    for (int ce = 0; ce < 2; ++ce) {
        cen[ce] = Ent[(size_t)blockIdx.x * 64 + ce * 32 + lane];
#pragma unroll
        for (int q = 0; q < MT; ++q) cv[ce][q] = 0.f;
    }

    for (int c = 0; c < XS - 1; ++c) load_x(c);

    float sc[TPW];
#pragma unroll
    for (int t = 0; t < TPW; ++t) sc[t] = Scale[group * RT + tg * TPW + t];

    uint4 a[UC][TPW][3];
    auto ldc = [&](int j, int cs) {
#pragma unroll
        for (int t = 0; t < TPW; ++t)
#pragma unroll
            for (int sl = 0; sl < 3; ++sl) a[j][t][sl] = cs_ldg(wp + cs * csstride + sl * slot + t * 32);
    };
#pragma unroll
    for (int j = 0; j < UC; ++j) ldc(j, phys(0) * UC + j);

    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;

    const int lr = lane & 7, lm = lane >> 3;
    const uint32_t xb4 = ((((lm >> 1) * 8 + lr) * ldx + ks * 16 + (lm & 1) * 8) * 2);
    const uint32_t xb2 = ((lr * ldx + ks * 16 + (lm & 1) * 8) * 2);

    for (int c = 0; c < nchunk; ++c) {
        asm volatile("cp.async.wait_group %0;" :: "n"(XS - 2) : "memory");
        __syncthreads();
        load_x(c + XS - 1);
        const uint32_t sbase = xs_s0 + (c % XS) * xstage * 2;
        const int pc = phys(c);
#pragma unroll
        for (int jc = 0; jc < UC; ++jc) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int u = jc * 4 + i;
                const int koff = u * WK * 32;
                uint32_t b[MT][2];
#pragma unroll
                for (int t = 0; t < MT; t += 2) {
                    if (t + 1 < MT) {
                        uint32_t addr = sbase + xb4 + t * 8 * ldx * 2 + koff;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(b[t][0]), "=r"(b[t][1]), "=r"(b[t + 1][0]), "=r"(b[t + 1][1]) : "r"(addr));
                    } else {
                        uint32_t addr = sbase + xb2 + t * 8 * ldx * 2 + koff;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                     : "=r"(b[t][0]), "=r"(b[t][1]) : "r"(addr));
                    }
                }
#pragma unroll
                for (int t = 0; t < TPW; ++t) {
                    const uint4& s01 = a[jc][t][i >> 1];
                    const uint32_t wa = (i & 1) ? s01.z : s01.x;
                    const uint32_t wb = (i & 1) ? s01.w : s01.y;
                    const uint32_t nb = i == 0 ? a[jc][t][2].x : i == 1 ? a[jc][t][2].y : i == 2 ? a[jc][t][2].z : a[jc][t][2].w;
                    const uint4 f = cs_decode(wa, wb, nb);
#pragma unroll
                    for (int j = 0; j < MT; ++j) cs_mma(acc[t][j], f, b[j][0], b[j][1]);
                }
            }
            if (c + 1 < nchunk) ldc(jc, phys(c + 1) * UC + jc);
        }
        {
#pragma unroll
            for (int ce = 0; ce < 2; ++ce) {
                if (((cen[ce].x >> 11) & 127) == pc) {
                    const __nv_bfloat16* xr =
                        reinterpret_cast<const __nv_bfloat16*>(smem_raw) + (c % XS) * xstage + (cen[ce].x & 2047);
                    const float dl = __int_as_float(cen[ce].y);
#pragma unroll
                    for (int q = 0; q < MT; ++q) {
                        const int tok = warp + q * W;
                        if (tok < m) cv[ce][q] += __bfloat162float(xr[tok * ldx]) * dl;
                    }
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    float* red = reinterpret_cast<float*>(smem_raw);
    __syncthreads();
    {
        const int g = lane >> 2, q = lane & 3;
#pragma unroll
        for (int t = 0; t < TPW; ++t) {
            float* rw = red + ((tg * TPW + t) * WK + ks) * M8 * 20;
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                const int tok = j * 8 + 2 * q;
                rw[tok * 20 + g] = acc[t][j][0] * sc[t];
                rw[(tok + 1) * 20 + g] = acc[t][j][1] * sc[t];
                rw[tok * 20 + g + 8] = acc[t][j][2] * sc[t];
                rw[(tok + 1) * 20 + g + 8] = acc[t][j][3] * sc[t];
            }
        }
    }
    __syncthreads();
    {
#pragma unroll
        for (int ce = 0; ce < 2; ++ce) {
            if (((cen[ce].x >> 11) & 127) != 127) {
                const int rowl = cen[ce].x >> 18;
                float* rp = red + (rowl >> 4) * WK * M8 * 20 + (rowl & 15);
#pragma unroll
                for (int q = 0; q < MT; ++q) {
                    const int tok = warp + q * W;
                    if (tok < m) atomicAdd(rp + tok * 20, cv[ce][q]);
                }
            }
        }
        __syncthreads();
    }
    const int rows4 = RT * 4;
    const int rbase = group * RT * 16;
    const int nel = m * rows4;
    float* part = red + RT * WK * M8 * 20;
    for (int e = threadIdx.x; e < nel; e += blockDim.x) {
        const int tok = e / rows4, r4 = e - tok * rows4;
        const int tl = r4 >> 2, r = (r4 & 3) * 4;
        const float* p = red + (tl * WK) * M8 * 20 + tok * 20 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k2 = 0; k2 < WK; ++k2) {
            float4 w = *reinterpret_cast<const float4*>(p + k2 * M8 * 20);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        if (S == 1) cs_store4(out, (size_t)tok * N + rbase + r4 * 4, v);
        else *reinterpret_cast<float4*>(part + e * 4) = v;
    }
    if (S == 1) return;
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    {
        const int per = (nel + S - 1) / S;
        const int e0 = s * per, e1 = min(nel, e0 + per);
        const uint32_t pl = static_cast<uint32_t>(__cvta_generic_to_shared(part));
        for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
            float4 w[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < S) {
                    uint32_t ra;
                    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(pl + e * 16), "r"(j));
                    asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                                 : "=f"(w[j].x), "=f"(w[j].y), "=f"(w[j].z), "=f"(w[j].w) : "r"(ra));
                }
            }
            float4 v = w[0];
#pragma unroll
            for (int j = 1; j < 8; ++j)
                if (j < S) { v.x += w[j].x; v.y += w[j].y; v.z += w[j].z; v.w += w[j].w; }
            const int tok = e / rows4, r4 = e - tok * rows4;
            cs_store4(out, (size_t)tok * N + rbase + r4 * 4, v);
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template <int MT, int TPW, int U, int XS, bool ROT, int NT>
static void cstream_t(const torch::Tensor& Wc, const torch::Tensor& Ent, const torch::Tensor& Scale,
                      const torch::Tensor& x, torch::Tensor& out, int m, int N, int KT, int KC, int S, int RT, int W) {
    const int WK = W * TPW / RT;
    const int XC = U * WK;
    const size_t smem = std::max((size_t)XS * MT * 8 * (XC * 16 + 8) * 2,
                                 (size_t)RT * WK * MT * 8 * 20 * 4 + (S > 1 ? (size_t)m * RT * 16 * 4 : 0));
    auto kern = cstream_kernel<MT, TPW, U, XS, ROT, NT>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 16 / RT) * S);
    lc.blockDim = dim3(W * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const uint4*>(Wc.data_ptr()),
                                         reinterpret_cast<const int2*>(Ent.data_ptr()), Scale.data_ptr<float>(),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                         reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, KT, KC, S, RT);
    TORCH_CHECK(err == cudaSuccess, "cstream launch: ", cudaGetErrorString(err));
}

void cstream(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t N,
             int64_t K, int64_t KC, int64_t W, int64_t RT, int64_t U, int64_t TPW, int64_t rotate) {
    const int m = x.size(0);
    const int KT = K / 16;
    const int S = KT / KC;
    const int mt = m > 16 ? 4 : (m > 8 ? 2 : 1);
    TORCH_CHECK(m <= 32 && S >= 1 && S <= 8 && KT % KC == 0, "cstream: unsupported shape");
#define CSD(MT_, TPW_, U_, R_, NT_)                                                                    \
    if (mt == MT_ && TPW == TPW_ && U == U_ && (rotate != 0) == R_ && W * 32 == NT_)                   \
        return cstream_t<MT_, TPW_, U_, 3, R_, NT_>(Wc, Ent, Scale, x, out, m, N, KT, KC, S, RT, W);
    CSD(1, 1, 8, true, 512) CSD(2, 2, 8, true, 512)
#undef CSD
    TORCH_CHECK(false, "cstream: unsupported config");
}
"""

def _wgmma_rs_fn(n):
    """wgmma m64n{n}k16 with A (4 regs per thread, mma.m16n8k16 A layout per warp) from registers."""
    nreg = n // 2
    regs = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    a = ",".join(f"%{nreg + i}" for i in range(4))
    return f"""
__device__ __forceinline__ void wgmma_rs_n{n}(float* d, const uint4& a, uint64_t db) {{
    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"
                 "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{a}}}, %{nreg + 4}, p, 1, 1, 0;\\n}}\\n"
                 : {outs}
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}}
"""


CX_SRC = r"""
// Latency probes for prepare(). One thread per block, a block per SM (big shared memory); only the block on
// SM `ref` runs numa_lat: per 4 KB chunk, a chain of 4 dependent L2-missing loads at line `line0`, mean
// cycles per load. numa_smmap: every block times nper chunks from list a and from list b (distinct per block).
// zero: 0 at run time, so the loads form a dependent chain whatever the buffer holds.
__global__ void numa_lat(const unsigned* __restrict__ buf, long nch, int line0, int ref, unsigned zero, int* lat) {
    extern __shared__ unsigned dyn[];
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if (threadIdx.x || sm != (uint32_t)ref) return;
    unsigned idx = 0;
    for (long c = 0; c < nch; c++) {
        const unsigned* base = buf + c * 1024 + line0 * 32;
        const long long t0 = clock64();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned v;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(base + j * 32 + idx) : "memory");
            idx += v & zero;
        }
        dyn[0] = idx;
        const long long t1 = clock64();
        lat[c] = (int)((t1 - t0) / 4);
    }
}
__global__ void numa_smmap(const unsigned* __restrict__ buf, const int* la, const int* lb, int nper, int line0,
                           unsigned zero, int* out) {
    extern __shared__ unsigned dyn[];
    if (threadIdx.x) return;
    int* o = out + blockIdx.x * (1 + 2 * nper);
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    o[0] = sm;
    unsigned idx = 0;
    for (int which = 0; which < 2; which++) {
        const int* l = which ? lb : la;
        for (int i = 0; i < nper; i++) {
            const unsigned* base = buf + (long)l[blockIdx.x * nper + i] * 1024 + line0 * 32;
            const long long t0 = clock64();
#pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned v;
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(base + j * 32 + idx) : "memory");
                idx += v & zero;
            }
            dyn[0] = idx;
            const long long t1 = clock64();
            o[1 + which * nper + i] = (int)((t1 - t0) / 4);
        }
    }
}
void numa_probe(torch::Tensor buf, int64_t mode, int64_t a0, int64_t a1, torch::Tensor la, torch::Tensor lb,
                torch::Tensor out) {
    int nsm = 0;
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, buf.device().index());
    const int smem = 160 * 1024;
    auto st = at::cuda::getCurrentCUDAStream();
    if (mode == 0) {  // a0 line0, a1 ref SM
        cudaFuncSetAttribute(numa_lat, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        numa_lat<<<nsm, 32, smem, st>>>((const unsigned*)buf.data_ptr(), buf.numel() / 4096, (int)a0, (int)a1, 0u,
                                        out.data_ptr<int>());
    } else {  // a0 line0, a1 nper
        cudaFuncSetAttribute(numa_smmap, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        numa_smmap<<<nsm, 32, smem, st>>>((const unsigned*)buf.data_ptr(), la.data_ptr<int>(), lb.data_ptr<int>(),
                                          (int)a1, (int)a0, 0u, out.data_ptr<int>());
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "numa probe launch");
}

__device__ __forceinline__ uint4 cx_ldx(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

// Compressed-weight GEMV with x read straight into the mma B fragments (no shared-memory x, no block
// sync in the main loop). Block (g, s) = blockIdx (g * S + s): TPW row tiles of 16 rows, k16 steps
// [s*KB, (s+1)*KB), split over NW warps (KW = KB / NW each, NC = KW / 4 chunks of 4 k16 steps). Each warp
// streams its chunks (TPW x 3 x 16 B per lane, cstream's chunk format) through a D-deep register ring;
// the weights' k order is permuted within each 32-column block (_kperm) so a lane's B fragments for two
// k16 steps are 8 contiguous x values (one 16 B load). Warps are summed in shared memory; S > 1 splits
// are summed over the S blocks of a cluster through distributed shared memory.
// Out-of-window weights: entry slots (up to 64 per block, sorted by row) hold the x column, local row
// and FP32 delta; the entry threads fetch their x values with cp.async after the first chunk (so they
// never stall on the Ent load), turn them into delta * x in shared memory at the end, and the final sum
// adds each row's run of entries (Rinfo, after the entries in Ent: first slot | count << 8). No atomics.
// Wc: [g][s][warp][c][t][3][32] uint4. Ent: [block][64] int2 (col | rowl << 16, delta; x < 0 = none).
template <int MT, int TPW, int D, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) cx_kernel(
    const uint4* __restrict__ Wc, const int2* __restrict__ Ent, const float* __restrict__ Scale,
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int m, int N, int K, int KB, int S) {
    constexpr int M8 = MT * 8;
    constexpr int RP = 17;
    constexpr int ROWS = TPW * 16;
    extern __shared__ __align__(16) float red[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x / S, s = blockIdx.x - g * S;
    const int KW = KB / NW, NC = KW / 4;
    const uint4* wp = Wc + ((size_t)blockIdx.x * NW + warp) * NC * (TPW * 3 * 32) + lane;
    const int n = lane >> 2, q = lane & 3;
    const int kbase = (s * KB + warp * KW) * 16;
    const uint4* xp[MT];
    bool xok[MT];
#pragma unroll
    for (int j = 0; j < MT; ++j) {
        xok[j] = j * 8 + n < m;
        xp[j] = reinterpret_cast<const uint4*>(x + (size_t)(xok[j] ? j * 8 + n : 0) * K + kbase + 8 * q);
    }
    int2 ent = make_int2(-1, 0);
    if (threadIdx.x < 64) ent = Ent[(size_t)blockIdx.x * 64 + threadIdx.x];
    const int rinfo = reinterpret_cast<const int*>(Ent + (size_t)gridDim.x * 64)[
        (size_t)blockIdx.x * ROWS + (threadIdx.x & (ROWS - 1))];

    uint4 a[D][TPW][3];
    uint4 xv[D][MT][2];
    auto load = [&](int d, int c) {
#pragma unroll
        for (int t = 0; t < TPW; ++t)
#pragma unroll
            for (int sl = 0; sl < 3; ++sl) a[d][t][sl] = cs_ldg(wp + (size_t)c * (TPW * 3 * 32) + (t * 3 + sl) * 32);
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                xv[d][j][h] = xok[j] ? cx_ldx(xp[j] + c * 8 + h * 4) : make_uint4(0, 0, 0, 0);
    };
#pragma unroll
    for (int d = 0; d < D; ++d)
        if (d < NC) load(d, d);
    float sc[TPW];
#pragma unroll
    for (int t = 0; t < TPW; ++t) sc[t] = Scale[g * TPW + t];
    uint32_t* xe = reinterpret_cast<uint32_t*>(red + NW * TPW * M8 * RP + ROWS * m);
    auto prefetch_xe = [&]() {  // 4 B holding each needed bf16 x value
        if (ent.x >= 0) {
            const int col = ent.x & 0xFFFF;
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(xe + threadIdx.x * M8));
            for (int tok = 0; tok < m; ++tok)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                             :: "r"(dst + tok * 4), "l"(x + (size_t)tok * K + (col & ~1)) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;

    for (int c0 = 0; c0 < NC; c0 += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int c = c0 + d;
            if (c < NC) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int t = 0; t < TPW; ++t) {
                        const uint4& s01 = a[d][t][i >> 1];
                        const uint32_t wa = (i & 1) ? s01.z : s01.x;
                        const uint32_t wb = (i & 1) ? s01.w : s01.y;
                        const uint32_t nb = i == 0 ? a[d][t][2].x : i == 1 ? a[d][t][2].y : i == 2 ? a[d][t][2].z : a[d][t][2].w;
                        const uint4 f = cs_decode(wa, wb, nb);
#pragma unroll
                        for (int j = 0; j < MT; ++j) {
                            const uint4& v = xv[d][j][i >> 1];
                            cs_mma(acc[t][j], f, (i & 1) ? v.z : v.x, (i & 1) ? v.w : v.y);
                        }
                    }
                }
                if (c + D < NC) load(d, c + D);
                if (d == 0 && c0 == 0) prefetch_xe();
            }
        }
    }

    {  // acc (rows n / n + 8, tokens 2q, 2q + 1 of tile j) -> red[warp][t][tok][row]
#pragma unroll
        for (int t = 0; t < TPW; ++t) {
            float* rw = red + ((warp * TPW + t) * M8) * RP;
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                const int tok = j * 8 + 2 * q;
                rw[tok * RP + n] = acc[t][j][0] * sc[t];
                rw[(tok + 1) * RP + n] = acc[t][j][1] * sc[t];
                rw[tok * RP + n + 8] = acc[t][j][2] * sc[t];
                rw[(tok + 1) * RP + n + 8] = acc[t][j][3] * sc[t];
            }
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    float* cv = reinterpret_cast<float*>(xe);  // delta * x, in place of the entry's own x values
    if (ent.x >= 0) {
        const int col = ent.x & 0xFFFF;
        const float dl = __int_as_float(ent.y);
        for (int tok = 0; tok < m; ++tok) {
            const uint32_t v = xe[threadIdx.x * M8 + tok];
            cv[threadIdx.x * M8 + tok] = __uint_as_float((col & 1) ? (v & 0xFFFF0000u) : (v << 16)) * dl;
        }
    }
    __syncthreads();
    const int nel = m * ROWS;
    float* part = red + NW * TPW * M8 * RP;
    const int rbase = g * ROWS;
    const int r0 = rinfo & 255, r1 = r0 + (rinfo >> 8);  // this thread's row (NW * 32 % ROWS == 0)
    for (int e = threadIdx.x; e < nel; e += NW * 32) {
        const int tok = e / ROWS, rl = e - tok * ROWS;
        const float* p = red + ((rl >> 4) * M8 + tok) * RP + (rl & 15);
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += p[w * TPW * M8 * RP];
        for (int j = r0; j < r1; ++j) v += cv[j * M8 + tok];
        if (S == 1) out[(size_t)tok * N + rbase + rl] = __float2bfloat16_rn(v);
        else part[e] = v;
    }
    if (S == 1) return;
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    {
        const int per = (nel + S - 1) / S;
        const int e0 = s * per, e1 = min(nel, e0 + per);
        const uint32_t pl = static_cast<uint32_t>(__cvta_generic_to_shared(part));
        for (int e = e0 + threadIdx.x; e < e1; e += NW * 32) {
            float v = 0.f;
            for (int j = 0; j < S; ++j) {
                uint32_t ra;
                float w;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(pl + e * 4), "r"(j));
                asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(w) : "r"(ra));
                v += w;
            }
            const int tok = e / ROWS, rl = e - tok * ROWS;
            out[(size_t)tok * N + rbase + rl] = __float2bfloat16_rn(v);
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template <int MT, int TPW, int D, int NW, int MINB>
static void cx_t(const torch::Tensor& Wc, const torch::Tensor& Ent, const torch::Tensor& Scale,
                 const torch::Tensor& x, torch::Tensor& out, int m, int N, int K, int KB, int S) {
    const size_t smem = ((size_t)NW * TPW * MT * 8 * 17 + TPW * 16 * m + 64 * MT * 8) * 4;
    auto kern = cx_kernel<MT, TPW, D, NW, MINB>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 100 * 1024);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 16 / TPW) * S);
    lc.blockDim = dim3(NW * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const uint4*>(Wc.data_ptr()),
                                         reinterpret_cast<const int2*>(Ent.data_ptr()), Scale.data_ptr<float>(),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                         reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, K, KB, S);
    TORCH_CHECK(err == cudaSuccess, "cx launch: ", cudaGetErrorString(err));
}

void cx(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t N,
        int64_t K, int64_t KB, int64_t TPW, int64_t D, int64_t NW, int64_t MINB) {
    const int m = x.size(0);
    const int S = (K / 16) / KB;
    const int mt = m > 8 ? 2 : 1;
    TORCH_CHECK(m <= 16 && S >= 1 && S <= 8 && (K / 16) % KB == 0 && KB % (NW * 4) == 0, "cx: unsupported shape");
#define CXD(MT_, TPW_, D_, NW_, MB_)                                                                   \
    if (mt == MT_ && TPW == TPW_ && D == D_ && NW == NW_ && MINB == MB_)                               \
        return cx_t<MT_, TPW_, D_, NW_, MB_>(Wc, Ent, Scale, x, out, m, N, K, KB, S);
    CXD(1, 1, 2, 16, 2) CXD(2, 2, 2, 16, 1) CXD(2, 2, 2, 8, 2)
#undef CXD
    TORCH_CHECK(false, "cx: unsupported config");
}
""" + _wgmma_rs_fn(16) + _wgmma_rs_fn(32) + _wgmma_rs_fn(64) + _wgmma_rs_fn(128) + r"""
template <int MB>
__device__ __forceinline__ void wgmma_rs(float* d, const uint4& a, uint64_t db) {
    if (MB == 16) wgmma_rs_n16(d, a, db);
    else if (MB == 32) wgmma_rs_n32(d, a, db);
    else if (MB == 64) wgmma_rs_n64(d, a, db);
    else wgmma_rs_n128(d, a, db);
}

// wg_kernel's pipeline (producer warpgroup, one consumer warpgroup, split-K S over a cluster) over the
// 12-bit compressed weights of pack_g: each stage's 64 x 64 W tile is one 6 KB bulk copy, [warp][3][32]
// x 16 B in cstream's chunk format (natural k order), which the consumer decodes straight into the A
// registers of wgmma (A from registers, x tile from shared memory). The few out-of-window weights are
// fixed in the epilogue: producer warps 2-3 fetch delta * x for this block's entries (up to 64, Ent
// [block][64] int2: col | row << 16, delta) while the pipeline runs, and the consumers add them to the
// block's tile in shared memory before the split-K exchange.
// KTS: k tiles of 64 per stage (one bulk copy of W, KTS x boxes); the split's last stage may be partial.
template <int MB, int S, int ST, int NCW, int KTS>
__global__ void __launch_bounds__(128 * (NCW + 1), 1) wgc_kernel(const __grid_constant__ CUtensorMap tx,
                                                     const uint4* __restrict__ wc, const int2* __restrict__ Ent,
                                                     const float* __restrict__ Scale,
                                                     const __nv_bfloat16* __restrict__ x,
                                                     __nv_bfloat16* __restrict__ out, int m, int N, int K, int KT) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int WB = 6144, WS = 6144 * KTS;  // compressed tile, the stage's W slot (x tiles stay 1024 B aligned)
    constexpr int XB = MB * 128;
    constexpr int SB = WS + XB * KTS;
    const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t base = (raw + 1023) & ~1023u;
    const uint32_t bars = base + ST * SB;  // full[ST], empty[ST]
    float* xe = reinterpret_cast<float*>(smem_raw + (bars + 16 * ST - raw));  // [64][MB] delta * x
    const int group = blockIdx.x / S, s = blockIdx.x - group * S;
    // split boundaries on whole stages (pack_g's kts), so no stage is partial
    const int kt0 = (s * (KT / KTS) / S) * KTS, nkt = ((s + 1) * (KT / KTS) / S) * KTS - kt0, nk = nkt / KTS;
    const int n0 = group * 64;
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (ST + i)), "r"(4) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    const bool has_ent = Ent[(size_t)blockIdx.x * 64].x >= 0;  // entries fill slots from 0
    if (threadIdx.x < 128) {
        if (threadIdx.x == 0) {
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
            for (int i = 0; i < nk; ++i) {
                const int st = i % ST;
                mb_wait(bars + 8 * (ST + st), ((i / ST) & 1) ^ 1);
                const uint32_t fb = bars + 8 * st;
                constexpr int kc = KTS;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(fb), "r"(kc * (WB + MB * 128)) : "memory");
                const uint4* src = wc + ((size_t)group * KT + kt0 + i * KTS) * (WB / 16);
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1], %2, [%3], %4;"
                             :: "r"(base + st * SB), "l"(src), "r"(kc * WB), "r"(fb), "l"(pol) : "memory");
                asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3, %4}], [%5];"
                             :: "r"(base + st * SB + WS), "l"(&tx), "r"(0), "r"(0), "r"(kt0 + i * KTS), "r"(fb) : "memory");
            }
        }
        if (threadIdx.x >= 64) {  // warps 2-3: delta * x of the corrections, for the consumers' epilogue
            if (has_ent) {
                const int p = threadIdx.x - 64;
                const int2 e = Ent[(size_t)blockIdx.x * 64 + p];
                reinterpret_cast<int*>(xe + 64 * MB)[p] = e.x >= 0 ? ((e.x >> 16) & 63) | (((e.x >> 22) & 127) << 8) : -1;
                if (e.x >= 0) {
                    const int col = e.x & 0xFFFF;
                    const float dl = __int_as_float(e.y);
#pragma unroll
                    for (int t = 0; t < MB; ++t)
                        if (t < m) xe[p * MB + t] = dl * __bfloat162float(x[(size_t)t * K + col]);
                }
            }
            asm volatile("bar.arrive 2, %0;" :: "n"(64 + 128 * NCW) : "memory");
        }
        __syncwarp();
        if (S > 1) { cluster_sync_all(); cluster_sync_all(); }
        return;
    }
    float acc[MB / 2];
#pragma unroll
    for (int i = 0; i < MB / 2; ++i) acc[i] = 0.f;
    const int cw = (threadIdx.x - 128) >> 7, tid = (threadIdx.x - 128) & 127;
    const int w = tid >> 5, lane = tid & 31;
    const float sc = Scale[n0 / 16 + w];
    {
        const unsigned char* wsm = smem_raw + (base - raw) + (size_t)(w * 3 * 32 + lane) * 16;
        // Consumer warpgroup cw takes stages i = cw mod 2 (ST is even, so each slot has one owner); a
        // warpgroup's decode overlaps the other's wgmmas (A from registers can't overlap within one).
        for (int i = cw; i < nk; i += NCW) {
            const int st = i % ST;
            mb_wait(bars + 8 * st, (i / ST) & 1);
            // Every fragment of the stage is decoded before the first wgmma (writing A registers under an
            // in-flight wgmma, or a wgmma on a divergent path, makes ptxas serialize them).
            uint4 f[KTS][4];
#pragma unroll
            for (int j = 0; j < KTS; ++j) {
                const uint4* wl = reinterpret_cast<const uint4*>(wsm + st * SB + j * WB);
                const uint4 s0 = wl[0], s1 = wl[32], nb = wl[64];
                f[j][0] = cq_decode(s0.x, s0.y, nb.x);
                f[j][1] = cq_decode(s0.z, s0.w, nb.y);
                f[j][2] = cq_decode(s1.x, s1.y, nb.z);
                f[j][3] = cq_decode(s1.z, s1.w, nb.w);
            }
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int j = 0; j < KTS; ++j) {
                const uint32_t b = base + st * SB + WS + j * XB;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) wgmma_rs<MB>(acc, f[j][kk], sdesc(b + kk * 32));
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (ST + st)) : "memory");
        }
    }
    // Each consumer warpgroup's scaled tile P_cw[token][64 rows] in shared memory (the drained ring); the
    // corrections added to P_0 per (run of one row's entries, token); then the sum of the tiles is the
    // output (S = 1) or, kept in P_0, this block's split-K partial, which block s sums over the cluster
    // for 1/S of the tokens. Output as whole 128 B token rows.
    constexpr int PS = 68, PT = MB * PS;
    const int g = lane >> 2, q = lane & 3;
    float* P = reinterpret_cast<float*>(smem_raw + (base - raw));
    constexpr int NCT = 128 * NCW;
    const int ct = threadIdx.x - 128;
    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");  // every consumer is done with the ring
    {
        float* Pc = P + cw * PT;
#pragma unroll
        for (int j = 0; j < MB / 8; ++j) {
            const int t = 8 * j + 2 * q, r = 16 * w + g;
            Pc[t * PS + r] = acc[4 * j] * sc;
            Pc[(t + 1) * PS + r] = acc[4 * j + 1] * sc;
            Pc[t * PS + r + 8] = acc[4 * j + 2] * sc;
            Pc[(t + 1) * PS + r + 8] = acc[4 * j + 3] * sc;
        }
    }
    asm volatile("bar.sync 2, %0;" :: "n"(64 + NCT) : "memory");  // xe is ready (and every P_c written)
    if (has_ent) {
        const int* er = reinterpret_cast<const int*>(xe + 64 * MB);  // row | run length << 8, -1: none
        for (int idx = ct; idx < 64 * m; idx += NCT) {
            const int e = idx / m, t = idx - e * m;
            const int ev = er[e];
            if (ev < 256) continue;  // empty slot, or not the first entry of its row's run
            float v = 0.f;
            for (int k = 0; k < (ev >> 8); ++k) v += xe[(e + k) * MB + t];
            P[t * PS + (ev & 255)] += v;
        }
        asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
    }
    const int tps = (m + S - 1) / S, t0 = s * tps, t1 = min(m, t0 + tps);
    if (S > 1) {
        for (int idx = ct; idx < m * 32; idx += NCT) {
            const int t = idx >> 5, c = (idx & 31) * 2;
            float2 v = *reinterpret_cast<const float2*>(P + t * PS + c);
#pragma unroll
            for (int cc = 1; cc < NCW; ++cc) {
                const float2 u = *reinterpret_cast<const float2*>(P + cc * PT + t * PS + c);
                v.x += u.x;
                v.y += u.y;
            }
            *reinterpret_cast<float2*>(P + t * PS + c) = v;
        }
        cluster_sync_all();
    }
    for (int idx = ct; idx < (t1 - t0) * 32; idx += NCT) {
        const int t = t0 + (idx >> 5), c = (idx & 31) * 2;
        float2 v = make_float2(0.f, 0.f);
        if (S == 1) {
#pragma unroll
            for (int cc = 0; cc < NCW; ++cc) {
                const float2 u = *reinterpret_cast<const float2*>(P + cc * PT + t * PS + c);
                v.x += u.x;
                v.y += u.y;
            }
        } else {
#pragma unroll
            for (int src = 0; src < S; ++src) {
                uint32_t ra;
                float2 u;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(base + (uint32_t)((t * PS + c) * 4)), "r"(src));
                asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(u.x), "=f"(u.y) : "r"(ra) : "memory");
                v.x += u.x;
                v.y += u.y;
            }
        }
        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * N + n0 + c) = __floats2bfloat162_rn(v.x, v.y);
    }
    if (S > 1) cluster_sync_all();  // the other blocks are done reading this block's tile
}



template <int MB, int S, int BPS, int NCW, int KTS = 1>
static void wgc_t(const torch::Tensor& Wc, const torch::Tensor& Ent, const torch::Tensor& Scale,
                  const torch::Tensor& x, torch::Tensor& out) {
    constexpr int XE = 64 * MB * 4 + 256;
    // a multiple of NCW, so each slot has one owner (see wgc_kernel)
    constexpr int ST = (227 * 1024 / BPS - 2048 - XE) / (KTS * (6144 + MB * 128)) / NCW * NCW;
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    const CUtensorMap tx = make_map3(x.data_ptr(), K, m, MB, KTS);
    auto kern = wgc_kernel<MB, S, ST, NCW, KTS>;
    const size_t smem = (size_t)ST * KTS * (6144 + MB * 128) + 16 * ST + XE + 1024;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 64) * S);
    lc.blockDim = dim3(128 * (NCW + 1));
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, tx, reinterpret_cast<const uint4*>(Wc.data_ptr()),
                                         reinterpret_cast<const int2*>(Ent.data_ptr()), Scale.data_ptr<float>(),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                         reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, K, K / 64);
    TORCH_CHECK(err == cudaSuccess, "wgc launch: ", cudaGetErrorString(err));
}

// Compressed weights (pack_g) through the wgmma pipeline: token tile mb (m <= mb), split-K cluster S,
// ncw consumer warpgroups.
void wgc(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t S,
         int64_t mb, int64_t bps, int64_t ncw, int64_t kts) {
    const int m = x.size(0);
    TORCH_CHECK(m <= mb && out.size(1) % 64 == 0 && x.size(1) % (64 * kts) == 0 && x.size(1) >= 64 * kts * S, "wgc: unsupported shape");
#define WGC(MB_, S_, B_, C_, K_) \
    if (mb == MB_ && S == S_ && bps == B_ && ncw == C_ && kts == K_) return wgc_t<MB_, S_, B_, C_, K_>(Wc, Ent, Scale, x, out);
    WGC(32, 1, 1, 4, 1) WGC(32, 2, 1, 4, 1) WGC(16, 1, 1, 4, 1) WGC(16, 2, 1, 4, 1) WGC(32, 3, 1, 4, 1)
    WGC(128, 1, 1, 2, 2) WGC(128, 2, 1, 2, 2) WGC(128, 3, 1, 2, 2) WGC(128, 1, 1, 2, 1) WGC(128, 2, 1, 2, 1) WGC(128, 3, 1, 2, 1)
#undef WGC
    TORCH_CHECK(false, "wgc: unsupported config");
}
"""

CS_CPP = """
void wgc(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t S,
         int64_t mb, int64_t bps, int64_t ncw, int64_t kts);
void cx(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t N,
        int64_t K, int64_t KB, int64_t TPW, int64_t D, int64_t NW, int64_t MINB);
void numa_probe(torch::Tensor buf, int64_t mode, int64_t a0, int64_t a1, torch::Tensor la, torch::Tensor lb,
                torch::Tensor out);
void cstream(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t N,
             int64_t K, int64_t KC, int64_t W, int64_t RT, int64_t U, int64_t TPW, int64_t rotate);
"""


CPP_SRC = """
void gemv(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
          int64_t N, int64_t K, int64_t KC, int64_t S, int64_t W, int64_t RT, int64_t U, int64_t router);
void stream(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t K, int64_t KC, int64_t W,
            int64_t RT, int64_t U, int64_t TPW, int64_t rotate);
void lat(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t K, int64_t NW, int64_t RT,
         int64_t TPW, int64_t KPW, int64_t router, std::vector<int64_t> numa);
void rsum(torch::Tensor y, torch::Tensor out);
"""

def _wgmma_fn(n):
    """wgmma m64n{n}k16 (bf16 in, FP32 accumulate) with both operands from shared memory descriptors."""
    nreg = n // 2
    regs = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return f"""
__device__ __forceinline__ void wgmma_n{n}(float* d, uint64_t da, uint64_t db) {{
    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
                 "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nreg}, %{nreg + 1}, p, 1, 1, 0, 0;\\n}}\\n"
                 : {outs}
                 : "l"(da), "l"(db), "r"(1));
}}
"""


# 32 < m <= 256: TMA + wgmma swap-AB kernel. W rows on the wgmma M side (64 per block), the m token
# rows of x on N (128 or 256), both K-major tiles of 64 k with a 128B swizzle, loaded by TMA into an
# mbarrier ring by a producer warpgroup; one consumer warpgroup issues the wgmmas. Split-K S runs as
# a cluster of S blocks that exchange partials through distributed shared memory.
WG_SRC = r"""
#include <cuda.h>
#include <cudaTypedefs.h>

__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t ph) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra WAIT_%=;\n}" :: "r"(bar), "r"(ph) : "memory");
}

__device__ __forceinline__ uint64_t sdesc(uint32_t addr) {
    // K-major, 128B swizzle: SBO = 1024 B (8 rows x 128 B), LBO unused (1).
    return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
""" + _wgmma_fn(8) + _wgmma_fn(16) + _wgmma_fn(32) + _wgmma_fn(64) + _wgmma_fn(128) + _wgmma_fn(256) + r"""
template <int MB>
__device__ __forceinline__ void wgmma_t(float* d, uint64_t da, uint64_t db) {
    if (MB == 8) wgmma_n8(d, da, db);
    else if (MB == 16) wgmma_n16(d, da, db);
    else if (MB == 32) wgmma_n32(d, da, db);
    else if (MB == 64) wgmma_n64(d, da, db);
    else if (MB == 128) wgmma_n128(d, da, db);
    else wgmma_n256(d, da, db);
}

__device__ __forceinline__ void cluster_sync_all() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Block (group, s): W rows [group*64, +64) against all m token rows of x, over k tiles
// [s*KT/S, (s+1)*KT/S) of 64. Warpgroup 0 is the TMA producer (one thread), warpgroup 1 the consumer.
// The S split blocks form a cluster; each owns 1/S of the token columns of the tile and receives the
// other blocks' partials for them through distributed shared memory.
// With CL = 2 (S = 1 only) pairs of row groups form a cluster and each block loads half of every x tile
// (xh rows), multicast into both blocks; a stage is refilled once both blocks' consumers released it.
// R (router): W holds [hi; lo] interleaved by 8-row blocks (rows 16b..16b+7 hi, 16b+8..16b+15 lo of
// outputs 8b..8b+7), so a thread's rows g and g + 8 are the hi and lo halves of one output; out is FP32
// [m][N / 2], and blockIdx.y picks a tile of MB tokens.
// PK: the weights come pre-packed (wp, [N / 64][KT][64 x 64] in the 128B-swizzled smem layout), each
// stage's tile one contiguous 8 KB bulk copy instead of 64 rows of 128 B.
template <int MB, int S, int CL, int ST, bool R = false, bool PK = false, bool EX = false>
__global__ void __launch_bounds__(256, 1) wg_kernel(const __grid_constant__ CUtensorMap tw,
                                                    const __grid_constant__ CUtensorMap tx,
                                                    __nv_bfloat16* __restrict__ out, int m, int N, int KT, int xh,
                                                    const __nv_bfloat16* __restrict__ wp) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int WB = 64 * 128;
    constexpr int XB = MB * 128;
    constexpr int SB = WB + XB;
    const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t base = (raw + 1023) & ~1023u;
    // EX: split-K exchange into a dedicated receive buffer past the ring ((S - 1) source slots of JX
    // chunks of 128 x 16 B), pushed by st.async as soon as a block's mainloop ends and counted on rbar,
    // so neither cluster barrier of the exchange is needed.
    constexpr int JX = (MB / 8 + S - 1) / S;
    constexpr uint32_t RBSZ = EX ? (S - 1) * JX * 2048 : 0;
    const uint32_t rbuf = base + ST * SB;
    const uint32_t bars = rbuf + RBSZ;  // full[ST], empty[ST], rbar
    const uint32_t rbar = bars + 16 * ST;
    const int group = blockIdx.x / S, s = blockIdx.x - group * S;
    const int kt0 = s * KT / S, nk = (s + 1) * KT / S - kt0;
    const int n0 = group * 64;
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (ST + i)), "r"(4 * CL) : "memory");
        }
        if (EX) {
            constexpr int JJ = MB / 8;
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(rbar), "r"((S - 1) * ((s + 1) * JJ / S - s * JJ / S) * 2048) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (CL > 1) cluster_sync_all();
    else __syncthreads();
    // EX: rbar's init and expect_tx are released to the cluster here and acquired before the first push.
    if (S > 1 && EX) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    const int cr = CL > 1 ? (int)(blockIdx.x % CL) : 0;
    if (threadIdx.x < 128) {
        if (threadIdx.x == 0) {
            uint64_t pol;
            if (EX) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
            else asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
            for (int i = 0; i < nk; ++i) {
                const int st = i % ST;
                mb_wait(bars + 8 * (ST + st), ((i / ST) & 1) ^ 1);
                const uint32_t fb = bars + 8 * st;
                // x's box is exactly m rows; smem rows >= m only feed output columns that are dropped.
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(fb), "r"(R ? WB + XB : CL > 1 ? WB + 2 * xh * 128 : WB + m * 128) : "memory");
                const int kc = (kt0 + i) * 64;
                if (PK) {
                    const __nv_bfloat16* src = wp + ((size_t)group * KT + kt0 + i) * 4096;
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                 " [%0], [%1], 8192, [%2], %3;"
                                 :: "r"(base + st * SB), "l"(src), "r"(fb), "l"(pol) : "memory");
                } else {
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                 " [%0], [%1, {%2, %3}], [%4], %5;"
                                 :: "r"(base + st * SB), "l"(&tw), "r"(kc), "r"(n0), "r"(fb), "l"(pol) : "memory");
                }
                if (CL > 1) {
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                                 " [%0], [%1, {%2, %3}], [%4], %5;"
                                 :: "r"(base + st * SB + WB + cr * xh * 128), "l"(&tx), "r"(kc), "r"(cr * xh), "r"(fb),
                                    "h"((unsigned short)((1 << CL) - 1)) : "memory");
                } else {
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1, {%2, %3}], [%4];"
                                 :: "r"(base + st * SB + WB), "l"(&tx), "r"(kc), "r"(R ? (int)blockIdx.y * MB : 0), "r"(fb)
                                 : "memory");
                }
            }
        }
        __syncwarp();
        // The producer only joins the cluster barriers of the split-K exchange below.
        if (S > 1 && !EX) { cluster_sync_all(); cluster_sync_all(); }
        if (S > 1 && EX) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (CL > 1) cluster_sync_all();
        return;
    }
    float acc[MB / 2];
#pragma unroll
    for (int i = 0; i < MB / 2; ++i) acc[i] = 0.f;
    const int tid = threadIdx.x - 128;
    {
        const int lane = threadIdx.x & 31;
        for (int i = 0; i < nk; ++i) {
            const int st = i % ST;
            mb_wait(bars + 8 * st, (i / ST) & 1);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            const uint32_t a = base + st * SB, b = a + WB;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) wgmma_t<MB>(acc, sdesc(a + kk * 32), sdesc(b + kk * 32));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            if (i > 0 && lane == 0) {
                const uint32_t eb = bars + 8 * (ST + (i - 1) % ST);
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(eb) : "memory");
                if (CL > 1) {
                    uint32_t rb;
                    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(eb), "r"(cr ^ 1));
                    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rb) : "memory");
                }
            }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    if constexpr (EX) {
        // Keep the accumulators out of the exchange's divergent paths for ptxas, which otherwise
        // serializes the mainloop's wgmmas (C7520).
#pragma unroll
        for (int i = 0; i < MB / 2; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
    }
    // acc[4j + e]: W row 16*w + g (+8 for e >= 2), token 8j + 2q (+1 for odd e).
    constexpr int J = MB / 8;
    const int w = tid >> 5, g = (tid & 31) >> 2, q = tid & 3;
    const int r0 = n0 + 16 * w + g;
    if constexpr (R) {
        // hi + lo per output into this block's tile P[token][32 outputs] (row stride 36 floats against
        // bank conflicts), then block s sums its MB / S tokens over the cluster's tiles with DSMEM reads.
        constexpr int PS = 36;
        asm volatile("bar.sync 1, 128;" ::: "memory");  // the whole warpgroup is done reading the ring
        float* P = reinterpret_cast<float*>(smem_raw + (base - raw));
        const int c = 8 * w + g;
#pragma unroll
        for (int j = 0; j < J; ++j) {
            P[(8 * j + 2 * q) * PS + c] = acc[4 * j] + acc[4 * j + 2];
            P[(8 * j + 2 * q + 1) * PS + c] = acc[4 * j + 1] + acc[4 * j + 3];
        }
        if (S > 1) cluster_sync_all();
        else asm volatile("bar.sync 1, 128;" ::: "memory");
        constexpr int TPS = MB / S;
        const int no = N / 2, tb = blockIdx.y * MB;
        float* of = reinterpret_cast<float*>(out);
#pragma unroll 1
        for (int idx = tid; idx < TPS * 8; idx += 128) {
            const int t = s * TPS + (idx >> 3), c4 = idx & 7;
            const uint32_t la = base + (uint32_t)((t * PS + 4 * c4) * 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int src = 0; src < S; ++src) {
                uint32_t ra;
                float4 u;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(src));
                asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(ra) : "memory");
                v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
            }
            if (tb + t < m) *reinterpret_cast<float4*>(of + (size_t)(tb + t) * no + group * 32 + 4 * c4) = v;
        }
        if (S > 1) cluster_sync_all();  // the other blocks are done reading this block's tile
        return;
    }
    if (S > 1 && EX) {
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        uint32_t rb[S];
#pragma unroll
        for (int o = 0; o < S; ++o)
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb[o]) : "r"(rbar), "r"(o));
#pragma unroll
        for (int j = 0; j < J; ++j) {
            int o = 0;
#pragma unroll
            for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
            if (o != s) {
                const int sl = s < o ? s : s - 1;
                const uint32_t loc = rbuf + (uint32_t)(((sl * JX + (j - o * J / S)) * 128 + tid) * 16);
                uint32_t ra;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(loc), "r"(o));
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
                             :: "r"(ra), "r"(__float_as_uint(acc[4 * j])), "r"(__float_as_uint(acc[4 * j + 1])),
                                "r"(__float_as_uint(acc[4 * j + 2])), "r"(__float_as_uint(acc[4 * j + 3])), "r"(rb[o])
                             : "memory");
            }
        }
        mb_wait(rbar, 0);
        const float4* recv = reinterpret_cast<const float4*>(smem_raw + (rbuf - raw));
#pragma unroll
        for (int j = 0; j < J; ++j) {
            int o = 0;
#pragma unroll
            for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
            if (o == s) {
#pragma unroll
                for (int src = 0; src < S; ++src) {
                    if (src != s) {
                        const int sl = src < s ? src : src - 1;
                        const float4 t = recv[(sl * JX + (j - o * J / S)) * 128 + tid];
                        acc[4 * j] += t.x; acc[4 * j + 1] += t.y; acc[4 * j + 2] += t.z; acc[4 * j + 3] += t.w;
                    }
                }
            }
        }
        // The staging tile below reuses the ring: the whole warpgroup is past its last wgmma.
        asm volatile("bar.sync 1, 128;" ::: "memory");
    } else if (S > 1) {
        constexpr int JM = (J + S - 1) / S;
        cluster_sync_all();  // every block of the cluster is done with its pipeline
#pragma unroll
        for (int j = 0; j < J; ++j) {
            int o = 0;
#pragma unroll
            for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
            if (o != s) {
                const uint32_t loc = base + (uint32_t)(((s * JM + (j - o * J / S)) * 128 + tid) * 16);
                uint32_t ra;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(loc), "r"(o));
                asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};"
                             :: "r"(ra), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3])
                             : "memory");
            }
        }
        cluster_sync_all();
        const float4* recv = reinterpret_cast<const float4*>(smem_raw + (base - raw));
#pragma unroll
        for (int j = 0; j < J; ++j) {
            int o = 0;
#pragma unroll
            for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
            if (o == s) {
#pragma unroll
                for (int src = 0; src < S; ++src) {
                    if (src != s) {
                        const float4 t = recv[(src * JM + (j - o * J / S)) * 128 + tid];
                        acc[4 * j] += t.x; acc[4 * j + 1] += t.y; acc[4 * j + 2] += t.z; acc[4 * j + 3] += t.w;
                    }
                }
            }
        }
    }
    // Stage the block's BF16 tile [token][64 rows] in shared memory (past the exchange buffer; the
    // pipeline is drained), 16 B chunk c of token row t at chunk c ^ (t & 7), then store whole 128 B
    // token rows.
    // Without split-K the direct fragment stores measured faster.
    if (S == 1) {
        const int r0 = n0 + 16 * w + g;
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int tok = 8 * j + 2 * q;
            if (tok < m) {
                out[(size_t)tok * N + r0] = __float2bfloat16_rn(acc[4 * j]);
                out[(size_t)tok * N + r0 + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
            }
            if (tok + 1 < m) {
                out[(size_t)(tok + 1) * N + r0] = __float2bfloat16_rn(acc[4 * j + 1]);
                out[(size_t)(tok + 1) * N + r0 + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
            }
        }
        if (CL > 1) cluster_sync_all();
        return;
    }
    // Past the exchange buffer (S * JM chunks of 128 x 16 B).
    const uint32_t stg = EX ? base : base + (uint32_t)(((S * ((J + S - 1) / S) * 2048) + 1023) & ~1023);
#pragma unroll
    for (int j = 0; j < J; ++j) {
        int o = 0;
#pragma unroll
        for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
        if (o == s) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = 8 * j + 2 * q + (e & 1);
                const int c = 2 * w + (e >> 1);
                const __nv_bfloat16 v = __float2bfloat16_rn(acc[4 * j + e]);
                asm volatile("st.shared.b16 [%0], %1;"
                             :: "r"(stg + t * 128 + ((c ^ (t & 7)) * 16) + g * 2), "h"(*reinterpret_cast<const unsigned short*>(&v))
                             : "memory");
            }
        }
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int t0 = 8 * (s * J / S), t1 = min(m, 8 * ((s + 1) * J / S));
    for (int idx = tid; idx < (t1 - t0) * 8; idx += 128) {
        const int t = t0 + (idx >> 3), c = idx & 7;
        uint4 v;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg + t * 128 + ((c ^ (t & 7)) * 16)));
        *reinterpret_cast<uint4*>(out + (size_t)t * N + n0 + c * 8) = v;
    }
    // The peer may still arrive on this block's empty barriers.
    if (CL > 1) cluster_sync_all();
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

static CUtensorMap make_map(const void* p, uint64_t inner, uint64_t outer, uint32_t box_in, uint32_t box_out) {
    if (!g_encode) {
        cudaDriverEntryPointQueryResult q;
        void* fn = nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
        TORCH_CHECK(fn != nullptr, "no cuTensorMapEncodeTiled");
        g_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
    }
    CUtensorMap mp;
    cuuint64_t dims[2] = {inner, outer};
    cuuint64_t strides[1] = {inner * 2};
    cuuint32_t box[2] = {box_in, box_out};
    cuuint32_t es[2] = {1, 1};
    CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return mp;
}

// x [rows][K] BF16 as a 3D map (64 k, rows, K / 64 chunks; row stride K * 2 B, chunk stride 128 B), so one copy lands
// box_c consecutive 64-wide k chunks as [box_c][box_rows][64] SW128 tiles (rows past `rows` zero-filled).
static CUtensorMap make_map3(const void* p, uint64_t K, uint64_t rows, uint32_t box_rows, uint32_t box_c) {
    if (!g_encode) make_map(p, K, rows, 64, 1);
    CUtensorMap mp;
    cuuint64_t dims[3] = {64, rows, K / 64};
    cuuint64_t strides[2] = {K * 2, 128};
    cuuint32_t box[3] = {64, box_rows, box_c};
    cuuint32_t es[3] = {1, 1, 1};
    CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(p), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3D) failed: ", (int)r);
    return mp;
}

template <int MB, int S, int CL, int BPS = 1, bool PK = false, bool EX = false>
static void wg_t(const torch::Tensor& W, const torch::Tensor& x, torch::Tensor& out,
                 const __nv_bfloat16* wp = nullptr) {
    constexpr int RBSZ = EX ? (S - 1) * ((MB / 8 + S - 1) / S) * 2048 : 0;
    constexpr int ST = (227 * 1024 / BPS - 2048 - RBSZ) / ((64 + MB) * 128);
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    // With the x multicast each block loads xh rows (a multiple of 8, so the halves keep the swizzle).
    const int xh = CL > 1 ? ((m + 1) / 2 + 7) / 8 * 8 : m;
    const CUtensorMap tw = make_map(W.data_ptr(), K, N, 64, 64);
    const CUtensorMap tx = make_map(x.data_ptr(), K, m, 64, xh);
    auto kern = wg_kernel<MB, S, CL, ST, false, PK, EX>;
    const size_t smem = (size_t)ST * (64 + MB) * 128 + RBSZ + 16 * ST + 8 + 1024;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 64) * S);
    lc.blockDim = dim3(256);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S * CL;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, tw, tx, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, K / 64, xh, wp);
    TORCH_CHECK(err == cudaSuccess, "wg launch: ", cudaGetErrorString(err));
}

template <int MB, int S, int BPS>
static void wgr_t(const torch::Tensor& W, const torch::Tensor& x, torch::Tensor& out) {
    constexpr int ST = (227 * 1024 / BPS - 2048) / ((64 + MB) * 128);
    const int m = x.size(0), N = W.size(0), K = x.size(1);
    const CUtensorMap tw = make_map(W.data_ptr(), K, N, 64, 64);
    const CUtensorMap tx = make_map(x.data_ptr(), K, m, 64, MB);
    auto kern = wg_kernel<MB, S, 1, ST, true>;
    const size_t smem = (size_t)ST * (64 + MB) * 128 + 16 * ST + 1024;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (S > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 64) * S, (m + MB - 1) / MB);
    lc.blockDim = dim3(256);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, tw, tx, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, K / 64, MB,
                                         (const __nv_bfloat16*)nullptr);
    TORCH_CHECK(err == cudaSuccess, "wgr launch: ", cudaGetErrorString(err));
}

// Router: W [2N][K] hi/lo interleaved (see wg_kernel), out FP32 [m][N]; token tile mb, split-K cluster S.
void wgr(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t bps) {
    TORCH_CHECK(W.size(0) % 64 == 0 && x.size(1) % 64 == 0 && out.size(1) * 2 == W.size(0), "wgr: unsupported shape");
#define WGR(MB_, S_, B_) if (mb == MB_ && S == S_ && bps == B_) return wgr_t<MB_, S_, B_>(W, x, out);
    WGR(64, 8, 1) WGR(128, 8, 1) WGR(128, 8, 2) WGR(64, 4, 1) WGR(128, 4, 1)
#undef WGR
    TORCH_CHECK(false, "wgr: unsupported config");
}

// S > 0: split-K cluster of S blocks. S = -2: no split, x multicast over pairs of row groups.
// mb: token tile (>= m); bps: blocks per SM the shared-memory ring is sized for.
void wg(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t bps) {
    const int m = x.size(0);
    TORCH_CHECK(m <= mb && out.size(1) % 128 == 0 && x.size(1) % 64 == 0 && W.is_contiguous(), "wg: unsupported shape");
#define WGB(MB_, S_, B_) if (mb == MB_ && S == S_ && bps == B_) return wg_t<MB_, S_, 1, B_>(W, x, out);
    WGB(16, 3, 2) WGB(32, 1, 2) WGB(32, 2, 2) WGB(32, 3, 2) WGB(128, 2, 2)
#undef WGB
#define WGD(MB_, S_, CL_) if (mb == MB_ && S == (CL_ > 1 ? -CL_ : S_)) return wg_t<MB_, S_, CL_>(W, x, out);
    WGD(128, 1, 1) WGD(128, 2, 1) WGD(128, 3, 1) WGD(256, 1, 1) WGD(256, 2, 1) WGD(256, 3, 1)
    WGD(128, 1, 2) WGD(256, 1, 2)
#undef WGD
    TORCH_CHECK(false, "wg: unsupported config");
}

// As wg with pre-packed weights Wp ([N / 64][K / 64][64 x 64], swizzled) loaded by 8 KB bulk copies.
void wgp(torch::Tensor W, torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t bps) {
    const int m = x.size(0);
    TORCH_CHECK(m <= mb && out.size(1) % 64 == 0 && x.size(1) % 64 == 0 && Wp.numel() == W.numel(), "wgp: unsupported shape");
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(Wp.data_ptr());
#define WGB(MB_, S_, B_) if (mb == MB_ && S == S_ && bps == B_) return wg_t<MB_, S_, 1, B_, true>(W, x, out, wp);
    WGB(16, 3, 2) WGB(32, 1, 2) WGB(32, 2, 2) WGB(32, 3, 2) WGB(16, 2, 2) WGB(16, 1, 2) WGB(32, 1, 1) WGB(32, 2, 1)
    WGB(128, 2, 1) WGB(128, 3, 1) WGB(256, 2, 1) WGB(256, 3, 1) WGB(128, 2, 2) WGB(128, 1, 1) WGB(256, 1, 1)
    WGB(32, 4, 2) WGB(32, 6, 2) WGB(32, 7, 2) WGB(16, 4, 2) WGB(16, 7, 2) WGB(32, 3, 3) WGB(16, 3, 3)
#undef WGB
    // bps 101: one block per SM with the st.async exchange (EX).
#define WGE(MB_, S_) if (mb == MB_ && S == S_ && bps == 101) return wg_t<MB_, S_, 1, 1, true, true>(W, x, out, wp);
    WGE(128, 2) WGE(128, 3) WGE(256, 2) WGE(256, 3)
#undef WGE
    TORCH_CHECK(false, "wgp: unsupported config");
}
"""

# oz in its own module, so the main module stays byte for byte as the best's.
OZ_SRC = r"""

// o projection at 96 < m <= 256 (oz): block g owns W rows [64 g, +64) over all of K (no split, no exchange).
// One producer warp (warp 4) streams the pre-packed W tile (8 KB bulk copy) and the x tile (TMA, m rows) of
// each 64-wide k step into an ST-stage mbarrier ring; the first ST stages go out before the block barrier.
// Warpgroup 0 runs m64nMBk16 wgmmas with the W rows as M and the tokens as N, then writes its BF16 tile
// [token][64 rows] by stmatrix.trans into the drained ring (128B swizzle) and one TMA tensor store sends it.
template <int MB, int ST, int WF>
__global__ void __launch_bounds__(160, 1) oz_kernel(const __grid_constant__ CUtensorMap tx,
                                                    const __grid_constant__ CUtensorMap to,
                                                    const __nv_bfloat16* __restrict__ wp, int m, int KT) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int KS = (WF & 8) ? 2 : 1;   // 64-wide k steps per ring stage
    constexpr int WB = 64 * 128;
    constexpr int SB = KS * (WB + MB * 128);
    constexpr int ORD = WF & 3;          // prefill order: 0 W then x per stage, 1 x then W, 2 every x first
    constexpr bool EARLY = (WF & 4) != 0;  // prefill goes out before the block barrier
    const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t base = (raw + 1023) & ~1023u;
    const uint32_t bars = base + ST * SB;  // full[ST], empty[ST]
    const int group = blockIdx.x;
    const uint32_t txb = KS * (WB + m * 128);
    const __nv_bfloat16* wg0 = wp + (size_t)group * KT * KS * 4096;
    const int pre = KT < ST ? KT : ST;
    uint64_t pol = 0;
    auto prefill = [&]() {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        for (int i = 0; i < pre; ++i)
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bars + 8 * i), "r"(txb) : "memory");
        auto cw = [&](int i) {
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                         " [%0], [%1], %2, [%3], %4;"
                         :: "r"(base + i * SB), "l"(wg0 + (size_t)i * KS * 4096), "r"(KS * WB), "r"(bars + 8 * i), "l"(pol)
                         : "memory");
        };
        auto cx = [&](int i) {
#pragma unroll
            for (int j = 0; j < KS; ++j)
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(base + i * SB + KS * WB + j * MB * 128), "l"(&tx), "r"((i * KS + j) * 64), "r"(0),
                                "r"(bars + 8 * i) : "memory");
        };
        if (ORD == 2) {
            for (int i = 0; i < pre; ++i) cx(i);
            for (int i = 0; i < pre; ++i) cw(i);
        } else {
            for (int i = 0; i < pre; ++i) {
                if (ORD == 0) { cw(i); cx(i); } else { cx(i); cw(i); }
            }
        }
    };
    if (threadIdx.x == 128) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;" :: "r"(bars + 8 * (ST + i)) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (EARLY) prefill();
    }
    __syncthreads();
    if (threadIdx.x >= 128) {
        if (threadIdx.x == 128) {
            if (!EARLY) prefill();
            for (int i = pre; i < KT; ++i) {
                const int st = i % ST;
                mb_wait(bars + 8 * (ST + st), ((i / ST) & 1) ^ 1);
                const uint32_t fb = bars + 8 * st;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(txb) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1], %2, [%3], %4;"
                             :: "r"(base + st * SB), "l"(wg0 + (size_t)i * KS * 4096), "r"(KS * WB), "r"(fb), "l"(pol)
                             : "memory");
#pragma unroll
                for (int j = 0; j < KS; ++j)
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1, {%2, %3}], [%4];"
                                 :: "r"(base + st * SB + KS * WB + j * MB * 128), "l"(&tx), "r"((i * KS + j) * 64), "r"(0),
                                    "r"(fb) : "memory");
            }
        }
        return;
    }
    float acc[MB / 2];
#pragma unroll
    for (int i = 0; i < MB / 2; ++i) acc[i] = 0.f;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    for (int i = 0; i < KT; ++i) {
        const int st = i % ST;
        mb_wait(bars + 8 * st, (i / ST) & 1);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int j = 0; j < KS; ++j) {
            const uint32_t a = base + st * SB + j * WB, b = base + st * SB + KS * WB + j * MB * 128;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) wgmma_t<MB>(acc, sdesc(a + kk * 32), sdesc(b + kk * 32));
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        if (i > 0 && lane == 0)
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (ST + (i - 1) % ST)) : "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    asm volatile("bar.sync 1, 128;" ::: "memory");  // every wgmma of the warpgroup is done reading the ring
    // acc[4j + e]: W row 16 w + g (+8 for e >= 2), token 8 j + 2 q (+1 for odd e): per j two 8x8 fragments
    // (rows x tokens), stored transposed as token rows of 8 W rows (16 B chunk 2 w + hi at chunk ^ (t & 7)).
    const uint32_t stg = base;
#pragma unroll
    for (int jp = 0; jp < MB / 8; jp += 2) {
        const int t = 8 * (jp + (lane >> 4)) + (lane & 7);
        const int c = 2 * w + ((lane >> 3) & 1);
        const uint32_t addr = stg + t * 128 + ((c ^ (t & 7)) << 4);
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            __nv_bfloat162 h = __floats2bfloat162_rn(acc[4 * jp + 2 * u], acc[4 * jp + 2 * u + 1]);
            r[u] = *reinterpret_cast<uint32_t*>(&h);
        }
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tid == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&to), "r"(group * 64), "r"(0), "r"(stg) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
}

template <int MB, int ST, int WF>
static void oz_t(const torch::Tensor& Wp, const torch::Tensor& x, torch::Tensor& out) {
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    const CUtensorMap tx = make_map(x.data_ptr(), K, m, 64, m);
    const CUtensorMap to = make_map(out.data_ptr(), N, m, 64, m);
    auto kern = oz_kernel<MB, ST, WF>;
    const size_t smem = (size_t)ST * ((WF & 8) ? 2 : 1) * (64 + MB) * 128 + 16 * ST + 1024;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    kern<<<N / 64, 160, smem, at::cuda::getCurrentCUDAStream()>>>(
        tx, to, reinterpret_cast<const __nv_bfloat16*>(Wp.data_ptr()), m, K / ((WF & 8) ? 128 : 64));
}

// o projection at 96 < m <= 256 on pre-packed weights Wp ([N / 64][K / 64][64 x 64], swizzled): token tile mb,
// st ring stages, wf: prefill order (bits 0-1) and early issue before the block barrier (bit 2).
void oz(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t mb, int64_t st, int64_t wf) {
    const int m = x.size(0);
    TORCH_CHECK(m <= mb && m > 0 && out.size(1) % 64 == 0 && x.size(1) % 128 == 0 && Wp.numel() == out.size(1) * x.size(1),
                "oz: unsupported shape");
#define OZB(MB_, ST_, WF_) if (mb == MB_ && st == ST_ && wf == WF_) return oz_t<MB_, ST_, WF_>(Wp, x, out);
    OZB(128, 4, 12)
#undef OZB
    TORCH_CHECK(false, "oz: unsupported config");
}
"""
OZ_CPP = "void oz(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t mb, int64_t st, int64_t wf);\n"

RK_SRC = r"""

__device__ __forceinline__ uint4 rk_ldw(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ float2 rk_bf2(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}

// m = 1 GEMV with whole rows per block, FP32 FMAs on CUDA cores, no split-K across blocks.
// Block b owns rows [b * NR, +NR) over all of K. W row-major ([N][K], FP32 or BF16): a row is R4 = CPR * T
// uint4s, thread t loads uint4s t + T * c (c < CPR) of each of its block's NR rows, all at entry.
// x [m][K] BF16 is read straight from global for the same k. Partials: a butterfly reduce-scatter
// inside each warp, then a sum over the warps in shared memory.
template <int T, int NR, int CPR, int MT, bool F32W>
__global__ void __launch_bounds__(T, 1) rk_kernel(const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                  void* __restrict__ out, int m, int K, int N) {
    constexpr int U = NR * CPR, EPV = F32W ? 4 : 8, V = NR * MT, NWP = T / 32;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint4* wb = W + (size_t)blockIdx.x * NR * CPR * T + t;
    uint4 a[U];
#pragma unroll
    for (int j = 0; j < U; ++j) a[j] = rk_ldw(wb + j * T);
    float acc[V];
#pragma unroll
    for (int i = 0; i < V; ++i) acc[i] = 0.f;
#pragma unroll
    for (int c = 0; c < CPR; ++c) {
        const int k0 = (t + c * T) * EPV;
#pragma unroll
        for (int tok = 0; tok < MT; ++tok) {
            float xf[EPV];
            if (tok < m) {
                if constexpr (F32W) {
                    uint2 u = __ldg(reinterpret_cast<const uint2*>(x + (size_t)tok * K + k0));
                    float2 p0 = rk_bf2(u.x), p1 = rk_bf2(u.y);
                    xf[0] = p0.x; xf[1] = p0.y; xf[2] = p1.x; xf[3] = p1.y;
                } else {
                    uint4 u = __ldg(reinterpret_cast<const uint4*>(x + (size_t)tok * K + k0));
                    float2 p0 = rk_bf2(u.x), p1 = rk_bf2(u.y), p2 = rk_bf2(u.z), p3 = rk_bf2(u.w);
                    xf[0] = p0.x; xf[1] = p0.y; xf[2] = p1.x; xf[3] = p1.y;
                    if constexpr (EPV == 8) { xf[4] = p2.x; xf[5] = p2.y; xf[6] = p3.x; xf[7] = p3.y; }
                }
            } else {
#pragma unroll
                for (int e = 0; e < EPV; ++e) xf[e] = 0.f;
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const uint4 w = a[r * CPR + c];
                float s = acc[r * MT + tok];
                if constexpr (F32W) {
                    s = fmaf(__uint_as_float(w.x), xf[0], s);
                    s = fmaf(__uint_as_float(w.y), xf[1], s);
                    s = fmaf(__uint_as_float(w.z), xf[2], s);
                    s = fmaf(__uint_as_float(w.w), xf[3], s);
                } else {
                    float2 q0 = rk_bf2(w.x), q1 = rk_bf2(w.y), q2 = rk_bf2(w.z), q3 = rk_bf2(w.w);
                    s = fmaf(q0.x, xf[0], s); s = fmaf(q0.y, xf[1], s);
                    s = fmaf(q1.x, xf[2], s); s = fmaf(q1.y, xf[3], s);
                    s = fmaf(q2.x, xf[EPV == 8 ? 4 : 0], s); s = fmaf(q2.y, xf[EPV == 8 ? 5 : 0], s);
                    s = fmaf(q3.x, xf[EPV == 8 ? 6 : 0], s); s = fmaf(q3.y, xf[EPV == 8 ? 7 : 0], s);
                }
                acc[r * MT + tok] = s;
            }
        }
    }
    // Butterfly reduce-scatter over the warp: while more than one value is left, each lane keeps half
    // of them (by its bit o) and adds the partner's copy of that half; then plain xor reductions.
    int off = 0;
    bool writer = true;
    {
        int n = V;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            if (n >= 2) {
                const int h = n / 2;
                const bool up = (lane & o) != 0;
#pragma unroll
                for (int i = 0; i < V / 2; ++i) {
                    if (i < h) {
                        const float send = up ? acc[i] : acc[i + h];
                        const float keep = up ? acc[i + h] : acc[i];
                        acc[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
                    }
                }
                if (up) off += h;
                n = h;
            } else {
                acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], o);
                if (lane & o) writer = false;
            }
        }
    }
    constexpr int NF = V >= 32 ? V / 32 : 1;
    __shared__ float red[NWP][V];
    if (writer) {
#pragma unroll
        for (int i = 0; i < NF; ++i) red[warp][off + i] = acc[i];
    }
    __syncthreads();
    for (int e = t; e < V; e += T) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < NWP; ++w) s += red[w][e];
        const int r = e / MT, tok = e - r * MT;
        if (tok < m) {
            const size_t o = (size_t)tok * N + blockIdx.x * NR + r;
            if constexpr (F32W) reinterpret_cast<float*>(out)[o] = s;
            else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(s);
        }
    }
}

void rk(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t T, int64_t NR) {
    const int m = x.size(0), K = x.size(1), N = out.size(1);
    const bool f32 = W.scalar_type() == torch::kFloat32;
    const int R4 = K * (f32 ? 4 : 2) / 16;
    const int CPR = R4 / T;
    TORCH_CHECK(m == 1 && R4 % T == 0 && N % NR == 0 && W.size(0) == N, "rk: unsupported shape");
    auto s = at::cuda::getCurrentCUDAStream();
#define RKD(T_, NR_, CPR_, F_)                                                                          \
    if (T == T_ && NR == NR_ && CPR == CPR_ && f32 == F_) {                                             \
        rk_kernel<T_, NR_, CPR_, 1, F_><<<N / NR_, T_, 0, s>>>((const uint4*)W.data_ptr(),             \
            (const __nv_bfloat16*)x.data_ptr(), out.data_ptr(), m, K, N);                               \
        return;                                                                                         \
    }
    RKD(512, 2, 4, true) RKD(512, 4, 1, false)
#undef RKD
    TORCH_CHECK(false, "rk: unsupported config");
}
"""


RT_SRC = r"""
__device__ __forceinline__ void rt_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// m <= 16 BF16 GEMV without split-K: out [m][N] = x @ W^T on tensor cores, the tokens as the mma M side
// (one 16-token tile), 8 weight rows per block as N, over all of K. Warp w takes the 32-column k blocks
// [w P, +P); in each, lane (g, q) holds the 8 columns [8q, +8) of row g for both k16 steps (the mma's k
// order permuted the same way for x and W, so each is one 16 B load). Wp [N/8][NWP][P][32 lanes] uint4,
// all of a thread's loads issued at entry; the warps are summed in shared memory.
template <int NWP, int P>
__global__ void __launch_bounds__(NWP * 32, 1) rt_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,
                                                         __nv_bfloat16* __restrict__ out, int m, int K, int N) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int rg = blockIdx.x;
    const uint4* wp = Wp + ((size_t)rg * NWP + warp) * (P * 32) + lane;
    uint4 b[P];
#pragma unroll
    for (int p = 0; p < P; ++p) b[p] = rk_ldw(wp + p * 32);
    const int k0 = warp * P * 32 + q * 8;
    uint4 xa[P], xb[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        xa[p] = g < m ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)g * K + k0 + p * 32)) : make_uint4(0, 0, 0, 0);
        xb[p] = g + 8 < m ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)(g + 8) * K + k0 + p * 32))
                          : make_uint4(0, 0, 0, 0);
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int p = 0; p < P; ++p) {
        rt_mma(acc, xa[p].x, xb[p].x, xa[p].y, xb[p].y, b[p].x, b[p].y);
        rt_mma(acc, xa[p].z, xb[p].z, xa[p].w, xb[p].w, b[p].z, b[p].w);
    }
    __shared__ float red[NWP][16][8];
    red[warp][g][2 * q] = acc[0];
    red[warp][g][2 * q + 1] = acc[1];
    red[warp][g + 8][2 * q] = acc[2];
    red[warp][g + 8][2 * q + 1] = acc[3];
    __syncthreads();
    const int e = threadIdx.x;
    if (e < m * 8) {
        const int tok = e >> 3, col = e & 7;
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NWP; ++w) v += red[w][tok][col];
        out[(size_t)tok * N + rg * 8 + col] = __float2bfloat16_rn(v);
    }
}

// Wp from _pack_rt: [N/8][NWP][P][32][8] BF16.
void rt(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t NWP) {
    const int m = x.size(0), K = x.size(1), N = out.size(1);
    const int P = K / NWP / 32;
    TORCH_CHECK(m <= 16 && N % 8 == 0 && P * NWP * 32 == K && Wp.size(2) == P, "rt: unsupported shape");
    auto s = at::cuda::getCurrentCUDAStream();
#define RTD(NWP_, P_)                                                                                       \
    if (NWP == NWP_ && P == P_) {                                                                           \
        rt_kernel<NWP_, P_><<<N / 8, NWP_ * 32, 0, s>>>(reinterpret_cast<const uint4*>(Wp.data_ptr()),      \
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, K, N); \
        return;                                                                                             \
    }
    RTD(32, 4)
#undef RTD
    TORCH_CHECK(false, "rt: unsupported config");
}
"""


RR_SRC = r"""
// Router split-K for 8 < m <= 256: out [m][256] FP32 = x @ (hi + lo)^T. Block (t, gb, s): outputs
// [gb * 64 * NWG, +64 * NWG) (consumer warpgroup w: 64 of them), tokens [t * MB, +MB), k tiles
// [s * KT / S, (s + 1) * KT / S) of 64. Each stage holds, per consumer, the pre-packed 64 x 64 hi and lo
// tiles (one contiguous 16 KB bulk copy) and one x tile (TMA); the hi and lo wgmmas accumulate into the
// same registers, so a consumer warpgroup covers 64 outputs.
// The S split blocks reduce with red.global.add.v4.f32 into out, which they zero themselves first: warps
// 1-3 of the producer warpgroup zero a 1/S slice of the block's output tile, then arrive on a counter of
// the (t, gb) tile; the consumers' reduction waits until all S blocks of this launch arrived (the counter
// only grows, by S per launch; the grid fits on the SMs at once, so every block is resident).
template <int MB, int NWG, int ST, int KP>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) rr_kernel(const __grid_constant__ CUtensorMap tx,
                                                               const __nv_bfloat16* __restrict__ wp,
                                                               float* __restrict__ out, unsigned* __restrict__ cnt,
                                                               int m, int KT, int S, int GB) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int WB = 64 * 128;
    constexpr int XB = MB * 128;
    constexpr int SB = KP * (2 * NWG * WB + XB);
    constexpr int NO = 256;
    const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t base = (raw + 1023) & ~1023u;
    const uint32_t bars = base + ST * SB;  // full[ST], empty[ST]
    // Token tiles fastest: the T blocks that stream the same W slice are launched next to each other.
    const int T = gridDim.x / (S * GB);
    const int t = blockIdx.x % T, s = (blockIdx.x / T) % S, gb = blockIdx.x / T / S;
    const int tg = t * GB + gb;
    const int kt0 = s * KT / S, nk = ((s + 1) * KT / S - kt0) / KP;
    const int c0 = gb * 64 * NWG, tok0 = t * MB;
    // Thread 0 issues the first ST stages right after the barrier init, before the block-wide sync.
    uint64_t pol;
    auto issue = [&](int i) {
        const int st = i % ST;
        const uint32_t fb = bars + 8 * st;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(SB) : "memory");
#pragma unroll
        for (int w = 0; w < NWG; ++w) {
            const __nv_bfloat16* src = wp + ((size_t)(gb * NWG + w) * KT + kt0 + i * KP) * 8192;
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                         " [%0], [%1], %2, [%3], %4;"
                         :: "r"(base + st * SB + 2 * w * KP * WB), "l"(src), "r"(KP * 2 * WB), "r"(fb), "l"(pol)
                         : "memory");
        }
#pragma unroll
        for (int p = 0; p < KP; ++p)
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                         " [%0], [%1, {%2, %3}], [%4];"
                         :: "r"(base + st * SB + 2 * NWG * KP * WB + p * XB), "l"(&tx), "r"((kt0 + i * KP + p) * 64),
                            "r"(tok0), "r"(fb)
                         : "memory");
    };
    const int ne = min(ST, nk);
    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * i), "r"(1) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (ST + i)), "r"(4 * NWG) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        for (int i = 0; i < ne; ++i) issue(i);
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        if (threadIdx.x == 0) {
            for (int i = ne; i < nk; ++i) {
                mb_wait(bars + 8 * (ST + i % ST), ((i / ST) & 1) ^ 1);
                issue(i);
            }
        } else if (threadIdx.x >= 32) {
            // Zero this block's slice of the output tile, then arrive on the tile's counter. The counter only
            // grows, by S per launch, so a read of it before our own arrival gives this launch's target.
            unsigned* c = cnt + S * 64 + tg;
            unsigned v0 = 0;
            if (threadIdx.x == 32) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v0) : "l"(c) : "memory");
            const int rows = min(MB, m - tok0);
            const int e4 = rows * 16 * NWG;
            const int a = s * e4 / S, b = (s + 1) * e4 / S;
            for (int i = a + (int)threadIdx.x - 32; i < b; i += 96) {
                const int r = i / (16 * NWG), c4 = i - r * (16 * NWG);
                *reinterpret_cast<float4*>(out + (size_t)(tok0 + r) * NO + c0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            asm volatile("bar.sync 5, 96;" ::: "memory");
            if (threadIdx.x == 32) {
                // A release add (no return) instead of fence + atomicAdd: one memory round trip less before the
                // spin, which at S = 16 still ends after the mainloop.
                asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(c) : "memory");
                const unsigned target = (v0 / S + 1) * S;
                while (true) {
                    unsigned v;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
                    if ((int)(v - target) >= 0) break;
                }
            }
            if (threadIdx.x < 64) {
                __syncwarp();
                asm volatile("bar.arrive 6, %0;" :: "r"(32 + 128 * NWG) : "memory");
            }
        }
        return;
    }
    const int wg = (threadIdx.x >> 7) - 1;
    const int tid = threadIdx.x & 127;
    float acc[MB / 2];
#pragma unroll
    for (int i = 0; i < MB / 2; ++i) acc[i] = 0.f;
    {
        const int lane = threadIdx.x & 31;
        for (int i = 0; i < nk; ++i) {
            const int st = i % ST;
            mb_wait(bars + 8 * st, (i / ST) & 1);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int p = 0; p < KP; ++p) {
                const uint32_t ah = base + st * SB + 2 * (wg * KP + p) * WB, al = ah + WB;
                const uint32_t b = base + st * SB + 2 * NWG * KP * WB + p * XB;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    wgmma_t<MB>(acc, sdesc(ah + kk * 32), sdesc(b + kk * 32));
                    wgmma_t<MB>(acc, sdesc(al + kk * 32), sdesc(b + kk * 32));
                }
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            if (i > 0 && lane == 0)
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (ST + (i - 1) % ST)) : "memory");
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    // acc[4j + e]: output 16 * warp + g (+8 for e >= 2), token 8j + 2q (+1 for odd e) -> P[token][64]
    // (row stride 68 floats), then 16 B reductions of whole 4-output chunks.
    constexpr int PS = 68;
    constexpr int J = MB / 8;
    const int w = tid >> 5, g = (tid & 31) >> 2, q = tid & 3;
    asm volatile("bar.sync 7, %0;" :: "r"(128 * NWG) : "memory");  // every consumer is done with the ring
    float* P = reinterpret_cast<float*>(smem_raw + (base - raw)) + wg * MB * PS;
    const int c = 16 * w + g;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        P[(8 * j + 2 * q) * PS + c] = acc[4 * j];
        P[(8 * j + 2 * q + 1) * PS + c] = acc[4 * j + 1];
        P[(8 * j + 2 * q) * PS + c + 8] = acc[4 * j + 2];
        P[(8 * j + 2 * q + 1) * PS + c + 8] = acc[4 * j + 3];
    }
    asm volatile("bar.sync 6, %0;" :: "r"(32 + 128 * NWG) : "memory");  // P written, output zeroed
    const int rows = min(MB, m - tok0);
#pragma unroll 4
    for (int idx = tid; idx < rows * 16; idx += 128) {
        const int r = idx >> 4, c4 = idx & 15;
        const float4 v = *reinterpret_cast<const float4*>(P + r * PS + 4 * c4);
        float* dst = out + (size_t)(tok0 + r) * NO + c0 + wg * 64 + 4 * c4;
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
}

template <int MB, int NWG, int KP>
static void rr_t(const torch::Tensor& Wp, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& cnt, int S) {
    constexpr int SB = KP * (2 * NWG * 64 * 128 + MB * 128);
    constexpr int STX = (227 * 1024 - 2048) / SB;
    constexpr int ST = STX > 8 ? 8 : STX;
    static_assert(MB * 68 * 4 * NWG <= ST * SB, "rr: staging does not fit");
    static_assert(ST >= 2, "rr: the ring needs two stages");
    const int m = x.size(0), K = x.size(1);
    const int GB = 4 / NWG, T = (m + MB - 1) / MB;
    const CUtensorMap tx = make_map(x.data_ptr(), K, m, 64, MB);
    auto kern = rr_kernel<MB, NWG, ST, KP>;
    const size_t smem = (size_t)ST * SB + 16 * ST + 1024;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    kern<<<T * GB * S, 128 * (NWG + 1), smem, at::cuda::getCurrentCUDAStream()>>>(
        tx, reinterpret_cast<const __nv_bfloat16*>(Wp.data_ptr()), out.data_ptr<float>(),
        reinterpret_cast<unsigned*>(cnt.data_ptr()), m, K / 64, S, GB);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "rr launch");
}

// Router, 8 < m <= 256: Wp [4][K / 64][hi, lo][64 x 64] pre-packed swizzled tiles, out FP32 [m][256],
// cnt a zeroed int32 buffer of at least 64 * (S + 1) counters kept across calls.
void rr(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t S, int64_t mb, int64_t kp) {
    const int m = x.size(0);
    const int nwg = 1;
    int nsm = 0;
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, x.device().index());
    const int T = (m + mb - 1) / mb;
    TORCH_CHECK(out.size(1) == 256 && x.size(1) % 64 == 0 && (S & (S - 1)) == 0 && (x.size(1) / 64 / S) % kp == 0 && T * (4 / nwg) <= 64 &&
                T * (4 / nwg) * S <= nsm && cnt.numel() >= 64 * (S + 1), "rr: unsupported shape");
#define RRD(MB_, KP_) if (mb == MB_ && kp == KP_) return rr_t<MB_, 1, KP_>(Wp, x, out, cnt, (int)S);
    RRD(16, 1) RRD(32, 1) RRD(64, 1) RRD(128, 1) RRD(64, 2) RRD(32, 2)
#undef RRD
    TORCH_CHECK(false, "rr: unsupported config");
}
"""
RR_CPP = "void rr(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t S, int64_t mb, int64_t kp);\n"

WG_CPP = ("void wg(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t bps);\n"
          "void wgp(torch::Tensor W, torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t bps);\n"
          "void wgr(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t bps);\n")

RK_CPP = ("void rk(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t T, int64_t NR);\n"
          "void rt(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t NWP);\n")


LT_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>

// cuBLASLt GEMM with a pinned algorithm: out [m][n] BF16 = x [m][k] @ W^T, FP32 accumulation. ta = 1: W is
// [n][k]; ta = 0: W is its transposed copy [k][n]. tile, cust and cl (cuBLASLt tile id, custom option and cluster
// shape id) pin the algorithm; tile 0 takes the heuristic's first one. Returns false without running when
// cublasLtMatmulAlgoCheck rejects the pinned algorithm for this shape (the caller then takes its other path).
// Plans are built once per shape and configuration (host-only calls, so a graph capture is fine).
struct LtPlan {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulAlgo_t algo;
    bool ok;
};
static cublasLtHandle_t g_lt = nullptr;
static std::map<std::tuple<int, int, int, int, int, int, int>, LtPlan> g_lt_plans;

bool ltmm(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, int64_t ta, int64_t tile, int64_t cust,
          int64_t cl) {
    const int m = x.size(0), k = x.size(1), n = out.size(1);
    TORCH_CHECK(x.is_contiguous() && W.is_contiguous() && out.is_contiguous(), "ltmm: contiguous tensors only");
    const size_t wsz = ws.numel();
    auto key = std::make_tuple(m, n, k, (int)ta, (int)tile, (int)cust, (int)cl);
    auto it = g_lt_plans.find(key);
    if (it == g_lt_plans.end()) {
        if (!g_lt) TORCH_CHECK(cublasLtCreate(&g_lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
        LtPlan p;
        p.ok = !tile;
        cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opa = ta ? CUBLAS_OP_T : CUBLAS_OP_N, opb = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa));
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb));
        if (ta) cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, k, n, k);
        else cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, n, k, n);
        cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k);
        cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, n, m, n);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz));
        cublasLtMatmulHeuristicResult_t res;
        int got = 0;
        cublasLtMatmulAlgoGetHeuristic(g_lt, p.op, p.a, p.b, p.c, p.c, pref, 1, &res, &got);
        cublasLtMatmulPreferenceDestroy(pref);
        TORCH_CHECK(got > 0, "ltmm: no cuBLASLt algorithm");
        p.algo = res.algo;
        if (tile) {
            // A fixed algorithm (the sm90 kernel family, id 66) with every configuration field pinned, so it does
            // not change with m (an automatic cluster shape picks very differently from one m to the next).
            cublasLtMatmulAlgo_t al;
            cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                   CUDA_R_16BF, 66, &al);
            const uint32_t t = tile, c = cust, s = 1, st = 35, z = 0;  // stages 35: 64xAUTO
            const uint16_t cs = cl, in = 0;
            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t));
            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st));
            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &s, sizeof(s));
            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &z, sizeof(z));
            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &z, sizeof(z));
            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c, sizeof(c));
            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &in, sizeof(in));
            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cs, sizeof(cs));
            cublasLtMatmulHeuristicResult_t chk;
            if (cublasLtMatmulAlgoCheck(g_lt, p.op, p.a, p.b, p.c, p.c, &al, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.workspaceSize <= wsz) {
                p.algo = al;
                p.ok = true;
            }
        }
        it = g_lt_plans.emplace(key, p).first;
    }
    const LtPlan& p = it->second;
    if (!p.ok) return false;
    const float alpha = 1.f, beta = 0.f;
    const cublasStatus_t st = cublasLtMatmul(g_lt, p.op, &alpha, W.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(),
                                             p.c, out.data_ptr(), p.c, &p.algo, ws.data_ptr(), wsz,
                                             at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "ltmm: cublasLtMatmul failed: ", (int)st);
    return true;
}
"""

_ext = None


KQ_SRC = r"""
#include <cuda_bf16.h>
__device__ __forceinline__ uint4 kq_ld(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t kq_prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ float kq_dot8(uint32_t l0, uint32_t l1, uint32_t nb, const float* xf, float s) {
    const uint32_t ha = (nb & 0x87878787u) | 0x38383838u;
    const uint32_t hb = (__funnelshift_r(nb, nb, 4) & 0x87878787u) | 0x38383838u;
    const uint32_t p0 = kq_prmt(l0, ha, 0x5140), p1 = kq_prmt(l0, ha, 0x7362);
    const uint32_t p2 = kq_prmt(l1, hb, 0x5140), p3 = kq_prmt(l1, hb, 0x7362);
    s = fmaf(__uint_as_float(p0 << 16), xf[0], s); s = fmaf(__uint_as_float(p0 & 0xFFFF0000u), xf[1], s);
    s = fmaf(__uint_as_float(p1 << 16), xf[2], s); s = fmaf(__uint_as_float(p1 & 0xFFFF0000u), xf[3], s);
    s = fmaf(__uint_as_float(p2 << 16), xf[4], s); s = fmaf(__uint_as_float(p2 & 0xFFFF0000u), xf[5], s);
    s = fmaf(__uint_as_float(p3 << 16), xf[6], s); s = fmaf(__uint_as_float(p3 & 0xFFFF0000u), xf[7], s);
    return s;
}

// Block b owns rows [b NR, +NR) over all of K (UPR units of 32 per row). Thread t takes units t + T j
// (j < J = NR UPR / T). Ent [blocks][CAP] int2 (col | rowloc << 16, FP32 delta), col < 0 empty.
template <int T, int NR, int UPR, int CAP>
__global__ void __launch_bounds__(T) kq_kernel(const uint4* __restrict__ W, const int2* __restrict__ ent,
                                               const float* __restrict__ scale, const __nv_bfloat16* __restrict__ x,
                                               __nv_bfloat16* __restrict__ out) {
    constexpr int J = NR * UPR / T, XU = UPR >= T ? UPR / T : 1, NACC = UPR >= T ? NR : J, NWP = T / 32;
    static_assert(J >= 1 && (UPR % T == 0 || T % UPR == 0) && UPR % 32 == 0, "kq shape");
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint4* wb = W + (size_t)blockIdx.x * J * 3 * T + t;
    uint4 a[J][3];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int p = 0; p < 3; ++p) a[j][p] = kq_ld(wb + (j * 3 + p) * T);
    const int ku0 = UPR >= T ? t : t % UPR;
    uint4 xr[XU][4];
#pragma unroll
    for (int u = 0; u < XU; ++u)
#pragma unroll
        for (int q = 0; q < 4; ++q) xr[u][q] = __ldg(reinterpret_cast<const uint4*>(x + (ku0 + u * T) * 32) + q);
    int2 e = make_int2(-1, 0);
    if (t < CAP) e = __ldg(ent + (size_t)blockIdx.x * CAP + t);
    // Everything the epilogue reads is fetched here, while the weights stream: a load after the barrier
    // would put a cold DRAM round trip after the last weight byte.
    const float scl = t < NR ? __ldg(scale + (size_t)blockIdx.x * NR + t) : 0.f;
    const float xc = e.x >= 0 ? __bfloat162float(x[e.x & 0xFFFF]) : 0.f;
    __shared__ float corr[NR];
    __shared__ float red[NWP][NACC];
    if (t < NR) corr[t] = 0.f;
    float acc[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
#pragma unroll
    for (int u = 0; u < XU; ++u) {
        float xf[32];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t w4[4] = {xr[u][q].x, xr[u][q].y, xr[u][q].z, xr[u][q].w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                xf[q * 8 + h * 2] = __uint_as_float(w4[h] << 16);
                xf[q * 8 + h * 2 + 1] = __uint_as_float(w4[h] & 0xFFFF0000u);
            }
        }
#pragma unroll
        for (int jj = 0; jj < J / XU; ++jj) {
            const int j = UPR >= T ? jj * XU + u : jj;  // unit j: k unit ku0 + u T when UPR >= T
            const int ai = UPR >= T ? jj : jj;
            const uint4 l0 = a[j][0], l1 = a[j][1], nb = a[j][2];
            float s = acc[ai];
            s = kq_dot8(l0.x, l0.y, nb.x, xf + 0, s);
            s = kq_dot8(l0.z, l0.w, nb.y, xf + 8, s);
            s = kq_dot8(l1.x, l1.y, nb.z, xf + 16, s);
            s = kq_dot8(l1.z, l1.w, nb.w, xf + 24, s);
            acc[ai] = s;
        }
    }
#pragma unroll
    for (int i = 0; i < NACC; ++i)
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], o);
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < NACC; ++i) red[warp][i] = acc[i];
    }
    __syncthreads();
    if (e.x >= 0) {
        const int rl = e.x >> 16;
        atomicAdd(&corr[rl], __int_as_float(e.y) * xc);
    }
    __syncthreads();
    if (t < NR) {
        float s = 0.f;
        if constexpr (UPR >= T) {
#pragma unroll
            for (int w = 0; w < NWP; ++w) s += red[w][t];
        } else {
            constexpr int G = T / UPR, WPG = UPR / 32;
            const int g = t % G, ai = t / G;
#pragma unroll
            for (int w = 0; w < WPG; ++w) s += red[g * WPG + w][ai];
        }
        const int row = blockIdx.x * NR + t;
        out[row] = __float2bfloat16_rn(s * scl + corr[t]);
    }
}

void kq(torch::Tensor W, torch::Tensor ent, torch::Tensor scale, torch::Tensor x, torch::Tensor out, int64_t T, int64_t NR) {
    const int K = x.size(1), N = out.size(1), UPR = K / 32;
    auto s = at::cuda::getCurrentCUDAStream();
#define KQD(T_, NR_, UPR_)                                                                              \
    if (T == T_ && NR == NR_ && UPR == UPR_) {                                                          \
        kq_kernel<T_, NR_, UPR_, 32><<<N / NR_, T_, 0, s>>>((const uint4*)W.data_ptr(),                 \
            (const int2*)ent.data_ptr(), scale.data_ptr<float>(), (const __nv_bfloat16*)x.data_ptr(),   \
            (__nv_bfloat16*)out.data_ptr());                                                            \
        return;                                                                                         \
    }
    KQD(128, 2, 256) KQD(64, 2, 256) KQD(64, 8, 32)
#undef KQD
    TORCH_CHECK(false, "kq: unsupported config");
}
"""
CY_SRC = r"""
__device__ __forceinline__ uint32_t cy_prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
// pack_y's planes: wa / wb the (code & 1) << 7 | mantissa bytes of A-fragment elements 0-3 / 4-7, nb their
// sign | code >> 1 nibbles; 8 weights (times 2^(112 - window base)) in 1 shf + 2 lop3 + 4 prmt.
__device__ __forceinline__ uint4 cy_decode(uint32_t wa, uint32_t wb, uint32_t nb) {
    const uint32_t ha = (nb & 0x87878787u) | 0x38383838u;
    const uint32_t hb = (__funnelshift_r(nb, nb, 4) & 0x87878787u) | 0x38383838u;
    uint4 r;
    r.x = cy_prmt(wa, ha, 0x5140);
    r.y = cy_prmt(wa, ha, 0x7362);
    r.z = cy_prmt(wb, hb, 0x5140);
    r.w = cy_prmt(wb, hb, 0x7362);
    return r;
}
__device__ __forceinline__ uint4 cy_lds(uint32_t a) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
    return r;
}
__device__ __forceinline__ void cy_wait(uint32_t bar, uint32_t par) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra WAIT_%=;\n}" :: "r"(bar), "r"(par) : "memory");
}

// 12-bit compressed-weight GEMM for 1 < m <= 32 (pack_y). Block g owns TPW 16-row tiles over all of K, one block
// per SM. Stage s holds k16 steps [s KS, (s + 1) KS), KS = NW * 4 (stages rotated by 5 g so blocks spread
// over x): warp NW streams each stage's W (NW * TPW * 1536 B) by one cp.async.bulk into an ST-deep ring;
// consumer warp w takes the stage's 4 k16 steps [4 w, 4 w + 4), its x fragments copied by its own lanes
// (cp.async, XD stages ahead) into a private shared-memory ring, the W fragments decoded into the mma A side
// (tokens as N). Warp NW + 1 sums the few out-of-window weights' delta * x into a partial of its own while the
// stream runs. The NW + 1 partials are summed in shared memory, scaled per tile.
// Wc: [g][s][NW][TPW][3][32] x 16 B. Ent: [g][CAP] int2 (col | row << 16, FP32 delta; col < 0: none).
template <int MT, int TPW, int NW, int ST, int XD>
__global__ void __launch_bounds__((NW + 2) * 32, (NW <= 8 && TPW * MT <= 4) ? 2 : 1) cy_kernel(
    const uint4* __restrict__ Wc, const int2* __restrict__ Ent, const float* __restrict__ Scale,
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int m, int N, int K) {
    constexpr int CAP = 128;
    constexpr int KS = NW * 4;
    constexpr int SB = NW * TPW * 1536;
    constexpr int ROWS = TPW * 16, M8 = MT * 8, RP = ROWS + 4;
    constexpr int XSL = MT * 2 * 512;
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) unsigned long long bars[2 * ST];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x;
    const int nst = (K / 16) / KS;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t bb = static_cast<uint32_t>(__cvta_generic_to_shared(bars));
    float* cr = reinterpret_cast<float*>(smem + ST * SB);  // [M8][RP] the corrections' partial
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bb + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bb + 8 * (ST + i)), "r"(NW) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == NW) {  // producer
        const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(Wc) + (size_t)g * nst * SB;
        for (int s = 0; s < nst; ++s) {
            const int b = s % ST;
            if (s >= ST) cy_wait(bb + 8 * (ST + b), ((s / ST) - 1) & 1);
            if (lane == 0) {
                const uint32_t full = bb + 8 * b;
                const int se = (s + g * 5) % nst;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full), "r"(SB) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(sbase + b * SB), "l"(wsrc + (size_t)se * SB), "r"(SB), "r"(full) : "memory");
            }
        }
        __syncwarp();
        asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
        return;
    }
    if (warp == NW + 1) {  // corrections: cr[tok][row] += delta * x[tok][col], lane = token
        for (int i = lane; i < M8 * RP; i += 32) cr[i] = 0.f;
        int2 en[CAP / 32];
#pragma unroll
        for (int i = 0; i < CAP / 32; ++i) en[i] = Ent[(size_t)g * CAP + lane + 32 * i];
        int2* ents = reinterpret_cast<int2*>(cr + M8 * RP);
#pragma unroll
        for (int i = 0; i < CAP / 32; ++i) ents[lane + 32 * i] = en[i];
        __syncwarp();
        const __nv_bfloat16* xr = x + (size_t)(lane < m ? lane : m - 1) * K;
        for (int e0 = 0; e0 < CAP; e0 += 8) {
            if (ents[e0].x < 0) break;
            float v[8];
            int2 ee[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ee[j] = ents[e0 + j];
                v[j] = __bfloat162float(xr[ee[j].x >= 0 ? (ee[j].x & 0xFFFF) : 0]);
            }
            if (lane < m)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (ee[j].x >= 0) cr[lane * RP + (ee[j].x >> 16)] += __int_as_float(ee[j].y) * v[j];
        }
        __syncwarp();
        asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
        return;
    }
    const int n = lane >> 2, q = lane & 3;
    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;
    const uint4* xp[MT];
    bool xok[MT];
#pragma unroll
    for (int j = 0; j < MT; ++j) {
        xok[j] = j * 8 + n < m;
        xp[j] = reinterpret_cast<const uint4*>(x + (size_t)(xok[j] ? j * 8 + n : 0) * K + warp * 64 + 8 * q);
    }
    const uint32_t xr = sbase + ST * SB + M8 * RP * 4 + CAP * 8 + warp * XD * XSL + lane * 16;
    auto ldx = [&](int d, int s) {
        if (s < nst) {
            const int se = (s + g * 5) % nst;
#pragma unroll
            for (int j = 0; j < MT; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    if (xok[j])
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                     :: "r"(xr + d * XSL + (j * 2 + h) * 512), "l"(xp[j] + (size_t)se * KS * 2 + h * 4)
                                     : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int d = 0; d < XD; ++d) ldx(d, d);
    for (int s0 = 0; s0 < nst; s0 += XD) {
#pragma unroll
        for (int d = 0; d < XD; ++d) {
            const int s = s0 + d;
            if (s >= nst) break;
            asm volatile("cp.async.wait_group %0;" :: "n"(XD - 1) : "memory");
            uint4 xv[MT][2];
#pragma unroll
            for (int j = 0; j < MT; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) xv[j][h] = xok[j] ? cy_lds(xr + d * XSL + (j * 2 + h) * 512) : make_uint4(0, 0, 0, 0);
            ldx(d, s + XD);
            const int b = s % ST;
            cy_wait(bb + 8 * b, (s / ST) & 1);
            const uint32_t ws = sbase + b * SB + warp * (TPW * 1536) + lane * 16;
            uint4 a[TPW][3];
#pragma unroll
            for (int t = 0; t < TPW; ++t)
#pragma unroll
                for (int sl = 0; sl < 3; ++sl) a[t][sl] = cy_lds(ws + t * 1536 + sl * 512);
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bb + 8 * (ST + b)) : "memory");
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int t = 0; t < TPW; ++t) {
                    const uint4& s01 = a[t][i >> 1];
                    const uint32_t nb = i == 0 ? a[t][2].x : i == 1 ? a[t][2].y : i == 2 ? a[t][2].z : a[t][2].w;
                    const uint4 f = cy_decode((i & 1) ? s01.z : s01.x, (i & 1) ? s01.w : s01.y, nb);
#pragma unroll
                    for (int j = 0; j < MT; ++j) {
                        const uint4& v = xv[j][i >> 1];
                        cs_mma(acc[t][j], f, (i & 1) ? v.z : v.x, (i & 1) ? v.w : v.y);
                    }
                }
            }
        }
    }
    float* red = reinterpret_cast<float*>(smem);  // [NW][M8][RP] in the drained ring
    asm volatile("bar.sync 1, %0;" :: "r"(NW * 32) : "memory");
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
        const float sc = Scale[g * TPW + t];
        float* rw = red + warp * M8 * RP + t * 16;
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            const int tok = j * 8 + 2 * q;
            rw[tok * RP + n] = acc[t][j][0] * sc;
            rw[(tok + 1) * RP + n] = acc[t][j][1] * sc;
            rw[tok * RP + n + 8] = acc[t][j][2] * sc;
            rw[(tok + 1) * RP + n + 8] = acc[t][j][3] * sc;
        }
    }
    asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
    constexpr int R4 = ROWS / 4;  // 4 rows a thread: 128-bit loads, one 8 B store
    for (int e = threadIdx.x; e < m * R4; e += NW * 32) {
        const int tok = e / R4, rl = (e - tok * R4) * 4;
        float4 v = *reinterpret_cast<const float4*>(cr + tok * RP + rl);
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float4 r = *reinterpret_cast<const float4*>(red + (w * M8 + tok) * RP + rl);
            v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
        }
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(out + (size_t)tok * N + g * ROWS + rl) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
}

template <int MT, int TPW, int NW, int ST, int XD>
static void cy_t(const torch::Tensor& Wc, const torch::Tensor& Ent, const torch::Tensor& Scale, const torch::Tensor& x,
                 torch::Tensor& out, int m, int N, int K) {
    const size_t smem = (size_t)ST * NW * TPW * 1536 + (size_t)MT * 8 * (TPW * 16 + 4) * 4 + 128 * 8 +
                        (size_t)NW * XD * MT * 2 * 512;
    auto kern = cy_kernel<MT, TPW, NW, ST, XD>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    kern<<<N / (TPW * 16), (NW + 2) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(Wc.data_ptr()), reinterpret_cast<const int2*>(Ent.data_ptr()),
        Scale.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, K);
}

void cy(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t TPW,
        int64_t NW, int64_t ST, int64_t XD) {
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    const int mt = (m + 7) / 8;
    TORCH_CHECK(m <= 32 && (K / 16) % (NW * 4) == 0 && N % (TPW * 16) == 0, "cy: unsupported shape");
#define CYD(MT_, TPW_, NW_, ST_, XD_) \
    if (mt == MT_ && TPW == TPW_ && NW == NW_ && ST == ST_ && XD == XD_) return cy_t<MT_, TPW_, NW_, ST_, XD_>(Wc, Ent, Scale, x, out, m, N, K);
    CYD(1, 2, 16, 3, 4) CYD(2, 2, 16, 3, 2) CYD(2, 2, 8, 3, 2) CYD(2, 2, 8, 4, 2) CYD(2, 2, 8, 4, 4) CYD(1, 2, 8, 3, 4) CYD(1, 2, 8, 4, 4)
#undef CYD
    TORCH_CHECK(false, "cy: unsupported config");
}
"""
CY_CPP = 'void cy(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t TPW, int64_t NW, int64_t ST, int64_t XD);\n'

FK_SRC = r"""
// FK2: cy_kernel's 12-bit ring (pack_y) with x in lockstep. Block g owns TPW 16-row tiles over all of K, one block
// per SM, and every block streams its stages in the same k order, so each x chunk is read by all blocks at once.
// The producer warp lands stage s as one cp.async.bulk of W (NW * TPW * 1536 B) plus one bulk copy per token row of
// x[:, s KS 16 : (s + 1) KS 16] (KS = NW * 4 k16 steps) into the same ring slot, rows XS B apart (bank-conflict
// free fragment loads). Consumer warp w takes the stage's k16 steps [4 w, 4 w + 4): loads its W and x fragments,
// releases the slot, decodes and runs mma.m16n8k16 with the tokens as N. Warp NW + 1 sums the corrections.
// XP (m < M8): the x box holds exactly m token rows, one copy per 64-k chunk, so no out-of-bounds rows are zero
// filled; the chunk's rows m..M8-1 keep stale bytes, which only reach mma N columns of tokens that are never stored.
template <int MT, int TPW, int NW, int ST, int MINB, bool XP>
__global__ void __launch_bounds__((NW + 2) * 32, MINB) fk_kernel(const __grid_constant__ CUtensorMap tx,
    const uint4* __restrict__ Wc, const int2* __restrict__ Ent, const float* __restrict__ Scale,
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int m, int N, int K, int rot) {
    constexpr int CAP = 128;
    constexpr int KS = NW * 4;
    constexpr int SB = NW * TPW * 1536;
    constexpr int XBOX = MT * 1024;  // one warp's [M8 tokens][64 k] SW128 box
    constexpr int ROWS = TPW * 16, M8 = MT * 8, RP = ROWS + 4;
    constexpr int STB = SB + NW * XBOX;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* smem = smem_raw + ((1024 - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & 1023)) & 1023);
    __shared__ __align__(8) unsigned long long bars[2 * ST];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x;
    const int nst = (K / 16) / KS;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t bb = static_cast<uint32_t>(__cvta_generic_to_shared(bars));
    float* cr = reinterpret_cast<float*>(smem + ST * STB);  // [M8][RP] the corrections' partial
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bb + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bb + 8 * (ST + i)), "r"(NW + 1) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == NW) {  // producer; W interleaved [s][g], so stage s of all blocks is one contiguous range
        const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(Wc) + (size_t)g * SB;
        const int G = gridDim.x;
        const uint32_t txb = XP ? SB + NW * m * 128 : STB;
        for (int s = 0; s < nst; ++s) {
            const int b = s % ST;
            if (s >= ST) cy_wait(bb + 8 * (ST + b), ((s / ST) - 1) & 1);
            const uint32_t full = bb + 8 * b;
            const int se = rot ? (s + rot * g) % nst : s;  // rot 0: every block in the same stage order
            if (lane == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full), "r"(txb) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(sbase + b * STB), "l"(wsrc + (size_t)se * G * SB), "r"(SB), "r"(full) : "memory");
                if constexpr (!XP) {
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1, {%2, %3, %4}], [%5];"
                                 :: "r"(sbase + b * STB + SB), "l"(&tx), "r"(0), "r"(0), "r"(se * NW), "r"(full) : "memory");
                } else if (m == 1) {  // one token row: its 128-B chunks land unswizzled, by plain bulk copies with no
                    // tensor map, so the first stage does not wait on a cold descriptor fetch before the x read
#pragma unroll
                    for (int c = 0; c < NW; ++c)
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];"
                                     :: "r"(sbase + b * STB + SB + c * XBOX), "l"(x + (size_t)(se * NW + c) * 64), "r"(full)
                                     : "memory");
                } else {
#pragma unroll
                    for (int c = 0; c < NW; ++c)
                        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                                     " [%0], [%1, {%2, %3, %4}], [%5];"
                                     :: "r"(sbase + b * STB + SB + c * XBOX), "l"(&tx), "r"(0), "r"(0), "r"(se * NW + c),
                                        "r"(full) : "memory");
                }
            }
        }
        __syncwarp();
        asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
        return;
    }
    if (warp == NW + 1) {  // corrections: cr[tok][row] += delta * x[tok][col], lane = token
        for (int i = lane; i < M8 * RP; i += 32) cr[i] = 0.f;
        int2 en[CAP / 32];
#pragma unroll
        for (int i = 0; i < CAP / 32; ++i) en[i] = Ent[(size_t)g * CAP + lane + 32 * i];
        int2* ents = reinterpret_cast<int2*>(cr + M8 * RP);
#pragma unroll
        for (int i = 0; i < CAP / 32; ++i) ents[lane + 32 * i] = en[i];
        __syncwarp();
        // x[tok][col] from the landed stage's x box, not global memory: scattered DRAM reads mid-stream cost ~0.4 us
        // at m32. Entries are in stage order; this warp is the empty barrier's (NW + 1)-th arrival.
        const int xt = lane < m ? lane : 0;  // the box holds M8 token rows
        const uint32_t xrow = sbase + SB + xt * 128;
        int ei = 0;
        int2 cur = ents[0];
        for (int s = 0; s < nst; ++s) {
            const int b = s % ST;
            const int k0 = s * KS * 16, kend = k0 + KS * 16;
            cy_wait(bb + 8 * b, (s / ST) & 1);
            while (cur.x >= 0 && (cur.x & 0xFFFF) < kend) {
                const int kl = (cur.x & 0xFFFF) - k0;
                const uint32_t ad = xrow + b * STB + (kl >> 6) * XBOX + ((((kl >> 3) & 7) ^ (xt & 7)) << 4) + ((kl & 7) << 1);
                unsigned short hv;
                asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hv) : "r"(ad));
                if (lane < m) cr[lane * RP + (cur.x >> 16)] += __int_as_float(cur.y) * __bfloat162float(__ushort_as_bfloat16(hv));
                cur = (++ei < CAP) ? ents[ei] : make_int2(-1, 0);
            }
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bb + 8 * (ST + b)) : "memory");
        }
        __syncwarp();
        asm volatile("bar.arrive 1, %0;" :: "r"((NW + 1) * 32) : "memory");  // done reading the ring: red may overwrite it
        asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
        return;
    }
    const int n = lane >> 2, q = lane & 3;
    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;
    float scv[TPW];  // row scales fetched before the mainloop, off the epilogue's critical path
#pragma unroll
    for (int t = 0; t < TPW; ++t) scv[t] = __ldg(Scale + g * TPW + t);
    const uint32_t woff = warp * (TPW * 1536) + lane * 16;
    // x stage: [NW chunks][M8 tokens][64 k] SW128, one 3D copy (tokens past m zero-filled).
    // ldmatrix.x4 row addresses: matrix lane / 8 = 16 B chunk (4 h + lane / 8) of token row (j 8 + lane % 8), swizzled
    const int lr = lane & 7, lc = lane >> 3;
    const uint32_t xoff = SB + warp * XBOX + lr * 128;
    for (int s = 0; s < nst; ++s) {
        const int b = s % ST;
        cy_wait(bb + 8 * b, (s / ST) & 1);
        const uint32_t st = sbase + b * STB;
        uint4 a[TPW][3];
#pragma unroll
        for (int t = 0; t < TPW; ++t)
#pragma unroll
            for (int sl = 0; sl < 3; ++sl) a[t][sl] = cy_lds(st + woff + t * 1536 + sl * 512);
        uint4 xv[MT][2];
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t ad = st + xoff + j * 1024 + (((4 * h + lc) ^ lr) << 4);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(xv[j][h].x), "=r"(xv[j][h].y), "=r"(xv[j][h].z), "=r"(xv[j][h].w) : "r"(ad));
            }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bb + 8 * (ST + b)) : "memory");
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int t = 0; t < TPW; ++t) {
                const uint4& s01 = a[t][i >> 1];
                const uint32_t nb = i == 0 ? a[t][2].x : i == 1 ? a[t][2].y : i == 2 ? a[t][2].z : a[t][2].w;
                const uint4 f = cy_decode((i & 1) ? s01.z : s01.x, (i & 1) ? s01.w : s01.y, nb);
#pragma unroll
                for (int j = 0; j < MT; ++j) {
                    const uint4& v = xv[j][i >> 1];
                    cs_mma(acc[t][j], f, (i & 1) ? v.z : v.x, (i & 1) ? v.w : v.y);
                }
            }
        }
    }
    float* red = reinterpret_cast<float*>(smem);  // [NW][M8][RP] in the drained ring
    asm volatile("bar.sync 1, %0;" :: "r"((NW + 1) * 32) : "memory");
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
        const float sc = scv[t];
        float* rw = red + warp * M8 * RP + t * 16;
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            const int tok = j * 8 + 2 * q;
            rw[tok * RP + n] = acc[t][j][0] * sc;
            rw[(tok + 1) * RP + n] = acc[t][j][1] * sc;
            rw[tok * RP + n + 8] = acc[t][j][2] * sc;
            rw[(tok + 1) * RP + n + 8] = acc[t][j][3] * sc;
        }
    }
    asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
    constexpr int R4 = ROWS / 4;  // 4 rows a thread: 128-bit loads, one 8 B store
    for (int e = threadIdx.x; e < m * R4; e += NW * 32) {
        const int tok = e / R4, rl = (e - tok * R4) * 4;
        float4 v = *reinterpret_cast<const float4*>(cr + tok * RP + rl);
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float4 r = *reinterpret_cast<const float4*>(red + (w * M8 + tok) * RP + rl);
            v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
        }
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(out + (size_t)tok * N + g * ROWS + rl) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
}

template <int MT, int TPW, int NW, int ST, int MINB>
static void fk_t(const torch::Tensor& Wc, const torch::Tensor& Ent, const torch::Tensor& Scale, const torch::Tensor& x,
                 torch::Tensor& out, int m, int N, int K, int rot) {
    constexpr int ROWS = TPW * 16, M8 = MT * 8;
    const size_t stb = (size_t)NW * TPW * 1536 + (size_t)NW * MT * 1024;
    const size_t red = (size_t)NW * M8 * (ROWS + 4) * 4;
    const size_t smem = std::max((size_t)ST * stb, red) + (size_t)M8 * (ROWS + 4) * 4 + 128 * 8 + 1024;
    const CUtensorMap tx = m < M8 ? make_map3(x.data_ptr(), K, m, m, 1) : make_map3(x.data_ptr(), K, m, M8, NW);
    auto kern = m < M8 ? fk_kernel<MT, TPW, NW, ST, MINB, true> : fk_kernel<MT, TPW, NW, ST, MINB, false>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(fk_kernel<MT, TPW, NW, ST, MINB, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        cudaFuncSetAttribute(fk_kernel<MT, TPW, NW, ST, MINB, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    kern<<<N / ROWS, (NW + 2) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        tx, reinterpret_cast<const uint4*>(Wc.data_ptr()), reinterpret_cast<const int2*>(Ent.data_ptr()),
        Scale.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, K, rot);
}

void fk(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t TPW,
        int64_t NW, int64_t ST, int64_t ROT, int64_t MINB) {
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    const int mt = (m + 7) / 8;
    TORCH_CHECK(m <= 32 && (K / 16) % (NW * 4) == 0 && N % (TPW * 16) == 0 && ROT == 0, "fk: unsupported shape");
#define FKD(TPW_, NW_, ST_, MB_) \
    if (TPW == TPW_ && NW == NW_ && ST == ST_ && MINB == MB_) { \
        if (mt == 1) return fk_t<1, TPW_, NW_, ST_, MB_>(Wc, Ent, Scale, x, out, m, N, K, ROT); \
        if (mt == 2) return fk_t<2, TPW_, NW_, ST_, MB_>(Wc, Ent, Scale, x, out, m, N, K, ROT); \
        if (mt == 3) return fk_t<3, TPW_, NW_, ST_, MB_>(Wc, Ent, Scale, x, out, m, N, K, ROT); \
        return fk_t<4, TPW_, NW_, ST_, MB_>(Wc, Ent, Scale, x, out, m, N, K, ROT); \
    }
    FKD(2, 8, 3, 1) FKD(4, 4, 3, 1) FKD(2, 16, 3, 1) FKD(2, 16, 2, 1)
    FKD(1, 8, 3, 2) FKD(1, 8, 2, 2) FKD(2, 8, 2, 2) FKD(2, 4, 3, 2) FKD(2, 4, 4, 2)
#undef FKD
    TORCH_CHECK(false, "fk: unsupported config");
}
"""
FR_SRC = r"""
// x as the mma A side (tokens as M, 16 per tile), weight rows as N in NG groups of 8 per block over all of K, no
// split-K: N / (8 NG) blocks, so qkv_gate (2304 rows) runs 96 blocks of 24 rows instead of fk's 72 of 32, and each
// SM takes fewer W bytes beside its full copy of x. pack_fr's 12-bit format: per-row exponent window, one unit
// [3][32 lanes][16 B] per (8-row group, 8 k16 steps); decode v of a lane gives the B fragments of steps 2v, 2v + 1.
// Stage s = NW warps x 8 k16 steps; warp NW streams each stage's W (one bulk copy, [s][g] interleaved) and x (one 3D
// tensor-map box: 2 NW chunks of [M16 tokens][64 k] SW128, tokens past m zero-filled) into an ST-deep ring; warp
// NW + 1 sums the out-of-window weights' delta * x and prefetches the row scales.
// Wp: [S][G][NW][NG][3][32][16]. Ent: [G][CAP] int2 (col | rowloc << 16, FP32 delta; col < 0: none). Scale [N].
// fr_kernel's consumer warps: the stage loop, then the warp's partial into red.
template <int MT, int NG, int NW, int ST>
__device__ __forceinline__ void fr_consume(const uint32_t sbase, const uint32_t bb, const int nst, const int warp,
                                           const int lane, float* red) {
    constexpr int SB = NW * NG * 1536;
    // MT 0: m <= 8, an 8-token box, A rows 8-15 zero (ldmatrix.x2)
    constexpr int TM = MT ? MT : 1, M16 = MT ? MT * 16 : 8, CB = M16 * 128, XB = 2 * NW * CB;
    constexpr int RP = NG * 8 + 4;
    constexpr int STB = SB + XB;
    constexpr bool WA = MT == 0 && NG >= 2;  // m <= 8: pairs of 8-row W groups as the mma A side
    const int gr = lane >> 2, q = lane & 3;
    float acc[TM][NG][4];
#pragma unroll
    for (int t = 0; t < TM; ++t)
#pragma unroll
        for (int j = 0; j < NG; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;
    const uint32_t woff = warp * (NG * 1536) + lane * 16;
    // ldmatrix.x4 A (16 tokens x 16 k): matrix lane / 8 = (token half (i & 1), 16 B chunk half (i >> 1)), row lane % 8
    const int lr = lane & 7, li = lane >> 3;
    const uint32_t xoff = SB + 2 * warp * CB + ((MT ? (li & 1) * 8 : 0) + lr) * 128;
    const int xch = MT ? li >> 1 : li & 1;
    for (int s = 0; s < nst; ++s) {
        const int b = s % ST;
        cy_wait(bb + 8 * b, (s / ST) & 1);
        const uint32_t st = sbase + b * STB;
        uint4 a[NG][3];
#pragma unroll
        for (int t = 0; t < NG; ++t)
#pragma unroll
            for (int sl = 0; sl < 3; ++sl) a[t][sl] = cy_lds(st + woff + t * 1536 + sl * 512);
        uint4 xv[8][TM];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                const uint32_t ad = st + xoff + (j >> 2) * CB + t * 2048 + (((2 * (j & 3) + xch) ^ lr) << 4);
                if constexpr (MT > 0) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(xv[j][t].x), "=r"(xv[j][t].y), "=r"(xv[j][t].z), "=r"(xv[j][t].w) : "r"(ad));
                } else {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(xv[j][t].x), "=r"(xv[j][t].z) : "r"(ad));
                    xv[j][t].y = 0u;
                    xv[j][t].w = 0u;
                }
            }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bb + 8 * (ST + b)) : "memory");
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            uint4 f[NG];
#pragma unroll
            for (int n = 0; n < NG; ++n) {
                const uint4& s01 = a[n][v >> 1];
                const uint32_t nb = v == 0 ? a[n][2].x : v == 1 ? a[n][2].y : v == 2 ? a[n][2].z : a[n][2].w;
                f[n] = cy_decode((v & 1) ? s01.z : s01.x, (v & 1) ? s01.w : s01.y, nb);
            }
            if constexpr (WA) {
                // weights as A: groups 2p, 2p + 1 are A rows 0-7 / 8-15, the (<= 8) tokens are N
#pragma unroll
                for (int p = 0; p < NG / 2; ++p) {
                    const uint4& f0 = f[2 * p];
                    const uint4& f1 = f[2 * p + 1];
                    cs_mma(acc[0][2 * p], make_uint4(f0.x, f1.x, f0.z, f1.z), xv[2 * v][0].x, xv[2 * v][0].z);
                    cs_mma(acc[0][2 * p], make_uint4(f0.y, f1.y, f0.w, f1.w), xv[2 * v + 1][0].x, xv[2 * v + 1][0].z);
                }
                if constexpr (NG & 1) {
                    cs_mma(acc[0][NG - 1], xv[2 * v][0], f[NG - 1].x, f[NG - 1].z);
                    cs_mma(acc[0][NG - 1], xv[2 * v + 1][0], f[NG - 1].y, f[NG - 1].w);
                }
            } else {
#pragma unroll
                for (int n = 0; n < NG; ++n)
#pragma unroll
                    for (int t = 0; t < TM; ++t) {
                        cs_mma(acc[t][n], xv[2 * v][t], f[n].x, f[n].z);
                        cs_mma(acc[t][n], xv[2 * v + 1][t], f[n].y, f[n].w);
                    }
            }
        }
    }
    asm volatile("bar.sync 1, %0;" :: "r"(NW * 32) : "memory");
    if constexpr (WA) {  // acc[0][2p]: (row gr of group 2p / 2p + 1) x (tokens 2q, 2q + 1)
        float* rw = red + (warp * M16 + 2 * q) * RP + gr;
#pragma unroll
        for (int p = 0; p < NG / 2; ++p) {
            rw[2 * p * 8] = acc[0][2 * p][0];
            rw[RP + 2 * p * 8] = acc[0][2 * p][1];
            rw[(2 * p + 1) * 8] = acc[0][2 * p][2];
            rw[RP + (2 * p + 1) * 8] = acc[0][2 * p][3];
        }
        if constexpr (NG & 1) {
            float* rl = red + (warp * M16 + gr) * RP + (NG - 1) * 8 + 2 * q;
            rl[0] = acc[0][NG - 1][0];
            rl[1] = acc[0][NG - 1][1];
        }
        return;
    }
#pragma unroll
    for (int t = 0; t < TM; ++t)
#pragma unroll
        for (int n = 0; n < NG; ++n) {
            float* rw = red + (warp * M16 + t * 16 + gr) * RP + n * 8 + 2 * q;
            rw[0] = acc[t][n][0];
            rw[1] = acc[t][n][1];
            if constexpr (MT > 0) {
                rw[8 * RP] = acc[t][n][2];
                rw[8 * RP + 1] = acc[t][n][3];
            }
        }
}

template <int MT, int NG, int NW, int ST, bool XP>
__global__ void __launch_bounds__((NW + 2) * 32, 1) fr_kernel(const __grid_constant__ CUtensorMap tx,
    const uint4* __restrict__ Wp, const int2* __restrict__ Ent, const float* __restrict__ Scale,
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int m, int N, int K) {
    constexpr int CAP = 128;
    constexpr int KS = NW * 8;
    constexpr int SB = NW * NG * 1536;
    constexpr int M16 = MT ? MT * 16 : 8, CB = M16 * 128, XB = 2 * NW * CB;
    constexpr int ROWS = NG * 8, RP = ROWS + 4;
    constexpr int STB = SB + XB;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* smem = smem_raw + ((1024 - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & 1023)) & 1023);
    __shared__ __align__(8) unsigned long long bars[2 * ST];
    __shared__ __align__(16) float scl[ROWS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x;
    const int gs = g * NG;  // first 8-row group
    const int nst = (K / 16) / KS;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t bb = static_cast<uint32_t>(__cvta_generic_to_shared(bars));
    float* cr = reinterpret_cast<float*>(smem + ST * STB);  // [M16][RP] the corrections' partial
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bb + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bb + 8 * (ST + i)), "r"(NW) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == NW) {
        const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(Wp) + (size_t)gs * NW * 1536;
        const size_t sstride = (size_t)(N / 8) * NW * 1536;
        // x box rows = min(m, M16) at MT > 0: no out-of-bounds rows (zero fill of 4-15 rows costs 0.7-3.5 us); rows m..M16-1 of a chunk keep stale
        // bytes, which only reach accumulator rows that are never stored. m < M16: one copy per 64-k chunk.
        const int mb = XP ? m : M16;  // XP (m < M16): exact rows, also in the 8-token box (MT 0), whose stale rows are
                                      // A rows (or, weights as A, N columns) of tokens that are never stored
        const uint32_t txb = SB + 2 * NW * mb * 128;
        for (int s = 0; s < nst; ++s) {
            const int b = s % ST;
            if (s >= ST) cy_wait(bb + 8 * (ST + b), ((s / ST) - 1) & 1);
            const uint32_t full = bb + 8 * b;
            if (lane == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full), "r"(txb) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(sbase + b * STB), "l"(wsrc + s * sstride), "r"(SB), "r"(full) : "memory");
                if constexpr (!XP) {
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1, {%2, %3, %4}], [%5];"
                                 :: "r"(sbase + b * STB + SB), "l"(&tx), "r"(0), "r"(0), "r"(s * 2 * NW), "r"(full) : "memory");
                } else {
#pragma unroll
                    for (int c = 0; c < 2 * NW; ++c)
                        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                                     " [%0], [%1, {%2, %3, %4}], [%5];"
                                     :: "r"(sbase + b * STB + SB + c * CB), "l"(&tx), "r"(0), "r"(0), "r"(s * 2 * NW + c),
                                        "r"(full) : "memory");
                }
            }
        }
        __syncwarp();
        asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
        return;
    }
    if (warp == NW + 1) {  // corrections: cr[tok][row] += delta * x[tok][col], lane = token
        if (lane < ROWS) scl[lane] = Scale[(size_t)gs * 8 + lane];
        for (int i = lane; i < M16 * RP; i += 32) cr[i] = 0.f;
        int2 en[CAP / 32];
#pragma unroll
        for (int i = 0; i < CAP / 32; ++i) en[i] = Ent[(size_t)g * CAP + lane + 32 * i];
        int2* ents = reinterpret_cast<int2*>(cr + M16 * RP);
#pragma unroll
        for (int i = 0; i < CAP / 32; ++i) ents[lane + 32 * i] = en[i];
        __syncwarp();
        const __nv_bfloat16* xr = x + (size_t)(lane < m ? lane : m - 1) * K;
        for (int e0 = 0; e0 < CAP; e0 += 8) {
            if (ents[e0].x < 0) break;
            float v[8];
            int2 ee[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ee[j] = ents[e0 + j];
                v[j] = __bfloat162float(xr[ee[j].x >= 0 ? (ee[j].x & 0xFFFF) : 0]);
            }
            if (lane < m)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (ee[j].x >= 0) cr[lane * RP + (ee[j].x >> 16)] += __int_as_float(ee[j].y) * v[j];
        }
        __syncwarp();
        asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
        return;
    }
    float* red = reinterpret_cast<float*>(smem);  // [NW][M16][RP] in the drained ring
    fr_consume<MT, NG, NW, ST>(sbase, bb, nst, warp, lane, red);
    asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
    constexpr int R4 = ROWS / 4;  // 4 rows a thread: 128-bit loads, one 8 B store
    for (int e = threadIdx.x; e < m * R4; e += NW * 32) {
        const int tok = e / R4, rl = (e - tok * R4) * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float4 r = *reinterpret_cast<const float4*>(red + (w * M16 + tok) * RP + rl);
            v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
        }
        const float4 sc = *reinterpret_cast<const float4*>(scl + rl), c = *reinterpret_cast<const float4*>(cr + tok * RP + rl);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x * sc.x + c.x, v.y * sc.y + c.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z * sc.z + c.z, v.w * sc.w + c.w);
        *reinterpret_cast<uint2*>(out + (size_t)tok * N + gs * 8 + rl) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
}

template <int MT, int NG, int NW, int ST>
static void fr_t(const torch::Tensor& Wp, const torch::Tensor& Ent, const torch::Tensor& Scale, const torch::Tensor& x,
                 torch::Tensor& out, int m, int N, int K) {
    constexpr int ROWS = NG * 8, M16 = MT ? MT * 16 : 8;
    const size_t stb = (size_t)NW * NG * 1536 + (size_t)2 * NW * M16 * 128;
    const size_t red = (size_t)NW * M16 * (ROWS + 4) * 4;
    const size_t smem = std::max((size_t)ST * stb, red) + (size_t)M16 * (ROWS + 4) * 4 + 128 * 8 + 1024;
    const CUtensorMap tx = m < M16 ? make_map3(x.data_ptr(), K, m, m, 1) : make_map3(x.data_ptr(), K, m, M16, 2 * NW);
    auto kern = m < M16 ? fr_kernel<MT, NG, NW, ST, true> : fr_kernel<MT, NG, NW, ST, false>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(fr_kernel<MT, NG, NW, ST, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        cudaFuncSetAttribute(fr_kernel<MT, NG, NW, ST, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    kern<<<N / ROWS, (NW + 2) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        tx, reinterpret_cast<const uint4*>(Wp.data_ptr()), reinterpret_cast<const int2*>(Ent.data_ptr()),
        Scale.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, K);
}

void fr(torch::Tensor Wp, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t NG,
        int64_t NW, int64_t ST) {
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    TORCH_CHECK(m <= 32 && (K / 16) % (NW * 8) == 0 && N % (NG * 8) == 0, "fr: unsupported shape");
#define FRD(NG_, NW_, ST_) \
    if (NG == NG_ && NW == NW_ && ST == ST_) { \
        if (m <= 8) return fr_t<0, NG_, NW_, ST_>(Wp, Ent, Scale, x, out, m, N, K); \
        if (m <= 16) return fr_t<1, NG_, NW_, ST_>(Wp, Ent, Scale, x, out, m, N, K); \
        return fr_t<2, NG_, NW_, ST_>(Wp, Ent, Scale, x, out, m, N, K); \
    }
    FRD(3, 4, 4) FRD(3, 4, 3) FRD(1, 8, 4)
#undef FRD
    TORCH_CHECK(false, "fr: unsupported config");
}
"""
FR_CPP = "void fr(torch::Tensor Wp, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t NG, int64_t NW, int64_t ST);\n"
FK_CPP = 'void fk(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t TPW, int64_t NW, int64_t ST, int64_t ROT, int64_t MINB);\n'




KQ_CPP = "void kq(torch::Tensor W, torch::Tensor ent, torch::Tensor scale, torch::Tensor x, torch::Tensor out, int64_t T, int64_t NR);\n"



def _load():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="muse_bf16_gemv_fr21",
            cpp_sources=CPP_SRC + WG_CPP + CS_CPP + RR_CPP + RK_CPP + KQ_CPP + CY_CPP + FK_CPP + FR_CPP + LT_SRC,
            cuda_sources=CUDA_SRC + WG_SRC + RR_SRC + CS_SRC + CX_SRC + RK_SRC + RT_SRC + KQ_SRC + CY_SRC + FK_SRC + FR_SRC,
            functions=["gemv", "stream", "lat", "rsum", "wg", "wgp", "wgr", "cstream", "cx", "numa_probe", "wgc", "rr", "rk", "rt", "ltmm", "kq", "cy", "fk", "fr"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_ldflags=["-lcublasLt"],
            verbose=False,
        )
    return _ext


_ozx = None


def _load_oz():
    global _ozx
    if _ozx is None:
        _ozx = load_inline(
            name="muse_bf16_oz1",
            cpp_sources=OZ_CPP,
            cuda_sources=CUDA_SRC + WG_SRC + OZ_SRC,
            functions=["oz"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
    return _ozx


LZ_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 lz_ldw(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint4 lz_ldx(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void lz_mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// Router split-K without a cluster: lat_kernel's (8,1,1,8) layout (block b = group * 8 + s owns 16 outputs
// and k range [s*1024, +1024); warp w its 128 k; hi and lo as two A tiles into one FP32 accumulator), plus
// block 0 on a spare SM that zeroes out and then publishes flags[LZ_ZF] = call + 1 (fence + release). Each
// mma block's 9th warp bumps the block's own call counter flags[b] and polls (acquire) for the zeroer's
// flag, so the zero stores' fence runs on an SM with no weight traffic, off the mma blocks' critical path.
// After the barrier the block adds its FP32 partial with red.global.add. Wp: [16][8][8 warps][8][2][32] uint4.
#define LZ_ZF 256
// RT 16-row tiles per block: warp w = tg * WKs + ks (WKs = 8 / RT) owns tile tg and k16 steps [s*KC + ks*8, +8),
// KC = WKs * 8, so S = 8 * RT k splits and 16 / RT row groups: 128 mma blocks for every RT.
__device__ __forceinline__ void lz_cpw(uint32_t d, const void* p) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
}
__device__ __forceinline__ void lz_cpx(uint32_t d, const void* p, int n) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(p), "r"(n) : "memory");
}
template <int N>
__device__ __forceinline__ void lz_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ uint4 lz_lds(uint32_t a) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
    return r;
}
// XT: the block's x slice [m][KC*16] comes into shared memory by one cp.async.bulk per token row (issued by
// the 9th warp, one mbarrier), instead of per-warp ld.global, so each x byte crosses L2->SM once per block.
template <int MT, int RT, int TPW, int XT>
__global__ void __launch_bounds__(288, 1) lz_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int* __restrict__ flags, int m) {
    constexpr int N = 256, K = 8192, NL = 16, KPW = 8 / TPW, M8 = MT * 8, WR = RT / TPW, WKs = 8 / WR, KC = WKs * KPW, S = 8 * RT;
    constexpr int RS = RT * WKs * M8 * 20 * 4, XB = KC * 32, XS = XB + 64;
    extern __shared__ __align__(128) unsigned char lsm[];
    float* red = reinterpret_cast<float*>(lsm);  // [tile][ks][tok][20]
    const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(lsm) + RS, xs = xbar + 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x == 0) {
        const int z = *reinterpret_cast<volatile int*>(flags + LZ_ZF);
        float4* o4 = reinterpret_cast<float4*>(out);
        for (int i = threadIdx.x; i < m * (N / 4); i += blockDim.x) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flags + LZ_ZF), "r"(z + 1) : "memory");
        }
        return;
    }
    const int b = blockIdx.x - 1;
    if (warp == 8) {
        if (XT == 1) {
            const int s = b % S;
            if (lane == 0) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(xbar));
                asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xbar), "r"(m * XB) : "memory");
            }
            __syncwarp();
            if (lane < m)
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(xs + lane * XS), "l"(x + (size_t)lane * K + s * KC * 16), "r"(XB), "r"(xbar) : "memory");
            asm volatile("bar.arrive 1, 288;" ::: "memory");
        }
        if (lane == 0) {
            volatile int* fb = flags + b;
            const int c = *fb + 1;
            *fb = c;
            int f;
            do {
                asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + LZ_ZF) : "memory");
            } while (f - c < 0);
        }
        __syncthreads();
        return;
    }
    if constexpr (XT >= 2) {
        // W (and x) through cp.async in NG commit groups per thread, each consumed as soon as it lands, so the
        // HMMAs on early groups overlap the later groups' stream. Each thread reads back only its own bytes.
        constexpr int NG = XT == 3 ? KPW : KPW / 2, AG = NL / NG, WSB = NL * 512 + (KPW / 2) * MT * 512;
        const uint4* wq = Wp + ((size_t)b * 8 + warp) * (NL * 32) + lane;
        const int group = b / S, s = b - group * S;
        const int tg = warp / WKs, ks = warp - tg * WKs;
        const int g = lane >> 2, q = lane & 3;
        const __nv_bfloat16* xq = x + (size_t)(s * KC + ks * KPW) * 16 + q * 8;
        const uint32_t ws = (uint32_t)__cvta_generic_to_shared(lsm) + RS + warp * WSB + lane * 16, wx = ws + NL * 512;
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
            if (XT == 2 || gi % 2 == 0) {
                const int p = XT == 2 ? gi : gi / 2;
#pragma unroll
                for (int j = 0; j < MT; ++j) {
                    const int tok = j * 8 + g;
                    lz_cpx(wx + (p * MT + j) * 512, tok < m ? xq + (size_t)tok * K + p * 32 : xq, tok < m ? 16 : 0);
                }
            }
#pragma unroll
            for (int j = 0; j < AG; ++j) lz_cpw(ws + (gi * AG + j) * 512, wq + (gi * AG + j) * 32);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        float acc[TPW][MT][4];
#pragma unroll
        for (int t = 0; t < TPW; ++t)
#pragma unroll
            for (int j = 0; j < MT; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;
        uint4 xr[MT];
#pragma unroll
        for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int gi = XT == 2 ? p : 2 * p + e;
                if (XT == 3 || e == 0) {
                    switch (NG - 1 - gi) {
                        case 0: lz_wait<0>(); break;
                        case 1: lz_wait<1>(); break;
                        case 2: lz_wait<2>(); break;
                        case 3: lz_wait<3>(); break;
                        case 4: lz_wait<4>(); break;
                        case 5: lz_wait<5>(); break;
                        case 6: lz_wait<6>(); break;
                        default: lz_wait<7>(); break;
                    }
                }
                if (e == 0) {
#pragma unroll
                    for (int j = 0; j < MT; ++j) xr[j] = lz_lds(wx + (p * MT + j) * 512);
                }
                uint4 ar[TPW][2];
#pragma unroll
                for (int t = 0; t < TPW; ++t)
#pragma unroll
                    for (int h = 0; h < 2; ++h) ar[t][h] = lz_lds(ws + (((2 * p + e) * TPW + t) * 2 + h) * 512);
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int t = 0; t < TPW; ++t)
#pragma unroll
                        for (int j = 0; j < MT; ++j)
                            lz_mma(acc[t][j], ar[t][h], e ? xr[j].z : xr[j].x, e ? xr[j].w : xr[j].y);
            }
#pragma unroll
        for (int t = 0; t < TPW; ++t) {
            float* rw = red + ((tg * TPW + t) * WKs + ks) * M8 * 20;
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                const int tok = j * 8 + 2 * q;
                rw[tok * 20 + g] = acc[t][j][0];
                rw[(tok + 1) * 20 + g] = acc[t][j][1];
                rw[tok * 20 + g + 8] = acc[t][j][2];
                rw[(tok + 1) * 20 + g + 8] = acc[t][j][3];
            }
        }
    } else {
    uint4 a[NL];
    const uint4* wp = Wp + ((size_t)b * 8 + warp) * (NL * 32) + lane;
#pragma unroll
    for (int j = 0; j < NL; ++j) a[j] = lz_ldw(wp + j * 32);
    const int group = b / S, s = b - group * S;
    const int tg = warp / WKs, ks = warp - tg * WKs;
    const int g = lane >> 2, q = lane & 3;
    const __nv_bfloat16* xp = x + (size_t)(s * KC + ks * KPW) * 16 + q * 8;
    uint4 xv[KPW / 2][MT];
    if (XT == 1) {
        asm volatile("bar.sync 1, 288;" ::: "memory");
        asm volatile("{\n .reg .pred p;\n LZW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra LZW_%=;\n}"
                     :: "r"(xbar) : "memory");
        const uint32_t xa = xs + g * XS + (ks * KPW * 16 + q * 8) * 2;
#pragma unroll
        for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
            for (int j = 0; j < MT; ++j) xv[p][j] = lz_lds(xa + j * 8 * XS + p * 64);
    } else {
#pragma unroll
        for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                const int tok = j * 8 + g;
                xv[p][j] = tok < m ? lz_ldx(xp + (size_t)tok * K + p * 32) : make_uint4(0, 0, 0, 0);
            }
    }
    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;
#pragma unroll
    for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int t = 0; t < TPW; ++t)
#pragma unroll
                    for (int j = 0; j < MT; ++j)
                        lz_mma(acc[t][j], a[((2 * p + e) * TPW + t) * 2 + h], e ? xv[p][j].z : xv[p][j].x,
                               e ? xv[p][j].w : xv[p][j].y);
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
        float* rw = red + ((tg * TPW + t) * WKs + ks) * M8 * 20;
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            const int tok = j * 8 + 2 * q;
            rw[tok * 20 + g] = acc[t][j][0];
            rw[(tok + 1) * 20 + g] = acc[t][j][1];
            rw[tok * 20 + g + 8] = acc[t][j][2];
            rw[(tok + 1) * 20 + g + 8] = acc[t][j][3];
        }
    }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < m * RT * 4; e += 256) {
        const int tok = e / (RT * 4), r4 = e - tok * (RT * 4);
        const float* p = red + (r4 >> 2) * WKs * M8 * 20 + tok * 20 + (r4 & 3) * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k2 = 0; k2 < WKs; ++k2) {
            float4 w = *reinterpret_cast<const float4*>(p + k2 * M8 * 20);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        float* dst = out + (size_t)tok * N + (b / S) * RT * 16 + r4 * 4;
        asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
}

void lz(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor flags, int64_t RT, int64_t TPW, int64_t XT) {
    const int m = x.size(0);
    TORCH_CHECK(m >= 1 && m <= 32 && x.size(1) == 8192 && out.size(1) == 256, "lz: unsupported shape");
    auto st = at::cuda::getCurrentCUDAStream();
    const uint4* w = reinterpret_cast<const uint4*>(Wp.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    float* o = out.data_ptr<float>();
    int* f = flags.data_ptr<int>();
    const int mt = m > 16 ? 4 : (m > 8 ? 2 : 1);
#define LZ(MT_, RT_, TPW_, XT_) \
    if (mt == MT_ && RT == RT_ && TPW == TPW_ && XT == XT_) { \
        constexpr int wks = 8 / (RT_ / TPW_), sm = RT_ * wks * MT_ * 8 * 20 * 4 + (XT_ == 1 ? 128 + 32 * (wks * (8 / TPW_) * 32 + 64) : XT_ >= 2 ? 8 * (8192 + (4 / TPW_) * MT_ * 512) : 0); \
        static bool attr = false; \
        if (!attr) { cudaFuncSetAttribute(lz_kernel<MT_, RT_, TPW_, XT_>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); attr = true; } \
        return lz_kernel<MT_, RT_, TPW_, XT_><<<129, 288, sm, st>>>(w, xp, o, f, m); \
    }
    LZ_CASES
#undef LZ
    TORCH_CHECK(false, "lz: unsupported config");
}
"""
# Router at LZ_MIN..32 tokens on lz_kernel: [(max m, RT)].
LZ_MIN = 2
LZ_CFG = [(8, 2, 1, 3), (16, 2, 1, 3), (32, 2, 1, 3)]
LZ_CPP = "void lz(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor flags, int64_t RT, int64_t TPW, int64_t XT);\n"
_lzx = None


def _load_lz():
    global _lzx
    if _lzx is None:
        _lzx = load_inline(
            name="muse_bf16_lz5b",
            cpp_sources=LZ_CPP,
            cuda_sources=LZ_SRC.replace("LZ_CASES", " ".join(f"LZ({mt}, {rt}, {tpw}, {xt})" for mt in (1, 2, 4) for rt, tpw, xt in sorted({c[1:] for c in LZ_CFG}))),
            functions=["lz"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
    return _lzx


def _frag(w: torch.Tensor) -> torch.Tensor:
    """[N, K] bf16 -> [T][KT][32 lanes][8] in mma.m16n8k16 A-fragment order."""
    n, k = w.shape
    v = w.reshape(n // 16, 2, 8, k // 16, 2, 4, 2)  # T, h, g, KT, q, tq, e
    return v.permute(0, 3, 2, 5, 4, 1, 6).contiguous().reshape(n // 16, k // 16, 32, 8)


def _arrange(frag: torch.Tensor, rt: int, kc: int) -> torch.Tensor:
    """[T][KT][...] fragments -> the kernel's read order [s][group][kt local][tile local][...]."""
    t, kt = frag.shape[:2]
    rest = frag.shape[2:]
    parts = []
    for s0 in range(0, kt, kc):
        sl = frag[:, s0:s0 + kc]
        nkt = sl.shape[1]
        parts.append(sl.reshape(-1, *rest))
    return torch.cat(parts).contiguous()


MAX_M = 32
ROUTER_SPLIT = 4
WS_FLOATS = 4 * 1024 * 1024
MAX_GROUPS = 4096
LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096),
          "router": (256, 8192)}

# (layer, n, MT) -> (KC k16-tiles per split, W warps per block, RT row tiles per block, U ring stages),
# tuned under CUDA graph replay with a cold L2. Missing entries run on cuBLAS, which is faster there.
CFG = {
    ("qkv_gate", 2304, 1): (64, 8, 8, 8),
    ("qkv_gate", 2304, 2): (40, 8, 4, 4),
    ("pooler", 4096, 1): (64, 8, 8, 8),
    ("unpooler", 1024, 1): (32, 8, 4, 8),
    ("router", 256, 1): (64, 8, 1, 4),
    ("router", 256, 2): (32, 8, 2, 4),
    ("router", 256, 4): (32, 16, 2, 4),
}

# (layer, n, MT) -> (KC, W, RT, U, TPW, rotate k chunks per row group) for the cluster streaming
# kernel; checked first. KC must
# divide K/16 into at most 8 splits (the cluster size), and U*WK (WK = W*TPW/RT) must divide KC.
STREAM_CFG = {
    ("pooler", 4096, 1): (512, 16, 2, 8, 1, 1),
    ("pooler", 4096, 2): (256, 8, 4, 8, 2, 1),
    ("pooler", 4096, 4): (256, 16, 4, 4, 2, 1),
    ("qkv_gate", 2304, 1): (64, 8, 8, 4, 2, 0),
    ("qkv_gate", 2304, 2): (64, 8, 8, 4, 2, 0),
    ("unpooler", 1024, 1): (32, 8, 4, 4, 2, 0),
    ("qkv_gate", 2304, 4): (64, 8, 4, 4, 1, 1),
    ("unpooler", 8192, 2): (256, 8, 4, 8, 2, 1),
}

# (layer, n, MT) -> (KC, W, RT, U, TPW, rotate) for the compressed-weight streaming kernel (cstream_kernel,
# U a multiple of 4); checked before STREAM_CFG. Used where the 25% fewer bytes beat the decode and
# correction cost (at m > 8 and on qkv_gate they did not).
CSTREAM_CFG = {
    ("pooler", 4096, 1): (512, 16, 2, 8, 1, 1),
    ("pooler", 4096, 2): (256, 16, 4, 8, 2, 1),
    ("unpooler", 8192, 2): (256, 16, 4, 8, 2, 1),
}


def _arrange_stream(frag: torch.Tensor, rt: int, kc: int) -> torch.Tensor:
    """[T][KT][32][8] fragments -> the streaming kernel's order [s][group][kt local][tile local][32][8]."""
    t, kt = frag.shape[:2]
    v = frag.reshape(t // rt, rt, kt // kc, kc, 32, 8)  # group, tile local, s, kt local
    return v.permute(2, 0, 3, 1, 4, 5).contiguous()


# (layer, n) -> [(max m, (NW, RT, TPW, KPW)), ...] for the one-shot latency kernel, the first entry with
# m <= max m (NW warps per block, KPW*TPW*NH weight loads per thread, S = K/16 / (NW*TPW/RT * KPW) k splits
# in one cluster, S = 1 without one). o (S 1, 256 blocks of 16 loads per thread) runs in one wave;
# qkv_gate (1152 or 576 small blocks) runs in a few, where block scheduling balances the SMs better than
# the static split of the stream kernel, but each block reads x for its RT row tiles, which only pays at
# a few tokens. Above the last max m, cuBLAS / the stream kernel are faster (at m 32 the one-shot
# kernel's mma and reduction tail after the last byte cost more).
LAT_CFG = {
    ("router", 256): [(8, (8, 1, 1, 8))],
    ("unpooler", 1024): [(MAX_M, (8, 1, 1, 8))],
    ("o", 8192): [(16, (8, 1, 1, 8))],
    ("qkv_gate", 2304): [(4, (8, 1, 1, 8))],
}


# (layer, n) -> [(max m, (TPW, KB, D, NW, MINB)), ...] for the compressed-weight kernel with x in registers
# (cx_kernel, packed by pack_x), the first entry with m <= max m; checked after WGS_CFG.
CX_CFG = {
    ("pooler", 4096): [(8, (1, 512, 2, 16, 2)), (16, (2, 512, 2, 16, 1))],
    ("unpooler", 8192): [(16, (2, 256, 2, 8, 2))],
}


def _lat_cfg(layer, n, m):
    return next((c for mm, c in LAT_CFG.get((layer, n), ()) if m <= mm), None)


# (layer, n, token tile) -> split-K cluster size S for the wgmma kernel at 32 < m <= 256 (token tile
# 128 up to 128 tokens, else 256). Missing entries run on cuBLAS, which is faster there.
WG_CFG = {
    ("pooler", 4096, 128): (2, 1),
    ("pooler", 4096, 256): (2, 1),
    ("qkv_gate", 2304, 128): (3, 101),
    ("unpooler", 8192, 128): (1, 1),
}


# (layer, n) -> [(max m, (token tile, split-K cluster size S, blocks per SM)), ...] for the wgmma kernel
# at m <= 32, the first entry with m <= max m; checked first.
# (layer, n) -> [(max m, (token tile, split-K cluster S, blocks per SM, consumer warpgroups[, k tiles per stage]) or None), ...]
# for the wgmma kernel
# over compressed weights (wgc_kernel, packed by pack_g); checked first, None falls through.
WGC_CFG = {
    ("pooler", 4096): [(16, None), (32, (32, 2, 1, 4))],
    ("unpooler", 8192): [(16, (16, 1, 1, 4)), (32, (32, 1, 1, 4))],
}


WGS_CFG = {
    ("qkv_gate", 2304): [(4, None), (16, (16, 3, 2, 1)), (32, (32, 3, 2, 1))],
    ("pooler", 4096): [(16, None), (32, (32, 2, 2, 1))],
    ("unpooler", 8192): [(16, None), (32, (32, 1, 2, 1))],
    ("o", 8192): [(16, None), (32, (32, 1, 2, 1))],
}


def _pack_tiles(w: torch.Tensor) -> torch.Tensor:
    """[N, K] -> [N/64][K/64][64 rows][8 chunks][8], each 64 x 64 tile in the 128B-swizzled shared
    memory layout of a TMA load (16 B chunk c of row r at chunk c ^ (r & 7))."""
    n, k = w.shape
    v = w.reshape(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)  # group, k tile, row, chunk, e
    r = torch.arange(64, device=w.device)[:, None]
    idx = torch.arange(8, device=w.device)[None, :] ^ (r & 7)
    return v[:, :, r, idx].contiguous()


# (layer, n) -> [(max m, (ta, cuBLASLt tile id, custom option, cluster shape id) or None), ...] at 32 < m: ltmm with
# that pinned algorithm (ta 0 runs against the transposed copy of W); None, or m past the last entry, falls
# through to the other paths. Each range is where its algorithm beat those paths at every m of a cold-L2
# graph-replay sweep over 33..256 (search: all tile ids x custom options, cluster 1x1 or 2x1, both layouts).
LT_CFG = {
    ("qkv_gate", 2304): [(128, None), (144, (0, 315, 1, 2)), (173, None), (180, (1, 134, 0, 2)), (189, None),
                         (192, (0, 15, 1, 2)), (200, (1, 320, 3, 2)), (206, None), (211, (0, 317, 1, 2)), (240, None),
                         (256, (1, 124, 0, 2))],
    ("pooler", 4096): [(107, None), (128, (0, 16, 1, 2)), (160, None), (185, (0, 397, 1, 2)), (192, (0, 26, 1, 2)),
                       (207, None), (224, (0, 398, 1, 2)), (231, (0, 18, 0, 2)), (240, (0, 322, 1, 2)),
                       (256, (0, 18, 0, 2))],
    ("unpooler", 8192): [(48, None), (63, (0, 18, 4, 2)), (75, None), (96, (0, 33, 5, 2)), (111, None),
                         (121, (0, 18, 4, 2)), (128, (0, 18, 7, 5)), (144, (0, 399, 5, 2)), (175, None), (192, (0, 33, 5, 2)),
                         (208, (0, 402, 5, 2)), (223, None), (240, (0, 404, 5, 2)), (256, (0, 20, 4, 2))],
    ("o", 8192): [(96, None), (128, (0, 18, 6, 5)), (224, None), (256, (0, 21, 4, 5))],
}


# o at 96 < m <= 256 on oz_kernel (64 W rows over all of K per block, TMA store epilogue), checked before LT_CFG:
# (layer, n) -> [(max m, (token tile, ring stages, W-first prefill)), ...].
OZ_CFG = {("o", 8192): [(96, None), (128, (128, 4, 12))]}


# Router at 8 < m <= 256: [(max m, (token tile, k tiles of 64 per stage, k splits)), ...] for rr_kernel; checked first.
RR_CFG = [(16, (16, 1, 16)), (32, (32, 1, 16)), (64, (64, 1, 16)), (96, (128, 1, 16)), (128, (32, 2, 8)), (256, (64, 2, 8))]


# m = 1 on rk_kernel (whole rows per block, CUDA-core FMAs, no split-K): (layer, n) -> (threads, rows per block).
RK_CFG = {("router", 256): (512, 2), ("unpooler", 1024): (512, 4)}


# m = 1 on kq_kernel over 12-bit losslessly compressed weights (pack_kq; whole rows per block, all loads at
# entry, CUDA-core FP32 FMAs, exact FP32 corrections): (layer, n) -> (threads, rows per block). o m1 runs fk (XP
# exact-row x box) instead: x1.0156 on o m1 against kq (job 20356).
KQ_CFG = {}


# Pooler at 1 < m <= 16 on cy_kernel over the 12-bit format of pack_y (W by one bulk copy per stage into a shared-memory
# ring, x by per-lane cp.async into per-warp rings, mma.m16n8k16 with the tokens as N): (layer, n) ->
# [(max m, (TPW row tiles per block, NW consumer warps, ST W stages, XD x stages ahead)), ...]. The unpooler at
# 8 < m <= 16 measured x0.985 against wgc head to head, so it stays there.
CY_CFG = {("pooler", 4096): [(8, (2, 8, 3, 4)), (16, (2, 8, 3, 2))],
          ("qkv_gate", 2304): [(8, (2, 16, 3, 4)), (16, (2, 16, 3, 2))]}


# 1 < m <= 32 on fr_kernel (x as the mma A side, weight rows as N in 8-row groups over all of K, no split-K, so
# qkv_gate's 2304 rows spread over 96 SMs instead of fk's 72): (layer, n) -> [(max m, (NG 8-row groups per block,
# NW consumer warps, ST stages)), ...]; checked before FK_CFG.
FR_CFG = {("qkv_gate", 2304): [(32, (3, 4, 4))],
          # The unpooler slice at 6 <= m <= 8 (128 CTAs x 8 rows over all of K, 12-bit): rt_kernel (BF16) is faster below.
          ("unpooler", 1024): [(8, (1, 8, 4))]}

# 1 < m <= 32 on fk_kernel (FK2: cy_kernel's pack_y ring with x landed in lockstep by the producer's bulk copies):
# (layer, n) -> [(max m, (TPW row tiles per block, NW consumer warps, ST stages[, stage rotation per block[, min blocks
# per SM]])), ...];
# checked before CY_CFG.
FK_CFG = {("pooler", 4096): [(16, (2, 8, 3, 0)), (32, (2, 4, 4, 0, 2))],
          ("qkv_gate", 2304): [(8, (2, 16, 3, 0)), (32, (2, 8, 3, 0))],
          ("unpooler", 8192): [(8, (4, 4, 3, 0)), (16, (2, 4, 3, 0, 2)), (32, (4, 4, 3, 0))],
          ("o", 8192): [(32, (2, 4, 3, 0, 2))]}


# 1 < m <= 8 on rt_kernel (tensor cores, tokens as the mma M side, 8 weight rows per block over all of K, no
# split-K): (layer, n) -> [(max m, warps per block), ...].
RT_CFG = {("unpooler", 1024): [(5, 32)]}


def _pack_rt(w, nwp):
    """[N, K] BF16 -> rt_kernel's [N/8][NWP][P][32 lanes (row g, k quarter q)][8]."""
    n, k = w.shape
    p = k // nwp // 32
    return w.reshape(n // 8, 8, nwp, p, 4, 8).permute(0, 2, 3, 1, 4, 5).contiguous()


# Router at m > 32: [(max m, (token tile, split-K cluster size S, blocks per SM)), ...] for the wgr kernel.
RWG_CFG = [(64, (64, 8, 1)), (128, (128, 8, 1))]


def _kperm(k: int) -> torch.Tensor:
    """Column order within each 32-wide k block such that a lane's B fragments for two k16 steps are
    8 contiguous x elements (logical k -> physical column)."""
    perm = []
    for lk in range(32):
        st, l = divmod(lk, 16)
        hi, l = divmod(l, 8)
        q, e = divmod(l, 2)
        perm.append(8 * q + 4 * st + 2 * hi + e)
    return (torch.arange(k // 32)[:, None] * 32 + torch.tensor(perm)[None]).flatten()


def _pack_lat(ws, nw: int, rt: int, tpw: int, kpw: int) -> torch.Tensor:
    """NH [N, K] bf16 weights -> [G][S][WR][WKs][KPW][TPW][NH][32][8] (k permuted by _kperm)."""
    n, k = ws[0].shape
    idx = _kperm(k).to(ws[0].device)
    f = torch.stack([_frag(w[:, idx].contiguous()) for w in ws], dim=2)  # [T][KT][NH][32][8]
    wr = rt // tpw
    wks = nw // wr
    s = (k // 16) // (wks * kpw)
    f = f.reshape(n // 16 // rt, wr, tpw, s, wks, kpw, len(ws), 32, 8)
    return f.permute(0, 3, 1, 4, 5, 2, 6, 7, 8).contiguous()


def _mt(m):
    mt = (m + 7) // 8
    return 4 if mt == 3 else mt


PAGE = 2 << 20
# Layers whose lat_kernel weights get NUMA-local copies (_numa_dup). The cx kernel (pooler, unpooler) gained
# nothing from them (it is not limited by the link between the partitions).
NUMA_LAYERS = {"qkv_gate"}


def _i64(v):
    return v - (1 << 64) if v >= 1 << 63 else v


def _parity(x):
    r = torch.zeros_like(x)
    while bool((x != 0).any()):
        r ^= x & 1
        x = x >> 1
    return r


def _numa_dup(ext, wc, sm):
    """wc -> (buffer for cx_kernel, numa params, SM -> partition map). The buffer holds each 4 KB chunk of
    wc twice, in both chunks of an aligned 8 KB pair (one on each L2 partition), 2 MB aligned. Which chunk
    is homed where, and which SM is on which partition, is measured here by load latency from SM 0
    (partition 0). If any measurement is unclear, the plain buffer is returned with hmask 0."""
    plain = (wc, [0] * 6, sm)
    dev = wc.device
    wb = wc.contiguous().view(torch.uint8).flatten()
    nch = -(-wb.numel() // 4096)
    phys = -(-2 * nch // 512) * 512  # whole 2 MB pages
    if phys > 64 * 512:  # one pg bit per 2 MB page
        return plain
    alloc = torch.zeros(phys * 4096 + PAGE, dtype=torch.uint8, device=dev)
    off = (-alloc.data_ptr()) % PAGE
    dup = alloc[off:off + phys * 4096]
    lp = torch.zeros(nch * 4096, dtype=torch.uint8, device=dev)
    lp[:wb.numel()] = wb
    dup[:2 * nch * 4096].view(nch, 2, 4096).copy_(lp.view(nch, 1, 4096).expand(nch, 2, 4096))
    del lp
    flush = torch.ones(128 * 1024 * 1024, dtype=torch.float32, device=dev)  # 512 MB, read to empty L2
    none = torch.zeros(1, dtype=torch.int32, device=dev)
    lat = torch.zeros(phys, dtype=torch.int32, device=dev)
    acc = torch.zeros(phys, dtype=torch.float64)
    for line0 in (0, 8, 16, 24):
        flush.sum()
        ext.numa_probe(dup, 0, line0, 0, none, none, lat)
        acc += lat.cpu().double()
    pr = acc.view(-1, 2)
    raw = torch.stack([pr[:, 0] < pr[:, 1], pr[:, 1] <= pr[:, 0]], 1).flatten()  # homed on SM 0's partition
    ci = torch.arange(phys)
    mask = 1
    for b in range(1, 9):
        f = (raw != raw[ci ^ (1 << b)]).float().mean().item()
        if 0.02 < f < 0.98:
            return plain
        if f >= 0.98:
            mask |= 1 << b
    low = _parity(ci & mask).bool()
    pg = ((raw ^ low).view(-1, 512).float().mean(1) > 0.5)
    model = low ^ pg.repeat_interleave(512)
    if (model == raw).float().mean().item() < 0.995:
        return plain
    if sm is None:
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        if nsm > 192:
            return plain
        la, lb = torch.nonzero(model).flatten().int(), torch.nonzero(~model).flatten().int()
        nper = 16
        if min(len(la), len(lb)) < nsm * nper:
            return plain
        maps = []
        for line0 in (4, 12):
            pa = la[torch.randperm(len(la))][:nsm * nper].contiguous().to(dev)
            pb = lb[torch.randperm(len(lb))][:nsm * nper].contiguous().to(dev)
            out = torch.zeros(nsm * (1 + 2 * nper), dtype=torch.int32, device=dev)
            flush.sum()
            ext.numa_probe(dup, 1, line0, nper, pa, pb, out)
            o = out.cpu().view(nsm, 1 + 2 * nper)
            ma = o[:, 1:1 + nper].double().median(1).values
            mb = o[:, 1 + nper:].double().median(1).values
            if len(set(o[:, 0].tolist())) != nsm or bool(((ma - mb).abs() < 60).any()):
                return plain
            p = torch.zeros(nsm, dtype=torch.int64)
            p[o[:, 0].long()] = (ma > mb).long()
            maps.append(p)
        if not bool((maps[0] == maps[1]).all()) or int(maps[0][0]) != 0 or min(int(maps[0].sum()), int((1 - maps[0]).sum())) < 16:
            return plain
        sm = maps[0]
    pm = [0, 0, 0]
    for s in range(len(sm)):
        if int(sm[s]):
            pm[s // 64] |= 1 << (s % 64)
    pgv = sum(1 << i for i in range(len(pg)) if bool(pg[i]))
    del flush
    return dup, [dup.data_ptr() >> 12, _i64(pgv), _i64(pm[0]), _i64(pm[1]), _i64(pm[2]), mask], sm
def prepare(weights: Weights):
    ext = _load()
    dev = weights["qkv_gate"].device
    state = {"raw": {name: w.contiguous() for name, w in weights.items()}}
    state["kq"] = {}
    state["cy"] = {}
    ypacked = {}
    for (layer, n), cfgs in CY_CFG.items():
        for _, c in cfgs:
            if (layer, n, c[0], c[1]) not in ypacked:
                ypacked[(layer, n, c[0], c[1])] = pack_y(weights[layer][:n].contiguous(), c[0], c[1])
            if ypacked[(layer, n, c[0], c[1])] is not None:  # else the layer keeps its other paths
                state["cy"][(layer, n, c)] = ypacked[(layer, n, c[0], c[1])]
    state["fk"] = {}
    fpacked = {}
    for (layer, n), cfgs in FK_CFG.items():
        for _, c in cfgs:
            if (layer, n, c[0], c[1]) not in fpacked:
                pk = pack_y(weights[layer][:n].contiguous(), c[0], c[1], perm=False)
                if pk is not None:  # natural k order; W interleaved [stage][block]
                    G = n // 16 // c[0]
                    pk = (pk[0].view(G, -1, c[1] * c[0] * 1536).transpose(0, 1).contiguous(), pk[1], pk[2])
                fpacked[(layer, n, c[0], c[1])] = pk
            if fpacked[(layer, n, c[0], c[1])] is not None:
                state["fk"][(layer, n, c)] = fpacked[(layer, n, c[0], c[1])]
    state["fr"] = {}
    for (layer, n), cfgs in FR_CFG.items():
        for _, c in cfgs:
            if (layer, n, c) not in state["fr"]:
                pk = pack_fr(weights[layer][:n].contiguous(), c[0], c[1])
                if pk is not None:
                    state["fr"][(layer, n, c)] = pk
    for (layer, n), (t, nr) in KQ_CFG.items():
        pk = pack_kq(weights[layer][:n].contiguous(), t, nr)
        if pk is not None:
            state["kq"][(layer, n)] = (pk[0], pk[1], pk[2], t, nr)
    state["wpk"] = {layer: _pack_tiles(weights[layer][:n].contiguous()) for (layer, n), cfgs in WGS_CFG.items()
                    if any(c is not None and len(c) > 3 and c[3] for _, c in cfgs)}
    for (layer, n, _), s in WG_CFG.items():
        if isinstance(s, tuple) and layer not in state["wpk"]:
            state["wpk"][layer] = _pack_tiles(weights[layer][:n].contiguous())
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    packed = {}
    for (layer, n, mt), (kc, w, rt, u) in CFG.items():
        key = (layer, n, rt, kc)
        if key in packed:
            continue
        if layer == "router":
            frag = torch.stack([_frag(hi), _frag(lo)], dim=2)  # [T][KT][2][32][8]
        else:
            frag = _frag(weights[layer][:n].contiguous())
        packed[key] = _arrange(frag, rt, kc)
    state["packed"] = packed
    spacked = {}
    for (layer, n, mt), (kc, w, rt, u, tpw, rot) in STREAM_CFG.items():
        key = (layer, n, rt, kc)
        if key not in spacked:
            spacked[key] = _arrange_stream(_frag(weights[layer][:n].contiguous()), rt, kc)
    state["spacked"] = spacked
    # Compressed weights; a layer whose weights don't fit the format (more than 64 corrections in a
    # block, or a correction not exact in FP32) stays on the uncompressed kernel.
    cpacked = {}
    for key, (kc, w, rt, u, tpw, rot) in CSTREAM_CFG.items():
        try:
            pk = pack_c(weights[key[0]][:key[1]], rt, kc, w * tpw // rt, u)
        except AssertionError:
            pk = None
        if pk is not None:
            cpacked[key] = pk[:3]
    state["cpacked"] = cpacked
    xpacked = {}
    for (layer, n), cfgs in CX_CFG.items():
        for _, c in cfgs:
            pk = pack_x(weights[layer][:n], c[0], c[1], c[3])
            if pk is not None:  # else the layer keeps its other paths
                xpacked[(layer, n, c)] = pk
    state["xpacked"] = xpacked
    gpacked = {}
    for (layer, n), cfgs in WGC_CFG.items():
        for _, c in cfgs:
            kts = c[4] if c is not None and len(c) > 4 else 1
            if c is not None and (layer, n, c[1], kts) not in gpacked:
                try:
                    pk = pack_g(weights[layer][:n].contiguous(), c[1], kts)
                except AssertionError:
                    pk = None
                if pk is not None:  # else the layer keeps its other paths
                    gpacked[(layer, n, c[1], kts)] = pk
    state["gpacked"] = gpacked
    numa_sm = None

    def numa_dup(layer, buf):
        nonlocal numa_sm
        if layer not in NUMA_LAYERS:
            return buf, [0] * 6
        dup, numa, numa_sm = _numa_dup(ext, buf, numa_sm)
        return dup, numa

    lpacked = {}
    for (layer, n), cfgs in LAT_CFG.items():
        ws = [hi, lo] if layer == "router" else [weights[layer][:n].contiguous()]
        for _, c in cfgs:
            lpacked[(layer, n, c)] = numa_dup(layer, _pack_lat(ws, *c))
    state["lpacked"] = lpacked
    state["lzw"] = {c: _pack_lat([hi, lo], 8, c[0], c[1], 8 // c[1]) for c in {c[1:] for c in LZ_CFG}}
    # m > 32: one GEMM against [hi; lo] stacked along N (FP32 accumulation and output), then hi + lo.
    hilo = torch.cat([hi, lo], dim=0)  # [512, K]
    # The wgr kernel's order: 8-row blocks of hi and lo alternating, [32][hi 8 | lo 8][K].
    kk = r.shape[1]
    state["rwg"] = torch.cat([hi.view(-1, 8, kk), lo.view(-1, 8, kk)], dim=1).reshape(-1, kk).contiguous()
    # m > 32: [hi; lo] split into ROUTER_SPLIT k ranges, [S][512][K/S], for one batched GEMM.
    kk = r.shape[1]
    state["router_split"] = hilo.view(512, ROUTER_SPLIT, kk // ROUTER_SPLIT).permute(1, 0, 2).contiguous()
    state["rrw"] = torch.stack([_pack_tiles(hi), _pack_tiles(lo)], dim=2).contiguous()
    state["rcnt"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    state["ws"] = torch.zeros(WS_FLOATS, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(MAX_GROUPS, dtype=torch.int32, device=dev)
    # [K, N] transposed copies (the same values) for the cuBLASLt configurations with ta = 0.
    state["wt"] = {l: weights[l].t().contiguous() for l in ("qkv_gate", "pooler", "unpooler", "o")}
    state["unpool_t"] = state["wt"]["unpooler"]
    state["ltws"] = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=dev)
    state["rtw"] = {(ln, c): _pack_rt(weights[ln[0]][:ln[1]].contiguous(), c) for ln, cfgs in RT_CFG.items() for _, c in cfgs}
    state["ext"] = ext
    state["ozx"] = _load_oz()
    state["lz"] = _load_lz()
    state["lzflags"] = torch.zeros(512, dtype=torch.int32, device=dev)
    return state


def run_gemv(state, x, layer, n, k, kc, w, rt, u, out):
    s = -(-(k // 16) // kc)
    state["ext"].gemv(state["packed"][(layer, n, rt, kc)], x, out, state["ws"], state["cnt"], n, k, kc, s, w, rt, u,
                      1 if layer == "router" else 0)


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    x, layer, n, k = data["x"], cfg["layer"], cfg["n"], cfg["k"]
    m = x.shape[0]
    router = layer == "router"
    lzc = next((c[1:] for c in LZ_CFG if m <= c[0]), None) if router and m >= LZ_MIN and (n, k) == (256, 8192) else None
    if lzc is not None:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        state["lz"].lz(state["lzw"][lzc], x, out, state["lzflags"], lzc[0], lzc[1], lzc[2])
        return out
    kq = state["kq"].get((layer, n)) if m == 1 else None
    if kq is not None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].kq(kq[0], kq[1], kq[2], x, out, kq[3], kq[4])
        return out
    kc = RK_CFG.get((layer, n)) if m == 1 else None
    if kc is not None:  # the router on its FP32 weights as given
        out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16, device=x.device)
        state["ext"].rk(state["raw"][layer][:n], x, out, kc[0], kc[1])
        return out
    tc = next((c for mm, c in RT_CFG.get((layer, n), ()) if m <= mm), None)
    if tc is not None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].rt(state["rtw"][((layer, n), tc)], x, out, tc)
        return out
    rr = next((c for mm, c in RR_CFG if m <= mm), None) if router and m > 8 else None
    if rr is not None:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        state["ext"].rr(state["rrw"], x, out, state["rcnt"], rr[2], rr[0], rr[1])
        return out
    rc = next((c for mm, c in RWG_CFG if m <= mm), None) if router and m > MAX_M else None
    if rc is not None:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        state["ext"].wgr(state["rwg"], x, out, rc[1], rc[0], rc[2])
        return out
    frc = next((c for mm, c in FR_CFG.get((layer, n), ()) if m <= mm), None)
    if frc is not None and (layer, n, frc) in state["fr"]:
        wp, ent, scale = state["fr"][(layer, n, frc)]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].fr(wp, ent, scale, x, out, *frc)
        return out
    fc = next((c for mm, c in FK_CFG.get((layer, n), ()) if m <= mm), None)
    if fc is not None and (layer, n, fc) in state["fk"]:
        wy, ent, scale = state["fk"][(layer, n, fc)]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].fk(wy, ent, scale, x, out, fc[0], fc[1], fc[2], fc[3] if len(fc) > 3 else 0, fc[4] if len(fc) > 4 else 1)
        return out
    yc = next((c for mm, c in CY_CFG.get((layer, n), ()) if m <= mm), None) if m > 1 else None
    if yc is not None and (layer, n, yc) in state["cy"]:
        wy, ent, scale = state["cy"][(layer, n, yc)]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].cy(wy, ent, scale, x, out, *yc)
        return out
    gc = next((c for mm, c in WGC_CFG.get((layer, n), ()) if m <= mm), None)
    gk = gc[4] if gc is not None and len(gc) > 4 else 1
    if gc is not None and (layer, n, gc[1], gk) in state["gpacked"]:
        wc, ent, scale = state["gpacked"][(layer, n, gc[1], gk)]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].wgc(wc, ent, scale, x, out, gc[1], gc[0], gc[2], gc[3], gk)
        return out
    sc = next((c for mm, c in WGS_CFG.get((layer, n), ()) if m <= mm), None)
    if sc is not None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        if len(sc) > 3 and sc[3]:
            state["ext"].wgp(state["raw"][layer], state["wpk"][layer], x, out, sc[1], sc[0], sc[2])
        else:
            state["ext"].wg(state["raw"][layer], x, out, sc[1], sc[0], sc[2])
        return out
    xc = next((c for mm, c in CX_CFG.get((layer, n), ()) if m <= mm), None)
    if xc is not None and (layer, n, xc) in state["xpacked"]:
        wc, ent, scale = state["xpacked"][(layer, n, xc)]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].cx(wc, ent, scale, x, out, n, k, xc[1], xc[0], xc[2], xc[3], xc[4])
        return out
    lc = _lat_cfg(layer, n, m)
    if lc is not None:
        nw, rt, tpw, kpw = lc
        out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16, device=x.device)
        wp, numa = state["lpacked"][(layer, n, lc)]
        state["ext"].lat(wp, x, out, n, k, nw, rt, tpw, kpw, 1 if router else 0, numa)
        return out
    ck = (layer, n, _mt(m))
    if m <= MAX_M and ck in state["cpacked"]:
        kc, w, rt, u, tpw, rot = CSTREAM_CFG[ck]
        wc, ent, scale = state["cpacked"][ck]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].cstream(wc, ent, scale, x, out, n, k, kc, w, rt, u, tpw, rot)
        return out
    sc = STREAM_CFG.get((layer, n, _mt(m))) if m <= MAX_M else None
    if sc is not None:
        kc, w, rt, u, tpw, rot = sc
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].stream(state["spacked"][(layer, n, rt, kc)], x, out, n, k, kc, w, rt, u, tpw, rot)
        return out
    oc = next((c for mm, c in OZ_CFG.get((layer, n), ()) if m <= mm), None) if MAX_M < m else None
    if oc is not None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ozx"].oz(state["wpk"][layer], x, out, *oc)
        return out
    lt = next((c for mm, c in LT_CFG.get((layer, n), ()) if m <= mm), None) if MAX_M < m else None
    if lt is not None:
        ta, tile, cust, cl = lt
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        if state["ext"].ltmm(x, state["raw"][layer] if ta else state["wt"][layer], out, state["ltws"], ta, tile, cust, cl):
            return out
    if layer == "unpooler" and MAX_M < m <= 128:
        # cuBLAS against the K-major (transposed) copy of W picks a faster kernel here than the wg kernel.
        return torch.mm(x, state["unpool_t"])
    s = WG_CFG.get((layer, n, 128 if m <= 128 else 256)) if MAX_M < m <= 256 else None
    if s is not None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        if isinstance(s, tuple):  # (S, blocks per SM) on pre-packed weights
            state["ext"].wgp(state["raw"][layer], state["wpk"][layer], x, out, s[0], 128 if m <= 128 else 256, s[1])
        else:
            state["ext"].wg(state["raw"][layer], x, out, s, 128 if m <= 128 else 256, 1)
        return out
    c = CFG.get((layer, n, _mt(m))) if m <= MAX_M else None
    if c is None or -(-(k // 16) // c[0]) * m * n > WS_FLOATS:
        if router:
            # Split-K batched GEMM (FP32 output) against [hi; lo], then one kernel sums splits and halves.
            ws = state["router_split"]
            xs = x.view(m, ROUTER_SPLIT, k // ROUTER_SPLIT).transpose(0, 1)
            y = torch.bmm(xs, ws.transpose(1, 2), out_dtype=torch.float32)  # [S][m][512]
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            state["ext"].rsum(y, out)
            return out
        return F.linear(x, state["raw"][layer][:n])
    kc, w, rt, u = c
    out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16, device=x.device)
    run_gemv(state, x, layer, n, k, kc, w, rt, u, out)
    return out


def _nibword(c):
    """c: [..., 8] int64 exponent codes of one fragment's 8 elements -> [...] int32 word."""
    w = ((c[..., 0] << 7) | (c[..., 1] << 23) | (c[..., 2] << 11) | (c[..., 3] << 27) | (c[..., 4] << 3)
         | (c[..., 5] << 19) | (c[..., 6] >> 1) | ((c[..., 6] & 1) << 31) | (c[..., 7] << 15))
    return (w - ((w >> 31) << 32)).to(torch.int32)  # to signed 32-bit


def _decword(w, n):
    """Inverse of the kernel decode for checking: w [..., 2] int32 sm words, n [...] int32 nib word -> [..., 8] int16."""
    w = w.long() & 0xFFFFFFFF
    nb = n.long() & 0xFFFFFFFF
    sm = torch.stack([(w[..., i // 4] >> (8 * (i % 4))) & 0xFF for i in range(8)], -1)
    def rot8(v):
        return ((v << 8) | (v >> 24)) & 0xFFFFFFFF
    shs = [nb, nb >> 4, (nb << 4) & 0xFFFFFFFF, rot8(nb)]
    codes = []
    for r in range(4):
        codes.append((shs[r] >> 7) & 0xF)
        codes.append((shs[r] >> 23) & 0xF)
    code = torch.stack(codes, -1)
    v = ((sm & 0x80) << 8) | ((0x70 | code) << 7) | (sm & 0x7F)
    return v




def _i16(v):
    """int tensor holding 0..65535 -> int16 with the same bits."""
    return (v - ((v >> 15) << 16)).to(torch.int16)


def pack_c(w, rt, kc, wk, u, check=True):
    """[N, K] bf16 -> (Wc uint8 [s][g][cs][3][ks][tl][32][16], Ent int32 [blocks * 64][2], Scale float [T],
    number of corrected weights, most corrections in one block), or None if a block needs more than 64."""
    n, k = w.shape
    T, KT = n // 16, k // 16
    S, G, NCS = KT // kc, T // rt, kc // wk // 4
    assert KT % kc == 0 and kc % (4 * wk) == 0 and T % rt == 0
    dev = w.device
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF  # [N, K]
    e = (bits >> 7) & 0xFF
    et = e.view(T, 16 * k)
    emax = et.max(-1).values
    eb, best = None, None
    for d in range(15, 19):  # per tile: the 16-exponent window [eb, eb + 15] with the fewest misses
        c = (emax - d).clamp(1, 239)
        cnt = ((et < c[:, None]) | (et > c[:, None] + 15)).sum(-1)
        if eb is None:
            eb, best = c, cnt
        else:
            eb = torch.where(cnt < best, c, eb)
            best = torch.minimum(cnt, best)
    ebr = eb.repeat_interleave(16)[:, None]  # [N, 1]
    bad = (e < ebr) | (e > ebr + 15)
    code = (e - ebr).clamp(0, 15)
    sm = ((bits >> 8) & 0x80) | (bits & 0x7F)
    dec_bits = (bits & 0x8000) | ((ebr + code) << 7) | (bits & 0x7F)  # what the kernel decodes (true scale)
    dec = _i16(dec_bits).view(torch.bfloat16)
    # corrections: true minus decoded, exact in FP32
    r, c = bad.nonzero(as_tuple=True)
    delta = w[r, c].double() - dec[r, c].double()
    d32 = delta.float()
    assert bool((d32.double() == delta).all()) and bool(torch.isfinite(d32).all()), "correction not exact"
    g = (r // 16) // rt
    sk = (c // 16) // kc
    blk = g * S + sk
    rowl = r - g * rt * 16
    xc = u * wk  # k16 steps per x chunk
    ktl = c // 16 - sk * kc
    pc = ktl // xc
    col = c - (sk * kc + pc * xc) * 16
    assert xc * 16 <= 2048 and kc // xc < 127 and rt * 16 <= 128
    order = torch.argsort(blk, stable=True)
    ent = torch.stack([(col | (pc << 11) | (rowl << 18)).int(), d32.view(torch.int32)], -1)[order]
    nblk = G * S
    cnt = torch.bincount(blk, minlength=nblk)
    cap = int(cnt.max()) if r.numel() else 0
    if cap > 64:
        return None
    eoff = torch.zeros(nblk + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.cumsum(cnt, 0)
    bs = blk[order]
    pos = torch.arange(bs.numel(), device=dev) - eoff[bs]
    Ent = torch.zeros(nblk * 64, 2, dtype=torch.int32, device=dev)
    Ent[:, 0] = 127 << 11
    if r.numel():
        Ent[bs * 64 + pos] = ent

    def chunked(t):  # [N, K] -> fragments [T][KT][32][8] -> [S][G][NCS][ks][tl][i][32][8]
        return _frag(t).reshape(G, rt, S, NCS, 4, wk, 32, 8).permute(2, 0, 3, 5, 1, 4, 6, 7)
    smc = chunked(sm).to(torch.uint8)
    nib = _nibword(chunked(code).long())  # [..., 4, 32]
    shp = smc.shape[:5]
    slot0 = torch.cat([smc[..., 0, :, :], smc[..., 1, :, :]], -1)  # [..., 32, 16]
    slot1 = torch.cat([smc[..., 2, :, :], smc[..., 3, :, :]], -1)
    slot2 = nib.permute(0, 1, 2, 3, 4, 6, 5).contiguous().view(torch.uint8).reshape(*shp, 32, 16)
    comp = torch.stack([slot0, slot1, slot2], 5)  # [S][G][NCS][ks][tl][3][32][16]
    Wc = comp.permute(0, 1, 2, 5, 3, 4, 6, 7).contiguous()  # [S][G][NCS][3][ks][tl][32][16]
    Scale = torch.pow(2.0, (eb - 112).double()).float().contiguous()
    if check:  # decode(encode(W)) + corrections == W, bit for bit
        words = Wc.view(torch.int32).reshape(S, G, NCS, 3, wk, rt, 32, 4).permute(0, 1, 2, 4, 5, 3, 6, 7)
        smw = words[..., :2, :, :]
        smw = torch.stack([smw[..., 0, :, 0:2], smw[..., 0, :, 2:4], smw[..., 1, :, 0:2], smw[..., 1, :, 2:4]], 5)
        nbw = words[..., 2, :, :].permute(0, 1, 2, 3, 4, 6, 5)
        kd = _decword(smw, nbw)  # [..., 4, 32, 8]: W * 2^(112 - eb)
        ebt = eb.view(G, rt)[None, :, None, None, :, None, None, None]
        kd = (kd & 0x807F) | ((((kd >> 7) & 0xFF) - 112 + ebt) << 7)
        assert bool((kd == chunked(dec_bits)).all()), "compressed decode mismatch"
        assert bool(((dec_bits == bits) | bad).all())
        assert bool((dec[r, c].double() + d32.double() == w[r, c].double()).all())
    return Wc, Ent, Scale, int(r.numel()), cap


def pack_g(w, S, kts=1):
    """[N, K] bf16 -> wgc_kernel's (Wc uint8 [N/64][K/64][4 warps][3][32][16], Ent int32 [N/64 * S][64][2],
    Scale f32 [N/16]), or None if the weights don't fit. pack_x's 12-bit format (natural k order, one
    16-row tile per warp); the corrections regrouped by block (64 rows, split s of K)."""
    n, k = w.shape
    if n % 64 or k % 64:
        return None
    pk = pack_x(w, 1, k // 16, 1, perm=False)
    if pk is None:
        return None
    wc, ent, scale = pk
    T, dev = n // 16, w.device
    wc = wc.view(n // 64, 4, k // 64, 3, 32, 16).permute(0, 2, 1, 3, 4, 5).contiguous()
    wc = _requant(wc)  # cq_decode's planes
    if wc is None:
        return None
    e = ent[:T * 128].view(T, 64, 2)
    tt, slot = (e[..., 0] >= 0).nonzero(as_tuple=True)
    ex = e[tt, slot, 0]
    col, row, dl = ex & 0xFFFF, tt * 16 + (ex >> 16), e[tt, slot, 1]
    kt_end = torch.tensor([(s + 1) * (k // 64 // kts) // S * kts for s in range(S)], device=dev)  # split s: k tiles below
    blk = (row // 64) * S + torch.searchsorted(kt_end, col // 64, right=True)
    rl = row % 64
    order = torch.argsort(blk * 65536 + rl, stable=True)
    nblk = (n // 64) * S
    cnt = torch.bincount(blk, minlength=nblk)
    if blk.numel() and int(cnt.max()) > 64:
        return None
    eoff = torch.zeros(nblk + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.cumsum(cnt, 0)
    bs = blk[order]
    pos = torch.arange(bs.numel(), device=dev) - eoff[bs]
    E = torch.zeros(nblk * 64, 2, dtype=torch.int32, device=dev)
    E[:, 0] = -1
    if blk.numel():
        # the first entry of each run of one row's entries holds the run length (bits 22..28)
        key = bs * 64 + rl[order]
        _, rcnt = torch.unique_consecutive(key, return_counts=True)
        first = torch.cumsum(rcnt, 0) - rcnt
        run = torch.zeros_like(key)
        run[first] = rcnt
        E[bs * 64 + pos] = torch.stack([(col[order] | (rl[order] << 16) | (run << 22)).int(), dl[order].int()], -1)
    return wc, E.contiguous(), scale


def pack_x(w, tpw, kb, nw, perm=True):
    """[N, K] bf16 -> cx_kernel's (Wc uint8 [G][S][NW][NC][tpw][3][32][16], Ent int32 (entries [G*S][64][2] then
    Rinfo [G*S][tpw*16]), Scale f32 [T]), or None if the weights don't fit the format. Same 12-bit format as
    pack_c, over the k order of _kperm. Checks that decoding plus corrections gives W back bit for bit."""
    n, k = w.shape
    T, KT = n // 16, k // 16
    S, G = KT // kb, T // tpw
    NC = kb // nw // 4
    assert KT % kb == 0 and kb % (4 * nw) == 0 and T % tpw == 0 and k <= 65536 and tpw * 16 <= 256
    dev = w.device
    idx = (_kperm(k) if perm else torch.arange(k)).to(dev)
    wv = w[:, idx].contiguous()  # column v of wv is column idx[v] of w
    bits = wv.view(torch.int16).int() & 0xFFFF
    e = (bits >> 7) & 0xFF
    et = e.view(T, 16 * k)
    emax = et.max(-1).values
    eb, best = None, None
    for d in range(15, 19):  # per tile: the 16-exponent window with the fewest misses
        c = (emax - d).clamp(1, 239)
        cnt = ((et < c[:, None]) | (et > c[:, None] + 15)).sum(-1)
        if eb is None:
            eb, best = c, cnt
        else:
            eb = torch.where(cnt < best, c, eb)
            best = torch.minimum(cnt, best)
    ebr = eb.repeat_interleave(16)[:, None]
    bad = (e < ebr) | (e > ebr + 15)
    code = (e - ebr).clamp(0, 15)
    sm = ((bits >> 8) & 0x80) | (bits & 0x7F)
    dec_bits = (bits & 0x8000) | ((ebr + code) << 7) | (bits & 0x7F)
    dec = _i16(dec_bits).view(torch.bfloat16)
    r, cv = bad.nonzero(as_tuple=True)
    delta = wv[r, cv].double() - dec[r, cv].double()
    d32 = delta.float()
    if not (bool((d32.double() == delta).all()) and bool(torch.isfinite(d32).all())):
        return None
    g = (r // 16) // tpw
    sk = (cv // 16) // kb
    blk = g * S + sk
    rowl = r - g * tpw * 16
    order = torch.argsort(blk * 65536 + rowl, stable=True)  # by block, then row (the kernel sums row runs)
    ent = torch.stack([(idx[cv] | (rowl << 16)).int(), d32.view(torch.int32)], -1)[order]
    nblk = G * S
    cnt = torch.bincount(blk, minlength=nblk)
    if r.numel() and int(cnt.max()) > 64:
        return None
    eoff = torch.zeros(nblk + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.cumsum(cnt, 0)
    bs = blk[order]
    pos = torch.arange(bs.numel(), device=dev) - eoff[bs]
    Ent = torch.zeros(nblk * 64, 2, dtype=torch.int32, device=dev)
    Ent[:, 0] = -1
    rows = tpw * 16
    rfirst = torch.full((nblk * rows,), 1 << 30, dtype=torch.int64, device=dev)
    rcnt = torch.zeros(nblk * rows, dtype=torch.int64, device=dev)
    if r.numel():
        Ent[bs * 64 + pos] = ent
        key = bs * rows + rowl[order]
        rfirst.scatter_reduce_(0, key, pos, reduce="amin")
        rcnt = torch.bincount(key, minlength=nblk * rows)
    rinfo = torch.where(rcnt > 0, rfirst | (rcnt << 8), torch.zeros_like(rcnt)).to(torch.int32)
    Ent = torch.cat([Ent.flatten(), rinfo]).contiguous()

    def chunked(t):  # [N, K] -> [G][S][NW][NC][tpw][4][32][8]
        return _frag(t).reshape(G, tpw, S, nw, NC, 4, 32, 8).permute(0, 2, 3, 4, 1, 5, 6, 7)
    smc = chunked(sm).to(torch.uint8)
    nib = _nibword(chunked(code).long())  # [..., 4, 32]
    slot0 = torch.cat([smc[..., 0, :, :], smc[..., 1, :, :]], -1)
    slot1 = torch.cat([smc[..., 2, :, :], smc[..., 3, :, :]], -1)
    slot2 = nib.transpose(-1, -2).contiguous().view(torch.uint8)  # [..., 32, 16]
    Wc = torch.stack([slot0, slot1, slot2], -3).contiguous()  # [G][S][NW][NC][tpw][3][32][16]
    Scale = torch.pow(2.0, (eb - 112).double()).float().contiguous()
    # decode(encode(W)) + corrections == W, bit for bit
    words = Wc.view(torch.int32)  # [..., 3, 32, 4]
    smw = torch.stack([words[..., 0, :, 0:2], words[..., 0, :, 2:4], words[..., 1, :, 0:2], words[..., 1, :, 2:4]], -3)
    nbw = words[..., 2, :, :].transpose(-1, -2)  # [..., 4, 32]
    kd = _decword(smw, nbw)  # [..., 4, 32, 8]: W * 2^(112 - eb)
    ebt = eb.view(G, tpw)[:, None, None, None, :, None, None, None]
    kd = (kd & 0x807F) | ((((kd >> 7) & 0xFF) - 112 + ebt) << 7)
    if not bool((kd == chunked(dec_bits)).all()):
        return None
    if not bool(((dec_bits == bits) | bad).all()):
        return None
    if not bool((dec[r, cv].double() + d32.double() == wv[r, cv].double()).all()):
        return None
    return Wc, Ent, Scale


def _requant(Wc):
    """pack_x's 12-bit chunks [..., 3, 32, 16] -> pack_y's planes (cy_decode / cq_decode), or None. Checks the new
    decode against the old one bit for bit."""
    sh = Wc.shape
    words = Wc.view(torch.int32)  # [..., 3, 32, 4]
    smw = torch.stack([words[..., 0, :, 0:2], words[..., 0, :, 2:4], words[..., 1, :, 0:2], words[..., 1, :, 2:4]], -3)
    kd = _decword(smw, words[..., 2, :, :].transpose(-1, -2))  # [..., 4 fragments, 32, 8]
    sg, c, mn = (kd >> 15) & 1, ((kd >> 7) & 0xFF) - 112, kd & 0x7F
    if not bool(((c >= 0) & (c < 16)).all()):
        return None
    lb = ((c & 1) << 7) | mn
    h = c >> 1
    nb = sum(((h[..., j] & 7) | (sg[..., j] << 7) | ((h[..., 4 + j] & 7) << 4) | (sg[..., 4 + (j - 1) % 4] << 3)) << (8 * j)
             for j in range(4))  # [..., 4, 32]
    lw = torch.stack([lb[..., 0] | (lb[..., 1] << 8) | (lb[..., 2] << 16) | (lb[..., 3] << 24),
                      lb[..., 4] | (lb[..., 5] << 8) | (lb[..., 6] << 16) | (lb[..., 7] << 24)], -1)  # [..., 4, 32, 2]
    o = torch.stack([torch.cat([lw[..., 0, :, :], lw[..., 1, :, :]], -1), torch.cat([lw[..., 2, :, :], lw[..., 3, :, :]], -1),
                     nb.transpose(-1, -2)], -3)  # [..., 3, 32, 4], 0..2^32 - 1
    nbx = o[..., 2, :, :].transpose(-1, -2)
    rot = ((nbx >> 4) | (nbx << 28)) & 0xFFFFFFFF
    ha, hb = (nbx & 0x87878787) | 0x38383838, (rot & 0x87878787) | 0x38383838
    lwx = torch.stack([o[..., 0, :, 0:2], o[..., 0, :, 2:4], o[..., 1, :, 0:2], o[..., 1, :, 2:4]], -3)
    dec = torch.stack([((((ha if e < 4 else hb) >> (8 * (e % 4))) & 0xFF) << 8) | ((lwx[..., e // 4] >> (8 * (e % 4))) & 0xFF)
                       for e in range(8)], -1)
    if not bool((dec == kd).all()):
        return None
    return (((o + (1 << 31)) % (1 << 32)) - (1 << 31)).to(torch.int32).contiguous().view(torch.uint8).view(sh)


def pack_y(w, tpw, nw, cap=128, perm=True):
    """[N, K] bf16 -> cy_kernel's (Wc uint8 [G][S][NW][tpw][3][32][16], Ent int32 [G][cap][2], Scale f32 [T]) or None.
    pack_x's 12-bit codes (k16 stages of NW * 4 steps, one chunk per warp), re-laid out per lane and A fragment as
    two planes of (code & 1) << 7 | mantissa bytes and one of sign | code >> 1 nibbles (the kq decode); the entries
    of each block's stages gathered into one list. Checks the new decode against pack_x's bit for bit."""
    pk = pack_x(w, tpw, nw * 4, nw, perm)
    if pk is None:
        return None
    Wc, Ent, Scale = pk
    Wy = _requant(Wc)
    if Wy is None:
        return None
    n, k = w.shape
    G, S = n // 16 // tpw, (k // 16) // (nw * 4)
    e = Ent[: G * S * 64 * 2].view(G, S * 64, 2)
    valid = e[..., 0] >= 0
    cnt = valid.sum(-1)
    if int(cnt.max()) > cap:
        return None
    order = torch.argsort((~valid).int(), dim=-1, stable=True)  # each block's entries first
    eg = torch.gather(e, 1, order[..., None].expand(-1, -1, 2))[:, :cap]
    if eg.shape[1] < cap:
        eg = torch.cat([eg, eg.new_zeros(G, cap - eg.shape[1], 2)], 1)
    pos = torch.arange(cap, device=w.device)[None, :]
    eg = torch.where((pos < cnt[:, None])[..., None], eg, torch.tensor([-1, 0], dtype=torch.int32, device=w.device))
    return Wy, eg.contiguous(), Scale


def pack_fr(w, ng, nw, cap=128):
    """[N, K] bf16 -> fr_kernel's (Wp uint8 [S][G][NW][NG][3][32][16], Ent int32 [G][cap][2], Scale f32 [N]) or None.
    Per-row 16-exponent window (pack_kq's), 12-bit codes laid out per lane as B fragments: unit (8-row group, 8 k16
    steps) = two planes of low bytes (wa, wb of decodes v, v + 1) and one of sign | code >> 1 nibbles. Checks the
    kernel's decode (emulated) plus the corrections reproduce W bit for bit."""
    n, k = w.shape
    rows, kst = ng * 8, nw * 128
    if n % rows or k % kst or k > 65536:
        return None
    G, S = n // rows, k // kst
    dev = w.device
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    e = (bits >> 7) & 0xFF
    emax = e.max(-1).values
    eb, best = None, None
    for d in range(13, 20):  # per row: the 16-exponent window [eb, eb + 15] with the fewest misses
        c = (emax - d).clamp(1, 239)
        cnt = ((e < c[:, None]) | (e > c[:, None] + 15)).sum(-1)
        if eb is None:
            eb, best = c, cnt
        else:
            eb = torch.where(cnt < best, c, eb)
            best = torch.minimum(cnt, best)
    bad = (e < eb[:, None]) | (e > eb[:, None] + 15)
    code = (e - eb[:, None]).clamp(0, 15)
    sg = (bits >> 15) & 1
    m7 = bits & 0x7F
    lb = ((code & 1) << 7) | m7
    c1 = code >> 1
    dec_bits = (bits & 0x8000) | ((eb[:, None] + code) << 7) | m7
    dec = _i16(dec_bits).view(torch.bfloat16)
    r, cc = bad.nonzero(as_tuple=True)
    delta = w[r, cc].double() - dec[r, cc].double()
    d32 = delta.float()
    if not (bool((d32.double() == delta).all()) and bool(torch.isfinite(d32).all())):
        return None
    # k = ((s NW + warp) 8 + 2 v + p) 16 + half 8 + q 2 + h; row = g rows + grp 8 + g8
    sh = (G, ng, 8, S, nw, 2, 2, 2, 2, 4, 2)  # G, grp, g8, S, warp, sl, vl, p, half, q, h
    low = lb.view(sh).permute(3, 0, 4, 1, 5, 2, 9, 6, 8, 7, 10).reshape(S, G, nw, ng, 2, 32, 16)
    perm = (3, 0, 4, 1, 2, 9, 5, 6, 8, 7, 10)  # S, G, warp, grp, g8, q, sl, vl, half, p, h
    C = c1.view(sh).permute(*perm).reshape(S, G, nw, ng, 32, 4, 2, 4)  # [.., lane, v, half, j]
    Sb = sg.view(sh).permute(*perm).reshape(S, G, nw, ng, 32, 4, 2, 4)
    nbb = C[..., 0, :] | (torch.roll(Sb[..., 1, :], 1, -1) << 3) | (C[..., 1, :] << 4) | (Sb[..., 0, :] << 7)
    nbb = nbb.to(torch.uint8).reshape(S, G, nw, ng, 1, 32, 16)
    Wp = torch.cat([low.to(torch.uint8), nbb], 4).contiguous()
    # decode check (torch emulation of the kernel's cy_decode on this layout)
    words = Wp[:, :, :, :, 2].contiguous().view(torch.int32).long() & 0xFFFFFFFF  # [S,G,nw,ng,32,4 v]
    rot = ((words >> 4) | (words << 28)) & 0xFFFFFFFF
    HA = (words & 0x87878787) | 0x38383838
    HB = (rot & 0x87878787) | 0x38383838
    hi = torch.stack([torch.stack([(H >> (8 * j)) & 0xFF for j in range(4)], -1) for H in (HA, HB)], -2)  # [..,32,v,half,j]
    lo = Wp[:, :, :, :, :2].long().view(S, G, nw, ng, 2, 32, 2, 2, 4).permute(0, 1, 2, 3, 5, 4, 6, 7, 8)
    lo = lo.reshape(S, G, nw, ng, 32, 4, 2, 4)
    kd = (hi << 8) | lo
    kd = kd.view(S, G, nw, ng, 8, 4, 2, 2, 2, 2, 2)  # S, G, warp, grp, g8, q, sl, vl, half, p, h
    kd = kd.permute(1, 3, 4, 0, 2, 6, 7, 9, 8, 5, 10).reshape(n, k)
    kd = (kd & 0x807F) | ((((kd >> 7) & 0xFF) - 112 + eb[:, None].long()) << 7)
    if not bool((kd == dec_bits.long()).all()):
        return None
    if not bool(((dec_bits == bits) | bad).all()):
        return None
    blk, rl = r // rows, r % rows
    cnt = torch.bincount(blk, minlength=G)
    if r.numel() and int(cnt.max()) > cap:
        return None
    order = torch.argsort(blk, stable=True)
    eoff = torch.zeros(G + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.cumsum(cnt, 0)
    bs = blk[order]
    pos = torch.arange(bs.numel(), device=dev) - eoff[bs]
    Ent = torch.zeros(G * cap, 2, dtype=torch.int32, device=dev)
    Ent[:, 0] = -1
    if r.numel():
        Ent[bs * cap + pos] = torch.stack([(cc | (rl << 16)).int(), d32.view(torch.int32)], -1)[order]
    Scale = torch.pow(2.0, (eb - 112).double()).float().contiguous()
    return Wp.view(S, -1), Ent, Scale


def pack_kq(w, T, NR, cap=32):
    """[N, K] bf16 -> (Wq uint8 [N/NR][J][3][T][16], Ent int32 [N/NR][cap][2], Scale f32 [N]) or None.
    Checks decode(encode(W)) + corrections == W bit for bit."""
    n, k = w.shape
    upr = k // 32
    if k % 32 or n % NR or not (upr % T == 0 or T % upr == 0) or upr % 32:
        return None
    J = NR * upr // T
    dev = w.device
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    e = (bits >> 7) & 0xFF
    emax = e.max(-1).values
    eb, best = None, None
    for d in range(13, 20):  # per row: the 16-exponent window [eb, eb + 15] with the fewest misses
        c = (emax - d).clamp(1, 239)
        cnt = ((e < c[:, None]) | (e > c[:, None] + 15)).sum(-1)
        if eb is None:
            eb, best = c, cnt
        else:
            eb = torch.where(cnt < best, c, eb)
            best = torch.minimum(cnt, best)
    bad = (e < eb[:, None]) | (e > eb[:, None] + 15)
    code = (e - eb[:, None]).clamp(0, 15)
    s = (bits >> 15) & 1
    m7 = bits & 0x7F
    lb = ((code & 1) << 7) | m7  # [N, K]
    hb = (s << 7) | 0x38 | (code >> 1)  # [N, K]
    dec_bits = (bits & 0x8000) | ((eb[:, None] + code) << 7) | m7
    dec = _i16(dec_bits).view(torch.bfloat16)
    r, cc = bad.nonzero(as_tuple=True)
    delta = w[r, cc].double() - dec[r, cc].double()
    d32 = delta.float()
    if not (bool((d32.double() == delta).all()) and bool(torch.isfinite(d32).all())):
        return None
    # N plane: per 8 weights (local 0..7) a word; byte b bits 7,2,1,0 = hb(b) bits 7,2,1,0;
    # byte b bits 6,5,4 = hb(4+b) bits 2,1,0; byte (b+1)%4 bit 3 = hb(4+b) bit 7.
    h8 = hb.view(n, k // 8, 8).long()
    nw = torch.zeros(n, k // 8, dtype=torch.long, device=dev)
    for b in range(4):
        ha, hbb = h8[..., b], h8[..., 4 + b]
        byte = (ha & 0x87) | ((hbb & 0x7) << 4)
        nw |= byte << (8 * b)
        nw |= ((hbb >> 7) & 1) << (8 * ((b + 1) % 4) + 3)
    nwi = (nw - ((nw >> 31) << 32)).to(torch.int32)  # [N, K/8]
    lplane = lb.to(torch.uint8).view(n, upr, 32)  # unit: 32 bytes -> 2 uint4
    nplane = nwi.view(n, upr, 4).contiguous().view(torch.uint8).view(n, upr, 16)
    units = torch.cat([lplane, nplane], -1).view(n, upr, 3, 16)  # [N][UPR][3][16]
    # block b, thread t, unit j: flat unit id within block = t + T j -> row = id // upr, ku = id % upr
    nb_ = n // NR
    blk_units = units.view(nb_, NR * upr, 3, 16)
    Wq = blk_units.view(nb_, J, T, 3, 16).permute(0, 1, 3, 2, 4).contiguous()
    # decode check (torch emulation of the kernel)
    words = nwi.long() & 0xFFFFFFFF
    rot = ((words >> 4) | (words << 28)) & 0xFFFFFFFF
    HA = (words & 0x87878787) | 0x38383838
    HB = (rot & 0x87878787) | 0x38383838
    hdec = torch.stack([(HA >> (8 * b)) & 0xFF for b in range(4)] + [(HB >> (8 * b)) & 0xFF for b in range(4)], -1)
    kd = (hdec.view(n, k) << 8) | lb.long()
    kd = (kd & 0x807F) | ((((kd >> 7) & 0xFF) - 112 + eb[:, None].long()) << 7)
    if not bool((kd == dec_bits.long()).all()):
        return None
    if not bool(((dec_bits == bits) | bad).all()):
        return None
    blk = r // NR
    rl = r % NR
    cnt = torch.bincount(blk, minlength=nb_)
    if r.numel() and int(cnt.max()) > cap:
        return None
    order = torch.argsort(blk, stable=True)
    eoff = torch.zeros(nb_ + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.cumsum(cnt, 0)
    bs = blk[order]
    pos = torch.arange(bs.numel(), device=dev) - eoff[bs]
    Ent = torch.zeros(nb_ * cap, 2, dtype=torch.int32, device=dev)
    Ent[:, 0] = -1
    if r.numel():
        Ent[bs * cap + pos] = torch.stack([(cc | (rl << 16)).int(), d32.view(torch.int32)], -1)[order]
    Scale = torch.pow(2.0, (eb - 112).double()).float().contiguous()
    return Wq, Ent, Scale, int(r.numel()), int(cnt.max()) if r.numel() else 0

