# okc: problem=muse_bf16_proj
"""Small-m projections as a CUDA-core weight-streaming GEMV (one launch per shape).

- m == 1 (BF16, and the router with its FP32 weights read directly, exact FP32 FMAs): each block
  owns R output rows per row group; its threads split K, stream the weights with 16-byte
  no-L1-allocate loads, keep x chunks in registers across the R rows, and reduce with warp
  shuffles + shared memory. No split-K atomics, no memset, no second launch.
- qkv_gate / o / unpooler at 2 <= m <= 8: tensor-core GEMV (mma.sync m16n8k16, weight rows as A,
  tokens as B, K permuted identically on both so every load is 16 contiguous bytes; warps split K,
  smem reduce, one launch).
- router 2 <= m <= 32, and some BF16 shapes at 2 <= m <= 32: Triton tensor-core tiles (router hi/lo split in
  registers, FP32 accumulation), split-K reduced in-kernel by the last CTA.
- everything else: cuBLAS (router m > 32: BF16 hi + lo split with FP32 accumulation).
"""

from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

import torch
import torch.cuda.tunable as tunable
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
from triton.tools.tensor_descriptor import TensorDescriptor


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 ld_stream(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float2 bf2f(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

template <int MM, bool F32, int R, int TPR, int K, bool OUTF32, int TH, int UJX>
__global__ void __launch_bounds__(TH) gemv_kernel(const __nv_bfloat16* __restrict__ x,
                                                   const void* __restrict__ w,
                                                   void* __restrict__ out, int m, int N) {
    constexpr int VEC = F32 ? 4 : 8;
    constexpr int CPR = K / VEC;
    constexpr int J = CPR / TPR;
    static_assert(J >= 1 && CPR % TPR == 0, "bad tiling");
    constexpr int G = TH / TPR;
    constexpr int WPG = TPR / 32;
    const int tid = threadIdx.x;
    const int g = tid / TPR;
    const int t = tid % TPR;
    const int row0 = (blockIdx.x * G + g) * R;

    float acc[R][MM];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < MM; ++i) acc[r][i] = 0.f;

    const char* wb = reinterpret_cast<const char*>(w);
    constexpr int UJ = (J < UJX) ? J : UJX;
#pragma unroll 1
    for (int j0 = 0; j0 < J; j0 += UJ) {
        uint4 wv[UJ][R];
#pragma unroll
        for (int u = 0; u < UJ; ++u)
#pragma unroll
            for (int r = 0; r < R; ++r)
                wv[u][r] = ld_stream(wb + ((size_t)(row0 + r) * CPR + (size_t)(j0 + u) * TPR + t) * 16);
#pragma unroll
        for (int u = 0; u < UJ; ++u) {
            const int c = (j0 + u) * TPR + t;
#pragma unroll
            for (int i = 0; i < MM; ++i) {
                if (MM > 1 && i >= m) break;
                if (F32) {
                    uint2 xv = *reinterpret_cast<const uint2*>(x + (size_t)i * K + c * 4);
                    float2 x01 = bf2f(xv.x), x23 = bf2f(xv.y);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][i];
                        a = fmaf(__uint_as_float(wv[u][r].x), x01.x, a);
                        a = fmaf(__uint_as_float(wv[u][r].y), x01.y, a);
                        a = fmaf(__uint_as_float(wv[u][r].z), x23.x, a);
                        a = fmaf(__uint_as_float(wv[u][r].w), x23.y, a);
                        acc[r][i] = a;
                    }
                } else {
                    uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)i * K + c * 8);
                    float2 x0 = bf2f(xv.x), x1 = bf2f(xv.y), x2 = bf2f(xv.z), x3 = bf2f(xv.w);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float2 w0 = bf2f(wv[u][r].x), w1 = bf2f(wv[u][r].y), w2 = bf2f(wv[u][r].z), w3 = bf2f(wv[u][r].w);
                        float a = acc[r][i];
                        a = fmaf(w0.x, x0.x, a); a = fmaf(w0.y, x0.y, a);
                        a = fmaf(w1.x, x1.x, a); a = fmaf(w1.y, x1.y, a);
                        a = fmaf(w2.x, x2.x, a); a = fmaf(w2.y, x2.y, a);
                        a = fmaf(w3.x, x3.x, a); a = fmaf(w3.y, x3.y, a);
                        acc[r][i] = a;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < MM; ++i) {
            float v = acc[r][i];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][i] = v;
        }
    __shared__ float red[TH / 32][R * MM];
    const int warp = tid / 32, lane = tid % 32;
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int i = 0; i < MM; ++i) red[warp][r * MM + i] = acc[r][i];
    }
    __syncthreads();
    for (int q = t; q < R * MM; q += TPR) {
        const int r = q / MM, i = q % MM;
        if (i >= m) continue;
        float s = 0.f;
#pragma unroll
        for (int ww = 0; ww < WPG; ++ww) s += red[g * WPG + ww][q];
        const size_t o = (size_t)i * N + row0 + r;
        if (OUTF32) reinterpret_cast<float*>(out)[o] = s;
        else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16(s);
    }
}

#define LAUNCH(MM, F32, R, TPR, K, OUTF32)                                                        \
    if (mm == MM && f32 == F32 && r == R && tpr == TPR && k == K) {                               \
        constexpr int TH = TPR > 256 ? TPR : 256, UJ = TPR > 256 ? 2 : 4;                        \
        constexpr int G = TH / TPR;                                                               \
        TORCH_CHECK(n % (G * R) == 0);                                                            \
        gemv_kernel<MM, F32, R, TPR, K, OUTF32, TH, UJ><<<n / (G * R), TH, 0, stream>>>(          \
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr(), out.data_ptr(),   \
            m, n);                                                                                \
        return;                                                                                   \
    }

void gemv(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t mm, int64_t r, int64_t tpr) {
    const int m = x.size(0), k = x.size(1), n = out.size(1);
    const bool f32 = w.scalar_type() == torch::kFloat32;
    auto stream = at::cuda::getCurrentCUDAStream();
    LAUNCH(1, false, 1, 512, 8192, false)
    LAUNCH(1, false, 2, 128, 1024, false)
    LAUNCH(1, false, 1, 128, 4096, false)
    LAUNCH(1, true, 1, 512, 8192, true)
    TORCH_CHECK(false, "no gemv instantiation");
}

// Router m=1: rr<1, 1, 1024> from chenwainuo/okc muse_bf16_proj/submission.py (Apache License 2.0), kernel body
__device__ __forceinline__ uint4 rr_gnc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
template <int M, int R, int NT = 512>
__global__ void __launch_bounds__(NT) rr(const float4* W, const __nv_bfloat16* x, float* out, int m, int N, int K) {
  __shared__ float red[NT / 32][R * M];
  const int t = threadIdx.x, lane = t & 31, w = t >> 5, K4 = K >> 2, row0 = blockIdx.x * R;
  constexpr int NI = 2048 / NT;
  float4 wv[R][NI];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int i = 0; i < NI; i++) { const uint4 u = rr_gnc(W + (size_t)(row0 + r) * K4 + t + i * NT); wv[r][i] = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)); }
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int q = 0; q < M; q++) acc[r][q] = 0.f;
#pragma unroll
  for (int i = 0; i < NI; i++)
#pragma unroll
    for (int q = 0; q < M; q++) {
      if (q < m) {
        const uint2 xv = __ldg((const uint2*)(x + (size_t)q * K) + t + i * NT);
        const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)&xv.x), b = __bfloat1622float2(*(const __nv_bfloat162*)&xv.y);
#pragma unroll
        for (int r = 0; r < R; r++) acc[r][q] = fmaf(wv[r][i].w, b.y, fmaf(wv[r][i].z, b.x, fmaf(wv[r][i].y, a.y, fmaf(wv[r][i].x, a.x, acc[r][q]))));
      }
    }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int q = 0; q < M; q++) {
      float v = acc[r][q];
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (lane == 0) red[w][r * M + q] = v;
    }
  __syncthreads();
  if (t < R * M && t % M < m) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; i++) v += red[i][t];
    out[(size_t)(t % M) * N + row0 + t / M] = v;
  }
}
void rr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m == 1 && K == 8192 && w.scalar_type() == torch::kFloat32 && w.is_contiguous() && x.is_contiguous());
  auto st = at::cuda::getCurrentCUDAStream();
  rr<1, 1, 1024><<<N, 1024, 0, st>>>((const float4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), m, N, K);
}

template <int MT, int K, int U, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 512 / (WARPS * 32)) mma_gemv_kernel(const __nv_bfloat16* __restrict__ x,
                                                       const __nv_bfloat16* __restrict__ w,
                                                       __nv_bfloat16* __restrict__ out, int m, int N) {
    constexpr int KW = K / WARPS;
    constexpr int NC = KW / 32;
    static_assert(NC % U == 0, "bad unroll");
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane >> 2, q = lane & 3;
    const int row0 = blockIdx.x * 16;
    const __nv_bfloat16* wa = w + (size_t)(row0 + g) * K + warp * KW + 8 * q;
    const __nv_bfloat16* wb = wa + (size_t)8 * K;
    float acc[MT][4];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    bool tok_ok[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) tok_ok[t] = (t * 8 + g) < m;
#pragma unroll 1
    for (int c0 = 0; c0 < NC; c0 += U) {
        uint4 A[U], B[U], X[U][MT];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            A[u] = ld_stream(wa + (c0 + u) * 32);
            B[u] = ld_stream(wb + (c0 + u) * 32);
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int t = 0; t < MT; ++t)
                X[u][t] = tok_ok[t] ? *reinterpret_cast<const uint4*>(x + (size_t)(t * 8 + g) * K + warp * KW + (c0 + u) * 32 + 8 * q)
                                    : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
                             : "r"(A[u].x), "r"(B[u].x), "r"(A[u].y), "r"(B[u].y), "r"(X[u][t].x), "r"(X[u][t].y));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
                             : "r"(A[u].z), "r"(B[u].z), "r"(A[u].w), "r"(B[u].w), "r"(X[u][t].z), "r"(X[u][t].w));
            }
    }
    __shared__ float red[WARPS][MT][16][8];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        red[warp][t][g][2 * q] = acc[t][0];
        red[warp][t][g][2 * q + 1] = acc[t][1];
        red[warp][t][g + 8][2 * q] = acc[t][2];
        red[warp][t][g + 8][2 * q + 1] = acc[t][3];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < MT * 128; idx += WARPS * 32) {
        const int t = idx / 128, r = (idx / 8) % 16, j = idx % 8;
        const int tok = t * 8 + j;
        if (tok >= m) continue;
        float s = 0.f;
#pragma unroll
        for (int ww = 0; ww < WARPS; ++ww) s += red[ww][t][r][j];
        out[(size_t)tok * N + row0 + r] = __float2bfloat16(s);
    }
}

#define MLAUNCH(MT, K, U, WARPS)                                                                   \
    if (mt == MT && k == K) {                                                                     \
        mma_gemv_kernel<MT, K, U, WARPS><<<n / 16, WARPS * 32, 0, stream>>>(                                    \
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),                                 \
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),                                 \
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, n);                              \
        return;                                                                                   \
    }

void mma_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
    const int m = x.size(0), k = x.size(1), n = out.size(1);
    const int mt = (m + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    MLAUNCH(1, 8192, 8, 8) MLAUNCH(1, 1024, 2, 16) MLAUNCH(1, 4096, 8, 8)
    TORCH_CHECK(false, "no mma_gemv instantiation");
}
"""

_CPP = ("void gemv(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t mm, int64_t r, int64_t tpr);\n"
        "void mma_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor out);")

@triton.jit
def _kernel(x_ptr, w_ptr, out_ptr, part_ptr, cnt_ptr,
            M, N, K,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
            SPLIT_K: tl.constexpr, GEMV: tl.constexpr, W_FP32: tl.constexpr, OUT_FP32: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k0 = tl.arange(0, BLOCK_K)
    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split

    if GEMV:
        acc = tl.zeros((BLOCK_N,), tl.float32)
        for k0 in range(k_start, k_start + k_per_split, BLOCK_K):
            offs_k = k0 + offs_k0
            xv = tl.load(x_ptr + offs_k).to(tl.float32)
            wv = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :], eviction_policy="evict_first").to(tl.float32)
            acc += tl.sum(wv * xv[None, :], axis=1)
        acc2 = acc[None, :]
        offs_m = tl.zeros((1,), tl.int32)
        mask_m = offs_m < M
    else:
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        acc2 = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for k0 in range(k_start, k_start + k_per_split, BLOCK_K):
            offs_k = k0 + offs_k0
            xv = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0)
            wv = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :], eviction_policy="evict_first")
            if W_FP32:
                hi = wv.to(tl.bfloat16)
                lo = (wv - hi.to(tl.float32)).to(tl.bfloat16)
                acc2 = tl.dot(xv, tl.trans(hi), acc2)
                acc2 = tl.dot(xv, tl.trans(lo), acc2)
            else:
                acc2 = tl.dot(xv, tl.trans(wv), acc2)

    if SPLIT_K == 1:
        if OUT_FP32:
            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc2, mask=mask_m[:, None])
        else:
            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc2.to(tl.bfloat16), mask=mask_m[:, None])
    else:
        M_pad = tl.num_programs(1) * BLOCK_M
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        if GEMV:
            rows = tl.zeros((1,), tl.int32)
        tl.store(part_ptr + (pid_k * M_pad + rows)[:, None] * N + offs_n[None, :], acc2)
        cidx = pid_n * tl.num_programs(1) + pid_m
        count = tl.atomic_add(cnt_ptr + cidx, 1, sem="acq_rel")
        if count == SPLIT_K - 1:
            if GEMV:
                total = tl.zeros((1, BLOCK_N), tl.float32)
            else:
                total = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            for s in range(SPLIT_K):
                total += tl.load(part_ptr + (s * M_pad + rows)[:, None] * N + offs_n[None, :], volatile=True)
            if OUT_FP32:
                tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], total, mask=mask_m[:, None])
            else:
                tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], total.to(tl.bfloat16), mask=mask_m[:, None])
            tl.atomic_xchg(cnt_ptr + cidx, 0)



_CUDA_B3 = r"""
#ifndef CUSCOPE_INIT
#define CUSCOPE_INIT()
#define CUSCOPE_BEGIN(t)
#define CUSCOPE_END(t)
#define CUSCOPE_MARK(t, p)
#define CUSCOPE_TILE(x, y)
#define CUSCOPE_FINISH()
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 ldw(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t c12h(uint32_t x) {
    return ((x & 0x08080808u) << 4) | (x & 0x07070707u) | 0x38383838u;
}
__device__ __forceinline__ void c12mma(float* c, const uint4& lo, const uint4& nb, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    const uint32_t h0 = c12h(nb.x), h1 = c12h(nb.x >> 4), h2 = c12h(nb.y), h3 = c12h(nb.y >> 4);
    mma(c, __byte_perm(lo.x, h0, 0x5140u), __byte_perm(lo.x, h0, 0x7362u), __byte_perm(lo.y, h1, 0x5140u), __byte_perm(lo.y, h1, 0x7362u), b0, b1);
    mma(c, __byte_perm(lo.z, h2, 0x5140u), __byte_perm(lo.z, h2, 0x7362u), __byte_perm(lo.w, h3, 0x5140u), __byte_perm(lo.w, h3, 0x7362u), b2, b3);
}
__device__ __forceinline__ uint4 ldn8(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return make_uint4(v.x, v.y, 0, 0);
}

#include <cooperative_groups.h>
template <int NT, int RW, bool ROUTER, int U, bool PIPE, bool C12 = false, bool CL = false>
__device__ __forceinline__ void gemv_body(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp,
                                                   void* __restrict__ out, int m, int n, int k, float* __restrict__ ws, int* __restrict__ cnt,
                                                   const uint8_t* __restrict__ nibp = nullptr, const int* __restrict__ poff = nullptr,
                                                   const int* __restrict__ pcol = nullptr, const float* __restrict__ pcorr = nullptr,
                                                   float scale = 1.f, int pcm = 0) {
    const int pc = pcm & 0xffff, pmode = pcm >> 16;
    CUSCOPE_INIT();
    CUSCOPE_BEGIN(1);
    constexpr int H = ROUTER ? 4 : 2;
    extern __shared__ float red[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, KW = blockDim.x >> 5;
    const int gq = lane >> 2, t = lane & 3;
    const int SS = k >> 5;
    const int chunk = SS / (gridDim.y * KW);
    const int ss0 = (blockIdx.y * KW + warp) * chunk;
    const int g0 = blockIdx.x * RW;
    const bool SPLIT = !CL && gridDim.y > 1;
    int4* sslot = reinterpret_cast<int4*>(red + KW * (RW * 16) * (NT * 8));
    if (C12 && !(pmode & 1) && blockIdx.y == 0 && threadIdx.x < RW * pc) {
        const int r = threadIdx.x / pc;
        const int4* sp = reinterpret_cast<const int4*>(poff) + (size_t)(g0 + r) * pc + threadIdx.x % pc;
        const unsigned sa = (unsigned)__cvta_generic_to_shared(sslot + threadIdx.x);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\ncp.async.commit_group;" :: "r"(sa), "l"(sp) : "memory");
    }

    if (CL && NT <= 2 && RW == 1) {
        if (blockIdx.y == 0 && threadIdx.x == 0) {
            const unsigned mb = (unsigned)__cvta_generic_to_shared(reinterpret_cast<float*>(sslot + RW * pc) +
                                                                   gridDim.y * KW * (RW * 16) * (NT * 8) + RW * pc * (NT * 8));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"((int)(gridDim.y - 1) * KW * 512 * NT) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
    float acc[RW][NT][4];
#pragma unroll
    for (int r = 0; r < RW; r++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[r][j][q] = 0.f;

    const uint4* wbase[RW];
#pragma unroll
    for (int r = 0; r < RW; r++) wbase[r] = C12 ? wp + ((size_t)(g0 + r) * SS + ss0) * 32 + lane
                                           : wp + ((size_t)(g0 + r) * SS + ss0) * (H * 32) + lane;
    const __nv_bfloat16* xb[NT];
    bool tv[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        int tok = j * 8 + gq;
        tv[j] = tok < m;
        xb[j] = x + (size_t)(tv[j] ? tok : 0) * k + ss0 * 32 + t * 8;
    }

    if (PIPE) {
    auto loadA = [&](uint4 (&A)[U][RW][H], uint4 (&B)[U][NT], int s) {
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int r = 0; r < RW; r++)
            {
                if (C12) {
                    const size_t e = (size_t)(wbase[r] - wp) + (size_t)(s + u) * 32;
                    A[u][r][0] = ldw(wp + e);
                    A[u][r][1] = ldn8(nibp + e * 8);
                } else {
#pragma unroll
                for (int h = 0; h < H; h++) A[u][r][h] = ldw(wbase[r] + (size_t)(s + u) * (H * 32) + h * 32);
                }
            }
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int j = 0; j < NT; j++) {
                if (tv[j]) B[u][j] = __ldg(reinterpret_cast<const uint4*>(xb[j] + (s + u) * 32));
                else B[u][j] = make_uint4(0, 0, 0, 0);
            }
    };
    auto comp = [&](uint4 (&A)[U][RW][H], uint4 (&B)[U][NT]) {
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int r = 0; r < RW; r++)
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (C12) {
                        c12mma(acc[r][j], A[u][r][0], A[u][r][1], B[u][j].x, B[u][j].y, B[u][j].z, B[u][j].w);
                    } else if (ROUTER) {
                        mma(acc[r][j], A[u][r][0].x, A[u][r][0].y, A[u][r][0].z, A[u][r][0].w, B[u][j].x, B[u][j].y);
                        mma(acc[r][j], A[u][r][1].x, A[u][r][1].y, A[u][r][1].z, A[u][r][1].w, B[u][j].x, B[u][j].y);
                        mma(acc[r][j], A[u][r][2].x, A[u][r][2].y, A[u][r][2].z, A[u][r][2].w, B[u][j].z, B[u][j].w);
                        mma(acc[r][j], A[u][r][3].x, A[u][r][3].y, A[u][r][3].z, A[u][r][3].w, B[u][j].z, B[u][j].w);
                    } else {
                        mma(acc[r][j], A[u][r][0].x, A[u][r][0].y, A[u][r][0].z, A[u][r][0].w, B[u][j].x, B[u][j].y);
                        mma(acc[r][j], A[u][r][1].x, A[u][r][1].y, A[u][r][1].z, A[u][r][1].w, B[u][j].z, B[u][j].w);
                    }
                }
    };
        uint32_t* xs = reinterpret_cast<uint32_t*>(reinterpret_cast<float*>(sslot + RW * pc) + gridDim.y * KW * (RW * 16) * (NT * 8));
        const bool pfx = CL && C12 && NT <= 2 && blockIdx.y == 0 && threadIdx.x < RW * pc;
        auto prefetch_x = [&]() {
            asm volatile("cp.async.wait_all;" ::: "memory");
            const int4 sl = sslot[threadIdx.x];
            if (sl.y < 0) return;
#pragma unroll
            for (int t2 = 0; t2 < NT * 8; t2++)
                if (t2 < m) {
                    const unsigned sa = (unsigned)__cvta_generic_to_shared(xs + threadIdx.x * (NT * 8) + t2);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sa), "l"(x + (size_t)t2 * k + (sl.x & ~1)) : "memory");
                }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        const int pfs = (chunk / 4) / (2 * U) * (2 * U);
        bool pfd = false;
        uint4 A0[U][RW][H], B0[U][NT], A1[U][RW][H], B1[U][NT];
        loadA(A0, B0, 0);
        int s = 0;
        for (; s + 2 * U <= chunk; s += 2 * U) {
            if (pfx && s == pfs) { prefetch_x(); pfd = true; }
            loadA(A1, B1, s + U);
            comp(A0, B0);
            if (s + 2 * U < chunk) loadA(A0, B0, s + 2 * U);
            comp(A1, B1);
        }
        if (s < chunk) comp(A0, B0);
        if (pfx && !pfd) prefetch_x();
    } else {
    for (int s = 0; s < chunk; s += U) {
        uint4 A[U][RW][H];
        uint4 B[U][NT];
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int r = 0; r < RW; r++)
#pragma unroll
                for (int h = 0; h < H; h++) A[u][r][h] = ldw(wbase[r] + (size_t)(s + u) * (H * 32) + h * 32);
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int j = 0; j < NT; j++) {
                if (tv[j]) B[u][j] = __ldg(reinterpret_cast<const uint4*>(xb[j] + (s + u) * 32));
                else B[u][j] = make_uint4(0, 0, 0, 0);
            }
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int r = 0; r < RW; r++)
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (ROUTER) {
                        mma(acc[r][j], A[u][r][0].x, A[u][r][0].y, A[u][r][0].z, A[u][r][0].w, B[u][j].x, B[u][j].y);
                        mma(acc[r][j], A[u][r][1].x, A[u][r][1].y, A[u][r][1].z, A[u][r][1].w, B[u][j].x, B[u][j].y);
                        mma(acc[r][j], A[u][r][2].x, A[u][r][2].y, A[u][r][2].z, A[u][r][2].w, B[u][j].z, B[u][j].w);
                        mma(acc[r][j], A[u][r][3].x, A[u][r][3].y, A[u][r][3].z, A[u][r][3].w, B[u][j].z, B[u][j].w);
                    } else {
                        mma(acc[r][j], A[u][r][0].x, A[u][r][0].y, A[u][r][0].z, A[u][r][0].w, B[u][j].x, B[u][j].y);
                        mma(acc[r][j], A[u][r][1].x, A[u][r][1].y, A[u][r][1].z, A[u][r][1].w, B[u][j].z, B[u][j].w);
                    }
                }
    }
    }

    CUSCOPE_END(1);
    constexpr int ROWS = RW * 16, TOKS = NT * 8;
    if (CL && NT <= 2 && RW == 1) {
        float* part = reinterpret_cast<float*>(sslot + RW * pc);
        const int rank = blockIdx.y, NP = gridDim.y * KW;
        const unsigned mb = (unsigned)__cvta_generic_to_shared(part + NP * (ROWS * TOKS) + RW * pc * TOKS);
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        const unsigned la = (unsigned)__cvta_generic_to_shared(part + (rank * KW + warp) * (ROWS * TOKS) + lane * 4);
        if (rank != 0) {
            unsigned ra, rm;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(la));
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rm) : "r"(mb));
#pragma unroll
            for(int j=0;j<NT;j++)
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                         :: "r"(ra+j*128*4), "f"(acc[0][j][0]), "f"(acc[0][j][1]), "f"(acc[0][j][2]), "f"(acc[0][j][3]), "r"(rm) : "memory");
            CUSCOPE_FINISH();
            return;
        }
        #pragma unroll
        for(int j=0;j<NT;j++)
            *reinterpret_cast<float4*>(part + warp * (ROWS * TOKS) + j*128 + lane*4) = make_float4(acc[0][j][0], acc[0][j][1], acc[0][j][2], acc[0][j][3]);
        if (C12) asm volatile("cp.async.wait_all;" ::: "memory");  // patch slots + prefetched x words
        __syncthreads();
        CUSCOPE_BEGIN(3);
        for (uint32_t done = 0; !done;)
            asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                         : "=r"(done) : "r"(mb) : "memory");
        CUSCOPE_END(3);
        CUSCOPE_BEGIN(6);
        const int nrow0 = g0 * 16;
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(part + NP * (ROWS * TOKS));
        for (int e = threadIdx.x; e < ROWS * TOKS; e += blockDim.x) {
            const int ln = (NT == 1 ? e : (e & 127)) >> 2, q = e & 3;
            const int row = (ln >> 2) + (q >> 1) * 8, tok = (NT == 1 ? 0 : (e / 128) * 8) + (ln & 3) * 2 + (q & 1);
            if (tok >= m) continue;
            const float* pp = part + e;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 4
            for (int c = 0; c < NP; c += 4) {
                a0 += pp[c * ROWS * TOKS]; a1 += pp[(c + 1) * ROWS * TOKS];
                a2 += pp[(c + 2) * ROWS * TOKS]; a3 += pp[(c + 3) * ROWS * TOKS];
            }
            float v = ((a0 + a1) + (a2 + a3)) * scale;
            const int4* gs = sslot;
            const uint32_t* xg = xw + tok;
            const int p1 = gs[row + 1].w;
            for (int p = gs[row].w; p < p1; p++) {
                const uint32_t w = xg[p * TOKS];
                v = fmaf(__uint_as_float((gs[p].x & 1) ? (w & 0xffff0000u) : (w << 16)), __int_as_float(gs[p].z), v);
            }
            reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * n + nrow0 + row] = __float2bfloat16(v);
        }
        CUSCOPE_END(6);
        CUSCOPE_FINISH();
        return;
    }
    float* my = red + warp * (ROWS * TOKS);
#pragma unroll
    for (int r = 0; r < RW; r++)
#pragma unroll
        for (int j = 0; j < NT; j++) {
            int row = r * 16 + gq, tok = j * 8 + t * 2;
            my[tok * ROWS + row] = acc[r][j][0];
            my[(tok + 1) * ROWS + row] = acc[r][j][1];
            my[tok * ROWS + row + 8] = acc[r][j][2];
            my[(tok + 1) * ROWS + row + 8] = acc[r][j][3];
        }
    __syncthreads();
    const int nrow0 = g0 * 16;
    if (C12) asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    const int nslot = (C12 && blockIdx.y == 0 && !(pmode & 2)) ? RW * pc : 0;
    if (CL) {
        cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
        float* part = reinterpret_cast<float*>(sslot + RW * pc);
        const int rank = blockIdx.y;
        float* dst = cl.map_shared_rank(part, 0) + rank * (ROWS * TOKS);
        const int lim = ROWS * (m < TOKS ? m : TOKS);
        for (int idx = threadIdx.x; idx < lim; idx += blockDim.x) {
            float v = 0.f;
            for (int w = 0; w < KW; w++) v += red[w * ROWS * TOKS + idx];
            dst[idx] = v;
        }
        cl.sync();
        if (rank != 0) return;
        for (int idx = threadIdx.x; idx < lim; idx += blockDim.x) {
            int tok = idx / ROWS, row = idx % ROWS;
            float v = 0.f;
            for (int c = 0; c < (int)gridDim.y; c++) v += part[c * ROWS * TOKS + idx];
            v *= scale;
            const int4* gs = sslot + (row >> 4) * pc;
            const int p1 = gs[(row & 15) + 1].w;
            for (int p = gs[row & 15].w; p < p1; p++)
                v = fmaf(__bfloat162float(x[(size_t)tok * k + gs[p].x]), __int_as_float(gs[p].z), v);
            reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * n + nrow0 + row] = __float2bfloat16(v);
        }
        return;
    }
    for (int idx = threadIdx.x; idx < ROWS * TOKS; idx += blockDim.x) {
        int tok = idx / ROWS, row = idx % ROWS;
        if (tok >= m) break;
        float v = 0.f;
        for (int w = 0; w < KW; w++) v += red[w * ROWS * TOKS + idx];
        if (C12) {
            v *= scale;
            if (nslot) {
                const int4* gs = sslot + (row >> 4) * pc;
                const int p1 = gs[(row & 15) + 1].w;
                for (int p = gs[row & 15].w; p < p1; p++)
                    v = fmaf(__bfloat162float(x[(size_t)tok * k + gs[p].x]), __int_as_float(gs[p].z), v);
            }
        }
        if (ROUTER || SPLIT) atomicAdd(ws + (size_t)tok * n + nrow0 + row, v);
        else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * n + nrow0 + row] = __float2bfloat16(v);
    }
    if (ROUTER || SPLIT) {
        __shared__ int s_last;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == (int)gridDim.y - 1;
        __syncthreads();
        if (s_last) {
            __threadfence();
            for (int idx = threadIdx.x; idx < ROWS * m; idx += blockDim.x) {
                int tok = idx / ROWS, row = idx % ROWS;
                size_t o = (size_t)tok * n + nrow0 + row;
                float v = atomicExch(ws + o, 0.f);
                if (ROUTER) reinterpret_cast<float*>(out)[o] = v;
                else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16(v);
            }
            if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
        }
    }
}
template <int NT, int RW, bool ROUTER, int U, bool PIPE, bool C12 = false, bool CL = false>
__global__ void __launch_bounds__(512) gemv_kernel(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp,
        void* __restrict__ out, int m, int n, int k, float* __restrict__ ws, int* __restrict__ cnt,
        const uint8_t* __restrict__ nibp = nullptr, const int* __restrict__ poff = nullptr, const int* __restrict__ pcol = nullptr,
        const float* __restrict__ pcorr = nullptr, float scale = 1.f, int pcm = 0) {
    gemv_body<NT, RW, ROUTER, U, PIPE, C12, CL>(x, wp, out, m, n, k, ws, cnt, nibp, poff, pcol, pcorr, scale, pcm);
}
template <int NT, int RW, int U>
__global__ void __launch_bounds__(128, NT == 1 ? 8 : 5) gemv_cl_kernel(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp, void* __restrict__ out, int m, int n, int k, float* __restrict__ ws, int* __restrict__ cnt, const uint8_t* __restrict__ nibp, const int* __restrict__ poff, const int* __restrict__ pcol, const float* __restrict__ pcorr, float scale, int pcm) {
    gemv_body<NT, RW, false, U, true, true, true>(x, wp, out, m, n, k, ws, cnt, nibp, poff, pcol, pcorr, scale, pcm);
}

template <int NT, int RW, int U>
void launch_c12(const torch::Tensor& x, const torch::Tensor& lo, const torch::Tensor& nib, const torch::Tensor& poff,
                const torch::Tensor& pcol, const torch::Tensor& pcorr, double scale, torch::Tensor& out, int64_t KW,
                int64_t KS, float* ws, int* cnt, int64_t PC) {
    const int m = x.size(0), k = x.size(1), n = out.size(1);
    if constexpr (RW == 1 && U == -2 && NT <= 2) if (KS < 0) {
        const int cs = -KS;
        int smem = KW * RW * 16 * NT * 8 * 4 + RW * (PC & 0xffff) * 16 + cs * KW * RW * 16 * NT * 8 * 4 + RW * (PC & 0xffff) * NT * 8 * 4 + 16;
        TORCH_CHECK(KW == 4, "cluster split-K entry is bounded for 4-warp CTAs");
        auto kc = NT == 1 ? gemv_cl_kernel<NT, RW, (U > 0 ? U : -U)> : gemv_kernel<NT, RW, false, (U > 0 ? U : -U), true, true, true>;
        static bool ini = false;
        if (!ini) { cudaFuncSetAttribute(kc, cudaFuncAttributeMaxDynamicSharedMemorySize, 128 * 1024);
                    cudaFuncSetAttribute(kc, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); ini = true; }
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(n / (16 * RW), cs); cfg.blockDim = dim3(KW * 32); cfg.dynamicSmemBytes = smem;
        cfg.stream = at::cuda::getCurrentCUDAStream();
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = cs; at[0].val.clusterDim.z = 1;
        cfg.attrs = at; cfg.numAttrs = 1;
        TORCH_CHECK(cudaLaunchKernelEx(&cfg, kc, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(lo.data_ptr()),
            out.data_ptr(), m, n, k, ws, cnt, nib.data_ptr<uint8_t>(), poff.data_ptr<int>(), pcol.data_ptr<int>(),
            pcorr.data_ptr<float>(), (float)scale, (int)PC) == cudaSuccess, "c12 cluster launch");
        return;
    }
    TORCH_CHECK(KS > 0, "cluster split-K is instantiated for RW=1, U=-2 only");
    dim3 grid(n / (16 * RW), KS);
    int smem = KW * RW * 16 * NT * 8 * 4 + RW * (PC & 0xffff) * 16;
    auto kern = gemv_kernel<NT, RW, false, (U > 0 ? U : -U), (U < 0), true>;
    static bool init = false;
    if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 128 * 1024); init = true; }
    kern<<<grid, KW * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(lo.data_ptr()),
        out.data_ptr(), m, n, k, ws, cnt, nib.data_ptr<uint8_t>(), poff.data_ptr<int>(), pcol.data_ptr<int>(),
        pcorr.data_ptr<float>(), (float)scale, (int)PC);
}

template <int NT, int RW, bool ROUTER, int U>
void launch_t(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, int m, int n, int k, int KW, int KS, float* ws, int* cnt) {
    dim3 grid(n / (16 * RW), KS);
    int smem = KW * RW * 16 * NT * 8 * 4;
    auto kern = gemv_kernel<NT, RW, ROUTER, (U > 0 ? U : -U), (U < 0)>;
    static bool init = false;
    if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 128 * 1024); init = true; }
    kern<<<grid, KW * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(wp.data_ptr()),
        out.data_ptr(), m, n, k, ws, cnt, nullptr, nullptr, nullptr, nullptr, 1.f, 0);
}

#include <cooperative_groups.h>
namespace cg = cooperative_groups;
template <int NT, int U, int MODE>
__global__ void __launch_bounds__(512) rkc(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp, float* __restrict__ out, int m) {
    constexpr int n = 256, k = 8192, SS = k / 32, TOKS = NT * 8;
    extern __shared__ float dsm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5; constexpr int KW = 16;
    float* red = dsm;
    float* slots = dsm + KW * 16 * TOKS;
    const int gq = lane >> 2, t = lane & 3;
    const int chunk = SS / (gridDim.y * KW);
    const int ss0 = (blockIdx.y * KW + warp) * chunk;
    const int g = blockIdx.x;
    
    const int rank = blockIdx.y;
    const int NP = KW * gridDim.y;
    float* part = MODE == 2 ? red : slots;
    const unsigned mb = (unsigned)__cvta_generic_to_shared(MODE == 2 ? red + NP * 16 * TOKS : slots + gridDim.y * 16 * TOKS);
    if (rank == 0 && threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
        int tx = (gridDim.y - 1) * 16 * TOKS * 4 * (MODE == 2 ? KW : 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(tx) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const uint4* wb = wp + ((size_t)g * SS + ss0) * 128 + lane;
    const __nv_bfloat16* xb[NT]; bool tv[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) { int tok = j * 8 + gq; tv[j] = tok < m; xb[j] = x + (size_t)(tv[j] ? tok : 0) * k + ss0 * 32 + t * 8; }
    for (int s = 0; s < chunk; s += U) {
        uint4 A[U][4], B[U][NT];
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int h = 0; h < 4; h++) A[u][h] = ldw(wb + (size_t)(s + u) * 128 + h * 32);
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int j = 0; j < NT; j++) B[u][j] = tv[j] ? __ldg(reinterpret_cast<const uint4*>(xb[j] + (s + u) * 32)) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int j = 0; j < NT; j++) {
                mma(acc[j], A[u][0].x, A[u][0].y, A[u][0].z, A[u][0].w, B[u][j].x, B[u][j].y);
                mma(acc[j], A[u][1].x, A[u][1].y, A[u][1].z, A[u][1].w, B[u][j].x, B[u][j].y);
                mma(acc[j], A[u][2].x, A[u][2].y, A[u][2].z, A[u][2].w, B[u][j].z, B[u][j].w);
                mma(acc[j], A[u][3].x, A[u][3].y, A[u][3].z, A[u][3].w, B[u][j].z, B[u][j].w);
            }
    }

    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (MODE == 2) {
        unsigned rm;
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rm) : "r"(mb));
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float* pp = part + (rank * KW + warp) * (16*TOKS) + j*128 + lane*4;
            if (rank) {
                unsigned ra, la=(unsigned)__cvta_generic_to_shared(pp);
                asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(la));
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" :: "r"(ra), "f"(acc[j][0]), "f"(acc[j][1]), "f"(acc[j][2]), "f"(acc[j][3]), "r"(rm) : "memory");
            } else *reinterpret_cast<float4*>(pp)=make_float4(acc[j][0],acc[j][1],acc[j][2],acc[j][3]);
        }
        if (rank) return;
        __syncthreads();
        for (uint32_t done=0; !done;)
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(mb) : "memory");
        for (int e=threadIdx.x;e<16*TOKS;e+=blockDim.x) {
            int j=e/128,ln=(e%128)>>2,q=e&3;
            int row=(ln>>2)+(q>>1)*8,tok=j*8+(ln&3)*2+(q&1);
            float a0=0,a1=0,a2=0,a3=0;
#pragma unroll 4
            for(int c=0;c<NP;c+=4) {
                a0+=part[c*16*TOKS+e];a1+=part[(c+1)*16*TOKS+e];a2+=part[(c+2)*16*TOKS+e];a3+=part[(c+3)*16*TOKS+e];
            }
            if(tok<m)out[tok*256+g*16+row]=(a0+a1)+(a2+a3);
        }
    } else {
        float* my=red+warp*16*TOKS;
#pragma unroll
        for(int j=0;j<NT;j++) {
            int tok=j*8+t*2;
            my[tok*16+gq]=acc[j][0];my[(tok+1)*16+gq]=acc[j][1];
            my[tok*16+gq+8]=acc[j][2];my[(tok+1)*16+gq+8]=acc[j][3];
        }
        __syncthreads();
        for(int idx=threadIdx.x*4;idx<16*TOKS;idx+=blockDim.x*4) {
            float4 v=make_float4(0,0,0,0);
            #pragma unroll
            for(int w=0;w<KW;w++){
                float4 q=*reinterpret_cast<float4*>(red+w*16*TOKS+idx);
                v.x+=q.x;v.y+=q.y;v.z+=q.z;v.w+=q.w;
            }
            float* pp=slots+rank*16*TOKS+idx;
            if(rank){
                unsigned ra,rm,la=(unsigned)__cvta_generic_to_shared(pp);
                asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(la));
                asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rm) : "r"(mb));
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" :: "r"(ra), "f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(rm) : "memory");
            }else *reinterpret_cast<float4*>(pp)=v;
        }
        if(rank)return;
        __syncthreads();
        for(uint32_t done=0;!done;)
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(mb) : "memory");
        for(int idx=threadIdx.x;idx<16*m && idx<16*TOKS;idx+=blockDim.x){
            float v=0;
            for(int c=0;c<gridDim.y;c++)v+=slots[c*16*TOKS+idx];
            out[(idx>>4)*256+g*16+(idx&15)]=v;
        }
    }

}
void runc(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t KW, int64_t KS) {
    int m = x.size(0); int U = m <= 8 ? 2 : 1, MODE = 1;
    int NT = (m + 7) / 8;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(16, KS); cfg.blockDim = dim3(KW * 32);
    cfg.dynamicSmemBytes = ((MODE == 2 ? KW * KS : KW + KS) * 16 * NT * 8 * 4 + 16);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = KS; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
#define LC(nt,u,mode) if (NT == nt && U == u && MODE == mode) { auto kf = rkc<nt, u, mode>; static bool ini = false; if (!ini) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); ini = true; } \
        TORCH_CHECK(cudaLaunchKernelEx(&cfg, kf, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint4*>(wp.data_ptr()), out.data_ptr<float>(), m) == cudaSuccess, "launch"); return; }
    LC(1,2,1) LC(2,1,1) LC(4,1,1)
    TORCH_CHECK(false, "bad");
}


void sgemv(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t n, int64_t k, int64_t NT, int64_t RW,
          int64_t KW, int64_t KS, bool router, torch::Tensor ws, torch::Tensor cnt, int64_t U) {
    int m = x.size(0);
#define CASE(nt, rw, ro, u) if (NT == nt && RW == rw && router == ro && U == u) { launch_t<nt, rw, ro, u>(x, wp, out, m, n, k, KW, KS, ws.data_ptr<float>(), cnt.data_ptr<int>()); return; }
    CASE(1, 1, false, 4) CASE(2, 1, false, 4) CASE(4, 1, false, 4)
    CASE(1, 1, false, 8) CASE(2, 1, false, 8) CASE(4, 1, false, 8)
    CASE(1, 2, false, 2) CASE(2, 2, false, 2) CASE(4, 2, false, 2)
    CASE(1, 2, false, 4) CASE(2, 2, false, 4)
    CASE(1, 1, false, -4) CASE(2, 1, false, -4) CASE(2, 1, false, -8) CASE(1, 1, false, -8) CASE(1, 2, false, -4) CASE(1, 2, false, -2) CASE(1, 1, true, 2) CASE(2, 1, true, 2) CASE(4, 1, true, 2)
    TORCH_CHECK(false, "bad config");
}

void sgemv_c12(torch::Tensor x, torch::Tensor lo, torch::Tensor nib, torch::Tensor poff, torch::Tensor pcol,
               torch::Tensor pcorr, double scale, torch::Tensor out, int64_t RW, int64_t KW, int64_t U,
               int64_t KS, torch::Tensor ws, torch::Tensor cnt, int64_t PC) {
    const int m = x.size(0);
    TORCH_CHECK((x.size(1) / 32) % ((KS < 0 ? -KS : KS) * KW) == 0, "bad c12 split");
    TORCH_CHECK(RW * (PC & 0xffff) <= KW * 32, "too many patch slots for the block");
#define C12C(nt, rw, u) if ((m <= 8 ? 1 : m <= 16 ? 2 : 4) == nt && RW == rw && U == u) return launch_c12<nt, rw, u>(x, lo, nib, poff, pcol, pcorr, scale, out, KW, KS, ws.data_ptr<float>(), cnt.data_ptr<int>(), PC);
    C12C(1, 2, -2) C12C(1, 1, -4) C12C(1, 1, -8) C12C(1, 1, -2) C12C(1, 2, -4)
    C12C(2, 1, -1) C12C(2, 1, -2) C12C(2, 1, -4) C12C(2, 2, -1) C12C(2, 2, -2)
    C12C(4, 1, -1) C12C(4, 1, -2) C12C(4, 1, -4) C12C(4, 2, -1)
    TORCH_CHECK(false, "bad c12 config");
}
"""

_CPP_B3 = ("void sgemv_c12(torch::Tensor x, torch::Tensor lo, torch::Tensor nib, torch::Tensor poff, torch::Tensor pcol, "
           "torch::Tensor pcorr, double scale, torch::Tensor out, int64_t RW, int64_t KW, int64_t U, int64_t KS, torch::Tensor ws, torch::Tensor cnt, int64_t PC);\n") + "void sgemv(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t n, int64_t k, int64_t NT, int64_t RW, int64_t KW, int64_t KS, bool router, torch::Tensor ws, torch::Tensor cnt, int64_t U);\nvoid runc(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t KW, int64_t KS);"



@triton.jit
def _swab_tma(x_desc, w_desc, out_ptr, ws_ptr, cnt_ptr, M, N, K,
              BW: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr, NS: tl.constexpr):
    pid_w = tl.program_id(0); pid_t = tl.program_id(1); pid_k = tl.program_id(2)
    offs_w = pid_w * BW + tl.arange(0, BW)
    offs_t = pid_t * BT + tl.arange(0, BT)
    mask_t = offs_t < M
    iters = K // BK
    i0 = pid_k * iters // SK
    i1 = (pid_k + 1) * iters // SK
    acc = tl.zeros((BW, BT), tl.float32)
    for i in tl.range(i0, i1, num_stages=NS):
        w = w_desc.load([pid_w * BW, i * BK])
        xv = x_desc.load([pid_t * BT, i * BK])
        acc = tl.dot(w, tl.trans(xv), acc)
    optr = out_ptr + offs_t[None, :] * N + offs_w[:, None]
    if SK == 1:
        tl.store(optr, acc.to(tl.bfloat16), mask=mask_t[None, :])
    else:
        wptr = ws_ptr + offs_t[None, :] * N + offs_w[:, None]
        tl.atomic_add(wptr, acc, mask=mask_t[None, :], sem="relaxed")
        tl.debug_barrier()
        cidx = pid_w * tl.num_programs(1) + pid_t
        count = tl.atomic_add(cnt_ptr + cidx, 1, sem="acq_rel")
        if count == SK - 1:
            tot = tl.load(wptr, mask=mask_t[None, :], other=0.0, cache_modifier=".cg")
            tl.store(wptr, tl.zeros((BW, BT), tl.float32), mask=mask_t[None, :])
            tl.store(optr, tot.to(tl.bfloat16), mask=mask_t[None, :])
            tl.atomic_xchg(cnt_ptr + cidx, 0)


@triton.jit
def _router_tma(x_desc, h_desc, l_desc, out_ptr, ws_ptr, cnt_ptr, M, N, K,
                BW: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr, NS: tl.constexpr):
    pid_w = tl.program_id(0); pid_t = tl.program_id(1); pid_k = tl.program_id(2)
    offs_w = pid_w * BW + tl.arange(0, BW)
    offs_t = pid_t * BT + tl.arange(0, BT)
    mask_t = offs_t < M
    iters = K // BK
    i0 = pid_k * iters // SK
    i1 = (pid_k + 1) * iters // SK
    acc = tl.zeros((BW, BT), tl.float32)
    for i in tl.range(i0, i1, num_stages=NS):
        h = h_desc.load([pid_w * BW, i * BK])
        lw = l_desc.load([pid_w * BW, i * BK])
        xv = tl.trans(x_desc.load([pid_t * BT, i * BK]))
        acc = tl.dot(h, xv, acc)
        acc = tl.dot(lw, xv, acc)
    optr = out_ptr + offs_t[None, :] * N + offs_w[:, None]
    wptr = ws_ptr + offs_t[None, :] * N + offs_w[:, None]
    tl.atomic_add(wptr, acc, mask=mask_t[None, :], sem="relaxed")
    tl.debug_barrier()
    cidx = pid_w * tl.num_programs(1) + pid_t
    count = tl.atomic_add(cnt_ptr + cidx, 1, sem="acq_rel")
    if count == SK - 1:
        tot = tl.load(wptr, mask=mask_t[None, :], other=0.0, cache_modifier=".cg")
        tl.store(wptr, tl.zeros((BW, BT), tl.float32), mask=mask_t[None, :])
        tl.store(optr, tot, mask=mask_t[None, :])
        tl.atomic_xchg(cnt_ptr + cidx, 0)


@triton.jit
def _router_direct(x_desc, h_desc, l_desc, out_ptr, sync_ptr, M, N, K,
                   BW: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr, NS: tl.constexpr):
    pid_w = tl.program_id(0); pid_t = tl.program_id(1); pid_k = tl.program_id(2)
    offs_w = pid_w * BW + tl.arange(0, BW)
    offs_t = pid_t * BT + tl.arange(0, BT)
    mask_t = offs_t < M
    iters = K // BK
    i0 = pid_k * iters // SK
    i1 = (pid_k + 1) * iters // SK
    acc = tl.zeros((BW, BT), tl.float32)
    for i in tl.range(i0, i1, num_stages=NS):
        h = h_desc.load([pid_w * BW, i * BK])
        lw = l_desc.load([pid_w * BW, i * BK])
        xv = tl.trans(x_desc.load([pid_t * BT, i * BK]))
        acc = tl.dot(h, xv, acc)
        acc = tl.dot(lw, xv, acc)
    optr = out_ptr + offs_t[None, :] * N + offs_w[:, None]
    tile = pid_w * tl.num_programs(1) + pid_t
    arr = sync_ptr + 2 * tile
    done = arr + 1
    if pid_k == 0:
        tl.store(optr, acc, mask=mask_t[None, :])
        tl.debug_barrier()
        tl.atomic_add(done, 1, sem="release")
    else:
        call = tl.atomic_add(arr, 1, sem="relaxed") // (SK - 1)
        d = tl.atomic_add(done, 0, sem="acquire")
        while d <= call:
            d = tl.atomic_add(done, 0, sem="acquire")
        tl.atomic_add(optr, acc, mask=mask_t[None, :], sem="relaxed")


def c12_pack_mma(w):
    n, k = w.shape
    p = _pack(w).view(n // 16, k // 32, 2, 32, 8).permute(0, 1, 3, 2, 4).reshape(n, k)
    q = c12_pack(p)
    P = c12_pack(w)
    assert q["scale"] == P["scale"]
    po = P["poff"].long()
    rows = torch.repeat_interleave(torch.arange(n, device=w.device), po[1:] - po[:-1])
    g = rows // 16
    gc = torch.bincount(g, minlength=n // 16)
    pc = max(24, (int(gc.max()) + 7) // 8 * 8) if rows.numel() else 24
    first = torch.zeros(n // 16 + 1, dtype=torch.long, device=w.device); first[1:] = gc.cumsum(0)
    j = torch.arange(rows.numel(), device=w.device) - first[g]
    slots = torch.zeros(n // 16, pc, 4, dtype=torch.int32, device=w.device)
    slots[:, :, 1] = -1
    slots[g, j, 0] = P["pcol"]
    slots[g, j, 1] = (rows % 16).to(torch.int32)
    slots[g, j, 2] = P["pcorr"].view(torch.int32)
    rc = torch.bincount(rows, minlength=n).view(n // 16, 16)
    slots[:, 1:17, 3] = rc.cumsum(1).to(torch.int32)
    return {"sm": q["sm"], "nib": q["nib"], "poff": P["poff"], "pcol": P["pcol"], "pcorr": P["pcorr"], "scale": P["scale"],
            "pslot": slots.contiguous(), "pc": pc}


def _pack(w):
    n, k = w.shape
    v = w.reshape(n // 16, 2, 8, k // 32, 4, 2, 2, 2)
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()

_mod = None
_mod2 = None


C12_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 c12_ld16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 c12_ld8(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ float2 c12_bf2f(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ uint32_t c12b_h(uint32_t x) {
    return ((x & 0x08080808u) << 4) | (x & 0x07070707u) | 0x38383838u;
}
template <int TPR, int K, int UJ, int TH>
__global__ void __launch_bounds__(TH) c12b_gemv_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ sm,
        const uint8_t* __restrict__ nib, const int* __restrict__ poff, const int* __restrict__ pcol,
        const float* __restrict__ pcorr, __nv_bfloat16* __restrict__ out, float scale, float inv_scale) {
    constexpr int CPR = K / 16;
    constexpr int J = CPR / TPR;
    static_assert(J >= 1 && CPR % TPR == 0 && J % UJ == 0, "bad tiling");
    constexpr int G = TH / TPR;
    constexpr int WPG = TPR / 32;
    const int tid = threadIdx.x, g = tid / TPR, t = tid % TPR;
    const int row = blockIdx.x * G + g;
    float acc = 0.f, acc2 = 0.f;
    const uint8_t* sr = sm + (size_t)row * K;
    const uint8_t* nr = nib + (size_t)row * (K / 2);
#pragma unroll 1
    for (int j0 = 0; j0 < J; j0 += UJ) {
        uint4 sv[UJ]; uint2 nv[UJ];
#pragma unroll
        for (int u = 0; u < UJ; ++u) {
            const int c = (j0 + u) * TPR + t;
            sv[u] = c12_ld16(sr + (size_t)c * 16);
            nv[u] = c12_ld8(nr + (size_t)c * 8);
        }
#pragma unroll
        for (int u = 0; u < UJ; ++u) {
            const int c = (j0 + u) * TPR + t;
            const uint4 xa = *reinterpret_cast<const uint4*>(x + (size_t)c * 16);
            const uint4 xb = *reinterpret_cast<const uint4*>(x + (size_t)c * 16 + 8);
            const uint32_t xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const uint32_t ls[4] = {sv[u].x, sv[u].y, sv[u].z, sv[u].w};
            const uint32_t hs[4] = {
                (nv[u].x & 0x87878787u) + 0x38383838u,
                (__funnelshift_r(nv[u].x, nv[u].x, 4) & 0x87878787u) + 0x38383838u,
                (nv[u].y & 0x87878787u) + 0x38383838u,
                (__funnelshift_r(nv[u].y, nv[u].y, 4) & 0x87878787u) + 0x38383838u};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t w01 = __byte_perm(ls[q], hs[q], 0x5140u), w23 = __byte_perm(ls[q], hs[q], 0x7362u);
                const float2 x01 = c12_bf2f(xs[2 * q]), x23 = c12_bf2f(xs[2 * q + 1]);
                acc = fmaf(__uint_as_float(w01 << 16), x01.x, acc);
                acc2 = fmaf(__uint_as_float(w01 & 0xffff0000u), x01.y, acc2);
                acc = fmaf(__uint_as_float(w23 << 16), x23.x, acc);
                acc2 = fmaf(__uint_as_float(w23 & 0xffff0000u), x23.y, acc2);
            }
        }
    }
    {
        const int p0 = poff[row], p1 = poff[row + 1];
        for (int p = p0 + t; p < p1; p += TPR)
            acc = fmaf(__bfloat162float(x[pcol[p]]), pcorr[p] * inv_scale, acc);
    }
    acc += acc2;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float red[TH / 32];
    const int warp = tid / 32, lane = tid % 32;
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (t == 0) {
        float s = 0.f;
#pragma unroll
        for (int ww = 0; ww < WPG; ++ww) s += red[g * WPG + ww];
        out[row] = __float2bfloat16(s * scale);
    }
}

#define C12L(TPR_, K_, UJ_, TH_)                                                                         \
    if (tpr == TPR_ && k == K_ && uj == UJ_ && th == TH_) {                                              \
        constexpr int TH = TH_;                                                                          \
        constexpr int G = TH / TPR_;                                                                     \
        TORCH_CHECK(n % G == 0);                                                                         \
        c12b_gemv_kernel<TPR_, K_, UJ_, TH><<<n / G, TH, 0, stream>>>(                                   \
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), sm.data_ptr<uint8_t>(), nib.data_ptr<uint8_t>(), \
            poff.data_ptr<int>(), pcol.data_ptr<int>(), pcorr.data_ptr<float>(),                        \
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)scale, (float)(1.0 / scale));     \
        return;                                                                                          \
    }

void c12_gemv(torch::Tensor x, torch::Tensor sm, torch::Tensor nib, torch::Tensor poff, torch::Tensor pcol,
              torch::Tensor pcorr, torch::Tensor out, double scale, int64_t tpr, int64_t uj, int64_t th) {
    const int k = x.size(1), n = out.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    C12L(64, 8192, 8, 256) C12L(64, 8192, 8, 128) C12L(32, 1024, 2, 256) C12L(128, 4096, 2, 128)
    TORCH_CHECK(false, "no c12_gemv instantiation");
}
"""
C12_CPP = ("void c12_gemv(torch::Tensor x, torch::Tensor sm, torch::Tensor nib, torch::Tensor poff, torch::Tensor pcol, "
           "torch::Tensor pcorr, torch::Tensor out, double scale, int64_t tpr, int64_t uj, int64_t th);")



def c12_pack(w):
    n, k = w.shape
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    sign = (bits >> 15) & 1; exp = (bits >> 7) & 0xFF
    h = torch.bincount(exp.flatten(), minlength=256)
    base = max(range(2, 113, 2), key=lambda e: int(h[e:e + 16].sum()))
    e3 = ((exp >> 1) - base // 2).clamp(0, 7)
    lo = (bits & 0xFF).to(torch.uint8).contiguous()
    code = (sign << 3) | e3
    c4 = code.view(n, k // 8, 2, 4)
    nib = (c4[:, :, 0, :] | (c4[:, :, 1, :] << 4)).to(torch.uint8).reshape(n, k // 2).contiguous()
    dbits = (sign << 15) | ((e3 + base // 2) << 8) | (bits & 0xFF)
    dec = dbits.to(torch.int16).view(torch.bfloat16)
    bad = (dec.view(torch.int16) != w.view(torch.int16)) | (w == 0)
    rows, cols = bad.nonzero(as_tuple=True)
    corr = (w[rows, cols].float() - dec[rows, cols].float()).contiguous()
    off = torch.zeros(n + 1, dtype=torch.int32, device=w.device)
    off[1:] = torch.bincount(rows, minlength=n).cumsum(0).to(torch.int32)
    return {"sm": lo, "nib": nib, "poff": off, "pcol": cols.to(torch.int32).contiguous(), "pcorr": corr,
            "scale": float(2.0 ** (base - 112))}


_mod3 = None


def _ext3():
    global _mod3
    if _mod3 is None:
        _mod3 = load_inline("okc_nov1_c12_rotate_qchunk8", cpp_sources=C12_CPP, cuda_sources=C12_CUDA, functions=["c12_gemv", "m1_chunk8"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _mod3


def _ext():
    global _mod
    if _mod is None:
        _mod = load_inline("bf16_m1_gemv_" + __import__("hashlib").sha256(_CUDA.encode()).hexdigest()[:12], cpp_sources=_CPP + "\nvoid rr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);", cuda_sources=_CUDA, functions=["gemv", "mma_gemv", "rr_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _mod


def _ext2():
    global _mod2
    if _mod2 is None:
        _mod2 = load_inline("okc_nov1_qpf16_router_async", cpp_sources=_CPP_B3, cuda_sources=_CUDA_B3, functions=["sgemv", "sgemv_c12", "runc"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _mod2


_LT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
static cublasLtHandle_t H = nullptr;
static cublasLtHandle_t hdl() { if (!H) cublasLtCreate(&H); return H; }
struct Prob { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; };
static Prob mk(int64_t m, int64_t n, int64_t k, bool wt, int64_t lda) {
  Prob p;
  cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta = wt ? CUBLAS_OP_N : CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if (wt) cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, n, k, lda);
  else cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, k, n, lda);
  cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k);
  cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, n, m, n);
  return p;
}
static void fr(Prob& p) {
  cublasLtMatrixLayoutDestroy(p.a); cublasLtMatrixLayoutDestroy(p.b); cublasLtMatrixLayoutDestroy(p.c);
  cublasLtMatmulDescDestroy(p.op);
}
static bool setu(cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoConfigAttributes_t attr, uint32_t v) {
  if (cublasLtMatmulAlgoConfigSetAttribute(&a, attr, &v, 4) == CUBLAS_STATUS_SUCCESS) return true;
  uint16_t v16 = (uint16_t)v;
  return cublasLtMatmulAlgoConfigSetAttribute(&a, attr, &v16, 2) == CUBLAS_STATUS_SUCCESS;
}
torch::Tensor lt_make(int64_t m, int64_t n, int64_t k, bool wt, int64_t lda, torch::Tensor d) {
  auto dv = d.data_ptr<int64_t>();
  Prob p = mk(m, n, k, wt, lda);
  cublasLtMatmulAlgo_t a;
  auto res = torch::empty({0}, torch::kInt64);
  if (cublasLtMatmulAlgoInit(hdl(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             (int)dv[0], &a) == CUBLAS_STATUS_SUCCESS) {
    cublasLtMatmulAlgoConfigAttributes_t at[7] = {CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
      CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
      CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
    for (int i = 0; i < 5; i++) setu(a, at[i], (uint32_t)dv[i + 1]);
    int cc = (int)dv[6];
    uint32_t cl = cc == 11 ? CUBLASLT_CLUSTER_SHAPE_1x1x1 : cc == 21 ? CUBLASLT_CLUSTER_SHAPE_2x1x1 :
                  cc == 12 ? CUBLASLT_CLUSTER_SHAPE_1x2x1 : cc == 41 ? CUBLASLT_CLUSTER_SHAPE_4x1x1 :
                  cc == 14 ? CUBLASLT_CLUSTER_SHAPE_1x4x1 : cc == 22 ? CUBLASLT_CLUSTER_SHAPE_2x2x1 :
                  cc == 24 ? CUBLASLT_CLUSTER_SHAPE_2x4x1 : cc == 42 ? CUBLASLT_CLUSTER_SHAPE_4x2x1 :
                  cc == 81 ? CUBLASLT_CLUSTER_SHAPE_8x1x1 : cc == 18 ? CUBLASLT_CLUSTER_SHAPE_1x8x1 : CUBLASLT_CLUSTER_SHAPE_AUTO;
    setu(a, at[5], cl);
    setu(a, at[6], (uint32_t)dv[7]);
    cublasLtMatmulHeuristicResult_t r;
    if (cublasLtMatmulAlgoCheck(hdl(), p.op, p.a, p.b, p.c, p.c, &a, &r) == CUBLAS_STATUS_SUCCESS) {
      res = torch::zeros({9}, torch::kInt64);
      memcpy(res.data_ptr<int64_t>(), &a, sizeof(a));
      res[8] = (int64_t)r.workspaceSize;
    }
  }
  fr(p);
  return res;
}
void zero_(torch::Tensor t) {
  cudaMemsetAsync(t.data_ptr(), 0, t.numel() * t.element_size(), at::cuda::getCurrentCUDAStream());
}
void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor algo, bool wt, int64_t n) {
  int64_t m = x.size(0), k = x.size(1);
  Prob p = mk(m, n, k, wt, w.stride(0));
  cublasLtMatmulAlgo_t a; memcpy(&a, algo.data_ptr<int64_t>(), sizeof(a));
  float alpha = 1.f, beta = 0.f;
  auto st = cublasLtMatmul(hdl(), p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
                           out.data_ptr(), p.c, &a, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream());
  fr(p);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed ", (int)st);
}
"""
_mod_lt = None


def _ext_lt():
    global _mod_lt
    if _mod_lt is None:
        _mod_lt = load_inline("okc_ltd2", cpp_sources=_LT_CPP, functions=["lt_make", "lt_run", "zero_"], with_cuda=True,
                              extra_cflags=["-O3"], extra_ldflags=["-lcublasLt"], verbose=False)
    return _mod_lt


_LTD = {
    ("pooler", 256): (True, [66, 18, 35, 1, 0, 0, 11, 0]),
    ("pooler", 128): (True, [66, 15, 35, 1, 0, 0, 12, 4]),
    ("unpooler", 256): (True, [66, 20, 35, 1, 0, 0, 12, 4]),
    ("o", 256): (True, [66, 20, 35, 1, 0, 0, 11, 4]),
    ("qkv_gate", 256): (False, [66, 134, 35, 1, 0, 0, 24, 2]),
    ("pooler", 32): (True, [66, 13, 35, 1, 0, 0, 41, 5]),
    ("unpooler", 32): (True, [66, 16, 35, 1, 0, 0, 41, 5]),
}


def _ltb(m):
    return 256 if m > 128 else 128 if m > 32 else 32 if m > 16 else 0


def _ltd_algo(state, layer, m, n, k):
    key = (layer, m, n)
    cache = state["ltd"]
    if key not in cache:
        wt, d = _LTD[(layer, _ltb(m))]
        w = state[layer + "_t"] if wt else state[layer]
        a = state["ext_lt"].lt_make(m, n, k, wt, w.stride(0), torch.tensor(d, dtype=torch.int64))
        cache[key] = (a if a.numel() and int(a[8]) <= state["ltws"].numel() else None, wt, w)
    return cache[key]


_PRUNED = frozenset(("pooler_c12", "unpooler_c12", "pooler_c12m", "unpooler_c12m"))


def prepare(weights: Weights):
    pool = ThreadPoolExecutor(4)
    futs = {f.__name__: pool.submit(f) for f in (_ext2, _ext, _ext3, _ext_lt)}
    state = {k: v.contiguous() for k, v in weights.items()}
    router = state["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = lo.contiguous()
    state["router_wn"] = torch.cat([hi, lo], 0).t().contiguous()
    for name in _C12:
        if name + "_c12" in _PRUNED:
            continue
        state[name + "_c12"] = c12_pack(state[name][:1024].contiguous() if name == "unpooler" else state[name])
        # Layout reference: https://github.com/lee101/openkernels/blob/master/muse_bf16_proj/submission.py (dec1).
        packed = state[name + "_c12"]
        nibble = packed["nib"]
        words = nibble.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        sign1 = words & 0x80808080
        words = ((words & 0x77777777) | ((words & 0x08080808) << 4)
                 | ((sign1 << 4) & 0xFFFFFFFF) | (sign1 >> 28))
        packed["nib"] = words.to(torch.int32).view(torch.uint8).reshape_as(nibble).contiguous()
    for name in set(_C12M) | set(_C12M16) | set(_C12M32) | set(_C12EXTRA):
        if name + "_c12m" not in _PRUNED:
            state[name + "_c12m"] = c12_pack_mma(state[name])
    if _C12SLICE:
        state["unpooler_s_c12m"] = c12_pack_mma(state["unpooler"][:1024].contiguous())
    dev = router.device
    for name in ("o", "pooler", "unpooler"):
        state[name + "_t"] = state[name].t().contiguous()
    state["c12ws"] = torch.zeros(32 * 8192, dtype=torch.float32, device=dev)
    state["c12cnt"] = torch.zeros(8192 // 16, dtype=torch.int32, device=dev)
    state["ext"] = futs["_ext"].result()
    state["ext2"] = futs["_ext2"].result()
    state["ext3"] = futs["_ext3"].result()
    state["ext_lt"] = futs["_ext_lt"].result()
    pool.shutdown()
    state["rsync"] = {c[1] * 1000 + c[3]: torch.zeros(2 * (256 // c[0]) * (256 // c[1]), dtype=torch.int32, device=dev)
                      for c in _RDIR.values()}
    state["ltws"] = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    state["ltd"] = {}
    for layer, mb in _LTD:
        _ltd_algo(state, layer, mb, state[layer].shape[0], state[layer].shape[1])
    for layer, m in sorted(_TUN):
        w = state[layer]
        if state["ltd"].get((layer, m, w.shape[0]), (None,))[0] is not None:
            continue
        xr = torch.randn(m, w.shape[1], dtype=torch.bfloat16, device=dev)
        tunable.enable(True)
        tunable.tuning_enable(True)
        try:
            xr @ w.T
            torch.cuda.synchronize()
        finally:
            tunable.tuning_enable(False)
            tunable.enable(False)
    return state


_TMA = {
    ("qkv_gate", 8): (64, 16, 128, 3, 4, 6),
    ("o", 8): (64, 16, 128, 1, 4, 6),
    ("pooler", 8): (64, 16, 128, 1, 4, 8),
    ("qkv_gate", 16): (64, 16, 256, 3, 4, 4),
    ("o", 16): (64, 16, 128, 1, 4, 6),
    ("unpooler", 16): (64, 16, 256, 1, 4, 4),
    ("qkv_gate", 32): (64, 32, 128, 3, 4, 6),
    ("o", 32): (64, 32, 128, 1, 4, 6),
    ("pooler", 32): (64, 32, 128, 1, 4, 8),
    ("unpooler", 32): (64, 32, 128, 1, 4, 7),
    ("qkv_gate", 128): (64, 128, 64, 3, 4, 7),
    ("pooler", 128): (64, 128, 128, 2, 4, 4),
}


_RTMA = {32: (64, 32, 128, 24, 4, 4), 128: (64, 64, 128, 16, 4, 4), 256: (64, 64, 128, 8, 4, 4)}
_RDIR = {32: (64, 32, 128, 24, 4, 4), 128: (64, 64, 128, 16, 4, 4), 256: (64, 64, 128, 8, 4, 4)}


def _tma_cfg(layer: str, m: int):
    if layer == "router" or m <= 1:
        return None
    b = 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else None
    if b is None:
        return None
    return _TMA.get((layer, b))


def _gemv_cfg(layer: str, m: int, k: int):
    if layer == "router":
        if m <= 1:
            return (1, 1, 512)
        return None
    if m > 1:
        return None
    if k == 1024:
        return (1, 2, 128)
    if k == 4096:
        return (1, 1, 128)
    return (1, 1, 512)


def _tri_cfg(layer: str, m: int):
    if layer == "router":
        if m <= 16:
            return (32, 128, 8, 4, 4)
        if m <= 32:
            return (64, 128, 32, 8, 2)
        return None
    if m > 32:
        return None
    if layer == "pooler":
        return (64, 256, 1, 4, 5) if m <= 16 else None
    if layer == "o" and m <= 16:
        return (64, 256, 1, 4, 3)
    if layer == "unpooler" and m <= 8:
        return (32, 128, 4, 4, 5)
    return None


def _b3_cfg(layer: str, m: int):
    if layer == "pooler" and m == 1:
        return (1, 1, 8, 1, -4)
    if not 2 <= m <= 32:
        return None
    nt = 1 if m <= 8 else (2 if m <= 16 else 4)
    if layer == "router":
        return (nt, 1, 8, 16, 2) if m <= 16 else None
    if m <= 8:
        return {"qkv_gate": (1, 2, 16, 1, -2), "pooler": (1, 1, 8, 1, -4), "unpooler": (1, 1, 16, 1, -4)}.get(layer)
    if layer == "pooler" and m <= 16:
        return (nt, 1, 16, 1, 4)
    return None


_TUN = {("pooler", 128), ("qkv_gate", 256)}


def _tun_mm(x, w):
    tunable.enable(True)
    try:
        return x @ w.T
    finally:
        tunable.enable(False)


_C12 = {"pooler": (64, 8, 256), "qkv_gate": (64, 8, 128), "o": (32, 2, 256), "unpooler": (128, 2, 128)}


_C12M = {"pooler": (1, 16, -2), "qkv_gate": (1, 4, -2, -4)}


_C12M16 = {"pooler": (1, 16, -1), "unpooler": (1, 8, -1), "qkv_gate": (1, 4, -2, -4)}
_C12M32 = {}
_C12EXTRA = ()
_C12SLICE = False


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    m, n, k, layer = cfg["m"], cfg["n"], cfg["k"], cfg["layer"]
    if m == 1 and layer in _C12 and layer + "_c12" in state and n == state[layer + "_c12"]["poff"].numel() - 1:
        P = state[layer + "_c12"]
        out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
        state["ext3"].c12_gemv(x.contiguous(), P["sm"], P["nib"], P["poff"], P["pcol"], P["pcorr"], out, P["scale"],
                               *_C12[layer])
        return out
    c12m = _C12M.get(layer) if 2 <= m <= 8 else _C12M16.get(layer) if 9 <= m <= 16 \
        else _C12M32.get(layer) if 17 <= m <= 32 else None
    sl = layer == "unpooler" and n == 1024 and c12m is not None and "unpooler_s_c12m" in state
    if c12m is not None and (sl or (n == state[layer].shape[0] and layer + "_c12m" in state)):
        P = state["unpooler_s_c12m" if sl else layer + "_c12m"]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        rw, kw, u = c12m[:3]
        ks = c12m[3] if len(c12m) > 3 else 1
        state["ext2"].sgemv_c12(x.contiguous(), P["sm"], P["nib"], P["pslot"], P["pcol"], P["pcorr"], P["scale"], out,
                                rw, kw, u, ks, state["c12ws"], state["c12cnt"], P["pc"])
        return out
    g = _gemv_cfg(layer, m, k) if not (layer == "pooler" and m == 1) else None
    if layer == "router" and m == 1 and k == 8192 and state[layer].dtype == torch.float32:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        state["ext"].rr_run(state[layer], x.contiguous(), out)
        return out
    if g is not None:
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        state["ext"].gemv(x.contiguous(), state[layer], out, *g)
        return out
    if layer == "router" and 2 <= m <= 16 and "router_p" in state:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        state["ext2"].runc(x.contiguous(), state["router_p"], out, 16, 8)
        return out
    b3 = _b3_cfg(layer, m)
    if b3 is not None and all(k in state for k in (layer + "_p", "rws", "rcnt")):
        nt, rw, kw, ks, u = b3
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        state["ext2"].sgemv(x.contiguous(), state[layer + "_p"], out, n, k, nt, rw, kw, ks, layer == "router",
                            state["rws"], state["rcnt"], u)
        return out
    if m <= 256 and (layer, _ltb(m)) in _LTD:
        a, wt, w = _ltd_algo(state, layer, m, n, k)
        if a is not None:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            state["ext_lt"].lt_run(x.contiguous(), w[:, :n] if wt else w[:n], out, state["ltws"], a, wt, n)
            return out
    if (layer, m) in _TUN:
        return _tun_mm(x, state[layer])
    if layer == "router" and (17 <= m <= 256 or (2 <= m <= 16 and "router_p" not in state)):
        bw, bt, bk, sk, nw, ns = _RDIR[32 if m <= 32 else 128 if m <= 128 else 256]
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        xd = TensorDescriptor.from_tensor(x.contiguous(), [bt, bk])
        hd = TensorDescriptor.from_tensor(state["router_hi"], [bw, bk])
        ld = TensorDescriptor.from_tensor(state["router_lo"], [bw, bk])
        _router_direct[(n // bw, triton.cdiv(m, bt), sk)](xd, hd, ld, out, state["rsync"][bt * 1000 + sk], m, n, k,
                                                          BW=bw, BT=bt, BK=bk, SK=sk, NS=ns, num_warps=nw)
        return out
    c = _tma_cfg(layer, m)
    if c is not None and "tws" in state and "tcnt" in state:
        bw, bt, bk, sk, nw, ns = c
        w = state[layer][:n]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        xd = TensorDescriptor.from_tensor(x.contiguous(), [bt, bk])
        wd = TensorDescriptor.from_tensor(w, [bw, bk])
        _swab_tma[(n // bw, triton.cdiv(m, bt), sk)](xd, wd, out, state["tws"], state["tcnt"], m, n, k,
                                                     BW=bw, BT=bt, BK=bk, SK=sk, NS=ns, num_warps=nw)
        return out
    if layer in ("qkv_gate", "o", "unpooler") and 2 <= m <= 8:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].mma_gemv(x.contiguous(), state[layer], out)
        return out
    t = _tri_cfg(layer, m)
    if t is not None and "partials" in state and "counters" in state:
        bn, bk, sk, nw, ns = t[:5]
        bm = t[5] if len(t) > 5 else 16 if m <= 16 else 32
        w = state[layer]
        out = torch.empty((m, n), dtype=w.dtype, device=x.device)
        _kernel[(n // bn, triton.cdiv(m, bm), sk)](
            x, w, out, state["partials"], state["counters"], m, n, k,
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk, GEMV=False, W_FP32=layer == "router",
            OUT_FP32=layer == "router", num_warps=nw, num_stages=ns)
        return out
    if 32 < m <= 256 and ((layer == "unpooler" and n == 8192) or (m > 128 and layer in ("o", "pooler"))):
        return torch.mm(x, state[layer + "_t"])
    if layer == "router":
        o = torch.mm(x, state["router_wn"], out_dtype=torch.float32)
        return o[:, :n] + o[:, n:]
    return x @ state[layer][:n].T


_nov1_prepare_original = prepare
_nov1_kernel_original = kernel_fn

@triton.jit
def prime(xd,hd,ld,out,sync,M:tl.constexpr,BW:tl.constexpr,BT:tl.constexpr,BK:tl.constexpr,SK:tl.constexpr,NS:tl.constexpr,INIT:tl.constexpr,EARLY:tl.constexpr,SOLO:tl.constexpr):
 pw=tl.program_id(0);pt=tl.program_id(1);pk=tl.program_id(2)
 tile=pw*tl.num_programs(1)+pt;a=sync+2*tile;d=a+1
 call=0
 if SOLO:
  own=sync+tile*(SK+1)+pk
  call=tl.load(own)
  tl.store(own,call+1)
  d=sync+tile*(SK+1)+SK
 if EARLY and not SOLO:
  if pk!=0:call=tl.atomic_add(a,1,sem='relaxed')//(SK-1)
 if INIT<0:
  i0=pk*(8192//BK)//SK;i1=(pk+1)*(8192//BK)//SK
 else:
  if pk==0:i0=0;i1=INIT
  else:i0=INIT+(pk-1)*((8192//BK)-INIT)//(SK-1);i1=INIT+pk*((8192//BK)-INIT)//(SK-1)
 acc=tl.zeros((BW,BT),tl.float32)
 for i in tl.range(i0,i1,num_stages=NS):
  h=hd.load([pw*BW,i*BK]);l=ld.load([pw*BW,i*BK]);x=tl.trans(xd.load([pt*BT,i*BK]))
  acc=tl.dot(h,x,acc);acc=tl.dot(l,x,acc)
 op=out+(pt*BT+tl.arange(0,BT))[None,:]*256+(pw*BW+tl.arange(0,BW))[:,None]
 mask=(pt*BT+tl.arange(0,BT))[None,:]<M
 if pk==0:
  tl.store(op,acc,mask);tl.debug_barrier();tl.atomic_add(d,1,sem='release')
 else:
  if not EARLY and not SOLO:call=tl.atomic_add(a,1,sem='relaxed')//(SK-1)
  done=tl.atomic_add(d,0,sem='acquire')
  while done<=call:done=tl.atomic_add(d,0,sem='acquire')
  tl.atomic_add(op,acc,mask,sem='relaxed')

def _nov1_prime_call(x,h,l,sync,c):
 bw,bt,bk,sk,nw,ns,init,early,*extra=c
 solo=extra[0] if extra else 0
 out=torch.empty((x.shape[0],256),dtype=torch.float32,device=x.device)
 prime[(256//bw,triton.cdiv(x.shape[0],bt),sk)](TensorDescriptor.from_tensor(x,[bt,bk]),TensorDescriptor.from_tensor(h,[bw,bk]),TensorDescriptor.from_tensor(l,[bw,bk]),out,sync,x.shape[0],bw,bt,bk,sk,ns,init,early,solo,num_warps=nw)
 return out


def prepare(weights: Weights):
    return _nov1_prepare_original(weights)


def kernel_fn(data: Inputs, state):
    if data["config"]["layer"] == "router" and 65 <= data["x"].shape[0] <= 128 and "nov1_router_prime_sync" in state:
        return _nov1_prime_call(data["x"], state["router_hi"], state["router_lo"], state["nov1_router_prime_sync"],
                                (64, 64, 128, 16, 4, 4, 0, 0, 1))
    return _nov1_kernel_original(data, state)


"""r3_b4 (run 11 round 3): m=128 bf16 GEMM, out[m, n] = x[m, K] @ W[n, K]^T.
CTA = 64 W rows x 128 tokens; W prepacked in mma.m16n8k16 A-fragment order, one 16 KB cp.async.bulk per 128-k stage;
x tile [128 tok, 128 k] by two 128B-swizzled TMA boxes (32 KB); 4 consumer warps split along tokens (32 each),
one producer warp. Split-K S = grid.y: fp32 red.global.add.v4 into a self-resetting workspace + last-arriver convert.
MODE bits (ablation): 1 = load W, 2 = load x, 4 = math."""
import torch
from torch.utils.cpp_extension import load_inline

_q128_CUDA = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace q128 {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory"); }
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory"); }
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)); }
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1)); }

__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFFu) >> 4);
  d |= (uint64_t)(16 >> 4) << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
WGMMA_FN



template<int R,int S,int TOK> __device__ __forceinline__ void finish(float* d,float* red,uint64_t* rb,
 __nv_bfloat16* out,int m,int N,int rt,int tbase,int sl) {
 constexpr int NG=TOK/8,CAP=(NG+S-1)/S,N0=R*NG/S,N1=(R+1)*NG/S,MYTOK=(N1-N0)*8;
 const int t=threadIdx.x,warp=t/32,lane=t%32,g=lane>>2,q=lane&3;
 float v[(N1-N0)*4];
#pragma unroll
 for(int nt=N0;nt<N1;nt++) {
#pragma unroll
  for(int j=0;j<4;j++) {
   float a=d[nt*4+j];
#pragma unroll
   for(int s=0;s<S;s++) if(s!=R) a+=red[(s*CAP+nt-N0)*128*4+t*4+j];
   v[(nt-N0)*4+j]=a;
  }
 }
 asm volatile("bar.sync 1, 128;":::"memory");
#pragma unroll
 for(int nt=0;nt<N1-N0;nt++) {
  int tok=nt*8+2*q,r=warp*16+g;
  red[tok*68+r]=v[nt*4]; red[(tok+1)*68+r]=v[nt*4+1];
  red[tok*68+r+8]=v[nt*4+2]; red[(tok+1)*68+r+8]=v[nt*4+3];
 }
 asm volatile("bar.sync 1, 128;":::"memory");
 for(int e=t;e<MYTOK*8;e+=128) {
  int tok=e/8,c=(e%8)*8,ot=tbase+N0*8+tok;
  if(ot<m) {
   float* p=red+tok*68+c;
   __nv_bfloat162 h[4];
#pragma unroll
   for(int u=0;u<4;u++) h[u]=__floats2bfloat162_rn(p[2*u],p[2*u+1]);
   *(uint4*)(out+(size_t)ot*N+rt*64+c)=*(uint4*)h;
  }
 }
}

template <int ST, int S, int TOK, int MODE>
__global__ void __launch_bounds__(160, 1) w128_kernel(const uint8_t* __restrict__ Wp, const __grid_constant__ CUtensorMap xmap,
    __nv_bfloat16* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt, int m, int N, int K) {
  constexpr int WST = 16384, XST = TOK*256, STG = WST+XST;
  constexpr int NG=TOK/8, CAP=(NG+S-1)/S, RED=S*CAP*128*4;
  extern __shared__ __align__(1024) uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  float* red=(float*)(sm+ST*STG);
  uint64_t* full = (uint64_t*)(red+(RED>TOK*68?RED:TOK*68));
  uint64_t* empty = full + ST;
  uint64_t* rb=empty+ST;
  const int rt = blockIdx.x, sl = blockIdx.y, tbase=blockIdx.z*TOK;
  const int KB = K / 128, kb0 = sl * KB / S, kb1 = (sl + 1) * KB / S;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; i++) { mbar_init(full + i, 1); mbar_init(empty + i, 4); }
    if (S>1) {
      mbar_init(rb,1);
      mbar_expect_tx(rb,(S-1)*((sl+1)*NG/S-sl*NG/S)*128*16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S>1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  }
  if (warp == 4) {
    if (lane == 0) {
      const uint64_t pol = policy_evict_first();
      const uint8_t* wsrc = Wp + (size_t)rt * (K / 128) * WST;
      constexpr uint32_t BYTES = ((MODE & 1) ? WST : 0) + ((MODE & 2) ? XST : 0);
      for (int kb = kb0, i = 0; kb < kb1; kb++, i++) {
        const int s = i % ST;
        if (i >= ST) mbar_wait(empty + s, ((i / ST) & 1) ^ 1);
        uint8_t* st = sm + s * STG;
        mbar_expect_tx(full + s, BYTES);
        if (MODE & 1) bulk_load(st, wsrc + (size_t)kb * WST, WST, full + s, pol);
        if (MODE & 2) {
          tma_load_2d(st + WST, &xmap, kb * 128, tbase, full + s);
          tma_load_2d(st + WST + TOK*128, &xmap, kb * 128 + 64, tbase, full + s);
        }
      }
    }
  } else {
    float d[TOK/2];
#pragma unroll
    for (int i = 0; i < TOK/2; i++) d[i] = 0.f;
    const int tw = 0;
    if (MODE & 4) wgmma_fence();
    for (int kb = kb0, i = 0; kb < kb1; kb++, i++) {
      const int s = i % ST;
      mbar_wait(full + s, (i / ST) & 1);
      if (MODE & 4) {
        const uint32_t ws_ = smem_u32(sm + s * STG), xs = ws_ + WST;

#pragma unroll
        for (int j = 0; j < 8; j++)
          wgmma<TOK>(d, make_desc(ws_ + (j >> 2) * 8192 + (j & 3) * 32), make_desc(xs + (j >> 2) * (TOK*128) + (j & 3) * 32));
        wgmma_commit();
        wgmma_wait<2>();
      }
      if (i >= 2 && lane == 0) mbar_arrive(empty + (i - 2) % ST);
    }
    if (MODE & 4) wgmma_wait<0>();

    if constexpr (S == 1) {
      finish<0,S,TOK>(d,red,rb,out,m,N,rt,tbase,sl);
    } else {
#pragma unroll
      for (int q=0;q<S;q++) {
        if (q!=sl) {
          uint32_t rm;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rm) : "r"(smem_u32(rb)), "r"(q));
#pragma unroll
          for (int nt=q*NG/S;nt<(q+1)*NG/S;nt++) {
            uint32_t dst;
            const uint32_t local=smem_u32(red+(sl*CAP+nt-q*NG/S)*128*4+threadIdx.x*4);
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(local), "r"(q));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
              ::"r"(dst),"f"(d[nt*4]),"f"(d[nt*4+1]),"f"(d[nt*4+2]),"f"(d[nt*4+3]),"r"(rm):"memory");
          }
        }
      }
      asm volatile("{\n.reg .pred p;\nWCL_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],0;\n@!p bra WCL_%=;\n}" ::"r"(smem_u32(rb)):"memory");
      if (sl==0) finish<0,S,TOK>(d,red,rb,out,m,N,rt,tbase,sl);
      if constexpr (S>1) if (sl==1) finish<1,S,TOK>(d,red,rb,out,m,N,rt,tbase,sl);
      if constexpr (S>2) if (sl==2) finish<2,S,TOK>(d,red,rb,out,m,N,rt,tbase,sl);
      if constexpr (S>3) if (sl==3) finish<3,S,TOK>(d,red,rb,out,m,N,rt,tbase,sl);
    }
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiledFn get_encode() {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = (EncodeTiledFn)p;
  }
  return fn;
}

template <int ST, int S, int TOK, int MODE>
void launch_g(const torch::Tensor& Wp, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt, int N) {
  const int m = x.size(0), K = x.size(1);
  CUtensorMap map;
  cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t gstride[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, TOK};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstride, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  constexpr int STG=16384+TOK*256,RED=S*((TOK/8+S-1)/S)*128*4;
  const int smem = ST*STG+max(RED,TOK*68)*4+2*ST*8+8+1024;
  auto kfn = w128_kernel<ST,S,TOK,MODE>;
  cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(kfn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t lc={};
  lc.gridDim=dim3(N/64,S,(m+TOK-1)/TOK); lc.blockDim=160;
  lc.dynamicSmemBytes=smem; lc.stream=c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[2]={};
  attrs[0].id=cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x=1;attrs[0].val.clusterDim.y=S;attrs[0].val.clusterDim.z=1;
  attrs[1].id=cudaLaunchAttributeClusterSchedulingPolicyPreference;
  attrs[1].val.clusterSchedulingPolicyPreference=cudaClusterSchedulingPolicySpread;
  lc.attrs=attrs;lc.numAttrs=2;
  TORCH_CHECK(cudaLaunchKernelEx(&lc,kfn,(const uint8_t*)Wp.data_ptr(),map,
    (__nv_bfloat16*)out.data_ptr(),ws.data_ptr<float>(),cnt.data_ptr<int>(),m,N,K)==cudaSuccess,"cluster launch");
}
}

void g128(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t N,
          int64_t ST, int64_t TOK, int64_t MODE) {
#define L(st,s,tok,md) if(ST==st && S==s && TOK==tok && MODE==md) return q128::launch_g<st,s,tok,md>(Wp,x,out,ws,cnt,N);
  L(6,3,32,7)
  TORCH_CHECK(false, "no config");
}
"""
_q128_WG="template<int N> __device__ __forceinline__ void wgmma(float*,uint64_t,uint64_t);\n"
for tok in (32,):
 nr=tok//2; outs=",".join(f"%{i}" for i in range(nr)); cons=", ".join(f'"+f"(d[{i}])' for i in range(nr))
 _q128_WG+=(f'template<> __device__ __forceinline__ void wgmma<{tok}>(float* d,uint64_t da,uint64_t db) {{\n'
     f' asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nr+2}, 0;\\n"\n'
     f' "wgmma.mma_async.sync.aligned.m64n{tok}k16.f32.bf16.bf16 {{{outs}}}, %{nr}, %{nr+1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
     f' : {cons} : "l"(da),"l"(db),"r"(1));\n}}\n')
_q128_CUDA=_q128_CUDA.replace("WGMMA_FN",_q128_WG)

_q128_CPP = "void g128(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t N, int64_t ST, int64_t TOK, int64_t MODE);"


def _q128_build(name="nov1_qkvcl_v1"):
    return load_inline(name, cpp_sources=_q128_CPP, cuda_sources=_q128_CUDA, functions=["g128"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"])


def _q128_pack(w):
    N, K = w.shape
    v = w.view(N // 64, 64, K // 128, 2, 8, 8).permute(0, 2, 3, 1, 4, 5)
    r = torch.arange(64, device=w.device)[:, None]
    idx = torch.arange(8, device=w.device)[None, :] ^ (r & 7)
    return v[:, :, :, r, idx, :].contiguous().view(-1)


# okc: problem=muse_bf16_proj
"""r3_b4 (run 11 round 3): m=128 bf16 GEMM, out[m, n] = x[m, K] @ W[n, K]^T.
CTA = 64 W rows x 128 tokens; W prepacked in mma.m16n8k16 A-fragment order, one 16 KB cp.async.bulk per 128-k stage;
x tile [128 tok, 128 k] by two 128B-swizzled TMA boxes (32 KB); 4 consumer warps split along tokens (32 each),
one producer warp. Split-K S = grid.y: fp32 red.global.add.v4 into a self-resetting workspace + last-arriver convert.
MODE bits (ablation): 1 = load W, 2 = load x, 4 = math."""
import torch
from torch.utils.cpp_extension import load_inline

_q64_CUDA = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace q64 {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory"); }
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory"); }
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)); }
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1)); }

__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFFu) >> 4);
  d |= (uint64_t)(16 >> 4) << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
WGMMA_FN



template<int R,int S,int TOK> __device__ __forceinline__ void finish(float* d,float* red,uint64_t* rb,
 __nv_bfloat16* out,int m,int N,int rt,int tbase,int sl) {
 constexpr int NG=TOK/8,CAP=(NG+S-1)/S,N0=R*NG/S,N1=(R+1)*NG/S,MYTOK=(N1-N0)*8;
 const int t=threadIdx.x,warp=t/32,lane=t%32,g=lane>>2,q=lane&3;
 float v[(N1-N0)*4];
#pragma unroll
 for(int nt=N0;nt<N1;nt++) {
#pragma unroll
  for(int j=0;j<4;j++) {
   float a=d[nt*4+j];
#pragma unroll
   for(int s=0;s<S;s++) if(s!=R) a+=red[(s*CAP+nt-N0)*128*4+t*4+j];
   v[(nt-N0)*4+j]=a;
  }
 }
 asm volatile("bar.sync 1, 128;":::"memory");
#pragma unroll
 for(int nt=0;nt<N1-N0;nt++) {
  int tok=nt*8+2*q,r=warp*16+g;
  red[tok*68+r]=v[nt*4]; red[(tok+1)*68+r]=v[nt*4+1];
  red[tok*68+r+8]=v[nt*4+2]; red[(tok+1)*68+r+8]=v[nt*4+3];
 }
 asm volatile("bar.sync 1, 128;":::"memory");
 for(int e=t;e<MYTOK*8;e+=128) {
  int tok=e/8,c=(e%8)*8,ot=tbase+N0*8+tok;
  if(ot<m) {
   float* p=red+tok*68+c;
   __nv_bfloat162 h[4];
#pragma unroll
   for(int u=0;u<4;u++) h[u]=__floats2bfloat162_rn(p[2*u],p[2*u+1]);
   *(uint4*)(out+(size_t)ot*N+rt*64+c)=*(uint4*)h;
  }
 }
}

template <int ST, int S, int TOK, int MODE>
__global__ void __launch_bounds__(160, 1) w128_kernel(const uint8_t* __restrict__ Wp, const __grid_constant__ CUtensorMap xmap,
    __nv_bfloat16* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt, int m, int N, int K) {
  constexpr int WST = 8192, XST = TOK*128, STG = WST+XST;
  constexpr int NG=TOK/8, CAP=(NG+S-1)/S, RED=S*CAP*128*4;
  extern __shared__ __align__(1024) uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  float* red=(float*)(sm+ST*STG);
  uint64_t* full = (uint64_t*)(red+(RED>CAP*8*68?RED:CAP*8*68));
  uint64_t* empty = full + ST;
  uint64_t* rb=empty+ST;
  const int rt = blockIdx.x, sl = blockIdx.y, tbase=blockIdx.z*TOK;
  const int KB = K / 64, kb0 = sl * KB / S, kb1 = (sl + 1) * KB / S;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; i++) { mbar_init(full + i, 1); mbar_init(empty + i, 4); }
    if (S>1) {
      mbar_init(rb,1);
      mbar_expect_tx(rb,(S-1)*((sl+1)*NG/S-sl*NG/S)*128*16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S>1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  }
  if (warp == 4) {
    if (lane == 0) {
      const uint64_t pol = policy_evict_first();
      const uint8_t* wsrc = Wp + (size_t)rt * (K / 64) * WST;
      constexpr uint32_t BYTES = ((MODE & 1) ? WST : 0) + ((MODE & 2) ? XST : 0);
      for (int kb = kb0, i = 0; kb < kb1; kb++, i++) {
        const int s = i % ST;
        if (i >= ST) mbar_wait(empty + s, ((i / ST) & 1) ^ 1);
        uint8_t* st = sm + s * STG;
        mbar_expect_tx(full + s, BYTES);
        if (MODE & 1) bulk_load(st, wsrc + (size_t)kb * WST, WST, full + s, pol);
        if (MODE & 2) {
          tma_load_2d(st + WST, &xmap, kb * 64, tbase, full + s);
        }
      }
    }
  } else {
    float d[TOK/2];
#pragma unroll
    for (int i = 0; i < TOK/2; i++) d[i] = 0.f;
    const int tw = 0;
    int prev = -1;
    for (int kb = kb0, i = 0; kb < kb1; kb++, i++) {
      const int s = i % ST;
      mbar_wait(full + s, (i / ST) & 1);
      if (MODE & 4) {
        const uint32_t ws_ = smem_u32(sm + s * STG), xs = ws_ + WST;
        wgmma_fence();
#pragma unroll
        for (int j = 0; j < 4; j++)
          wgmma<TOK>(d, make_desc(ws_ + (j >> 2) * 8192 + (j & 3) * 32), make_desc(xs + (j >> 2) * (TOK*128) + (j & 3) * 32));
        wgmma_commit();
        wgmma_wait<1>();
      }
      if (prev >= 0 && lane == 0) mbar_arrive(empty + prev);
      prev = s;
    }
    if (MODE & 4) wgmma_wait<0>();
    if (prev >= 0 && lane == 0) mbar_arrive(empty + prev);
    if constexpr (S == 1) {
      finish<0,S,TOK>(d,red,rb,out,m,N,rt,tbase,sl);
    } else {
#pragma unroll
      for (int q=0;q<S;q++) {
        if (q!=sl) {
          uint32_t rm;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rm) : "r"(smem_u32(rb)), "r"(q));
#pragma unroll
          for (int nt=q*NG/S;nt<(q+1)*NG/S;nt++) {
            uint32_t dst;
            const uint32_t local=smem_u32(red+(sl*CAP+nt-q*NG/S)*128*4+threadIdx.x*4);
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(local), "r"(q));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
              ::"r"(dst),"f"(d[nt*4]),"f"(d[nt*4+1]),"f"(d[nt*4+2]),"f"(d[nt*4+3]),"r"(rm):"memory");
          }
        }
      }
      asm volatile("{\n.reg .pred p;\nWAITCL_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],0;\n@!p bra WAITCL_%=;\n}" ::"r"(smem_u32(rb)):"memory");
      if (sl==0) finish<0,S,TOK>(d,red,rb,out,m,N,rt,tbase,sl);
      if constexpr (S>1) if (sl==1) finish<1,S,TOK>(d,red,rb,out,m,N,rt,tbase,sl);
      if constexpr (S>2) if (sl==2) finish<2,S,TOK>(d,red,rb,out,m,N,rt,tbase,sl);
      if constexpr (S>3) if (sl==3) finish<3,S,TOK>(d,red,rb,out,m,N,rt,tbase,sl);
    }
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiledFn get_encode() {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = (EncodeTiledFn)p;
  }
  return fn;
}

template <int ST, int S, int TOK, int MODE>
void launch_g(const torch::Tensor& Wp, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt, int N) {
  const int m = x.size(0), K = x.size(1);
  CUtensorMap map;
  cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t gstride[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, TOK};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstride, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  constexpr int STG=8192+TOK*128,RED=S*((TOK/8+S-1)/S)*128*4;
  const int smem = ST*STG+max(RED,((TOK/8+S-1)/S)*8*68)*4+2*ST*8+8+1024;
  auto kfn = w128_kernel<ST,S,TOK,MODE>;
  cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(kfn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t lc={};
  lc.gridDim=dim3(N/64,S,(m+TOK-1)/TOK); lc.blockDim=160;
  lc.dynamicSmemBytes=smem; lc.stream=c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[2]={};
  attrs[0].id=cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x=1;attrs[0].val.clusterDim.y=S;attrs[0].val.clusterDim.z=1;
  attrs[1].id=cudaLaunchAttributeClusterSchedulingPolicyPreference;
  attrs[1].val.clusterSchedulingPolicyPreference=cudaClusterSchedulingPolicySpread;
  lc.attrs=attrs;lc.numAttrs=2;
  TORCH_CHECK(cudaLaunchKernelEx(&lc,kfn,(const uint8_t*)Wp.data_ptr(),map,
    (__nv_bfloat16*)out.data_ptr(),ws.data_ptr<float>(),cnt.data_ptr<int>(),m,N,K)==cudaSuccess,"cluster launch");
}
}

void g64(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t N,
          int64_t ST, int64_t TOK, int64_t MODE) {
#define L(st,s,tok,md) if(ST==st && S==s && TOK==tok && MODE==md) return q64::launch_g<st,s,tok,md>(Wp,x,out,ws,cnt,N);
  L(7,3,128,7)
  TORCH_CHECK(false, "no config");
}
"""
_q64_WG="template<int N> __device__ __forceinline__ void wgmma(float*,uint64_t,uint64_t);\n"
for tok in (128,):
 nr=tok//2; outs=",".join(f"%{i}" for i in range(nr)); cons=", ".join(f'"+f"(d[{i}])' for i in range(nr))
 _q64_WG+=(f'template<> __device__ __forceinline__ void wgmma<{tok}>(float* d,uint64_t da,uint64_t db) {{\n'
     f' asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nr+2}, 0;\\n"\n'
     f' "wgmma.mma_async.sync.aligned.m64n{tok}k16.f32.bf16.bf16 {{{outs}}}, %{nr}, %{nr+1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
     f' : {cons} : "l"(da),"l"(db),"r"(1));\n}}\n')
_q64_CUDA=_q64_CUDA.replace("WGMMA_FN",_q64_WG)

_q64_CPP = "void g64(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t N, int64_t ST, int64_t TOK, int64_t MODE);"


def _q64_build(name="nov1_qkvcl64_v1"):
    return load_inline(name, cpp_sources=_q64_CPP, cuda_sources=_q64_CUDA, functions=["g64"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"])


def _q64_pack(w):
    N, K = w.shape
    v = w.view(N // 64, 64, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)[:, None]
    idx = torch.arange(8, device=w.device)[None, :] ^ (r & 7)
    return v[:, :, r, idx, :].contiguous().view(-1)


_qcl_original_prepare = prepare
_qcl_original_kernel_fn = kernel_fn

def prepare(weights):
    return _qcl_original_prepare(weights)

def kernel_fn(data, state):
    cfg=data["config"]
    if cfg["layer"]=="qkv_gate" and 17<=cfg["m"]<=128 and cfg["n"]==2304 and cfg["k"]==8192 and all(k in state for k in ("qcl_wp", "tws", "tcnt")):
        x=data["x"].contiguous()
        out=torch.empty((cfg["m"],cfg["n"]),device=x.device,dtype=torch.bfloat16)
        if cfg["m"]<=32:
            state["qcl_ext"].g128(state["qcl_wp"],x,out,state["tws"],state["tcnt"],3,cfg["n"],6,32,7)
        else:
            state["qcl_ext"].g64(state["qcl_wp"],x,out,state["tws"],state["tcnt"],3,cfg["n"],7,128,7)
        return out
    return _qcl_original_kernel_fn(data,state)


_O_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 c12_ld16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 c12_ld8(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ float2 c12_bf2f(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ uint32_t c12b_h(uint32_t x) {
    return ((x & 0x08080808u) << 4) | (x & 0x07070707u) | 0x38383838u;
}
template <int TPR, int K, int UJ, int TH>
__global__ void __launch_bounds__(TH) c12b_gemv_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ sm,
        const uint8_t* __restrict__ nib, const int* __restrict__ poff, const int* __restrict__ pcol,
        const float* __restrict__ pcorr, __nv_bfloat16* __restrict__ out, float scale, float inv_scale) {
    constexpr int CPR = K / 16;
    constexpr int J = CPR / TPR;
    static_assert(J >= 1 && CPR % TPR == 0 && J % UJ == 0, "bad tiling");
    constexpr int G = TH / TPR;
    constexpr int WPG = TPR / 32;
    const int tid = threadIdx.x, g = tid / TPR, t = tid % TPR;
    const int row = blockIdx.x * G + g;
    float acc = 0.f, acc2 = 0.f;
    const int cap=poff[0];
    uint2 pv=make_uint2(0,0);
    if(t<cap) pv=__ldg((const uint2*)pcol+row*cap+t);
    const uint8_t* sr = sm + (size_t)row * K;
    const uint8_t* nr = nib + (size_t)row * (K / 2);
#pragma unroll 1
    for (int j0 = 0; j0 < J; j0 += UJ) {
        uint4 sv[UJ]; uint2 nv[UJ];
#pragma unroll
        for (int u = 0; u < UJ; ++u) {
            const int c = (j0 + u) * TPR + t;
            sv[u] = c12_ld16(sr + (size_t)c * 16);
            nv[u] = c12_ld8(nr + (size_t)c * 8);
        }
#pragma unroll
        for (int u = 0; u < UJ; ++u) {
            const int c = (j0 + u) * TPR + t;
            const uint4 xa = *reinterpret_cast<const uint4*>(x + (size_t)c * 16);
            const uint4 xb = *reinterpret_cast<const uint4*>(x + (size_t)c * 16 + 8);
            const uint32_t xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const uint32_t ls[4] = {sv[u].x, sv[u].y, sv[u].z, sv[u].w};
            const uint32_t hs[4] = {(nv[u].x&0x87878787u)+0x38383838u,(__funnelshift_r(nv[u].x,nv[u].x,4)&0x87878787u)+0x38383838u,(nv[u].y&0x87878787u)+0x38383838u,(__funnelshift_r(nv[u].y,nv[u].y,4)&0x87878787u)+0x38383838u};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t w01 = __byte_perm(ls[q], hs[q], 0x5140u), w23 = __byte_perm(ls[q], hs[q], 0x7362u);
                const float2 x01 = c12_bf2f(xs[2 * q]), x23 = c12_bf2f(xs[2 * q + 1]);
                acc = fmaf(__uint_as_float(w01 << 16), x01.x, acc);
                acc2 = fmaf(__uint_as_float(w01 & 0xffff0000u), x01.y, acc2);
                acc = fmaf(__uint_as_float(w23 << 16), x23.x, acc);
                acc2 = fmaf(__uint_as_float(w23 & 0xffff0000u), x23.y, acc2);
            }
        }
    }
    if(t<cap) acc=fmaf(__bfloat162float(x[pv.x]),__uint_as_float(pv.y)*inv_scale,acc);

    acc += acc2;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if constexpr(WPG==1) {if(t==0) out[row]=__float2bfloat16(acc*scale);}
    else {
    __shared__ float red[TH / 32];
    const int warp = tid / 32, lane = tid % 32;
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (t == 0) {
        float s = 0.f;
#pragma unroll
        for (int ww = 0; ww < WPG; ++ww) s += red[g * WPG + ww];
        out[row] = __float2bfloat16(s * scale);
    }
    }
}

#define C12L(TPR_, K_, UJ_, TH_)                                                                         \
    if (tpr == TPR_ && k == K_ && uj == UJ_ && th == TH_) {                                              \
        constexpr int TH = TH_;                                                                          \
        constexpr int G = TH / TPR_;                                                                     \
        TORCH_CHECK(n % G == 0);                                                                         \
        c12b_gemv_kernel<TPR_, K_, UJ_, TH><<<n / G, TH, 0, stream>>>(                                   \
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), sm.data_ptr<uint8_t>(), nib.data_ptr<uint8_t>(), \
            poff.data_ptr<int>(), pcol.data_ptr<int>(), pcorr.data_ptr<float>(),                        \
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)scale, (float)(1.0 / scale));     \
        return;                                                                                          \
    }

void c12_gemv(torch::Tensor x, torch::Tensor sm, torch::Tensor nib, torch::Tensor poff, torch::Tensor pcol,
              torch::Tensor pcorr, torch::Tensor out, double scale, int64_t tpr, int64_t uj, int64_t th) {
    TORCH_CHECK(pcol.dim()==3 && pcol.size(1)<=tpr, "bounded slot capacity exceeds row threads");
    const int k = x.size(1), n = out.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    C12L(32, 1024, 2, 256)
    TORCH_CHECK(false, "no c12_gemv instantiation");
}
"""

_O_CPP = 'void c12_gemv(torch::Tensor x, torch::Tensor sm, torch::Tensor nib, torch::Tensor poff, torch::Tensor pcol, torch::Tensor pcorr, torch::Tensor out, double scale, int64_t tpr, int64_t uj, int64_t th);'

def _o_build():
    return load_inline("nov1_oready_v1", cpp_sources=_O_CPP, cuda_sources=_O_CUDA,
                       functions=["c12_gemv"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                       verbose=False)

def _o_patch_slots(p):
    off = p["poff"].long()
    counts = off[1:] - off[:-1]
    cap = max(1, int(counts.max()))
    if cap > 32:
        return None
    n = counts.numel()
    rows = torch.repeat_interleave(torch.arange(n, device=off.device), counts)
    indices = torch.arange(rows.numel(), device=off.device) - off[rows]
    records = torch.zeros(n, cap, 2, device=off.device, dtype=torch.int32)
    records[rows, indices, 0] = p["pcol"]
    records[rows, indices, 1] = p["pcorr"].view(torch.int32)
    capacity = torch.tensor([cap], device=off.device, dtype=torch.int32)
    return capacity, records

def _o_run(x, p, patch_slots, ext):
    capacity, records = patch_slots
    n = p["poff"].numel() - 1
    out = torch.empty((1, n), device=x.device, dtype=torch.bfloat16)
    ext.c12_gemv(x.contiguous(), p["sm"], p["nib"], capacity, records,
                p["pcorr"], out, p["scale"], 32, 2, 256)
    return out

_o_previous_prepare = prepare
_o_previous_kernel = kernel_fn


def prepare(weights):
    with ThreadPoolExecutor(1) as pool:
        ext_future = pool.submit(_o_build)
        state = _o_previous_prepare(weights)
        state['o_patch_slots'] = _o_patch_slots(state['o_c12'])
        state['o_ext'] = ext_future.result()
    return state


def kernel_fn(data, state):
    cfg = data['config']
    if (cfg['layer'] == 'o' and cfg['m'] == 1
            and cfg['n'] == state['o_c12']['poff'].numel() - 1
            and state['o_patch_slots'] is not None):
        return _o_run(data['x'], state['o_c12'], state['o_patch_slots'], state['o_ext'])
    return _o_previous_kernel(data, state)


_Q1_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace m1csr {


__device__ __forceinline__ uint4 c12_ld16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 c12_ld8(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t c12_ld4(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float2 c12_bf2f(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ uint32_t c12b_h(uint32_t x) {
    return ((x & 0x08080808u) << 4) | (x & 0x07070707u) | 0x38383838u;
}
template <int TPR, int K, int UJ0, int TH>
__global__ void __launch_bounds__(TH) c12b_gemv_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ sm,
        const uint8_t* __restrict__ nib, const int* __restrict__ poff, const int* __restrict__ pcol,
        const float* __restrict__ pcorr, __nv_bfloat16* __restrict__ out, float scale, float inv_scale) {
    constexpr int CPR = K / 8;
    constexpr int UJ=2*UJ0;
    constexpr int J = CPR / TPR;
    static_assert(J >= 1 && CPR % TPR == 0 && J % UJ == 0, "bad tiling");
    constexpr int G = TH / TPR;
    constexpr int WPG = TPR / 32;
    const int tid = threadIdx.x, g = tid / TPR, t = tid % TPR;
    const int row = blockIdx.x * G + g;
    float acc = 0.f, acc2 = 0.f;
    const uint8_t* sr = sm + (size_t)row * K;
    const uint8_t* nr = nib + (size_t)row * (K / 2);
#pragma unroll 1
    for (int j0 = 0; j0 < J; j0 += UJ) {
        uint2 sv[UJ]; uint32_t nv[UJ];
#pragma unroll
        for (int u = 0; u < UJ; ++u) {
            const int c = (j0 + u) * TPR + t;
            sv[u] = c12_ld8(sr + (size_t)c * 8);
            nv[u] = c12_ld4(nr + (size_t)c * 4);
        }
#pragma unroll
        for (int u = 0; u < UJ; ++u) {
            const int c = (j0 + u) * TPR + t;
            const uint4 xa = *reinterpret_cast<const uint4*>(x + (size_t)c * 8);
            const uint32_t xs[4] = {xa.x, xa.y, xa.z, xa.w};
            const uint32_t ls[2] = {sv[u].x, sv[u].y};
            const uint32_t hs[2] = {(nv[u]&0x87878787u)+0x38383838u,(__funnelshift_r(nv[u],nv[u],4)&0x87878787u)+0x38383838u};
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint32_t w01 = __byte_perm(ls[q], hs[q], 0x5140u), w23 = __byte_perm(ls[q], hs[q], 0x7362u);
                const float2 x01 = c12_bf2f(xs[2 * q]), x23 = c12_bf2f(xs[2 * q + 1]);
                acc = fmaf(__uint_as_float(w01 << 16), x01.x, acc);
                acc2 = fmaf(__uint_as_float(w01 & 0xffff0000u), x01.y, acc2);
                acc = fmaf(__uint_as_float(w23 << 16), x23.x, acc);
                acc2 = fmaf(__uint_as_float(w23 & 0xffff0000u), x23.y, acc2);
            }
        }
    }
    {
        const int p0 = poff[row], p1 = poff[row + 1];
        for (int p = p0 + t; p < p1; p += TPR)
            acc = fmaf(__bfloat162float(x[pcol[p]]), pcorr[p] * inv_scale, acc);
    }
    acc += acc2;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float red[TH / 32];
    const int warp = tid / 32, lane = tid % 32;
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (t == 0) {
        float s = 0.f;
#pragma unroll
        for (int ww = 0; ww < WPG; ++ww) s += red[g * WPG + ww];
        out[row] = __float2bfloat16(s * scale);
    }
}

#define C12L(TPR_, K_, UJ_, TH_)                                                                         \
    if (tpr == TPR_ && k == K_ && uj == UJ_ && th == TH_) {                                              \
        constexpr int TH = TH_;                                                                          \
        constexpr int G = TH / TPR_;                                                                     \
        TORCH_CHECK(n % G == 0);                                                                         \
        c12b_gemv_kernel<TPR_, K_, UJ_, TH><<<n / G, TH, 0, stream>>>(                                   \
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), sm.data_ptr<uint8_t>(), nib.data_ptr<uint8_t>(), \
            poff.data_ptr<int>(), pcol.data_ptr<int>(), pcorr.data_ptr<float>(),                        \
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)scale, (float)(1.0 / scale));     \
        return;                                                                                          \
    }

}
void m1_chunk8(torch::Tensor x, torch::Tensor sm, torch::Tensor nib, torch::Tensor poff, torch::Tensor pcol,
              torch::Tensor pcorr, torch::Tensor out, double scale, int64_t tpr, int64_t uj, int64_t th) {
    const int k = x.size(1), n = out.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    using namespace m1csr;
    C12L(64, 8192, 8, 128)
    TORCH_CHECK(false, "no c12_gemv instantiation");
}
#undef C12L
"""

_Q1_CPP = 'void m1_chunk8(torch::Tensor x, torch::Tensor sm, torch::Tensor nib, torch::Tensor poff, torch::Tensor pcol, torch::Tensor pcorr, torch::Tensor out, double scale, int64_t tpr, int64_t uj, int64_t th);'

def _q1_run(x, p, ext):
    n = p["poff"].numel() - 1
    out = torch.empty((1, n), device=x.device, dtype=torch.bfloat16)
    ext.m1_chunk8(x.contiguous(), p["sm"], p["nib"], p["poff"], p["pcol"], p["pcorr"],
                  out, p["scale"], 64, 8, 128)
    return out

_Q1_CUDA = _Q1_CUDA.replace('c12b_gemv_kernel<TPR_, K_, UJ_, TH><<<',
                           'm1csr::c12b_gemv_kernel<TPR_, K_, UJ_, TH><<<')
C12_CUDA += "\n#undef C12L\n" + _Q1_CUDA
C12_CPP += "\n" + _Q1_CPP
_q1_previous_kernel = kernel_fn


def kernel_fn(data, state):
    cfg = data['config']
    if (cfg['layer'] == 'qkv_gate' and cfg['m'] == 1
            and cfg['n'] == 2304 and cfg['k'] == 8192):
        return _q1_run(data['x'], state['qkv_gate_c12'], state['ext3'])
    return _q1_previous_kernel(data, state)


# MIT License
# Copyright (c) 2026 Nathen Fernandes
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# The above copyright notice and this permission notice shall be included in all
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER

import hashlib


ALT_O8_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SM3D __device__ __forceinline__

SM3D int4 alt_o8_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SM3D uint4 alt_o8_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SM3D uint32_t alt_o8_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SM3D uint32_t alt_o8_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SM3D void alt_o8_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

SM3D void alt_o8_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = alt_o8_prmt(T0, T1, cm);
  const uint32_t hhi = alt_o8_prmt(T0, T1, cm >> 16);
  a[0] = alt_o8_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = alt_o8_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = alt_o8_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = alt_o8_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void alt_o8_never(void* p) { asm volatile("trap;"); }

SM3D void alt_o8_order_point(int m, void* p) {}

SM3D uint32_t alt_o8_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SM3D uint32_t alt_o8_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SM3D uint32_t alt_o8_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SM3D void alt_o8_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SM3D void alt_o8_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SM3D void alt_o8_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SM3D void alt_o8_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SM3D void alt_o8_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SM3D void alt_o8_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SM3D bool alt_o8_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}



SM3D void alt_o8_wait_bar(uint32_t bar) { while (!alt_o8_mbar_try(bar)) {} }

SM3D void alt_o8_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SM3D float4 alt_o8_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SM3D void alt_o8_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SM3D void alt_o8_store(float* p, float v) { *p = v; }

template <int FMT> struct Sm3Fmt;
template <> struct Sm3Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Sm3Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Sm3Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SM3D void alt_o8_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Sm3Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Sm3Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      alt_o8_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      alt_o8_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      alt_o8_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      alt_o8_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

template <int NR>
SM3D void alt_o8_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

template <class Emit>
SM3D void alt_o8_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) alt_o8_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) alt_o8_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Sm3Fmt<FMT>::NL, NA = Sm3Fmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = alt_o8_smem_u32(&s_bar);
    uint32_t rank = 0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {
    if constexpr (PUSH) {
      rank = alt_o8_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        alt_o8_mbar_init(bar, 1);
        alt_o8_mbar_expect(bar, parts * RT * TV * 128u);
        alt_o8_fence_init();
      }
      alt_o8_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = alt_o8_lde(esc + (size_t)gw * 32 + lane);

    }

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = alt_o8_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && !(OPT & 2)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = alt_o8_ldx(xp);
          xv[slot][n][1] = alt_o8_ldx(xp + 8);
        }
      }
    };
    uint4 xq1[MT][2];
    if constexpr (OPT & 2) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + 64;
        xq1[n][0] = alt_o8_ldx(xp);
        xq1[n][1] = alt_o8_ldx(xp + 8);
      }
    }
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    if constexpr (!(OPT & 4)) alt_o8_order_point(m, outp);
    if constexpr (OPT & 1) {
    if constexpr (PUSH) {
      rank = alt_o8_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        alt_o8_mbar_init(bar, 1);
        alt_o8_mbar_expect(bar, parts * RT * TV * 128u);
        alt_o8_fence_init();
      }
      alt_o8_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = alt_o8_lde(esc + (size_t)gw * 32 + lane);

    }

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) alt_o8_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr (OPT & 2) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              uint4 u, v;
              if (si == 1) {
                u = xq1[n][0];
                v = xq1[n][1];
              } else {
                u = alt_o8_ldx(xp);
                v = alt_o8_ldx(xp + 8);
              }
              b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
              b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) alt_o8_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) alt_o8_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) alt_o8_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  alt_o8_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) alt_o8_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          alt_o8_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) alt_o8_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                alt_o8_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) alt_o8_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          if constexpr (OPT & 8) { emit_full(idx, v); return; }
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) alt_o8_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
              part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            alt_o8_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            alt_o8_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) alt_o8_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          if constexpr (RED == 2) {
            alt_o8_cl_wait();
            if (t < TV) {
              const uint32_t rbar = alt_o8_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g);
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else alt_o8_st_async4(alt_o8_mapa(alt_o8_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            alt_o8_wait_bar(bar);
            alt_o8_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + n * 4 + t) * 8 + g)] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            alt_o8_cl_wait();
            const uint32_t rbar = alt_o8_mapa(bar, 0);
            alt_o8_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else alt_o8_st_async4(alt_o8_mapa(alt_o8_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            alt_o8_wait_bar(bar);
            alt_o8_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int alt_o8_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int alt_o8_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = alt_o8_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = alt_o8_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int alt_o8_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 0: return alt_o8_launch_t<1,1,1,2,0,0,256,0,8192,1024,1,8,2,1,6>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
    default: return -99;
  }
}
"""

ALT_O8_CPP = r"""

#include <pybind11/pybind11.h>
#include <stdint.h>
int alt_o8_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""

ALT_O8_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

ALT_O8_ESC_CAP = 32

def alt_o8_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def alt_o8_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def alt_o8_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(ALT_O8_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = alt_o8_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def alt_o8_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(ALT_O8_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def alt_o8_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def alt_o8_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def alt_o8_stream(pk, rt, wr, wk, ku, s):
    data = pk['data']
    R, C, B = data.shape
    geo = alt_o8_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, ALT_O8_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > ALT_O8_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = alt_o8_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def alt_o8_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.alt_o8_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

def _public_o8_build():
    return load_inline('bf16_xfirst_o8_' + hashlib.sha256(ALT_O8_CUDA_TEMPLATE.encode()).hexdigest()[:12],ALT_O8_CPP,
        cuda_sources=ALT_O8_CUDA_TEMPLATE,functions=['alt_o8_launch'],
        extra_cuda_cflags=['-O3','-lineinfo'],no_implicit_headers=True,
        with_pytorch_error_handling=False,verbose=False)

def _public_o8_pack(weight):
    if (weight.dtype != torch.bfloat16 or not weight.is_cuda or
            tuple(weight.shape) != (8192,1024)):
        return None
    values = alt_o8_units(weight)
    data,base,esc = alt_o8_c12_bytes(values)
    if not torch.equal(alt_o8_c12_unpack(data,base,esc),values):
        return None
    pk = {'data':data,'t01':alt_o8_table(base),'u01':0,'fmt':1,
          'esc':esc+(torch.zeros_like(esc[0]),)}
    return alt_o8_stream(pk,1,1,8,2,1)

def _public_o8_run(x,plan,ext):
    if (plan is None or x.dtype != torch.bfloat16 or not x.is_cuda
            or x.ndim != 2 or not 2 <= x.shape[0] <= 8
            or x.shape[1] != 1024 or not x.is_contiguous() or x.data_ptr() % 16
            or x.device != plan['wp'].device):
        return None
    out=torch.empty((x.shape[0],8192),device=x.device,dtype=torch.bfloat16)
    rc=alt_o8_launch_raw(ext,0,plan,x,out,8192,(1,8,2,1))
    if rc: raise RuntimeError(f'o native launch failed: {rc}')
    return out

dd_decodediet_CPSSM_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define CPSSD __device__ __forceinline__

CPSSD int4 dd_cap2_b_cpssm_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

CPSSD uint4 dd_cap2_b_cpssm_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

CPSSD uint32_t dd_cap2_b_cpssm_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

CPSSD uint32_t dd_cap2_b_cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

CPSSD void dd_cap2_b_cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

CPSSD void dd_cap2_b_cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x5140u);
  a[1] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x7362u);
  a[2] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x5140u);
  a[3] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x7362u);
}


CPSSD void dd_cap2_b_cpssm_order_point(int m, void* p) {}

CPSSD uint32_t dd_cap2_b_cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

CPSSD uint32_t dd_cap2_b_cpssm_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

CPSSD uint32_t dd_cap2_b_cpssm_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

CPSSD void dd_cap2_b_cpssm_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

CPSSD void dd_cap2_b_cpssm_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

CPSSD void dd_cap2_b_cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

CPSSD void dd_cap2_b_cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

CPSSD bool dd_cap2_b_cpssm_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}



CPSSD void dd_cap2_b_cpssm_wait_bar(uint32_t bar) { while (!dd_cap2_b_cpssm_mbar_try(bar)) {} }

CPSSD void dd_cap2_b_cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

CPSSD float4 dd_cap2_b_cpssm_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

CPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
CPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }

template <int FMT> struct CpsSmFmt;
template <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
CPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < CpsSmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < CpsSmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      dd_cap2_b_cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      dd_cap2_b_cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      dd_cap2_b_cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      dd_cap2_b_cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

template <int NR>
CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

template <class Emit>
CPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  static_assert(DIAG == 0 && FMT <= 1 && RED == 0, "Only full-compute BF16 routes are enabled");
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = dd_cap2_b_cpssm_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        dd_cap2_b_cpssm_mbar_init(bar, 1);
        dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);
        dd_cap2_b_cpssm_fence_init();
      }
      dd_cap2_b_cpssm_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4* rawring = reinterpret_cast<int4*>(smem);
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0) {
        if (si < KU) {
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    dd_cap2_b_cpssm_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
        } else {
          if constexpr (CP > 0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if constexpr (CP > 0) stage_weights(si%CP,si+CP);
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) dd_cap2_b_cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          dd_cap2_b_cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) dd_cap2_b_cpssm_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + rawbytes);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
          if constexpr (RED == 2) {
            dd_cap2_b_cpssm_cl_wait();
            if (t < TV) {
              const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            dd_cap2_b_cpssm_cl_wait();
            const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
            dd_cap2_b_cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int dd_cap2_b_cpssm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    lc.numAttrs = 2;
  }
  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
  if (query == 4) return (int)sm;
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""

dd_decodediet_CPSSM_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'

dd_decodediet_CPSSM_ESC_CAP = 32

def dd_decodediet_dd_cap2_b_cpssm_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = dd_decodediet_cpstage___to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = dd_decodediet_cpstage___to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def dd_decodediet_dd_cap2_b_cpssm_table(base):
    return base * 16843009

def dd_decodediet_dd_cap2_b_cpssm_pack_format(w, fmt):
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [dd_decodediet_dd_cap2_b_cpssm_units(hi), dd_decodediet_dd_cap2_b_cpssm_units(lo)]
    else:
        mats = [dd_decodediet_dd_cap2_b_cpssm_units(w)]
    if fmt in (0, 2):
        data = torch.cat([dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v)
        if not torch.equal(dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(dd_decodediet_dd_cap2_b_cpssm_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def dd_decodediet_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def dd_decodediet_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s):
    data = pk['data']
    R, C, B = data.shape
    geo = dd_decodediet_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, dd_decodediet_CPSSM_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > dd_decodediet_CPSSM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = dd_decodediet_cpstage___to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.dd_cap2_b_cpssm_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

def dd_decodediet_cpstage___to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def dd_decodediet_cpstage___to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def dd_decodediet_cps_build(family, instances, depth):
    is32 = False
    prefix = 'dd_cap2_b_cpssm_'
    template = dd_decodediet_CPSSM_CUDA_TEMPLATE
    cpp = dd_decodediet_CPSSM_CPP
    cases = []
    for i, inst in enumerate(instances):
        full = inst if len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    source = template.replace('@@CASES@@', '\n'.join(cases))
    name = 'cps_' + family + '_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name, cpp, cuda_sources=source, functions=[prefix + 'launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

_PUBLIC16_ROUTES = {
    'pooler': ((1, 2, 1, 2, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1), (1, 8, 16, 1)),
    'unpooler': ((1, 2, 1, 2, 0, 0, 256, 0, 8192, 4096, 2, 4, 16, 1), (2, 4, 16, 1)),
}

def public16_prepare(weights):
    instances = [i for inst, cfg in _PUBLIC16_ROUTES.values() for i in (inst, (0,) + inst[1:])]
    ext = dd_decodediet_cps_build('public16_ready', instances, 2)
    state = {'ext': ext, 'plans': {}}
    for layer, (inst, cfg) in _PUBLIC16_ROUTES.items():
        w = weights[layer]
        if w.dtype != torch.bfloat16 or tuple(w.shape) != (inst[8], inst[9]):
            continue
        for fmt in (1, 0):
            packed = dd_decodediet_dd_cap2_b_cpssm_pack_format(w, fmt)
            sp = None if packed is None else dd_decodediet_dd_cap2_b_cpssm_stream(packed, 1, *cfg)
            if sp is not None:
                sp.update(inst_id=instances.index((fmt,) + inst[1:]), cfg=cfg, n=inst[8], k=inst[9])
                state['plans'][layer] = sp
                break
    return state

def public16_run(x, layer, n, state):
    sp = state['plans'].get(layer)
    if (sp is None or x.ndim != 2 or not 9 <= x.shape[0] <= 16 or n != sp['n']
        or x.shape[1] != sp['k'] or x.dtype != torch.bfloat16 or not x.is_cuda
        or not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp['wp'].device):
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = dd_decodediet_dd_cap2_b_cpssm_launch_raw(state['ext'], sp['inst_id'], sp, x, out, n, sp['cfg'])
    if rc:
        raise RuntimeError(f'public16 launch failed: {rc}')
    return out

def dd_decodediet_tt_mw_mma(n):
    nr = n // 2
    regs = ','.join((f'%{i}' for i in range(nr)))
    outs = ','.join((f'"+f"(d[{i}])' for i in range(nr)))
    inputs = ','.join([f'"r"(a[{i}])' for i in range(16)] + [f'"l"(b+{2 * i})' for i in range(4)])
    ops = ['wgmma.fence.sync.aligned;']
    for kk in range(4):
        ar = ','.join((f'%{nr + 4 * kk + i}' for i in range(4)))
        ops.append(f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{ar}}}, %{nr + 16 + kk}, 1, 1, 1, 0;')
    ops.append('wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;')
    return f'D void mma{n}(float* d,uint32_t* a,uint64_t b) {{asm volatile("' + ' '.join(ops) + f'" : {outs} : {inputs} : "memory");}}'

dd_decodediet_tt_mw_CUDA_PREFIX = '''\
// dd_cap2_b_


#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define D __device__ __forceinline__
D uint32_t addr(void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
D void waitbar(uint32_t b,int p) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(p) : "memory");
}
D void arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
D void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
D uint64_t desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
D void tma(uint32_t d,const void* map,int k,int row,uint32_t b,uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(k),"r"(row),"r"(b),"l"(pol) : "memory");
}
D uint4 ldw(const uint4* p,uint64_t policy) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p),"l"(policy));
  return v;
}
D uint32_t prmt(uint32_t a,uint32_t b,uint32_t s) {
  uint32_t d;asm("prmt.b32 %0,%1,%2,%3;":"=r"(d):"r"(a),"r"(b),"r"(s));return d;
}
D void dec(uint32_t L0,uint32_t L1,uint32_t C,uint32_t T0,uint32_t T1,uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = prmt(L0, low_high, 0x5140u);
  a[1] = prmt(L0, low_high, 0x7362u);
  a[2] = prmt(L1, high_high, 0x5140u);
  a[3] = prmt(L1, high_high, 0x7362u);
}
D void patch(uint32_t* a,uint32_t e) {
  uint32_t reg=(e>>8)&31u,xr=(e&127u)<<(8+((e>>7)&1u)*16);
  #pragma unroll
  for(int r=0;r<16;r++) if(reg==r)a[r]^=xr;
}

'''

dd_decodediet_tt_mw_CUDA_CORE = r"""

template<int BN,int R,int WK,int PF,int Q,bool C12,int CAP>
__global__ __launch_bounds__(128*WK,CAP) void m32w_gemm(
    const __grid_constant__ CUtensorMap tx,const uint4* __restrict__ w,
    const uint32_t* __restrict__ esc,__nv_bfloat16* out,int m,int n,int k,int split,uint32_t t0,uint32_t t1) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int RW=R/16,NT=128*WK,RP=R+4,SB=BN*128,WS=(Q*(SB+8)+1023)/1024*1024,NL=C12?3:4;
  int tid=threadIdx.x,wg=tid/128,warp=tid%128/32,lane=tid%32;
  uint32_t base0=addr(sm),base=base0+wg*WS,full=base+Q*SB;
  int rank=blockIdx.x%split,nt=blockIdx.x/split,mt=blockIdx.y;
  int kb0=(k/64)*(rank*WK+wg)/(split*WK),nkb=(k/64)*(rank*WK+wg+1)/(split*WK)-kb0;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0,1.0;":"=l"(px));
  if(tid%128==0) {
    for(int s=0;s<Q;s++)asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  auto loadx=[&](int i) {
    if(tid%128==0 && i<nkb) {
      int s=i%Q;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
      tma(base+s*SB,&tx,(kb0+i)*64,mt*BN,full+s*8,px);
    }
  };
  #pragma unroll
  for(int s=0;s<Q;s++)loadx(s);
  uint32_t e0=0xffffffffu,e1=0xffffffffu,nxt=0xffffffffu;int ep=0;
  if(C12 && warp<RW) {
    const uint32_t* el=esc+((nt*split*WK+rank*WK+wg)*RW+warp)*64;
    e0=el[lane];e1=el[lane+32];nxt=__shfl_sync(0xffffffffu,e0,0);
  }
  uint4 raw[PF][NL]={};
  auto load=[&](int slot,int i) {
    if(i<nkb && warp<RW) {
      const uint4* src=w+((long)(nt*(k/64)+kb0+i)*RW+warp)*NL*32+lane;
      #pragma unroll
      for(int l=0;l<NL;l++)raw[slot][l]=ldw(src+l*32,pw);
    }
  };
  #pragma unroll
  for(int p=0;p<PF;p++)load(p,p);
  float acc[BN/2];
  #pragma unroll
  for(int j=0;j<BN/2;j++)asm volatile("mov.b32 %0,0;":"=f"(acc[j]));
  #pragma unroll 1
  for(int ib=0;ib<nkb;ib+=PF) {
    #pragma unroll
    for(int p=0;p<PF;p++) {
      int i=ib+p;if(i>=nkb)break;
      uint32_t a[16];
      if constexpr(C12) {
        dec(raw[p][0].x,raw[p][0].y,raw[p][2].x,t0,t1,a);
        dec(raw[p][0].z,raw[p][0].w,raw[p][2].y,t0,t1,a+4);
        dec(raw[p][1].x,raw[p][1].y,raw[p][2].z,t0,t1,a+8);
        dec(raw[p][1].z,raw[p][1].w,raw[p][2].w,t0,t1,a+12);
      } else {
        #pragma unroll
        for(int l=0;l<4;l++) {
          a[4*l]=raw[p][l].x;a[4*l+1]=raw[p][l].y;a[4*l+2]=raw[p][l].z;a[4*l+3]=raw[p][l].w;
        }
      }
      load(p,i+PF);
      if constexpr(C12) {
        while((nxt>>18)==uint32_t(i)) {
          if(lane==int((nxt>>13)&31u))patch(a,nxt);
          ++ep;
          uint32_t ev=ep<32?e0:e1;
          nxt=__shfl_sync(0xffffffffu,ev,ep&31);
          if(ep>=64)nxt=0xffffffffu;
        }
      }
      int s=i%Q;
      waitbar(full+s*8,(i/Q)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++)asm volatile("":"+f"(acc[j])::"memory");
      if constexpr(BN==16)mma16(acc,a,desc(base+s*SB));
      if constexpr(BN==32)mma32(acc,a,desc(base+s*SB));
      if constexpr(BN==64)mma64(acc,a,desc(base+s*SB));
      #pragma unroll
      for(int j=0;j<BN/2;j++)asm volatile("":"+f"(acc[j])::"memory");
      loadx(i+Q);
    }
  }
  __syncthreads();
  if(tid%128==0) {
    for(int s=0;s<Q;s++)asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(full+s*8) : "memory");
  }
  __syncthreads();
  int row=warp*16+lane/4,col=2*(lane%4);
  #pragma unroll
  for(int j=0;j<BN/8;j++) {
    #pragma unroll
    for(int h=0;h<2;h++) {
      if(warp>=RW)continue;
      ((float*)sm)[(wg*BN+col+8*j)*RP+row+8*h]=acc[4*j+2*h];
      ((float*)sm)[(wg*BN+col+8*j+1)*RP+row+8*h]=acc[4*j+2*h+1];
    }
  }
  __syncthreads();
  if(split>1)cluster_sync();
  for(int q=tid+rank*NT;q<BN*(R/4);q+=NT*split) {
    int token=q/(R/4),row=(q%(R/4))*4;
    if(mt*BN+token>=m)continue;
    float4 sum=make_float4(0,0,0,0);
    for(int pp=0;pp<split*WK;pp++) {
      int s=pp/WK;
      uint32_t remote=base0+((pp%WK*BN+token)*RP+row)*4;
      if(split>1)asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(remote):"r"(remote),"r"(s));
      float4 v;
      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(remote):"memory");
      sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
    }
    __nv_bfloat162 lo=__floats2bfloat162_rn(sum.x,sum.y),hi=__floats2bfloat162_rn(sum.z,sum.w);
    *(uint2*)(out+(long)(mt*BN+token)*n+nt*R+row)=make_uint2(*(uint32_t*)&lo,*(uint32_t*)&hi);
  }
  __syncthreads();
  if(split>1)cluster_sync();
}

"""

dd_decodediet_tt_mw_CUDA_MAP = '''\

using EncodeFn=decltype(&cuTensorMapEncodeTiled);
int map(CUtensorMap* tm,const void* ptr,int rows,int k,int box) {
  static EncodeFn encode=nullptr;
  if(!encode) {cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);}
  uint64_t dims[]={uint64_t(k),uint64_t(rows)},stride[]={uint64_t(k)*2};uint32_t b[]={64,uint32_t(box)},es[]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

'''

dd_decodediet_tt_mw_CUDA_HOST = r"""
template<int BN,int R,int WK,int PF,int Q,bool C12,int CAP>
int launch_t(const void* x,const void* w,const void* e,void* out,int m,int n,int k,int split,uint64_t tab,cudaStream_t st) {
  CUtensorMap tx;int rc=map(&tx,x,m,k,BN);if(rc)return rc;
  constexpr int a=WK*((Q*(BN*128+8)+1023)/1024*1024),b=WK*BN*(R+4)*4,smem=a>b?a:b;
  auto kern=m32w_gemm<BN,R,WK,PF,Q,C12,CAP>;
  static bool ready=false;
  if(!ready) {
    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));if(rc)return rc;
    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1));if(rc)return rc;
    ready=true;
  }
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((n/R)*split,(m+BN-1)/BN);cfg.blockDim=dim3(128*WK);cfg.dynamicSmemBytes=smem;cfg.stream=st;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={unsigned(split),1,1};
  if(split>1){cfg.attrs=&attr;cfg.numAttrs=1;}
  return int(cudaLaunchKernelEx(&cfg,kern,tx,(const uint4*)w,(const uint32_t*)e,(__nv_bfloat16*)out,m,n,k,split,uint32_t(tab),uint32_t(tab>>32)));
}
int launch(int id,uint64_t x,uint64_t w,uint64_t e,uint64_t out,int m,int n,int k,int split,uint64_t tab,uint64_t st) {
  switch(id) {DISPATCH}
  return -1;
}
int info(int id){cudaFuncAttributes fa={};switch(id){INFO}return fa.numRegs*10000+fa.localSizeBytes;}
"""

dd_decodediet_tt_mw_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint launch(int,uint64_t,uint64_t,uint64_t,uint64_t,int,int,int,int,uint64_t,uint64_t);\nint info(int);\n'

def dd_decodediet_tt_mw_cuda_source(instances):
    cases = []
    attrs = []
    for i, inst in enumerate(instances):
        bn, r, wk, pf, q, c, cap = inst
        params = f'{bn},{r},{wk},{pf},{q},{str(c).lower()},{cap}'
        cases.append(f'case {i}: return launch_t<{params}>((void*)x,(void*)w,(void*)e,(void*)out,m,n,k,split,tab,(cudaStream_t)st);')
        attrs.append(f'case {i}:cudaFuncGetAttributes(&fa,m32w_gemm<{params}>);break;')
    return dd_decodediet_tt_mw_CUDA_PREFIX + '\n'.join((dd_decodediet_tt_mw_mma(n) for n in (16, 32, 64))) + dd_decodediet_tt_mw_CUDA_CORE + dd_decodediet_tt_mw_CUDA_MAP + dd_decodediet_tt_mw_CUDA_HOST.replace('DISPATCH', '\n'.join(cases)).replace('INFO', '\n'.join(attrs))

def dd_decodediet_tt_mw_build(instances):
    src = dd_decodediet_tt_mw_cuda_source(instances)
    name = 'dd_cap2_b_m32w_' + hashlib.sha256(src.encode()).hexdigest()[:12]
    return load_inline(name, dd_decodediet_tt_mw_CPP, cuda_sources=src, functions=['launch', 'info'], no_implicit_headers=True, with_pytorch_error_handling=False, extra_cuda_cflags=['-O3', '-std=c++20', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'])

def dd_decodediet_tt_mw__to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def dd_decodediet_tt_mw__to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def dd_decodediet_tt_mw_sm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = dd_decodediet_tt_mw__to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def dd_decodediet_tt_mw_sm_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = dd_decodediet_tt_mw__to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def dd_decodediet_tt_mw_sm_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def dd_decodediet_tt_mw_sm_table(base):
    return base * 16843009

def dd_decodediet_tt_mw_pack_weight(w, r, wk, split, compressed=True):
    n, k = w.shape
    total = wk * split
    rw = r // 16
    if w.dtype != torch.bfloat16 or r not in (32, 64) or n % r or k % 64 or (k // 64 < total):
        return None
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(n // 16, k // 64, 32, 32)
    esc = torch.full((n // r * total * rw, 64), -1, dtype=torch.int32, device=w.device)
    table, max_esc, escapes = (0, 0, 0)
    if compressed:
        data, b, entries = dd_decodediet_tt_mw_sm_c12_bytes(v)
        if not torch.equal(dd_decodediet_tt_mw_sm_c12_unpack(data, b, entries), v):
            return None
        table = dd_decodediet_tt_mw_sm_table(b) & 18446744073709551615
        er, ec, el, ev, xor7 = entries
        escapes = er.numel()
        if escapes:
            boundaries = torch.tensor([k // 64 * s // total for s in range(1, total)], device=w.device)
            rank = torch.bucketize(ec, boundaries, right=True)
            seq = ec - k // 64 * rank // total
            group = (er // rw * total + rank) * rw + er % rw
            max_esc = int(torch.bincount(group, minlength=esc.shape[0]).max())
            if max_esc > 64 or int(seq.max()) >= (1 << 14) - 1:
                return None
            order = torch.argsort(group * (1 << 14) + seq)
            gs = group[order]
            ss = seq[order]
            pos = torch.arange(len(gs), device=w.device) - torch.searchsorted(gs, gs)
            entry = ss.long() << 18 | el[order].long() << 13 | (ev[order] // 2).long() << 8 | (ev[order] % 2).long() << 7 | xor7[order].long()
            esc[gs, pos] = dd_decodediet_tt_mw__to_i32(entry)
    else:
        data = dd_decodediet_tt_mw_sm_bf16_bytes(v)
    payload = data.view(n // r, rw, k // 64, -1).permute(0, 2, 1, 3).contiguous().view(-1)
    return dict(w=payload, esc=esc, table=table, r=r, wk=wk, split=split, compressed=compressed, n=n, k=k, escapes=escapes, max_esc=max_esc, pack_exact=True)

def dd_decodediet_tt_mw_launch_raw(ext, idx, pk, x, out):
    return ext.launch(idx, x.data_ptr(), pk['w'].data_ptr(), pk['esc'].data_ptr(), out.data_ptr(), x.shape[0], pk['n'], pk['k'], pk['split'], pk['table'], torch.cuda.current_stream().cuda_stream)

_PUBLIC32W_INSTANCES = [(32, 64, 4, 2, 2, True, 1), (32, 64, 4, 2, 2, False, 1)]

def public32wide_prepare(weights):
    w = weights['unpooler']
    ext = dd_decodediet_tt_mw_build(_PUBLIC32W_INSTANCES)
    state = {'ext': ext, 'plan': None}
    if w.dtype != torch.bfloat16 or tuple(w.shape) != (8192, 4096):
        return state
    for idx, compressed in enumerate((True, False)):
        pk = dd_decodediet_tt_mw_pack_weight(w, 64, 4, 1, compressed)
        if pk is not None:
            state['plan'] = (idx, pk)
            break
    return state

def public32wide_run(x, layer, n, state):
    plan = state['plan']
    if plan is None or layer != 'unpooler' or x.ndim != 2 or not 17 <= x.shape[0] <= 32:
        return None
    idx, pk = plan
    if (x.dtype != torch.bfloat16 or not x.is_cuda or x.device != pk['w'].device
        or not x.is_contiguous() or x.data_ptr() % 16 or n != pk['n'] or x.shape[1] != pk['k']):
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = dd_decodediet_tt_mw_launch_raw(state['ext'], idx, pk, x, out)
    if rc:
        raise RuntimeError(f'public32wide launch failed: {rc}')
    return out

b2p_tt_v10_m32x_M32X_ESC_CAP = 32

b2p_tt_v10_m32x__CFG = (1, 8, 16, 1)

b2p_tt_v10_m32x__CUDA = r"""#define DC2_DECODE 5

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define IFD __device__ __forceinline__

IFD int4 r3_pool32_pooler_d9_cap2_a_m32x_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

IFD uint4 r3_pool32_pooler_d9_cap2_a_m32x_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

IFD void r3_pool32_pooler_d9_cap2_a_m32x_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

IFD void r3_pool32_pooler_d9_cap2_a_m32x_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = r3_pool32_pooler_d9_cap2_a_m32x_prmt(T0, T1, cm);
  const uint32_t hhi = r3_pool32_pooler_d9_cap2_a_m32x_prmt(T0, T1, cm >> 16);
  a[0] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_mul(uint32_t a, uint32_t scale) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(scale));
  return d;
}

IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_mask_bias(uint32_t a) {
  uint32_t d;
  asm("lop3.b32 %0, %1, 0x87ff87ff, 0x40004000, 0xea;" : "=r"(d) : "r"(a));
  return d;
}

IFD void r3_pool32_pooler_d9_cap2_a_m32x_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L0, low_high, 0x5140u);
  a[1] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L0, low_high, 0x7362u);
  a[2] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L1, high_high, 0x5140u);
  a[3] = r3_pool32_pooler_d9_cap2_a_m32x_prmt(L1, high_high, 0x7362u);
}

__device__ __noinline__ void r3_pool32_pooler_d9_cap2_a_m32x_never(void* p) { asm volatile("trap;"); }

IFD void r3_pool32_pooler_d9_cap2_a_m32x_order_point(int m, void* p) {}

IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

IFD uint32_t r3_pool32_pooler_d9_cap2_a_m32x_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

IFD void r3_pool32_pooler_d9_cap2_a_m32x_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

IFD void r3_pool32_pooler_d9_cap2_a_m32x_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

IFD void r3_pool32_pooler_d9_cap2_a_m32x_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
IFD void r3_pool32_pooler_d9_cap2_a_m32x_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
IFD void r3_pool32_pooler_d9_cap2_a_m32x_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

IFD void r3_pool32_pooler_d9_cap2_a_m32x_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

IFD bool r3_pool32_pooler_d9_cap2_a_m32x_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}



IFD void r3_pool32_pooler_d9_cap2_a_m32x_wait_bar(uint32_t bar) { while (!r3_pool32_pooler_d9_cap2_a_m32x_mbar_try(bar)) {} }

IFD void r3_pool32_pooler_d9_cap2_a_m32x_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

IFD float4 r3_pool32_pooler_d9_cap2_a_m32x_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

IFD void r3_pool32_pooler_d9_cap2_a_m32x_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
IFD void r3_pool32_pooler_d9_cap2_a_m32x_store(float* p, float v) { *p = v; }

template <int FMT> struct M32xFmt;
template <> struct M32xFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct M32xFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32xFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32xFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
IFD void r3_pool32_pooler_d9_cap2_a_m32x_decode(const int4 (&w)[M32xFmt<FMT>::NL], uint32_t (&A)[M32xFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < M32xFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < M32xFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      r3_pool32_pooler_d9_cap2_a_m32x_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      r3_pool32_pooler_d9_cap2_a_m32x_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      r3_pool32_pooler_d9_cap2_a_m32x_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      r3_pool32_pooler_d9_cap2_a_m32x_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

template <int NR>
IFD void r3_pool32_pooler_d9_cap2_a_m32x_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

template <class Emit>
IFD void r3_pool32_pooler_d9_cap2_a_m32x_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) r3_pool32_pooler_d9_cap2_a_m32x_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
__global__ void __launch_bounds__(NTMAX,2) r3_pool32_pooler_d9_cap2_a_m32x_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = M32xFmt<FMT>::NL, NA = M32xFmt<FMT>::NA, MTT = MT * TG;
  constexpr bool NOW = DIAG & 256;
  constexpr bool C12 = (FMT == 1 || FMT == 3) && !NOW;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 4) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int xbytes = (XM == 2 || XM == 3 || XM == 5) ? MTT * 8 * (K / (CS ? CS : gridDim.y) + 8) * 2 : 0;
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem);
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  const int wbytes = rawbytes + (XM == 4 ? CWR * CWK * RT * NA * 2048 : 0);
  int4* sw = reinterpret_cast<int4*>(smem + xbytes);
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, pw = tid >> 5, warp = pw / TG, tg = pw % TG, lane = tid & 31;
    const int nt = CWR ? CWR * CWK * TG * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MTT, (m + 1) >> 1);
    const uint32_t bar = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = r3_pool32_pooler_d9_cap2_a_m32x_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        r3_pool32_pooler_d9_cap2_a_m32x_mbar_init(bar, 1);
        r3_pool32_pooler_d9_cap2_a_m32x_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
        r3_pool32_pooler_d9_cap2_a_m32x_fence_init();
      }
      r3_pool32_pooler_d9_cap2_a_m32x_cl_arrive();
    }

    if constexpr (XM == 2 || XM == 3 || XM == 5) {
      const int ks = K / S;
      for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {
        const int t = v / (ks / 8), c = v % (ks / 8);
        const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;
        void* dst = sx + t * (ks + 8) + c * 8;
        if constexpr (XM == 3 || XM == 5) {
          const uint32_t sa = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(dst);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");
        } else *reinterpret_cast<uint4*>(dst) = r3_pool32_pooler_d9_cap2_a_m32x_ldx(src);
      }
      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
      else __syncthreads();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = r3_pool32_pooler_d9_cap2_a_m32x_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);

    int4* rawring = reinterpret_cast<int4*>(smem + xbytes);
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0 && !NOW) {
        if (si < KU) {
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0 && !NOW) if (XM != 4 || tg == 0) w[slot][j][l] = r3_pool32_pooler_d9_cap2_a_m32x_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp);
          xv[slot][n][1] = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp + (XM >= 9 ? 32 : 8));
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
    if constexpr (XM == 3 || XM == 5) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
          if constexpr (!NOX && (XM == 7 || XM == 8 || XM == 11)) {
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;
              const uint4 z0=r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp), z1=r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp+(XM >= 9 ? 32 : 8));
              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;
              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
            }
            r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
          }
          if constexpr (CP > 0 && !NOW) {
            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          if constexpr (CP > 0 && !NOW) stage_weights(si%CP,si+CP);
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            if constexpr (NOW) {
#pragma unroll
              for (int a=0;a<NA*16;a++) A[j][a]=0x3f803f80u;
            } else if (XM != 4 || tg == 0) r3_pool32_pooler_d9_cap2_a_m32x_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          }

#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr ((XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          r3_pool32_pooler_d9_cap2_a_m32x_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) r3_pool32_pooler_d9_cap2_a_m32x_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
          if constexpr (XM == 4) {
            if (tg == 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q)
                  sw[((warp * RT + j) * NA * 4 + q) * 32 + lane] =
                    make_int4(A[j][q*4], A[j][q*4+1], A[j][q*4+2], A[j][q*4+3]);
            }
            __syncthreads();
            if (tg != 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q) {
                  const int4 v = sw[((warp * RT + j) * NA * 4 + q) * 32 + lane];
                  A[j][q*4]=v.x; A[j][q*4+1]=v.y; A[j][q*4+2]=v.z; A[j][q*4+3]=v.w;
                }
            }
          }
          if constexpr (XM == 6 || XM == 8 || XM == 10) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int n = 0; n < MT; ++n)
#pragma unroll
                for (int j = 0; j < RT; ++j)
                  r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
          } else if constexpr (XM == 5) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
              for (int np = 0; np < (MT + 1) / 2; ++np) {
                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);
                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;
                const uint32_t addr = r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(sx + tok * (K / S + 8) + col);
                uint32_t b0,b1,b2,b3;
                if constexpr (MT == 1)
                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                else
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                  r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
                  if constexpr (MT > 1) r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
                }
              }
            }
          } else {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              uint32_t bx[8];
              if constexpr (XM >= 1 && XM <= 4 && !NOX) {
                const int tok = min((tg * MT + n) * 8 + (lane >> 2), m - 1);
                const __nv_bfloat16* xp;
                if constexpr (XM == 2 || XM == 3 || XM == 5)
                  xp = sx + (size_t)tok * (K / S + 8) + (wk * KU + si) * 64 + (lane & 3) * 16;
                else xp = x0 + (size_t)tok * K + si * 64;
                uint4 z0, z1;
                if constexpr (XM == 2 || XM == 3 || XM == 5) {
                  z0 = *reinterpret_cast<const uint4*>(xp);
                  z1 = *reinterpret_cast<const uint4*>(xp + 8);
                } else {
                  z0 = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp); z1 = r3_pool32_pooler_d9_cap2_a_m32x_ldx(xp + (XM >= 9 ? 32 : 8));
                }
                bx[0]=z0.x; bx[1]=z0.y; bx[2]=z0.z; bx[3]=z0.w;
                bx[4]=z1.x; bx[5]=z1.y; bx[6]=z1.z; bx[7]=z1.w;
              }
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]) ^ ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]);
                } else {
                  r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                  if constexpr (HILO) r3_pool32_pooler_d9_cap2_a_m32x_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                }
              }
            }
          }
          if constexpr (XM == 4) __syncthreads();
        }
      }
    }

    if constexpr (CP > 0 && !NOW) asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          r3_pool32_pooler_d9_cap2_a_m32x_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) r3_pool32_pooler_d9_cap2_a_m32x_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = (tg * MT + n) * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                r3_pool32_pooler_d9_cap2_a_m32x_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) r3_pool32_pooler_d9_cap2_a_m32x_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) r3_pool32_pooler_d9_cap2_a_m32x_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          const int NI = WR * RT * MTT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[(((size_t)warp * RT + j) * MTT + tg * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            r3_pool32_pooler_d9_cap2_a_m32x_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MTT * 32;
            r3_pool32_pooler_d9_cap2_a_m32x_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) r3_pool32_pooler_d9_cap2_a_m32x_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = RED == 4 ? WR * RT * MTT * 32 : WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          if constexpr (RED == 2 || RED == 4) {
            r3_pool32_pooler_d9_cap2_a_m32x_cl_wait();
            if (RED == 4 || t < TV) {
              const uint32_t rbar = r3_pool32_pooler_d9_cap2_a_m32x_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = (tg * MT + n) * 4 + t;
                  if (RED == 4 || tn < TV) {
                    const int idx = RED == 4 ? ((wr * RT + j) * MTT + tg * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else r3_pool32_pooler_d9_cap2_a_m32x_st_async4(r3_pool32_pooler_d9_cap2_a_m32x_mapa(r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            r3_pool32_pooler_d9_cap2_a_m32x_wait_bar(bar);
            if constexpr (RED == 4) r3_pool32_pooler_d9_cap2_a_m32x_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
            else r3_pool32_pooler_d9_cap2_a_m32x_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (RED == 4 || t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if ((tg * MT + n) * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + (tg * MT + n) * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            r3_pool32_pooler_d9_cap2_a_m32x_cl_wait();
            const uint32_t rbar = r3_pool32_pooler_d9_cap2_a_m32x_mapa(bar, 0);
            r3_pool32_pooler_d9_cap2_a_m32x_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else r3_pool32_pooler_d9_cap2_a_m32x_st_async4(r3_pool32_pooler_d9_cap2_a_m32x_mapa(r3_pool32_pooler_d9_cap2_a_m32x_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            r3_pool32_pooler_d9_cap2_a_m32x_wait_bar(bar);
            r3_pool32_pooler_d9_cap2_a_m32x_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int r3_pool32_pooler_d9_cap2_a_m32x_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int CP>
static int r3_pool32_pooler_d9_cap2_a_m32x_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = r3_pool32_pooler_d9_cap2_a_m32x_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG, CP>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * TG * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * TG * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT * TG, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * TG * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * TG * 512;
    else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV) * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;
  if (XM == 4) sm += (size_t)WR * WK * RT * M32xFmt<FMT>::NA * 2048;
  sm += (size_t)CP * NW * RT * M32xFmt<FMT>::NL * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = r3_pool32_pooler_d9_cap2_a_m32x_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    lc.numAttrs = 2;
  }
  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
  if (query == 4) return (int)sm;
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int r3_pool32_pooler_d9_cap2_a_m32x_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 0:return r3_pool32_pooler_d9_cap2_a_m32x_launch_t<1,4,1,1,0,0,256,0,4096,8192,1,8,16,1,7,1,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
case 1:return r3_pool32_pooler_d9_cap2_a_m32x_launch_t<0,4,1,1,0,0,256,0,4096,8192,1,8,16,1,7,1,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
    default: return -99;
  }
}"""

b2p_tt_v10_m32x__CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint r3_pool32_pooler_d9_cap2_a_m32x_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'

def b2p_tt_v10_m32x_m32x_units(w, layout=0):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    if layout == 9:
        v = bits.view(n // 16, 2, 8, k // 64, 2, 4, 2, 2, 2).permute(0, 3, 2, 5, 4, 6, 7, 1, 8)
    elif layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def b2p_tt_v10_m32x_m32x_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def b2p_tt_v10_m32x_m32x_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def b2p_tt_v10_m32x_m32x_bf16_bytes(v):
    r, c = v.shape[:2]
    words = b2p_tt_v10_m32x_m32x_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def b2p_tt_v10_m32x_m32x_c12_bytes(v, decode=0):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = b2p_tt_v10_m32x_m32x_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def b2p_tt_v10_m32x_m32x_c12_unpack(data, base, esc, decode=0):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def b2p_tt_v10_m32x_m32x_table(base):
    return base * 16843009

def b2p_tt_v10_m32x_m32x_pack_format(w, fmt, layout=0, decode=2):
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [b2p_tt_v10_m32x_m32x_units(hi), b2p_tt_v10_m32x_m32x_units(lo)]
    else:
        mats = [b2p_tt_v10_m32x_m32x_units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([b2p_tt_v10_m32x_m32x_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = b2p_tt_v10_m32x_m32x_c12_bytes(v, decode)
        if not torch.equal(b2p_tt_v10_m32x_m32x_c12_unpack(data, base, esc, decode), v):
            return None
        if decode in (1, 2, 4) and (not 1 <= base <= 119):
            return None
        parts.append(data)
        if decode in (1, 2, 4):
            scale = 127 + 2 * (base - 64) << 7
            tabs.append(scale | scale << 16)
        elif decode in (3, 5):
            tabs.append(base * 16843009)
        else:
            tabs.append(b2p_tt_v10_m32x_m32x_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def b2p_tt_v10_m32x_m32x_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def b2p_tt_v10_m32x_m32x_stream(pk, rt, wr, wk, ku, s):
    data = pk['data']
    R, C, B = data.shape
    geo = b2p_tt_v10_m32x_m32x_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, b2p_tt_v10_m32x_M32X_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > b2p_tt_v10_m32x_M32X_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = b2p_tt_v10_m32x_m32x_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def b2p_tt_v10_m32x_m32x_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.r3_pool32_pooler_d9_cap2_a_m32x_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

def b2p_tt_v10_m32x__build():
    name = 'r3_pool32_pooler_d9_cap2_a_m32x_pooler_' + hashlib.sha256(b2p_tt_v10_m32x__CUDA.encode()).hexdigest()[:12]
    return load_inline(name, b2p_tt_v10_m32x__CPP, cuda_sources=b2p_tt_v10_m32x__CUDA, functions=['r3_pool32_pooler_d9_cap2_a_m32x_launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)

def b2p_tt_v10_m32x__make_plan(ext, weights, fmt):
    pack = b2p_tt_v10_m32x_m32x_pack_format(weights, fmt, 0, 5)
    if pack is None:
        return None
    stream = b2p_tt_v10_m32x_m32x_stream(pack, 1, *b2p_tt_v10_m32x__CFG)
    if stream is None:
        return None
    return dict(stream, ext=ext, idx=0 if fmt == 1 else 1, n=4096, cfg=b2p_tt_v10_m32x__CFG)

def b2p_tt_v10_m32x__run(x, plan):
    out = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=x.device)
    rc = b2p_tt_v10_m32x_m32x_launch_raw(plan['ext'], plan['idx'], plan, x, out, 4096, b2p_tt_v10_m32x__CFG)
    if rc:
        raise RuntimeError(f'm32x launch failed: {rc}')
    return out

_PUBLIC_POOL32_INDEX = 0
_public_previous_prepare = prepare
_public_previous_kernel = kernel_fn


def prepare(weights):
    with ThreadPoolExecutor(4) as pool:
        o_future = pool.submit(_public_o8_build)
        small_future = pool.submit(public16_prepare, weights)
        pool_future = pool.submit(b2p_tt_v10_m32x__build)
        state = _public_previous_prepare(weights)
        state['public_o8'] = _public_o8_pack(weights['o'])
        state['public_o8_ext'] = o_future.result()
        state['public16'] = small_future.result()
        ext = pool_future.result()
        plan = b2p_tt_v10_m32x__make_plan(ext, weights['pooler'], 1)
        state['public_pool32'] = plan
    return state


def kernel_fn(data, state):
    cfg, x = data['config'], data['x']
    layer, n, m = cfg['layer'], cfg['n'], x.shape[0]
    if layer == 'o' and n == 8192 and 2 <= m <= 8:
        out = _public_o8_run(x, state['public_o8'], state['public_o8_ext'])
        if out is not None:
            return out
    if layer in ('pooler', 'unpooler') and 9 <= m <= 16:
        out = public16_run(x, layer, n, state['public16'])
        if out is not None:
            return out
    if layer == 'unpooler' and 17 <= m <= 32 and 'public32wide' in state:
        out = public32wide_run(x, layer, n, state['public32wide'])
        if out is not None:
            return out
    if layer == 'pooler' and 17 <= m <= 32 and n == 4096 and x.shape[1] == 8192:
        plan = state['public_pool32']
        if (plan is not None and x.dtype == torch.bfloat16 and x.is_cuda
                and x.is_contiguous() and x.data_ptr() % 16 == 0
                and x.device == plan['wp'].device):
            out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
            rc = b2p_tt_v10_m32x_m32x_launch_raw(plan['ext'], _PUBLIC_POOL32_INDEX,
                    plan, x, out, n, plan['cfg'])
            if rc:
                raise RuntimeError(f'public pooler32 launch failed: {rc}')
            return out
    return _public_previous_kernel(data, state)


# Further routes from the same MIT source credited above.


ALT_Q8_ESC_CAP=32

ALT_Q8_CUDA = r"""#define DC2_DECODE 5

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMD __device__ __forceinline__

SMD int4 alt_q8_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint4 alt_q8_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint32_t alt_q8_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SMD uint32_t alt_q8_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SMD uint32_t mcx_ldxp(const __nv_bfloat16* a, uint32_t ok) {
  unsigned short v = 0;
  asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %2, 0;\n@q ld.global.nc.u16 %0, [%1];\n}\n" : "+h"(v) : "l"(a), "r"(ok));
  return (uint32_t)v;
}

SMD void alt_q8_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

SMD void alt_q8_dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = alt_q8_prmt(T0, T1, cm);
  const uint32_t hhi = alt_q8_prmt(T0, T1, cm >> 16);
  a[0] = alt_q8_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = alt_q8_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = alt_q8_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = alt_q8_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

SMD uint32_t alt_q8_mul(uint32_t a, uint32_t scale) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(scale));
  return d;
}

SMD uint32_t alt_q8_mask_bias(uint32_t a) {
  uint32_t d;
  asm("lop3.b32 %0, %1, 0x87ff87ff, 0x40004000, 0xea;" : "=r"(d) : "r"(a));
  return d;
}

SMD void alt_q8_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
#if DC2_DECODE == 0
  alt_q8_dec_old(L0, L1, C, T0, T1, a);
#elif DC2_DECODE == 1
  alt_q8_dec_old(L0, L1, C, 0x43424140u, 0x47464544u, a);
#pragma unroll
  for (int q = 0; q < 4; ++q) a[q] = alt_q8_mul(a[q], T0);
#else
#if DC2_DECODE >= 4
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
#else
  const uint32_t hi = ((C >> 4) & 0x07070707u) | ((C << 4) & 0x80808080u);
#endif
  a[0] = alt_q8_prmt(L0, C, 0x5140u);
  a[1] = alt_q8_prmt(L0, C, 0x7362u);
  a[2] = alt_q8_prmt(L1, hi, 0x5140u);
  a[3] = alt_q8_prmt(L1, hi, 0x7362u);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
#if DC2_DECODE == 2 || DC2_DECODE == 4
    a[q] = alt_q8_mul(alt_q8_mask_bias(a[q]), T0);
#else
    a[q] = (a[q] & 0x87ff87ffu) + T0;
#endif
  }
#endif
}

__device__ __noinline__ void alt_q8_never(void* p) { asm volatile("trap;"); }

SMD void alt_q8_order_point(int m, void* p) {}

SMD uint32_t alt_q8_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMD uint32_t alt_q8_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SMD uint32_t alt_q8_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SMD void alt_q8_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SMD void alt_q8_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SMD void alt_q8_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMD void alt_q8_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void alt_q8_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SMD void alt_q8_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SMD bool alt_q8_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}



SMD void alt_q8_wait_bar(uint32_t bar) { while (!alt_q8_mbar_try(bar)) {} }

SMD void alt_q8_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SMD float4 alt_q8_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SMD void alt_q8_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void alt_q8_store(float* p, float v) { *p = v; }

template <int FMT> struct SmFmt;
template <> struct SmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct SmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct SmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct SmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SMD void alt_q8_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < SmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < SmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      alt_q8_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      alt_q8_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      alt_q8_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      alt_q8_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

template <int NR>
SMD void alt_q8_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

template <class Emit>
SMD void alt_q8_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) alt_q8_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
__global__ void __launch_bounds__(128, 5) alt_q8_gemv(
   
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool MC = (DIAG & (1 << 21)) != 0;
  static_assert(!MC || (RT == 1 && FMT == 1), "mcx MC: one row tile per warp, 12-bit format");
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 5 || RED == 6) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = alt_q8_smem_u32(&s_bar);
    uint32_t rank = 0;
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = alt_q8_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 8;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = alt_q8_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = alt_q8_ldx(xp);
          xv[slot][n][1] = alt_q8_ldx(xp + 32);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    alt_q8_order_point(m, outp);
    if constexpr (PUSH) {
      rank = alt_q8_rank();
      if (RED >= 5 || rank == 0) {
        if (tid == 0) alt_q8_mbar_init(bar, 1);
        __syncthreads();
        if (tid == 0) {
          const int parts = (RED == 2 || RED == 5) ? (S-1)*NW : (S-1)*WR;
          alt_q8_mbar_expect(bar, parts * RT * TV * 128u / (RED >= 5 ? S : 1));
          alt_q8_fence_init();
        }
      }
      alt_q8_cl_arrive();
    }


    uint32_t mca[2][4], mcb[MT][2];
    auto mc_build = [&]() {
      const int g = lane >> 2, t = lane & 3;
      const uint32_t bb = T0 & 0xff00u;
      uint32_t ev[4];
      ev[0] = __shfl_sync(0xffffffffu, my_e, 2 * t);
      ev[1] = __shfl_sync(0xffffffffu, my_e, 2 * t + 1);
      ev[2] = __shfl_sync(0xffffffffu, my_e, 2 * t + 8);
      ev[3] = __shfl_sync(0xffffffffu, my_e, 2 * t + 9);
      uint32_t vt[4][2], vd[4][2];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t r = (ev[i] >> 26) & 15u;
        const bool ok = (int)ev[i] < 0;
        const uint32_t wt = ev[i] & 0xffffu, wdn = ((ev[i] & 0x80ffu) | bb) ^ 0x8000u;
        vt[i][0] = (ok && r == (uint32_t)g) ? wt : 0u;
        vt[i][1] = (ok && r == (uint32_t)g + 8u) ? wt : 0u;
        vd[i][0] = (ok && r == (uint32_t)g) ? wdn : 0u;
        vd[i][1] = (ok && r == (uint32_t)g + 8u) ? wdn : 0u;
      }
      mca[0][0] = vt[0][0] | vt[1][0] << 16; mca[0][1] = vt[0][1] | vt[1][1] << 16;
      mca[0][2] = vt[2][0] | vt[3][0] << 16; mca[0][3] = vt[2][1] | vt[3][1] << 16;
      mca[1][0] = vd[0][0] | vd[1][0] << 16; mca[1][1] = vd[0][1] | vd[1][1] << 16;
      mca[1][2] = vd[2][0] | vd[3][0] << 16; mca[1][3] = vd[2][1] | vd[3][1] << 16;
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xr = x + (size_t)min(n * 8 + g, m - 1) * K + (size_t)c0 * 64;
        uint32_t xv4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) xv4[i] = mcx_ldxp(xr + ((ev[i] >> 17) & 511u), ev[i] >> 31);
        mcb[n][0] = xv4[0] | xv4[1] << 16;
        mcb[n][1] = xv4[2] | xv4[3] << 16;
      }
    };
    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO && !MC) nxt = __shfl_sync(0xffffffffu, my_e, 0);

    auto kloop = [&](const int i0, const int i1) {
#pragma unroll 1
    for (int i = i0; i < i1; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          alt_q8_order_point(m, outp);
        } else {
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) alt_q8_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          alt_q8_order_point(m, outp);
          if constexpr (C12 && !MC) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) alt_q8_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  alt_q8_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) alt_q8_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }
    };
    if constexpr (MC) {
      kloop(0, ST);
      mc_build();
      kloop(ST, KU);
#pragma unroll
      for (int n = 0; n < MT; ++n) alt_q8_mma(acc[0][0][n], mca[1], mcb[n][0], mcb[n][1]);
#pragma unroll
      for (int n = 0; n < MT; ++n) alt_q8_mma(acc[0][0][n], mca[0], mcb[n][0], mcb[n][1]);
    } else {
      kloop(0, KU);
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          alt_q8_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) alt_q8_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                alt_q8_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) alt_q8_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) alt_q8_store(out + (size_t)tok * N + row, vv[c]);
          }
        };

        if constexpr (RED == 5 || RED == 6) {
          const int NI = WR * RT * TV * 8, OWN = NI / S;
          float4* recv = reinterpret_cast<float4*>(smem);
          const int t = lane & 3, g = lane >> 2;
          alt_q8_cl_wait();
          auto push = [&](int idx, int part, float4 v) {
            const int owner = idx / OWN, local = idx % OWN;
            float4* dst = recv + (size_t)part * OWN + local;
            if (rank == owner) *dst = v;
            else alt_q8_st_async4(alt_q8_mapa(alt_q8_smem_u32(dst), owner), v, alt_q8_mapa(bar, owner));
          };
          if constexpr (RED == 5) {
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j) {
                const int idx = ((wr * RT + j) * TV + t) * 8 + g;
                push(idx, rank * WK + wk, make_float4(r[j][0][0],r[j][0][1],r[j][0][2],r[j][0][3]));
              }
            }
          } else {
            float4* part = recv + S * OWN;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
                part[wk * NI + ((wr * RT + j) * TV + t) * 8 + g] =
                  make_float4(r[j][0][0],r[j][0][1],r[j][0][2],r[j][0][3]);
            }
            __syncthreads();
            alt_q8_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) {push(idx, rank, v);});
          }
          __syncthreads();
          alt_q8_wait_bar(bar);
          alt_q8_reduce(recv, OWN, S * (RED == 5 ? WK : 1), OWN, tid, nt,
                    [&](int idx, float4 v) {emit_compact(rank * OWN + idx, v);});
        } else if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            alt_q8_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            alt_q8_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) alt_q8_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          if constexpr (RED == 2) {
            alt_q8_cl_wait();
            if (t < TV) {
              const uint32_t rbar = alt_q8_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else alt_q8_st_async4(alt_q8_mapa(alt_q8_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            alt_q8_wait_bar(bar);
            alt_q8_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            alt_q8_cl_wait();
            const uint32_t rbar = alt_q8_mapa(bar, 0);
            alt_q8_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else alt_q8_st_async4(alt_q8_mapa(alt_q8_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            alt_q8_wait_bar(bar);
            alt_q8_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int alt_q8_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
static int alt_q8_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = alt_q8_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 5) sm = (size_t)NW * RT * TV * 128;
    else if (RED == 6) sm = (size_t)(1 + WK) * WR * RT * TV * 128;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = alt_q8_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 2;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int alt_q8_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
    case 0: return alt_q8_launch_t<1, 1, 1, 2, 5, 0, 256, 0, 2304, 8192, 1, 4, 8, 4>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    case 1: return alt_q8_launch_t<1, 1, 1, 2, 5, 0, 256, 8, 2304, 8192, 1, 4, 8, 4>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    case 2: return alt_q8_launch_t<1, 1, 1, 2, 5, 2097152, 256, 8, 2304, 8192, 1, 4, 8, 4>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    default: return -99;
  }
}
"""

ALT_Q8_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int alt_q8_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""

def alt_q8_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def alt_q8_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def alt_q8_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = alt_q8_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def alt_q8_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def alt_q8_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def alt_q8_stream(pk, rt, wr, wk, ku, s):
    data = pk['data']
    R, C, B = data.shape
    geo = alt_q8_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, ALT_Q8_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > ALT_Q8_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = alt_q8_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def mcx_q8_mc_list(w, base, gx=144, wr=1, wk=4, ku=8, s=4):
    nw = wr * wk
    b = w.contiguous().view(torch.int16).int() & 65535
    d = (b >> 8 & 127) - base
    esc = (d < 0) | (d >= 8)
    rows, ks = esc.nonzero(as_tuple=True)
    out = torch.zeros(gx * s * nw * 32, dtype=torch.int64, device=w.device)
    if len(rows):
        tile, r16, ch = rows // 16, rows % 16, ks // 64
        bx, wri = tile // wr, tile % wr
        by, wki = ch // (wk * ku), (ch // ku) % wk
        gw = (by * gx + bx) * nw + wki * wr + wri
        o = torch.argsort(gw, stable=True)
        gw = gw[o]
        rank = torch.arange(len(gw), device=w.device) - torch.searchsorted(gw, gw)
        if int(rank.max()) >= 16:
            return None
        out[gw * 32 + rank] = (1 << 31) | r16[o].long() << 26 | (ks[o] % (ku * 64)).long() << 17 | b[rows[o], ks[o]].long()
    v = out.view(-1, 32)
    gi, li = (v != 0).nonzero(as_tuple=True)
    e = v[gi, li]
    warp, cta = gi % nw, gi // nw
    wki, wri = warp // wr, warp % wr
    bx, by = cta % gx, cta // gx
    row = (bx * wr + wri) * 16 + (e >> 26 & 15)
    k = (by * wk + wki) * ku * 64 + (e >> 17 & 511)
    if (len(e) != len(rows) or bool((li >= 16).any()) or not torch.equal(b[row, k].long(), e & 65535)
            or not bool(esc[row, k].all())):
        return None
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()

def _public_qkv8_build():
 return load_inline('bf16_mcx_qkv8_'+hashlib.sha256(ALT_Q8_CUDA.encode()).hexdigest()[:12],ALT_Q8_CPP,cuda_sources=ALT_Q8_CUDA,
   functions=['alt_q8_launch'],extra_cuda_cflags=['-O3','-lineinfo','-gencode=arch=compute_90a,code=sm_90a'],
   no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)

def _q816_xc_units(w):
 n,k=w.shape
 bits=w.contiguous().view(torch.int16).to(torch.int32)&65535
 v=bits.view(n//16,2,8,k//64,2,4,2,2,2).permute(0,3,2,5,4,6,7,1,8)
 return v.reshape(n//16,k//64,32,32)

def _public_qkv8_pack(w):
 if w.dtype != torch.bfloat16 or not w.is_cuda or tuple(w.shape)!=(2304,8192):return None
 values=_q816_xc_units(w)
 data,base,esc=alt_q8_c12_bytes(values)
 if not torch.equal(alt_q8_c12_unpack(data,base,esc),values):return None
 pk={'data':data,'t01':(base<<8)|(base<<24),'u01':0,'fmt':1,'esc':esc+(torch.zeros_like(esc[0]),)}
 sp=alt_q8_stream(pk,1,1,4,8,4)
 if sp is not None:sp['mc']=mcx_q8_mc_list(w,base)
 return sp

def _public_qkv8_run(x,sp,ext):
 if (sp is None or x.ndim!=2 or x.dtype!=torch.bfloat16 or not x.is_cuda
     or not 2<=x.shape[0]<=8 or x.shape[1]!=8192 or not x.is_contiguous()
     or x.data_ptr()%16 or x.device!=sp['wp'].device):return None
 out=torch.empty((x.shape[0],2304),device=x.device,dtype=torch.bfloat16)
 mc=x.shape[0]==8 and sp.get('mc') is not None
 rc=ext.alt_q8_launch((2 if mc else 1) if x.shape[0]==8 else 0,sp['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),(sp['mc'] if mc else sp['esc']).data_ptr(),x.shape[0],2304,8192,1,4,8,4,sp['t01'],sp['u01'],torch.cuda.current_stream(x.device).cuda_stream,0)
 if rc:raise RuntimeError(f'qkv native launch failed: {rc}')
 return out

ALT_O16_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define M32D __device__ __forceinline__

M32D int4 alt_o16_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

M32D uint4 alt_o16_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

M32D uint32_t alt_o16_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

M32D uint32_t alt_o16_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

M32D void alt_o16_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

M32D void alt_o16_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = alt_o16_prmt(T0, T1, cm);
  const uint32_t hhi = alt_o16_prmt(T0, T1, cm >> 16);
  a[0] = alt_o16_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = alt_o16_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = alt_o16_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = alt_o16_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void alt_o16_never(void* p) { asm volatile("trap;"); }

M32D void alt_o16_order_point(int m, void* p) {}

M32D uint32_t alt_o16_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

M32D uint32_t alt_o16_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

M32D uint32_t alt_o16_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

M32D void alt_o16_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

M32D void alt_o16_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

M32D void alt_o16_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
M32D void alt_o16_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
M32D void alt_o16_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

M32D void alt_o16_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

M32D bool alt_o16_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}



M32D void alt_o16_wait_bar(uint32_t bar) { while (!alt_o16_mbar_try(bar)) {} }

M32D void alt_o16_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

M32D float4 alt_o16_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

M32D void alt_o16_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
M32D void alt_o16_store(float* p, float v) { *p = v; }

template <int FMT> struct M32Fmt;
template <> struct M32Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct M32Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct M32Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct M32Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
M32D void alt_o16_decode(const int4 (&w)[M32Fmt<FMT>::NL], uint32_t (&A)[M32Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < M32Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < M32Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      alt_o16_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      alt_o16_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      alt_o16_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      alt_o16_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

template <int NR>
M32D void alt_o16_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

template <class Emit>
M32D void alt_o16_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) alt_o16_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
__global__ void __launch_bounds__(NTMAX) alt_o16_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = M32Fmt<FMT>::NL, NA = M32Fmt<FMT>::NA, MTT = MT * TG;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 4) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int xbytes = (XM == 2 || XM == 3 || XM == 5) ? MTT * 8 * (K / (CS ? CS : gridDim.y) + 8) * 2 : 0;
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem);
  const int wbytes = XM == 4 ? CWR * CWK * RT * NA * 2048 : 0;
  int4* sw = reinterpret_cast<int4*>(smem + xbytes);
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, pw = tid >> 5, warp = pw / TG, tg = pw % TG, lane = tid & 31;
    const int nt = CWR ? CWR * CWK * TG * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MTT, (m + 1) >> 1);
    const uint32_t bar = alt_o16_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = alt_o16_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        alt_o16_mbar_init(bar, 1);
        alt_o16_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);
        alt_o16_fence_init();
      }
      alt_o16_cl_arrive();
    }

    if constexpr (XM == 2 || XM == 3 || XM == 5) {
      const int ks = K / S;
      for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {
        const int t = v / (ks / 8), c = v % (ks / 8);
        const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;
        void* dst = sx + t * (ks + 8) + c * 8;
        if constexpr (XM == 3 || XM == 5) {
          const uint32_t sa = alt_o16_smem_u32(dst);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");
        } else *reinterpret_cast<uint4*>(dst) = alt_o16_ldx(src);
      }
      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
      else __syncthreads();
    }
    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = alt_o16_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if (XM != 4 || tg == 0) w[slot][j][l] = alt_o16_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = alt_o16_ldx(xp);
          xv[slot][n][1] = alt_o16_ldx(xp + (XM >= 9 ? 32 : 8));
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    alt_o16_order_point(m, outp);
    if constexpr (XM == 3 || XM == 5) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          alt_o16_order_point(m, outp);
        } else {
          int4 current[RT][NL];
#pragma unroll
          for(int j=0;j<RT;++j)
#pragma unroll
            for(int z=0;z<NL;++z)current[j][z]=w[s][j][z];
          if(si+ST<KU)load(s,si+ST);
          uint32_t b[MT][8];
          if constexpr (XM == 7 || XM == 8 || XM == 11) {
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;
              const uint4 z0=alt_o16_ldx(xp), z1=alt_o16_ldx(xp+(XM >= 9 ? 32 : 8));
              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;
              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
            }
            alt_o16_order_point(m, outp);
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) if (XM != 4 || tg == 0) alt_o16_decode<FMT>(current[j], A[j], T0, T1, U0, U1);
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr ((XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }

          alt_o16_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) alt_o16_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
          if constexpr (XM == 4) {
            if (tg == 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q)
                  sw[((warp * RT + j) * NA * 4 + q) * 32 + lane] =
                    make_int4(A[j][q*4], A[j][q*4+1], A[j][q*4+2], A[j][q*4+3]);
            }
            __syncthreads();
            if (tg != 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q) {
                  const int4 v = sw[((warp * RT + j) * NA * 4 + q) * 32 + lane];
                  A[j][q*4]=v.x; A[j][q*4+1]=v.y; A[j][q*4+2]=v.z; A[j][q*4+3]=v.w;
                }
            }
          }
          if constexpr (XM == 6 || XM == 8 || XM == 10) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int n = 0; n < MT; ++n)
#pragma unroll
                for (int j = 0; j < RT; ++j)
                  alt_o16_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
          } else if constexpr (XM == 5) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
              for (int np = 0; np < (MT + 1) / 2; ++np) {
                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);
                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;
                const uint32_t addr = alt_o16_smem_u32(sx + tok * (K / S + 8) + col);
                uint32_t b0,b1,b2,b3;
                if constexpr (MT == 1)
                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                else
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                  alt_o16_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
                  if constexpr (MT > 1) alt_o16_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
                }
              }
            }
          } else {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              uint32_t bx[8];
              if constexpr (XM >= 1 && XM <= 4 && !NOX) {
                const int tok = min((tg * MT + n) * 8 + (lane >> 2), m - 1);
                const __nv_bfloat16* xp;
                if constexpr (XM == 2 || XM == 3 || XM == 5)
                  xp = sx + (size_t)tok * (K / S + 8) + (wk * KU + si) * 64 + (lane & 3) * 16;
                else xp = x0 + (size_t)tok * K + si * 64;
                uint4 z0, z1;
                if constexpr (XM == 2 || XM == 3 || XM == 5) {
                  z0 = *reinterpret_cast<const uint4*>(xp);
                  z1 = *reinterpret_cast<const uint4*>(xp + 8);
                } else {
                  z0 = alt_o16_ldx(xp); z1 = alt_o16_ldx(xp + (XM >= 9 ? 32 : 8));
                }
                bx[0]=z0.x; bx[1]=z0.y; bx[2]=z0.z; bx[3]=z0.w;
                bx[4]=z1.x; bx[5]=z1.y; bx[6]=z1.z; bx[7]=z1.w;
              }
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]) ^ ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]);
                } else {
                  alt_o16_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                  if constexpr (HILO) alt_o16_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));
                }
              }
            }
          }
          if constexpr (XM == 4) __syncthreads();
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          alt_o16_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) alt_o16_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = (tg * MT + n) * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                alt_o16_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) alt_o16_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) alt_o16_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          const int NI = WR * RT * MTT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[(((size_t)warp * RT + j) * MTT + tg * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            alt_o16_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MTT * 32;
            alt_o16_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) alt_o16_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = RED == 4 ? WR * RT * MTT * 32 : WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + xbytes + wbytes);
          if constexpr (RED == 2 || RED == 4) {
            alt_o16_cl_wait();
            if (RED == 4 || t < TV) {
              const uint32_t rbar = alt_o16_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = (tg * MT + n) * 4 + t;
                  if (RED == 4 || tn < TV) {
                    const int idx = RED == 4 ? ((wr * RT + j) * MTT + tg * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else alt_o16_st_async4(alt_o16_mapa(alt_o16_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            alt_o16_wait_bar(bar);
            if constexpr (RED == 4) alt_o16_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
            else alt_o16_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (RED == 4 || t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if ((tg * MT + n) * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + (tg * MT + n) * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            alt_o16_cl_wait();
            const uint32_t rbar = alt_o16_mapa(bar, 0);
            alt_o16_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else alt_o16_st_async4(alt_o16_mapa(alt_o16_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            alt_o16_wait_bar(bar);
            alt_o16_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int alt_o16_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>
static int alt_o16_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = alt_o16_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * TG * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * TG * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT * TG, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * TG * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * TG * 512;
    else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV) * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;
  if (XM == 4) sm += (size_t)WR * WK * RT * M32Fmt<FMT>::NA * 2048;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = alt_o16_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int alt_o16_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
case 0: return alt_o16_launch_t<1,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);
    default: return -99;
  }
}
"""

ALT_O16_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int alt_o16_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""

ALT_O16_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

ALT_O16_ESC_CAP = 32

def alt_o16_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def alt_o16_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def alt_o16_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(ALT_O16_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = alt_o16_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def alt_o16_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(ALT_O16_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def alt_o16_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def alt_o16_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def alt_o16_stream(pk, rt, wr, wk, ku, s):
    data = pk['data']
    R, C, B = data.shape
    geo = alt_o16_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, ALT_O16_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > ALT_O16_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = alt_o16_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _public_o16_build():
 return load_inline('nov1_alternative_o16ready',ALT_O16_CPP,cuda_sources=ALT_O16_CUDA,
   functions=['alt_o16_launch'],extra_cuda_cflags=['-O3','-lineinfo','-gencode=arch=compute_90a,code=sm_90a'],
   no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False)

def _public_o16_pack(w):
 if w.dtype != torch.bfloat16 or not w.is_cuda or tuple(w.shape)!=(8192,1024):return None
 values=alt_o16_units(w)
 data,base,esc=alt_o16_c12_bytes(values)
 if not torch.equal(alt_o16_c12_unpack(data,base,esc),values):return None
 pk={'data':data,'t01':alt_o16_table(base),'u01':0,'fmt':1,'esc':esc+(torch.zeros_like(esc[0]),)}
 return alt_o16_stream(pk,1,2,4,4,1)

def _public_o16_run(x,sp,ext):
 if (sp is None or x.ndim!=2 or x.dtype!=torch.bfloat16 or not x.is_cuda
     or not 9<=x.shape[0]<=16 or x.shape[1]!=1024 or not x.is_contiguous()
     or x.data_ptr()%16 or x.device!=sp['wp'].device):return None
 out=torch.empty((x.shape[0],8192),device=x.device,dtype=torch.bfloat16)
 rc=ext.alt_o16_launch(0,sp['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),sp['esc'].data_ptr(),x.shape[0],8192,1024,2,4,4,1,sp['t01'],sp['u01'],torch.cuda.current_stream(x.device).cuda_stream,0)
 if rc:raise RuntimeError(f'o native launch failed: {rc}')
 return out

PUBLIC_P8_CUDA_TEMPLATE = '''\

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SM3D __device__ __forceinline__

SM3D int4 public_p8_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SM3D uint4 public_p8_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SM3D uint32_t public_p8_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SM3D uint32_t public_p8_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SM3D void public_p8_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

SM3D void public_p8_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = public_p8_prmt(L0, low_high, 0x5140u);
  a[1] = public_p8_prmt(L0, low_high, 0x7362u);
  a[2] = public_p8_prmt(L1, high_high, 0x5140u);
  a[3] = public_p8_prmt(L1, high_high, 0x7362u);
}

__device__ __noinline__ void public_p8_never(void* p) { asm volatile("trap;"); }

SM3D void public_p8_order_point(int m, void* p) {}

SM3D uint32_t public_p8_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SM3D uint32_t public_p8_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SM3D uint32_t public_p8_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SM3D void public_p8_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SM3D void public_p8_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SM3D void public_p8_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SM3D void public_p8_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SM3D void public_p8_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SM3D void public_p8_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SM3D bool public_p8_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}



SM3D void public_p8_wait_bar(uint32_t bar) { while (!public_p8_mbar_try(bar)) {} }

SM3D void public_p8_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SM3D float4 public_p8_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SM3D void public_p8_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SM3D void public_p8_store(float* p, float v) { *p = v; }

template <int FMT> struct Sm3Fmt;
template <> struct Sm3Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Sm3Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Sm3Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SM3D void public_p8_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Sm3Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Sm3Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      public_p8_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      public_p8_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      public_p8_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      public_p8_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

template <int NR>
SM3D void public_p8_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

template <class Emit>
SM3D void public_p8_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) public_p8_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) public_p8_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  static_assert(DIAG == 0 && FMT <= 1, "Only full-compute BF16 routes are enabled");
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Sm3Fmt<FMT>::NL, NA = Sm3Fmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = public_p8_smem_u32(&s_bar);
    uint32_t rank = 0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {
    if constexpr (PUSH) {
      rank = public_p8_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        public_p8_mbar_init(bar, 1);
        public_p8_mbar_expect(bar, parts * RT * TV * 128u);
        public_p8_fence_init();
      }
      public_p8_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = public_p8_lde(esc + (size_t)gw * 32 + lane);

    }

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = public_p8_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && !(OPT & 2)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = public_p8_ldx(xp);
          xv[slot][n][1] = public_p8_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    if constexpr (!(OPT & 4)) public_p8_order_point(m, outp);
    if constexpr (OPT & 1) {
    if constexpr (PUSH) {
      rank = public_p8_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        public_p8_mbar_init(bar, 1);
        public_p8_mbar_expect(bar, parts * RT * TV * 128u);
        public_p8_fence_init();
      }
      public_p8_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = public_p8_lde(esc + (size_t)gw * 32 + lane);

    }

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) public_p8_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr (OPT & 2) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              uint4 u = public_p8_ldx(xp), v = public_p8_ldx(xp + 8);
              b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
              b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) public_p8_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) public_p8_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) public_p8_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  public_p8_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) public_p8_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          public_p8_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) public_p8_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                public_p8_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) public_p8_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          if constexpr (OPT & 8) { emit_full(idx, v); return; }
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) public_p8_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
              part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            public_p8_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            public_p8_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) public_p8_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          if constexpr (RED == 2) {
            public_p8_cl_wait();
            if (t < TV) {
              const uint32_t rbar = public_p8_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g);
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else public_p8_st_async4(public_p8_mapa(public_p8_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            public_p8_wait_bar(bar);
            public_p8_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + n * 4 + t) * 8 + g)] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            public_p8_cl_wait();
            const uint32_t rbar = public_p8_mapa(bar, 0);
            public_p8_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else public_p8_st_async4(public_p8_mapa(public_p8_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            public_p8_wait_bar(bar);
            public_p8_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int public_p8_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int public_p8_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = public_p8_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = public_p8_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int public_p8_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

template<int M, int NT, int ST>
__global__ void public_p8_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}

int public_p8_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=public_p8_router_scalar<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
'''

PUBLIC_P8_CPP = '\nint public_p8_router_launch(long,long,long,int,long,int);\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint public_p8_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'

PUBLIC_P8_SIGN_POS = (7, 15, 23, 31, 11, 19, 27, 3)

PUBLIC_P8_ESC_CAP = 32

def public_p8_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ', '.join((str(v) for v in inst + (0,) * (15 - len(inst))))
        cases.append(f'    case {i}: return public_p8_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
    return PUBLIC_P8_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))

def public_p8_build(instances, name='public_p8_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
    return load_inline(name, PUBLIC_P8_CPP + extra_cpp, cuda_sources=public_p8_cuda_source(instances) + extra_cuda, functions=['public_p8_launch', 'public_p8_router_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def public_p8_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def public_p8_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def public_p8_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def public_p8_bf16_bytes(v):
    r, c = v.shape[:2]
    words = public_p8_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def public_p8_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor(PUBLIC_P8_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = public_p8_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def public_p8_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor(PUBLIC_P8_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def public_p8_table(base):
    return base * 0x01010101

def public_p8_pack_format(w, fmt):
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [public_p8_units(hi), public_p8_units(lo)]
    else:
        mats = [public_p8_units(w)]
    if fmt in (0, 2):
        data = torch.cat([public_p8_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = public_p8_c12_bytes(v)
        if not torch.equal(public_p8_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(public_p8_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def public_p8_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def public_p8_stream(pk, rt, wr, wk, ku, s):
    data = pk['data']
    R, C, B = data.shape
    geo = public_p8_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, PUBLIC_P8_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > PUBLIC_P8_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = public_p8_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def public_p8_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    if sp['fmt'] == 4:
        return ext.public_p8_router_launch(sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query)
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.public_p8_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

_PUBLIC_POOL8_INST = (1, 1, 1, 1, 0, 0, 1024, 0, 4096, 8192, 2, 16, 8, 1, 6)

_PUBLIC_POOL8_CFG = (2, 16, 8, 1)

def public_pool8_prepare(weights):
    inst = _PUBLIC_POOL8_INST
    instances = [inst, (0,) + inst[1:]]
    ext = public_p8_build(instances, 'nov1_n17_pool_decode_v1')
    state = {'ext': ext, 'plan': None}
    w = weights['pooler'][:inst[8]].contiguous()
    if w.dtype != torch.bfloat16 or tuple(w.shape) != (inst[8], inst[9]):
        return state
    for idx, fmt in enumerate((1, 0)):
        pk = public_p8_pack_format(w, fmt)
        sp = None if pk is None else public_p8_stream(pk, inst[2], *_PUBLIC_POOL8_CFG)
        if sp is not None:
            sp.update(inst_id=idx, n=inst[8], k=inst[9])
            state['plan'] = sp
            break
    return state

def public_pool8_run(x, n, state):
    sp = state['plan']
    if (sp is None or x.ndim != 2 or not 1 <= x.shape[0] <= 8 or n != sp['n']
        or x.shape[1] != sp['k'] or x.dtype != torch.bfloat16 or not x.is_cuda
        or not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp['wp'].device):
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = public_p8_launch_raw(state['ext'], sp['inst_id'], sp, x, out, n, _PUBLIC_POOL8_CFG)
    if rc:
        raise RuntimeError(f'public_pool8 launch failed: {rc}')
    return out

PUBLIC_U8_CUDA_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMD __device__ __forceinline__

SMD int4 public_u8_native_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint4 public_u8_native_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint32_t public_u8_native_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SMD uint32_t public_u8_native_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SMD void public_u8_native_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

SMD void public_u8_native_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = public_u8_native_prmt(T0, T1, cm);
  const uint32_t hhi = public_u8_native_prmt(T0, T1, cm >> 16);
  a[0] = public_u8_native_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = public_u8_native_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = public_u8_native_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = public_u8_native_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}


SMD void public_u8_native_order_point(int m, void* p) {}

SMD uint32_t public_u8_native_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMD uint32_t public_u8_native_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SMD uint32_t public_u8_native_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SMD void public_u8_native_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SMD void public_u8_native_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SMD void public_u8_native_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMD void public_u8_native_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void public_u8_native_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SMD void public_u8_native_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SMD bool public_u8_native_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}



SMD void public_u8_native_wait_bar(uint32_t bar) { while (!public_u8_native_mbar_try(bar)) {} }

SMD void public_u8_native_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SMD float4 public_u8_native_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SMD void public_u8_native_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void public_u8_native_store(float* p, float v) { *p = v; }

template <int FMT> struct SmFmt;
template <> struct SmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct SmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct SmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct SmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SMD void public_u8_native_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < SmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < SmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      public_u8_native_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      public_u8_native_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      public_u8_native_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      public_u8_native_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

template <int NR>
SMD void public_u8_native_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

template <class Emit>
SMD void public_u8_native_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) public_u8_native_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
__global__ void __launch_bounds__(NTMAX) public_u8_native_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  static_assert(DIAG == 0 && FMT <= 1, "Only full-compute BF16 routes are enabled");
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = 4 * MT;
    const uint32_t bar = public_u8_native_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = public_u8_native_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        public_u8_native_mbar_init(bar, 1);
        public_u8_native_fence_init();
      }
      if (rank == 0) {
        __syncthreads();
        if(tid==0) {
          const uint32_t parts=RED==2?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);
          public_u8_native_mbar_expect(bar,parts*RT*TV*128u);
        }
      }
      public_u8_native_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = public_u8_native_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = public_u8_native_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = public_u8_native_ldx(xp);
          xv[slot][n][1] = public_u8_native_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    public_u8_native_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          public_u8_native_order_point(m, outp);
        } else {
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) public_u8_native_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          public_u8_native_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) public_u8_native_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  public_u8_native_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) public_u8_native_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          public_u8_native_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) public_u8_native_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                public_u8_native_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) public_u8_native_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) public_u8_native_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            public_u8_native_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            public_u8_native_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) public_u8_native_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          if constexpr (RED == 2) {
            public_u8_native_cl_wait();
            if (t < TV) {
              const uint32_t rbar = public_u8_native_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else public_u8_native_st_async4(public_u8_native_mapa(public_u8_native_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            public_u8_native_wait_bar(bar);
            public_u8_native_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            public_u8_native_cl_wait();
            const uint32_t rbar = public_u8_native_mapa(bar, 0);
            public_u8_native_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else public_u8_native_st_async4(public_u8_native_mapa(public_u8_native_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            public_u8_native_wait_bar(bar);
            public_u8_native_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int public_u8_native_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
static int public_u8_native_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = public_u8_native_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = 4 * MT;
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = public_u8_native_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int public_u8_native_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""

PUBLIC_U8_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint public_u8_native_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'

PUBLIC_U8_FIELDS = ('fmt', 'mt', 'rt', 'st', 'red', 'diag', 'ntmax')

PUBLIC_U8_NL = {0: 4, 1: 3, 2: 8, 3: 6}

PUBLIC_U8_FMT_NAME = {0: 'bf', 1: 'c12', 2: 'hl', 3: 'hlc'}

PUBLIC_U8_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)

PUBLIC_U8_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}

PUBLIC_U8_ESC_CAP = 32

def public_u8_inst(fmt, rt, st, red, mt=1, diag=0, ntmax=512):
    return (fmt, mt, rt, st, red, diag, ntmax)

def public_u8_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ', '.join((str(v) for v in (inst if len(inst) > 7 else inst + (0,) * 7)))
        cases.append(f'    case {i}: return public_u8_native_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
    return PUBLIC_U8_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))

def public_u8_build(instances, name='small_m_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
    return load_inline(name, PUBLIC_U8_CPP + extra_cpp, cuda_sources=public_u8_cuda_source(instances) + extra_cuda, functions=['public_u8_native_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def public_u8_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def public_u8_private_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def public_u8_private_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def public_u8_bf16_bytes(v):
    r, c = v.shape[:2]
    words = public_u8_private_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def public_u8_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(PUBLIC_U8_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = public_u8_private_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def public_u8_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(PUBLIC_U8_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def public_u8_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def public_u8_pack_format(w, fmt):
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [public_u8_units(hi), public_u8_units(lo)]
    else:
        mats = [public_u8_units(w)]
    if fmt in (0, 2):
        data = torch.cat([public_u8_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = public_u8_c12_bytes(v)
        if not torch.equal(public_u8_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(public_u8_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def public_u8_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def public_u8_stream(pk, rt, wr, wk, ku, s):
    data = pk['data']
    R, C, B = data.shape
    geo = public_u8_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, PUBLIC_U8_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > PUBLIC_U8_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = public_u8_private_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def public_u8_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.public_u8_native_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

_PUBLIC_UNPOOL8_INST = (1, 1, 1, 2, 2, 0, 512, 0, 1024, 4096, 1, 16, 2, 2)

_PUBLIC_UNPOOL8_CFG = (1, 16, 2, 2)

def public_unpool8_prepare(weights):
    inst = _PUBLIC_UNPOOL8_INST
    instances = [inst, (0,) + inst[1:]]
    ext = public_u8_build(instances, 'nov1_public_unpool8_ready')
    state = {'ext': ext, 'plan': None}
    w = weights['unpooler'][:inst[8]].contiguous()
    if w.dtype != torch.bfloat16 or tuple(w.shape) != (inst[8], inst[9]):
        return state
    for idx, fmt in enumerate((1, 0)):
        pk = public_u8_pack_format(w, fmt)
        sp = None if pk is None else public_u8_stream(pk, inst[2], *_PUBLIC_UNPOOL8_CFG)
        if sp is not None:
            sp.update(inst_id=idx, n=inst[8], k=inst[9])
            state['plan'] = sp
            break
    return state

def public_unpool8_run(x, n, state):
    sp = state['plan']
    if (sp is None or x.ndim != 2 or not 2 <= x.shape[0] <= 8 or n != sp['n']
        or x.shape[1] != sp['k'] or x.dtype != torch.bfloat16 or not x.is_cuda
        or not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp['wp'].device):
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = public_u8_launch_raw(state['ext'], sp['inst_id'], sp, x, out, n, _PUBLIC_UNPOOL8_CFG)
    if rc:
        raise RuntimeError(f'public_unpool8 launch failed: {rc}')
    return out

_public7_previous_prepare = prepare
_public7_previous_kernel = kernel_fn


def prepare(weights):
    with ThreadPoolExecutor(4) as pool:
        qkv_future = pool.submit(_public_qkv8_build)
        o_future = pool.submit(_public_o16_build)
        pool_future = pool.submit(public_pool8_prepare, weights)
        unpool_future = pool.submit(public_unpool8_prepare, weights)
        state = _public7_previous_prepare(weights)
        state['public_qkv8'] = _public_qkv8_pack(weights['qkv_gate'])
        state['public_qkv8_ext'] = qkv_future.result()
        state['public_o16'] = _public_o16_pack(weights['o'])
        state['public_o16_ext'] = o_future.result()
        state['public_pool8'] = pool_future.result()
        state['public_unpool8'] = unpool_future.result()
    return state


def kernel_fn(data, state):
    cfg, x = data['config'], data['x']
    layer, n, m = cfg['layer'], cfg['n'], x.shape[0]
    if layer == 'qkv_gate' and n == 2304 and 2 <= m <= 8 and x.shape[1] == 8192:
        out = _public_qkv8_run(x, state['public_qkv8'], state['public_qkv8_ext'])
        if out is not None:
            return out
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        state['ext'].mma_gemv(x.contiguous(), state['qkv_gate'], out)
        return out
    if layer == 'o' and n == 8192 and 9 <= m <= 16:
        out = _public_o16_run(x, state['public_o16'], state['public_o16_ext'])
        if out is not None:
            return out
    if layer == 'pooler' and 1 <= m <= 8:
        out = public_pool8_run(x, n, state['public_pool8'])
        if out is not None:
            return out
    if layer == 'unpooler' and 2 <= m <= 8:
        out = public_unpool8_run(x, n, state['public_unpool8'])
        if out is not None:
            return out
    return _public7_previous_kernel(data, state)


ro32_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t ro32_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void ro32_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void ro32_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void ro32_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD void ro32_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
RD uint32_t ro32_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void ro32_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD float4 ro32_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
RD void ro32_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t ro32_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void ro32_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}

template<int MT,int S,int WK,int P>
__global__ __launch_bounds__(WK*32) void ro32_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32, OWN=NI/P, PARTS=S*1;
  static_assert(P <= S && S % P == 0 && NI % P == 0);
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+PARTS*OWN;
  const uint32_t rb=ro32_smem(sm+(PARTS*OWN+WK*NI)*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank<P && tid==0) {ro32_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  __syncthreads();
  if(rank<P && tid==0) {ro32_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  if(tid<NI) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) ro32_add(sum,part[k*NI+tid]);
    const int dst=tid/OWN,local=tid%OWN;
    ro32_push(ro32_map(ro32_smem(recv+rank*OWN+local),dst),sum,ro32_map(rb,dst));
  }

  if(rank<P && tid<OWN) {
    ro32_wait(rb,0);
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<PARTS;k++) ro32_add(sum,recv[k*OWN+tid]);
    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
  }

}

template<int MT,int S,int WK,int P,int POL>
static int ro32_small_t(
int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=ro32_small_kernel<MT,S,WK,P>;
  constexpr int bytes=(S/P+WK)*MT*512+16;
  static bool configured=false;
  if(!configured) {
    auto rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(rc!=cudaSuccess) {cudaGetLastError(); return -int(rc);}
    rc=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(rc!=cudaSuccess) {cudaGetLastError(); return -int(rc);}
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at[2];
  at[0].id=cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim={S,1,1};
  at[1].id=cudaLaunchAttributeClusterSchedulingPolicyPreference;
  at[1].val.clusterSchedulingPolicyPreference=(cudaClusterSchedulingPolicy)POL;
  cfg.attrs=at;
  cfg.numAttrs=POL ? 2 : 1;
  if(query==1) {
    int n=0; auto rc=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);
    if(rc!=cudaSuccess) cudaGetLastError();
    return rc==cudaSuccess?n:-int(rc);
  }
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int ro32_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
if(s==8 && wk==8 && m>=2 && m<=8) return ro32_small_t<1,8,8,4,0>(w,x,out,m,stream,query);
if(s==16 && wk==8 && m>8 && m<=16) return ro32_small_t<2,16,8,4,2>(w,x,out,m,stream,query);
if(s==16 && wk==8 && m>16 && m<=32) return ro32_small_t<4,16,8,8,0>(w,x,out,m,stream,query);
return -99;
}

"""

ro32_CPP = '#include <stdint.h>\n#include <pybind11/pybind11.h>\nint ro32_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);\n'

def ro32_pack(w, s=16, wk=8):
    import torch
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)

    def units(v):
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()

def ro32_prepare(weights):
    w = weights.get('router')
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        return {'enabled': False}
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        return {'enabled': False}
    name = 'bf16_rtail_ro32_' + hashlib.sha256(ro32_CUDA.encode()).hexdigest()[:12]
    ext = load_inline(name, ro32_CPP, cuda_sources=ro32_CUDA, functions=['ro32_small'],
                      extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
                      no_implicit_headers=True, with_pytorch_error_handling=False)
    with torch.cuda.device(w.device):
        w = w.contiguous()
        st = {'enabled': True, 'ext': ext, 'weight': w,
              'packed': {s: ro32_pack(w, s=s) for s in (8, 16)}, 'capacity': {}}
        for m, s in ((8, 8), (16, 16), (32, 16)):
            x = torch.zeros((m, 8192), device=w.device, dtype=torch.bfloat16)
            y = torch.empty((m, 256), device=w.device, dtype=torch.float32)
            args = (st['packed'][s].data_ptr(), x.data_ptr(), y.data_ptr(), m, s, 8,
                    torch.cuda.current_stream(w.device).cuda_stream)
            capacity = ext.ro32_small(*args, 1)
            st['capacity'][m] = max(capacity, 0)
            if capacity > 0:
                rc = ext.ro32_small(*args, 0)
                if rc:
                    raise RuntimeError(f'ro32 warmup launch failed: {rc}')
        torch.cuda.synchronize(w.device)
    return st

def ro32_run(x, st):
    if not st.get('enabled') or x.ndim != 2 or x.shape[1] != 8192 or not 2 <= len(x) <= 32:
        return None
    if x.dtype != torch.bfloat16 or not x.is_cuda or x.device != st['weight'].device:
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        return None
    bucket = 8 if len(x) <= 8 else 16 if len(x) <= 16 else 32
    if st['capacity'].get(bucket, 0) <= 0:
        return None
    s = 8 if bucket == 8 else 16
    out = torch.empty((len(x), 256), device=x.device, dtype=torch.float32)
    rc = st['ext'].ro32_small(st['packed'][s].data_ptr(), x.data_ptr(), out.data_ptr(),
                             len(x), s, 8, torch.cuda.current_stream(x.device).cuda_stream, 0)
    if rc:
        raise RuntimeError(f'ro32 launch failed: {rc}')
    return out

# okc: problem=muse_bf16_proj
# Copyright 2026 Lee Penkman. Licensed under Apache-2.0.
# Source: https://github.com/lee101/openkernels/blob/master/muse_bf16_proj/submission.py
#                                  Apache License
#                         http://www.apache.org/licenses/
#       "License" shall mean the terms and conditions for use, reproduction,
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#       exercising permissions granted by this License.
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       of this License, Derivative Works shall not include works that remain
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       the copyright owner. For the purposes of this definition, "submitted"
#       designated in writing by the copyright owner as "Not a Contribution."
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       (except as stated in this section) patent license to make, have made,
#       where such license applies only to those patent claims licensable
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#           Derivative Works a copy of this License; and
#           that You distribute, all copyright, patent, trademark, and
#           do not modify the License. You may add Your own attribution
#           as modifying the License.
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       the conditions stated in this License.
#       this License, without any additional terms or conditions.
#       the terms of any separate license agreement you may have executed
#    6. Trademarks. This License does not grant permission to use the trade
#       risks associated with Your exercise of permissions under this License.
#       result of this License or out of the use or inability to use the
#       License. However, in accepting such obligations, You may act only
#    APPENDIX: How to apply the Apache License to your work.
#       To apply the Apache License to your work, attach the following
#       same "printed page" as the copyright notice for easier
#    Copyright [yyyy] [name of copyright owner]
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#        http://www.apache.org/licenses/LICENSE-2.0
#    distributed under the License is distributed on an "AS IS" BASIS,
#    See the License for the specific language governing permissions and
#    limitations under the License.












_public8_previous_prepare = prepare
_public8_previous_kernel = kernel_fn


def prepare(weights):
    with ThreadPoolExecutor(6) as pool:
        unpool32_future = pool.submit(sk2unpool32_prepare, weights)
        vjrk_future = pool.submit(rk128_s16_prepare, weights)
        vjpool_future = pool.submit(vjpool32_prepare, weights)
        qkv_future = pool.submit(remaining_q16_build)
        router_future = pool.submit(ro32_prepare, weights)
        state = _public8_previous_prepare(weights)
        state['gap_q16_ext'] = qkv_future.result()
        state['gap_q16'] = remaining_q16_pack(weights['qkv_gate'], state['gap_q16_ext'])
        state['ro32'] = router_future.result()
        state['vjpool32'] = vjpool_future.result()
        state['vj_rk'] = vjrk_future.result()
        state['sk2unpool32'] = unpool32_future.result()
    return state


def kernel_fn(data, state):
    cfg, x = data['config'], data['x']
    layer, n, m = cfg['layer'], cfg['n'], x.shape[0]
    if layer == 'qkv_gate' and n == 2304 and 17 <= m <= 32 and 'sk2qkv32' in state:
        out = sk2qkv32_run(x, layer, n, state['sk2qkv32'])
        if out is not None:
            return out
    if layer == 'unpooler' and n == 8192 and 17 <= m <= 32:
        out = sk2unpool32_run(x, state['sk2unpool32'])
        if out is not None:
            return out
    if layer == 'pooler' and n == 4096 and 28 <= m <= 32:
        out = vjpool32_run(x, layer, n, state['vjpool32'])
        if out is not None:
            return out
    if layer == 'router' and n == 256:
        if 65 <= m <= 128 or 193 <= m <= 256:
            out = rk128_s16_run(x, state['vj_rk'])
            if out is not None:
                return out
        out = ro32_run(x, state['ro32'])
        if out is not None:
            return out
    if layer == 'qkv_gate' and n == 2304 and x.shape[1] == 8192 and 13 <= m <= 16:
        out = remaining_q16_run(x, state['gap_q16'], state['gap_q16_ext'])
        if out is not None:
            return out
        return torch.nn.functional.linear(x, state['qkv_gate'])
    return _public8_previous_kernel(data, state)

# QKV S4 replacement; the Lee Apache-2.0 notice above applies.
RQ16_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace remaining_qkv_ready {
struct G { const uint4* W; const uint4* W2; const __nv_bfloat16* x; void* out; const uint32_t* esc; float4* ws; int* cnt; int m, N, K, KC; uint32_t T0, T1, U0, U1; };

__device__ __forceinline__ uint4 gnc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 gx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 lds4(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void hmma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dec0(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hl = prmt(T0, T1, cm) | ((C << 4) & 0x80808080u), hh = prmt(T0, T1, cm >> 16) | (C & 0x80808080u);
  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void dec1(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void sto(__nv_bfloat16* d, float v) { *d = __float2bfloat16(v); }
__device__ __forceinline__ void sto(float* d, float v) { *d = v; }
template <typename O>
__device__ __forceinline__ void emit(const G& p, int idx, int row0, float4 v, int MT) {
  const int l = idx & 31, r = idx >> 5, n = r % MT, row = row0 + (r / MT) * 16 + (l >> 2), tok = n * 8 + 2 * (l & 3);
  O* o = (O*)p.out + (size_t)tok * p.N + row;
  sto(o, v.x); sto(o + 8, v.z);
  if (tok + 1 < p.m) { sto(o + p.N, v.y); sto(o + p.N + 8, v.w); }
}
__device__ __forceinline__ uint32_t gv16_ldxp(const __nv_bfloat16* a, uint32_t ok) {
  unsigned short v = 0;
  asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %2, 0;\n@q ld.global.nc.u16 %0, [%1];\n}\n" : "+h"(v) : "l"(a), "r"(ok));
  return (uint32_t)v;
}
__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
__device__ __forceinline__ bool live(int idx, int MT, int m) { return ((idx >> 5) % MT) * 8 + 2 * (idx & 3) < m; }

template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>
__global__ void __launch_bounds__(WR * WK * 32, (V & 131072) ? 5 : XS == 2 && !(V & 8) && WR * WK * 32 < 512 ? 512 / (WR * WK * 32) : 1) gv(G p) {
  constexpr bool C12 = FMT & 1, HL = FMT >= 2;
  constexpr bool MC = (V & 1073741824) != 0, ME = MC && (V & 2048) != 0, WE = (V & 4096) != 0;
  static_assert(!MC || (RT == 1 && FMT == 1), "gv16 MC: RQ16 C12 geometry (one row tile, one W matrix)");
  constexpr int NL = C12 ? 3 : 4, NA = HL ? 2 : 1, NW = WR * WK, NT = NW * 32, NI = WR * RT * MT * 32, CH = WK * KU, TK = MT * 8;
  constexpr int NC = MT * RT * NA >= 2 ? 1 : 2, XB = XS ? 1 : ST;
  using O = typename std::conditional<HL, float, __nv_bfloat16>::type;
  extern __shared__ __align__(16) uint8_t smem[];
  float4* red = (float4*)(smem + (XS == 1 ? CH * TK * 128 : 0));
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = w % WR, wk = w / WR, g = lane >> 2, t = lane & 3;
  const int bz = blockIdx.x, bx = blockIdx.y, by = blockIdx.z, GX = gridDim.y;
  p.x += (size_t)bz * TK * p.K; p.out = (uint8_t*)p.out + (size_t)bz * TK * p.N * sizeof(O); p.m = min(TK, p.m - bz * TK);
  const int cb = by * CH, c0 = cb + wk * KU, row0 = bx * WR * RT * 16;
  const size_t wo = ((size_t)(bx * WR + wr) * RT * p.KC + c0) * (NL * 32) + lane, js = (size_t)p.KC * NL * 32;
  const __nv_bfloat16* xp[MT];
#pragma unroll
  for (int n = 0; n < MT; n++) xp[n] = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + c0 * 64 + t * 16;
  uint4 wb[ST][RT][NA][NL], xb[XB][MT][2];
  auto ld = [&](int s, int u) {
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int h = 0; h < NA; h++)
#pragma unroll
        for (int i = 0; i < NL; i++) wb[s][j][h][i] = gnc((h ? p.W2 : p.W) + wo + j * js + (u * NL + i) * 32);
    if (!XS) {
#pragma unroll
      for (int n = 0; n < MT; n++) { xb[s % XB][n][0] = gx(xp[n] + u * 64); xb[s % XB][n][1] = gx(xp[n] + u * 64 + 8); }
    }
  };
#pragma unroll
  uint32_t e_early = ~0u;
  if (C12) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(e_early) : "l"(p.esc + ((size_t)(by * GX + bx) * NW + w) * 32 + lane));
  for (int s = 0; s < ST; s++) if (s < KU) ld(s, s);
  uint4 xpre[XS == 2 ? MT : 1][2];
  if (XS == 2) {
#pragma unroll
    for (int n = 0; n < MT; n++) { xpre[n][0] = gx(xp[n]); xpre[n][1] = gx(xp[n] + 8); }
  }
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  if (XS == 1) {
    for (int e = threadIdx.x; e < CH * TK * 8; e += NT) {
      const int s8 = e & 7, tok = (e >> 3) % TK, ch = e / (TK * 8);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sb + ((ch * TK + tok) * 8 + (s8 ^ (tok & 7))) * 16),
                   "l"(p.x + (size_t)min(tok, p.m - 1) * p.K + (cb + ch) * 64 + s8 * 8));
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;\n" ::: "memory");
  }
  uint32_t e = ~0u, nx = ~0u;
  int ep = 0;
  if (C12 && !MC) { e = e_early; nx = __shfl_sync(~0u, e, 0); }
  if (XS == 1) __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr bool PUSH = (V & 4) && S > 1;
  const uint32_t pbar = (uint32_t)__cvta_generic_to_shared(red + (WK + 1 + (S - 1)) * NI);
  uint32_t crk = 0;
  if constexpr (PUSH) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(crk));
    if (crk == 0 && threadIdx.x == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nfence.mbarrier_init.release.cluster;\n" :: "r"(pbar) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(pbar), "n"((S - 1) * NI * 16) : "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  }
#endif
  uint32_t mca[2][4], mcb[MT][2];
  float acc[RT][MT][NC][4];
#pragma unroll
  for (int j = 0; j < RT; j++)
#pragma unroll
    for (int n = 0; n < MT; n++)
#pragma unroll
      for (int c = 0; c < NC; c++) acc[j][n][c][0] = acc[j][n][c][1] = acc[j][n][c][2] = acc[j][n][c][3] = 0.f;
  auto step = [&](const int u, const int s) {
    if constexpr (MC) {
      if constexpr (ME) {
        if (u == KU - 1) {
#pragma unroll
          for (int n = 0; n < MT; n++) hmma(acc[0][n][0], mca[1], mcb[n][0], mcb[n][1]);
        }
      }
      if (u == (ME ? KU - 2 : KU - 1)) {
        const uint32_t bb = (p.T0 & 0xffu) << 8;
        uint32_t ev[4];
        ev[0] = __shfl_sync(~0u, e_early, 2 * t); ev[1] = __shfl_sync(~0u, e_early, 2 * t + 1);
        ev[2] = __shfl_sync(~0u, e_early, 2 * t + 8); ev[3] = __shfl_sync(~0u, e_early, 2 * t + 9);
        uint32_t vt[4][2], vd[4][2];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t r = (ev[i] >> 26) & 15u;
          const bool ok = (int)ev[i] < 0;
          const uint32_t wt = ev[i] & 0xffffu, wdn = ((ev[i] & 0x80ffu) | bb) ^ 0x8000u;
          vt[i][0] = (ok && r == (uint32_t)g) ? wt : 0u; vt[i][1] = (ok && r == (uint32_t)g + 8u) ? wt : 0u;
          vd[i][0] = (ok && r == (uint32_t)g) ? wdn : 0u; vd[i][1] = (ok && r == (uint32_t)g + 8u) ? wdn : 0u;
        }
        mca[0][0] = vt[0][0] | vt[1][0] << 16; mca[0][1] = vt[0][1] | vt[1][1] << 16;
        mca[0][2] = vt[2][0] | vt[3][0] << 16; mca[0][3] = vt[2][1] | vt[3][1] << 16;
        mca[1][0] = vd[0][0] | vd[1][0] << 16; mca[1][1] = vd[0][1] | vd[1][1] << 16;
        mca[1][2] = vd[2][0] | vd[3][0] << 16; mca[1][3] = vd[2][1] | vd[3][1] << 16;
#pragma unroll
        for (int n = 0; n < MT; n++) {
          uint32_t xv[4];
#pragma unroll
          for (int i = 0; i < 4; i++) xv[i] = gv16_ldxp(xp[n] + ((int)((ev[i] >> 17) & 511u) - 16 * t), ev[i] >> 31);
          mcb[n][0] = xv[0] | xv[1] << 16; mcb[n][1] = xv[2] | xv[3] << 16;
        }
      }
    }
    uint32_t A[RT][NA][16], B[MT][8];
    uint4 xd[XS == 2 ? MT : 1][2];
    if (XS == 2) {
#pragma unroll
      for (int n = 0; n < MT; n++) {
        if (u == 0) { xd[n][0] = xpre[n % (XS == 2 ? MT : 1)][0]; xd[n][1] = xpre[n % (XS == 2 ? MT : 1)][1]; }
        else { xd[n][0] = gx(xp[n] + u * 64); xd[n][1] = gx(xp[n] + u * 64 + 8); }
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (WE && (V & 4) && S > 1) { if (u == KU - 1) asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }  // fork gv16 WE
#endif
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int h = 0; h < NA; h++) {
        const uint4* q = wb[s][j][h];
        if (C12) {
          const uint32_t T0 = h ? p.U0 : p.T0, T1 = h ? p.U1 : p.T1;
          if (V & 1) {
            dec1(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec1(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);
            dec1(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec1(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);
          } else {
            dec0(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec0(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);
            dec0(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec0(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; i++) { A[j][h][4 * i] = q[i].x; A[j][h][4 * i + 1] = q[i].y; A[j][h][4 * i + 2] = q[i].z; A[j][h][4 * i + 3] = q[i].w; }
        }
      }
#pragma unroll
    for (int n = 0; n < MT; n++) {
      uint4 b0, b1;
      if (XS == 1) {
        const uint32_t a = sb + ((wk * KU + u) * TK + n * 8 + g) * 128;
        b0 = lds4(a + (((2 * t) ^ g) << 4)); b1 = lds4(a + (((2 * t + 1) ^ g) << 4));
      } else if (XS == 2) { b0 = xd[n % (XS == 2 ? MT : 1)][0]; b1 = xd[n % (XS == 2 ? MT : 1)][1]; }
      else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }
      B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;
    }
    if (u + ST < KU) ld(s, u + ST);
    if (C12 && !MC) {
#pragma unroll
      for (int j = 0; j < RT; j++)
        while ((nx >> 20) == (uint32_t)(u * RT + j)) {
          if (lane == (int)((nx >> 15) & 31)) {
            const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);
#pragma unroll
            for (int h = 0; h < NA; h++)
#pragma unroll
              for (int i = 0; i < 16; i++) if (i == (int)r && h == (int)hm) A[j][h][i] ^= xr;
          }
          nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;
        }
    }
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
      for (int j = 0; j < RT; j++)
#pragma unroll
        for (int n = 0; n < MT; n++)
#pragma unroll
          for (int h = 0; h < NA; h++) hmma(acc[j][n][(q * NA + h) % NC], A[j][h] + 4 * q, B[n][2 * q], B[n][2 * q + 1]);
  };
  if (V & 2) {
#pragma unroll 1
    for (int u0 = 0; u0 < KU; u0 += ST)
#pragma unroll
      for (int s = 0; s < ST; s++) if (u0 + s < KU) step(u0 + s, s);
  } else {
#pragma unroll
    for (int u = 0; u < KU; u++) step(u, u % ST);
  }
  if constexpr (MC) {
    if constexpr (!ME) {
#pragma unroll
      for (int n = 0; n < MT; n++) hmma(acc[0][n][0], mca[1], mcb[n][0], mcb[n][1]);
    }
#pragma unroll
    for (int n = 0; n < MT; n++) hmma(acc[0][n][0], mca[0], mcb[n][0], mcb[n][1]);
  }
  float4 f[RT][MT];
#pragma unroll
  for (int j = 0; j < RT; j++)
#pragma unroll
    for (int n = 0; n < MT; n++) {
      f[j][n] = make_float4(acc[j][n][0][0], acc[j][n][0][1], acc[j][n][0][2], acc[j][n][0][3]);
#pragma unroll
      for (int c = 1; c < NC; c++) add4(f[j][n], make_float4(acc[j][n][c][0], acc[j][n][c][1], acc[j][n][c][2], acc[j][n][c][3]));
    }
  if (WK == 1 && S == 1) {
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int n = 0; n < MT; n++) if (n * 8 + 2 * t < p.m) emit<O>(p, ((wr * RT + j) * MT + n) * 32 + lane, row0, f[j][n], MT);
    return;
  }
  float4* cs = red + WK * NI;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (PUSH) {
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int n = 0; n < MT; n++) red[wk * NI + ((wr * RT + j) * MT + n) * 32 + lane] = f[j][n];
    if constexpr (!WE) asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // fork gv16 WE: waited in the last step
    __syncthreads();
    static_assert(NI <= NT && NI % 32 == 0, "q16ep lean epilogue: one float4 per thread");
    if (threadIdx.x < NI) {
      const int idx = threadIdx.x;
      float4 v = red[idx];
#pragma unroll
      for (int q = 1; q < WK; q++) add4(v, red[q * NI + idx]);
      if (crk) {
        uint32_t rrv, rbar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(rrv) : "r"((uint32_t)__cvta_generic_to_shared(cs + NI) + ((crk - 1) * NI + idx) * 16));
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(rbar) : "r"(pbar));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                     :: "r"(rrv), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
      } else {
        asm volatile("{\n.reg .pred P;\nPW: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0;\n@!P bra PW;\n}\n" :: "r"(pbar) : "memory");
        const float4* rvp = cs + NI;
#pragma unroll
        for (int q = 0; q < S - 1; q++) add4(v, rvp[q * NI + idx]);
        if (live(idx, MT, p.m)) emit<O>(p, idx, row0, v, MT);
      }
    }
    return;
  }
#endif
#pragma unroll
  for (int j = 0; j < RT; j++)
#pragma unroll
    for (int n = 0; n < MT; n++) red[wk * NI + ((wr * RT + j) * MT + n) * 32 + lane] = f[j][n];
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v = red[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) add4(v, red[q * NI + idx]);
    if (S == 1) emit<O>(p, idx, row0, v, MT); else cs[idx] = v;
  }
  if (S == 1) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rk));
  constexpr int PER = (NI + S - 1) / S;
  const uint32_t ca = (uint32_t)__cvta_generic_to_shared(cs);
  for (int idx = rk * PER + threadIdx.x; idx < min(NI, (int)(rk + 1) * PER); idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v[S];
#pragma unroll
    for (int q = 0; q < S; q++) {
      uint32_t ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(ca + idx * 16), "r"(q));
      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v[q].x), "=f"(v[q].y), "=f"(v[q].z), "=f"(v[q].w) : "r"(ra) : "memory");
    }
#pragma unroll
    for (int q = 1; q < S; q++) add4(v[0], v[q]);
    emit<O>(p, idx, row0, v[0], MT);
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#else
  float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;
  for (int idx = threadIdx.x; idx < NI; idx += NT) wsp[by * NI + idx] = cs[idx];
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int idx = threadIdx.x; idx < NI; idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v = __ldcg(wsp + idx);
    for (int q = 1; q < S; q++) add4(v, __ldcg(wsp + q * NI + idx));
    emit<O>(p, idx, row0, v, MT);
  }
  if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;
#endif
}

template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>
static int64_t gvl(const G& p, cudaStream_t st) {
  constexpr int NI = WR * RT * MT * 32;
  auto k = gv<FMT, MT, ST, WR, WK, KU, S, RT, XS, V>;
  if (p.N % (16 * WR * RT) || p.K != S * WK * KU * 64 || p.m < 1) return -1;
  const size_t sm = (XS == 1 ? (size_t)WK * KU * MT * 8 * 128 : 0) + ((WK > 1 || S > 1) ? (size_t)(WK + 1) * NI * 16 : 0) + ((V & 4) && S > 1 ? (size_t)(S - 1) * NI * 16 + 16 : 0);
  static bool once = false;
  if (!once) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    if (S > 8) { cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaGetLastError(); }
    once = true;
  }
  static int cc = 0;
  if (!cc) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev); }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((p.m + 8 * MT - 1) / (8 * MT), p.N / (16 * WR * RT), S); cfg.blockDim = dim3(WR * WK * 32); cfg.dynamicSmemBytes = sm; cfg.stream = st;
  cudaLaunchAttribute at[2];
  if (S > 1 && cc >= 9) {
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = S; cfg.attrs = at; cfg.numAttrs = 1;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
    cfg.numAttrs = 2;
  }
  const cudaError_t r = cudaLaunchKernelEx(&cfg, k, p);
  if (r != cudaSuccess) cudaGetLastError();
  return (int64_t)r;
}

int64_t gvrun(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U) {
  G p;
  p.W = (const uint4*)W.data_ptr(); p.W2 = (const uint4*)W2.data_ptr(); p.x = (const __nv_bfloat16*)x.data_ptr(); p.out = out.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr(); p.ws = (float4*)ws.data_ptr(); p.cnt = cnt.data_ptr<int>();
  p.m = x.size(0); p.K = x.size(1); p.N = out.size(1); p.KC = p.K / 64;
  p.T0 = (uint32_t)(T & 0xffffffff); p.T1 = (uint32_t)((uint64_t)T >> 32); p.U0 = (uint32_t)(U & 0xffffffff); p.U1 = (uint32_t)((uint64_t)U >> 32);
  auto st = at::cuda::getCurrentCUDAStream();
  switch (inst) {
@@CASES@@
  }
  return -2;
}

std::vector<int64_t> inspect_s4() {
  auto k=gv<1,2,1,1,4,8,4,1,2,1073879053>;
  constexpr size_t sm=8208;
  auto ae=cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,sm);
  cudaFuncAttributes a={};auto ie=cudaFuncGetAttributes(&a,k);
  int blocks=0,clusters=0;
  auto be=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,k,128,sm);
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(1,144,4);cfg.blockDim=dim3(128);cfg.dynamicSmemBytes=sm;
  cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x=1;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=4;
  cfg.attrs=at;cfg.numAttrs=1;
  auto ce=cudaOccupancyMaxActiveClusters(&clusters,k,&cfg);
  return {a.numRegs,(int64_t)a.localSizeBytes,sm,blocks,clusters,(int64_t)ae,(int64_t)ie,(int64_t)be,(int64_t)ce};
}
}
std::vector<int64_t> remaining_q16_info() {return remaining_qkv_ready::inspect_s4();}
int64_t remaining_q16_native(int64_t inst,torch::Tensor W,torch::Tensor W2,torch::Tensor x,torch::Tensor out,torch::Tensor esc,torch::Tensor ws,torch::Tensor cnt,int64_t T,int64_t U) {
 return remaining_qkv_ready::gvrun(inst,W,W2,x,out,esc,ws,cnt,T,U);
}
"""

RQ16_OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))

RQ16_SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))

def remaining_q16_encode(fr, dv=1):
    T, KC = fr.shape[:2]
    dev = fr.device
    b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 65535
    h7, sg = (b >> 8 & 127, b >> 15)
    win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
    B = int(win.argmax())
    d = h7 - B
    inw = (d >= 0) & (d < 8)
    d = torch.where(inw, d, 0).long()
    C = (d << torch.tensor(RQ16_OS[dv], device=dev) | sg.long() << torch.tensor(RQ16_SS[dv], device=dev)).sum(-1)
    C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
    lo = (b & 255).to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
    data = torch.stack((p0, p1, p2), 2).contiguous()
    ei = (~inw).nonzero()
    esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
    tab = B * 16843009 if dv else sum((B + i << 8 * i for i in range(8)))
    if not torch.equal(remaining_q16_decode(data, tab, esc, dv), b):
        return None
    return (data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc)

def remaining_q16_decode(data, tab, esc, dv):
    T, KC = data.shape[:2]
    dev = data.device
    w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 4294967295
    L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
    C = w[:, :, 2].permute(0, 1, 3, 2)
    off = C[..., None] >> torch.tensor(RQ16_OS[dv], device=dev) & 7
    sgn = C[..., None] >> torch.tensor(RQ16_SS[dv], device=dev) & 1
    tb = torch.tensor([tab >> 8 * i & 255 for i in range(8)], device=dev)
    hi = ((tab & 255) + off if dv else tb[off]) | sgn << 7
    lob = L.permute(0, 1, 2, 4, 3)[..., None] >> 8 * torch.arange(4, device=dev) & 255
    val = hi << 8 | lob.reshape(T, KC, 4, 32, 8)
    if len(esc):
        t, c, j, l, vv, x = esc.t()
        val[t, c, j, l, vv] ^= x << 8
    return val.int()

def remaining_q16_esc(esc, T, geo):
    wr, wk, ku, s, rt, xs = geo
    gx, nw = (T // (wr * rt), wr * wk)
    out = torch.full((gx * s * nw * 32,), -1, dtype=torch.int64, device=esc.device)
    e = esc[esc[:, 0] < T]
    if len(e):
        t, c, j, l, v, x, h = e.t()
        gw = (c // (wk * ku) * gx + t // (wr * rt)) * nw + c // ku % wk * wr + t // rt % wr
        seq = c % ku * rt + t % rt
        o = torch.argsort(gw * 4096 + seq)
        gw, ent = (gw[o], (seq << 20 | l << 15 | j * 4 + v // 2 << 11 | v % 2 << 10 | h << 9 | x)[o])
        rank = torch.arange(len(gw), device=gw.device) - torch.searchsorted(gw, gw)
        if int(rank.max()) >= 32:
            return None
        out[gw * 32 + rank] = ent
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()

def remaining_q16_frag(w):
    N, K = w.shape
    W = w.view(N // 16, 16, K // 64, 4, 4, 4)
    lo, hi = (W[:, :8], W[:, 8:])
    fr = torch.stack((lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1], lo[..., 2], lo[..., 3], hi[..., 2], hi[..., 3]), -1)
    return fr.permute(0, 2, 4, 1, 3, 5).contiguous()

def remaining_q16_build():
    src=RQ16_CUDA.replace('@@CASES@@','case 0: return gvl<1,2,1,1,4,8,4,1,2,1073879053>(p, st);')
    cpp='int64_t remaining_q16_native(int64_t,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t);std::vector<int64_t> remaining_q16_info();'
    return load_inline('bf16_q16ep_q16_'+hashlib.sha256(src.encode()).hexdigest()[:12],cpp_sources=cpp,cuda_sources=src,functions=['remaining_q16_native','remaining_q16_info'],extra_cuda_cflags=['-O3','-lineinfo'],verbose=False)

def gv16_q16_mc(w, table, gx=144, nw=4, s=4, ku=8):
    B = int(table) & 255
    b = w.contiguous().view(torch.int16).int() & 65535
    d = (b >> 8 & 127) - B
    esc = (d < 0) | (d >= 8)
    rows, ks = esc.nonzero(as_tuple=True)
    out = torch.zeros(gx * s * nw * 32, dtype=torch.int64, device=w.device)
    if len(rows):
        tile, r16, ch = rows // 16, rows % 16, ks // 64
        gw = ((ch // (nw * ku)) * gx + tile) * nw + ch // ku % nw
        o = torch.argsort(gw, stable=True)
        gw = gw[o]
        rank = torch.arange(len(gw), device=w.device) - torch.searchsorted(gw, gw)
        if int(rank.max()) >= 16:
            return None
        out[gw * 32 + rank] = 1 << 31 | r16[o].long() << 26 | (ks[o] % (ku * 64)).long() << 17 | b[rows[o], ks[o]].long()
    v = out.view(-1, 32)
    gi, li = (v != 0).nonzero(as_tuple=True)
    e = v[gi, li]
    wk, rest = gi % nw, gi // nw
    tile, by = rest % gx, rest // gx
    row = tile * 16 + (e >> 26 & 15)
    k = (by * nw + wk) * ku * 64 + (e >> 17 & 511)
    if len(e) != len(rows) or bool((li >= 16).any()) or not torch.equal(b[row, k].long(), e & 65535) or not bool(esc[row, k].all()):
        return None
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()

def remaining_q16_pack(w, ext):
    if ext is None or w.dtype!=torch.bfloat16 or not w.is_cuda or tuple(w.shape)!=(2304,8192):return None
    with torch.cuda.device(w.device):
        info=ext.remaining_q16_info()
    if len(info)!=9 or any(info[5:]) or info[1]!=0 or info[4]<144:return None
    coded=remaining_q16_encode(remaining_q16_frag(w.contiguous()),1)
    if coded is None:return None
    data,table,escapes=coded
    e=gv16_q16_mc(w,table)
    if e is None:return None
    return data,table,e,torch.empty(0,device=w.device,dtype=torch.float32),torch.empty(0,device=w.device,dtype=torch.int32)

def remaining_q16_run(x,plan,ext):
    if ext is None or plan is None or x.ndim!=2 or x.dtype!=torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or not 9<=x.shape[0]<=16 or x.shape[1]!=8192 or x.data_ptr()%16:return None
    data,table,esc,ws,cnt=plan
    if x.device!=data.device:return None
    out=torch.empty((x.shape[0],2304),device=x.device,dtype=torch.bfloat16)
    rc=ext.remaining_q16_native(0,data,data,x,out,esc,ws,cnt,table,table)
    if rc!=0:raise RuntimeError('QKV16 S4 launch failed: '+str(rc))
    return out


# okc: problem=muse_bf16_proj
# Public Apache-2.0 source: vjeux/okc-2026
#                                  Apache License
#                         http://www.apache.org/licenses/
#       "License" shall mean the terms and conditions for use, reproduction,
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#       exercising permissions granted by this License.
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       of this License, Derivative Works shall not include works that remain
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       the copyright owner. For the purposes of this definition, "submitted"
#       designated in writing by the copyright owner as "Not a Contribution."
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       (except as stated in this section) patent license to make, have made,
#       where such license applies only to those patent claims licensable
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#           Derivative Works a copy of this License; and
#           that You distribute, all copyright, patent, trademark, and
#           do not modify the License. You may add Your own attribution
#           as modifying the License.
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       the conditions stated in this License.
#       this License, without any additional terms or conditions.
#       the terms of any separate license agreement you may have executed
#    6. Trademarks. This License does not grant permission to use the trade
#       risks associated with Your exercise of permissions under this License.
#       result of this License or out of the use or inability to use the
#       License. However, in accepting such obligations, You may act only
#    APPENDIX: How to apply the Apache License to your work.
#       To apply the Apache License to your work, attach the following
#       same "printed page" as the copyright notice for easier
#    Copyright [yyyy] [name of copyright owner]
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#        http://www.apache.org/licenses/LICENSE-2.0
#    distributed under the License is distributed on an "AS IS" BASIS,
#    See the License for the specific language governing permissions and
#    limitations under the License.

import hashlib
import torch
from torch.utils.cpp_extension import load_inline
VJPOOL32_EXPONENT_WINDOW = 8
VJPOOL32_EXPONENT_VALUES = 128
VJPOOL32_MAX_ESCAPE_DENOMINATOR = 200
VJPOOL32_BASE4_REPLICATE = 16843009
VJPOOL32_CUDA = '''\
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>
namespace nov1_vjpool32 {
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
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}


__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.shared.b64 st, [%0];\\n}\\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\\n}\\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\\n"
                 " selp.u32 %0, 1, 0, p;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K) {
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);
  const int gs0 = (crank * tst) / CL;
  const int nst = ((crank + 1) * tst) / CL - gs0;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, XBYr + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    __syncwarp();
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        mbar_wait_sleep(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {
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
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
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
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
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
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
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
  }

  if constexpr (CL == 1 && COMP && !HL && MT == 2 && WSK == 2 && NWR == 2 && (NT == 2 || NT == 4)) {
    float4* xb = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(ptab_s + pmax) + 128);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = wk ? acc[0][0][nt][e] : acc[0][1][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += wk ? acc[c][0][nt][e] : acc[c][1][nt][e];
      }
      xb[((wr * WSK + (1 - wk)) * NT + nt) * 32 + lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    if (wr == 0) named_bar(2, 64); else named_bar(3, 64);
    mbar_wait(cbar, 0);
    const int* map = reinterpret_cast<const int*>(ptab_s + ptab_s[0].y);
    const int col0 = map[wr * 8 * NT + t4 * 2 * NT];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok = wk * 16 + g + 8 * h;
      uint32_t pk[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const float4 pv = xb[((wr * WSK + wk) * NT + nt) * 32 + lane];
        float2 cs = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NESC; ++c) {
          const float2 q = *reinterpret_cast<const float2*>(corr + c * CSZ + tok * CP + (wr * NT + nt) * 8 + 2 * t4);
          cs.x += q.x;
          cs.y += q.y;
        }
        float r[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float sum = e ? cs.y : cs.x;
          float own = wk ? acc[0][1][nt][2 * h + e] : acc[0][0][nt][2 * h + e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) own += wk ? acc[c][1][nt][2 * h + e] : acc[c][0][nt][2 * h + e];
          const float other = h ? (e ? pv.w : pv.z) : (e ? pv.y : pv.x);
          r[e] = (sum + (wk ? other : own)) + (wk ? own : other);
        }
        __nv_bfloat162 b2 = __floats2bfloat162_rn(r[0], r[1]);
        pk[nt] = *reinterpret_cast<uint32_t*>(&b2);
      }
      if (tok < M) {
        OutT* o = out + (size_t)tok * N + col0;
        if constexpr (NT == 2)
          *reinterpret_cast<uint2*>(o) = make_uint2(pk[0], pk[1]);
        else
          *reinterpret_cast<uint4*>(o) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
    }
    return;
  }
  if constexpr (COMP) mbar_wait(cbar, 0);
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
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
    return;
  }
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
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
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
    if (COMP && ptab_s[0].y != 0)
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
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
}


static int make_xmap(CUtensorMap* mp, const void* ptr, int m, int rows, int units) {
  using Encode = decltype(&cuTensorMapEncodeTiled);
  static Encode fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
    if (e != cudaSuccess || !fn) return -90;
  }
  uint64_t dims[] = {64, (uint64_t)m, 128}, strides[] = {16384, 128};
  uint32_t box[] = {64, (uint32_t)rows, (uint32_t)units}, es[] = {1, 1, 1};
  return int(fn(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, strides, box, es,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int TOKR, int UPW, bool PK>
std::vector<int64_t> launch_t(uint64_t wp, uint64_t xp, uint64_t op, uint64_t ep, int pmax,
                              uint32_t base4, int m, uint64_t stream, bool query) {
  constexpr int MT = TOKR / 16, NT = 2, NWR = 2, WSK = 2, NSTAGE = 5, NW = 4, NESC = 4;
  constexpr int WBY = NW * UPW * NT * 768, XBY = WSK * UPW * TOKR * 128;
  constexpr int SST = (XBY + WBY + 1023) & ~1023, TOKS = 16 * MT, CP = 40;
  const size_t smem = 1024 + NSTAGE * SST + 16 * NSTAGE + 32 + NESC * ((TOKS * CP + 3) & ~3) * 4 + pmax * 8 + 128
                      + (size_t)NWR * WSK * NT * 32 * 16;
  auto kern = sk2_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,true,false,1,1,__nv_bfloat16,PK>;
  cudaFuncAttributes fa = {};
  int ast = int(cudaFuncGetAttributes(&fa, kern));
  int setup = int(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (query) {
    int blocks = 0;
    int ost = int(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, 288, smem));
    return {ast, setup, ost, fa.numRegs, (int64_t)fa.localSizeBytes, (int64_t)smem, blocks, 288, 128};
  }
  if (ast || setup) return {ast ? ast : setup};
  CUtensorMap map;
  int rc = make_xmap(&map, (void*)xp, m, PK ? m : TOKR, WSK * UPW);
  if (rc) return {rc};
  kern<<<128,288,smem,(cudaStream_t)stream>>>(map,(const uint8_t*)wp,(const __nv_bfloat16*)xp,
       (__nv_bfloat16*)op,(const int2*)ep,pmax,base4,m,4096,8192);
  return {int(cudaGetLastError())};
}
}
std::vector<int64_t> vjpool32_launch(int id,uint64_t wp,uint64_t xp,uint64_t op,uint64_t ep,int pmax,
                                uint32_t base4,int m,uint64_t stream,bool query) {
  if(id == 1) {
    if (m < 17 || m > 32) return {-95};
    return m < 32 ? nov1_vjpool32::launch_t<32,2,true>(wp,xp,op,ep,pmax,base4,m,stream,query)
                  : nov1_vjpool32::launch_t<32,2,false>(wp,xp,op,ep,pmax,base4,m,stream,query);
  }
  return {-99};
}
'''

def vjpool32_exponent_window(e71):
    hist = torch.bincount(e71.flatten(), minlength=VJPOOL32_EXPONENT_VALUES)
    win = torch.stack([hist[b:b + VJPOOL32_EXPONENT_WINDOW].sum() for b in range(VJPOOL32_EXPONENT_VALUES - VJPOOL32_EXPONENT_WINDOW + 1)])
    base = int(win.argmax())
    return (base, (e71 - base).clamp(0, VJPOOL32_EXPONENT_WINDOW - 1))

def vjpool32_escapes(e71, base):
    return (e71 < base) | (e71 > base + VJPOOL32_EXPONENT_WINDOW - 1)

def vjpool32_sk2_tileunits(w):
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def vjpool32_sk2_compress(w):
    n, k = w.shape
    tu = vjpool32_sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
    hi = bits >> 8
    low = bits & 255
    e71 = hi & 127
    sign = hi >> 7
    base, o = vjpool32_exponent_window(e71)
    code = sign << 3 | o
    esc = vjpool32_escapes(e71, base)
    if int(esc.sum()) > n * k // VJPOOL32_MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = (n // 8, k // 64)
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | c8[..., 4:8] << 4
    w1 = c8[..., 8:12] | c8[..., 12:16] << 4
    codes = torch.cat([w0, w1], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    dec_bits = ((sign << 7 | base + o) << 8 | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool((wdec + delta == wtrue).all()):
        return None
    lane, v = (idx[:, 2], idx[:, 3])
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * (v >> 1 & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 65535).contiguous()
    return {'packed': packed, 'base4': base * VJPOOL32_BASE4_REPLICATE, 'rows': rows, 'cols': cols, 'wbits': wbits}

def vjpool32_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + w // WSK * NT + nt
    unit = s * ups + w % WSK * UPW + uu
    return tub[tile, unit].contiguous()

def vjpool32_sk2_table(comp, n_cfg, R):
    dev = comp['rows'].device
    rows, cols, delta = (comp['rows'], comp['cols'], comp['wbits'])
    keep = rows < n_cfg
    rows, cols, delta = (rows[keep], cols[keep], delta[keep])
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, delta = (cta[order], rows[order], cols[order], delta[order])
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (rows % R << 16 | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return (tab.contiguous(), pmax)
VJPOOL32_CPP = '#include <vector>\n#include <stdint.h>\n#include <pybind11/stl.h>\nstd::vector<int64_t> vjpool32_launch(int,uint64_t,uint64_t,uint64_t,uint64_t,int,uint32_t,int,uint64_t,bool);\n'

def vjpool32_build():
    return load_inline('nov1_vjpool32_' + hashlib.sha256((VJPOOL32_CPP + VJPOOL32_CUDA).encode()).hexdigest()[:12], VJPOOL32_CPP, cuda_sources=VJPOOL32_CUDA, functions=['vjpool32_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, extra_cuda_cflags=['-O3', '-std=c++20', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'])

def vjpool32_sk2_warp_balance_perm(w):
    import numpy as np
    bits = w.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    e71 = ((bits >> 8) & 127).astype(np.uint8)
    hist = np.bincount(e71.ravel(), minlength=VJPOOL32_EXPONENT_VALUES)
    base = int(np.argmax(np.convolve(hist, np.ones(VJPOOL32_EXPONENT_WINDOW, dtype=np.int64), 'valid')))
    esc = (e71 < base) | (e71 >= base + VJPOOL32_EXPONENT_WINDOW)
    stages = esc.reshape(1024, 4, 32, 256).sum((1, 3))
    if int(stages.sum()) > w.numel() // VJPOOL32_MAX_ESCAPE_DENOMINATOR:
        return None
    if int(stages.reshape(128, 8, 32).sum((1, 2)).max()) > 63:
        return None
    perwarp = np.stack([stages[:, j::4].sum(1) for j in range(4)], 1)
    ordered = np.lexsort((-stages.sum(1), -perwarp.max(1)))
    stage_loads = np.zeros((128, 32), dtype=np.int64)
    warp_loads = np.zeros((128, 4), dtype=np.int64)
    used = np.zeros(128, dtype=np.int64)
    groups = np.empty((128, 8), dtype=np.int64)
    for group in ordered:
        next_stage = stage_loads + stages[group]
        next_warp = warp_loads + perwarp[group]
        score = (16 * next_warp.max(1) ** 2 + 4 * (next_warp * next_warp).sum(1)
                 + (next_stage * next_stage).sum(1))
        score[used == 8] = np.iinfo(np.int64).max
        cta = int(np.argmin(score))
        groups[cta, used[cta]] = group
        used[cta] += 1
        stage_loads[cta] = next_stage[cta]
        warp_loads[cta] = next_warp[cta]
    assert np.array_equal(np.sort(groups.ravel()), np.arange(1024))
    rows = (groups.reshape(-1, 1) * 4 + np.arange(4)).reshape(-1)
    return torch.from_numpy(rows).to(device=w.device)


def vjpool32_sk2_table_add_perm(tab, pmax, perm, R):
    ncta = tab.shape[0]
    pm2 = pmax + R // 2
    pm2 += pm2 % 2
    out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
    out[:, :pmax] = tab
    out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
    out[:, 0, 1] = pmax
    return (out.contiguous(), pm2)



def sk2ep_lane_runs(n, R, NT, device):
    l = torch.arange(n, device=device)
    cta, lr = l // R, l % R
    wr, rem = lr // (8 * NT), lr % (8 * NT)
    nt, j = rem // 8, rem % 8
    return cta * R + wr * 8 * NT + (j >> 1) * 2 * NT + nt * 2 + (j & 1)

def vjpool32_pack(w):
    if w.dtype != torch.bfloat16 or tuple(w.shape) != (4096, 8192):
        return None
    perm = vjpool32_sk2_warp_balance_perm(w)
    if perm is None:
        return None
    assert torch.equal(torch.sort(perm).values, torch.arange(4096, device=w.device))
    rows = perm[sk2ep_lane_runs(4096, 32, 2, w.device)]
    work = w[rows].contiguous()
    comp = vjpool32_sk2_compress(work)
    if comp is None:
        return None
    p = comp['packed']
    lo = p[..., :512].reshape(512, 128, 32, 16).to(torch.int32)
    cw = p[..., 512:].reshape(512, 128, 32, 8).to(torch.int32)
    codes = torch.cat((cw[..., :4] & 15, cw[..., :4] >> 4, cw[..., 4:] & 15, cw[..., 4:] >> 4), -1)
    base = comp['base4'] & 255
    decoded = (codes >> 3 << 7 | base + (codes & 7)) << 8 | lo
    restored = decoded.view(512, 128, 8, 4, 4, 2, 2).permute(0, 2, 1, 4, 5, 3, 6).reshape(4096, 8192)
    restored[comp['rows'], comp['cols']] = comp['wbits']
    actual = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    assert torch.equal(restored[torch.argsort(rows)], actual), 'independent complete packed-weight reconstruction'
    table, escape_pmax = vjpool32_sk2_table(comp, 4096, 32)
    if escape_pmax > 64:
        return None
    table, pmax = vjpool32_sk2_table_add_perm(table, escape_pmax, perm, 32)
    assert torch.equal(table[:, escape_pmax:escape_pmax + 16].flatten(), perm.to(torch.int32))
    stream = vjpool32_sk2_stream(p, 4096, 32, 2, 2, 2, 2)
    return dict(stream=stream, table=table, pmax=pmax, base4=comp['base4'], escapes=comp['rows'].numel(),
                escape_pmax=escape_pmax, perm=perm)


def vjpool32_resources(ext, plan, m):
    return list(ext.vjpool32_launch(1, 0, 0, 0, 0, plan['pmax'], plan['base4'], m, 0, True))

def vjpool32_prepare(weights):
    ext = vjpool32_build()
    plan = vjpool32_pack(weights['pooler'])
    info = []
    if plan is not None:
        info = [vjpool32_resources(ext, plan, m) for m in (17, 32)]
        if any(len(r) != 9 or any(r[:3]) or r[4] or r[6] < 1 for r in info):
            plan = None
    return {'ext': ext, 'plan': plan, 'resources': info}

def vjpool32_run(x, layer, n, state):
    plan = state['plan']
    if plan is None or layer != 'pooler' or n != 4096 or x.ndim != 2:
        return None
    if (x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16
        or x.shape[1] != 8192 or x.device != plan['stream'].device or not 17 <= x.shape[0] <= 32):
        return None
    out = torch.empty((x.shape[0], 4096), device=x.device, dtype=torch.bfloat16)
    rc = state['ext'].vjpool32_launch(1, plan['stream'].data_ptr(), x.data_ptr(), out.data_ptr(),
                                     plan['table'].data_ptr(), plan['pmax'], plan['base4'], x.shape[0],
                                     torch.cuda.current_stream().cuda_stream, False)[0]
    if rc:
        raise RuntimeError(f'vjpool32 launch failed: {rc}')
    return out



# okc: problem=muse_bf16_proj
#                                  Apache License
#                         http://www.apache.org/licenses/
#       "License" shall mean the terms and conditions for use, reproduction,
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#       exercising permissions granted by this License.
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       of this License, Derivative Works shall not include works that remain
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       the copyright owner. For the purposes of this definition, "submitted"
#       designated in writing by the copyright owner as "Not a Contribution."
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       (except as stated in this section) patent license to make, have made,
#       where such license applies only to those patent claims licensable
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#           Derivative Works a copy of this License; and
#           that You distribute, all copyright, patent, trademark, and
#           do not modify the License. You may add Your own attribution
#           as modifying the License.
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       the conditions stated in this License.
#       this License, without any additional terms or conditions.
#       the terms of any separate license agreement you may have executed
#    6. Trademarks. This License does not grant permission to use the trade
#       risks associated with Your exercise of permissions under this License.
#       result of this License or out of the use or inability to use the
#       License. However, in accepting such obligations, You may act only
#    APPENDIX: How to apply the Apache License to your work.
#       To apply the Apache License to your work, attach the following
#       same "printed page" as the copyright notice for easier
#    Copyright [yyyy] [name of copyright owner]
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#        http://www.apache.org/licenses/LICENSE-2.0
#    distributed under the License is distributed on an "AS IS" BASIS,
#    See the License for the specific language governing permissions and
#    limitations under the License.

"""Ready RK router m65..128/S16 and m193..256/S8 with uint64 counters from vjeux/okc-2026, Apache-2.0.
Source: https://github.com/vjeux/okc-2026/blob/f35a41ee1c13e316dabbf772830d47b23b453393/muse_bf16_proj.py
Modified 2026-11-01: timer/watchdog removed, unique native namespace, exact
occupancy query, uint64 counters, selected S16/S8 wrappers, fixed-grid uint64 target arithmetic. Original wrapper/autotuner excluded.
Modified 2026-11-02: bind the input device context before driver tensor-map calls.
Modified 2026-11-03 (fork rk, c4l14): own native namespace rk_c4l14_rk.
W loads as one 16 KB 1D bulk copy per stage from a pre-tiled, pre-swizzled [hi | lo] copy (rk128_s16_tile; same bytes in shared memory as the two 2D tensor-map loads).
the producer lane initializes the ring barriers and issues stage 0 before the CTA-wide sync.
8-stage ring (192 KB of shared memory) for the m 193..256 / S8 launch: the same source is built a second time with -DRK_QS=8 (extension name hashed from source + knob) and serves m 193..256.
"""
import hashlib
import torch
from torch.utils.cpp_extension import load_inline

RK128_S16_CUDA = r'''#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>
namespace rk_c4l14_rk {

#ifndef RK_QS
#define RK_QS 6
#endif
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void rk_bulk(uint32_t dst, const void* src, uint32_t bar, uint32_t bytes) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

__global__ void __launch_bounds__(192, 1) rk_kernel(const unsigned char* __restrict__ wtiles, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, unsigned long long* __restrict__ zcnt) {
  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  auto issue = [&](int i) {
    const int s = i % QS;
    const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
    rk_mbar_expect(fb, ST);
    const int kb = kb0 + i;
    rk_bulk(st, wtiles + ((size_t)(rt * 128 + kb) << 14), fb, W_BYTES);
    rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
  };
  if (warp == 4 && lane == 0) {
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    issue(0);
  }
  __syncthreads();
  if (warp == 5) {
    unsigned long long target = 0;
    if (lane == 0) {
      unsigned long long v;
      asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zcnt) : "memory");
      target = (v + 128ULL) & ~127ULL;
    }
    const int n4 = M * 64;
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.u64 [%0], 1;" :: "l"(zcnt) : "memory");
      for (;;) {
        unsigned long long v;
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zcnt) : "memory");
        if ((long long)(v - target) >= 0) break;
        __nanosleep(128);
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {
    if (lane == 0) {
      for (int i = 1; i < nk; ++i) {
        if (i >= QS) rk_mbar_wait(emptyb + 8 * (i % QS), ((i / QS) - 1) & 1);
        issue(i);
      }
    }
    return;
  }
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "rk: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};
  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rk: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
void run(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  C10_CUDA_CHECK(cudaSetDevice(x.get_device()));
  const int M = x.size(0);
  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384 && x.size(1) == 8192 && M >= 1 && M <= 256, "rk: shape");
  const int ntt = (M + 63) / 64;
  TORCH_CHECK((ntt == 2 && S == 16) || (ntt == 4 && S == 8), "rk: unsupported grid");
  const int grid = 4 * ntt * (int)S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");
  const CUtensorMap mx = rk_map(x.data_ptr(), M, 8192);
  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  rk_kernel<<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const unsigned char*>(Wc.data_ptr()), mx, out.data_ptr<float>(), M, (int)S, ntt, reinterpret_cast<unsigned long long*>(zc.data_ptr<int64_t>()) + ntt);
  C10_CUDA_CHECK(cudaGetLastError());
}

std::vector<int64_t> metrics() {
  constexpr int smem=1024+RK_QS*24576+8*(2*RK_QS+1)+64;
  cudaFuncAttributes fa={};
  int ast=(int)cudaFuncGetAttributes(&fa,rk_kernel);
  int setup=(int)cudaFuncSetAttribute(rk_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
  int blocks=0;
  int bst=(int)cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,rk_kernel,192,smem);
  int dev=0,nsm=0;int dst=(int)cudaGetDevice(&dev);
  if(!dst)dst=(int)cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,dev);
  return {ast,setup,bst,dst,fa.numRegs,(int64_t)fa.localSizeBytes,smem,blocks,nsm,blocks*nsm,128};
}

}
void rk128_s16_rk(at::Tensor Wc,at::Tensor x,at::Tensor out,int64_t S,at::Tensor zc) {
  rk_c4l14_rk::run(Wc,x,out,S,zc);
}
std::vector<int64_t> rk128_s16_metrics() {return rk_c4l14_rk::metrics();}
'''
RK128_S16_CPP = '#include <ATen/core/Tensor.h>\n#include <torch/csrc/utils/pybind.h>\n#include <pybind11/stl.h>\n#include <vector>\nvoid rk128_s16_rk(at::Tensor,at::Tensor,at::Tensor,int64_t,at::Tensor);\nstd::vector<int64_t> rk128_s16_metrics();\n'

def rk128_s16_build(qs=6):
    knobs = f'RK_QS={qs}'
    name = 'bf16_rk_c4l14_' + hashlib.sha256((RK128_S16_CUDA + knobs).encode()).hexdigest()[:12]
    return load_inline(name, RK128_S16_CPP, cuda_sources=RK128_S16_CUDA,
                       functions=['rk128_s16_rk', 'rk128_s16_metrics'],
                       no_implicit_headers=True, with_pytorch_error_handling=False,
                       extra_cuda_cflags=['-O3', '-std=c++20', '-lineinfo', '--ptxas-options=-v', '-D' + knobs,
                                          '-gencode=arch=compute_90a,code=sm_90a'])


def rk128_s16_tile(high, low):
    parts = []
    for t in (high, low):
        v = t.reshape(4, 64, 128, 8, 8).permute(0, 2, 1, 3, 4)
        r = torch.arange(64, device=t.device).view(64, 1)
        p = torch.arange(8, device=t.device).view(1, 8)
        idx = (p ^ (r % 8)).view(1, 1, 64, 8, 1).expand(4, 128, 64, 8, 8)
        parts.append(torch.gather(v, 3, idx))
    return torch.stack(parts, dim=2).contiguous().reshape(256, 16384)


def rk128_s16_prepare(weights):
    ext = rk128_s16_build(6)
    resources = list(ext.rk128_s16_metrics())
    ast, setup, bst, dst, regs, local, smem, blocks, nsm, capacity, need = resources
    state = {'ext': ext, 'ext8': ext, 'resources': resources, 'enabled': False}
    if any((ast, setup, bst, dst, local)) or capacity < need:
        return state
    ext8 = rk128_s16_build(8)
    resources8 = list(ext8.rk128_s16_metrics())
    state['resources8'] = resources8
    if not any(resources8[:4]) and not resources8[5] and resources8[9] >= resources8[10]:
        state['ext8'] = ext8
    w = weights['router']
    if w.dtype != torch.float32 or tuple(w.shape) != (256, 8192):
        return state
    high = w.bfloat16()
    low = (w - high.float()).bfloat16()
    state.update(enabled=True, weights=rk128_s16_tile(high, low),
                 counters=torch.zeros(8, dtype=torch.int64, device=w.device))
    return state


def rk128_s16_run(x, state):
    if (not state['enabled'] or x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != 8192 or not (65 <= x.shape[0] <= 128 or 193 <= x.shape[0] <= 256)
        or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16 or x.device != state['weights'].device):
        return None
    out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
    if x.shape[0] <= 128:
        state['ext'].rk128_s16_rk(state['weights'], x, out, 16, state['counters'])
    else:
        state['ext8'].rk128_s16_rk(state['weights'], x, out, 8, state['counters'])
    return out


# okc: problem=muse_bf16_proj
# Public Apache-2.0 source: vjeux/okc-2026
#                                  Apache License
#                         http://www.apache.org/licenses/
#       "License" shall mean the terms and conditions for use, reproduction,
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#       exercising permissions granted by this License.
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       of this License, Derivative Works shall not include works that remain
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       the copyright owner. For the purposes of this definition, "submitted"
#       designated in writing by the copyright owner as "Not a Contribution."
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       (except as stated in this section) patent license to make, have made,
#       where such license applies only to those patent claims licensable
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#           Derivative Works a copy of this License; and
#           that You distribute, all copyright, patent, trademark, and
#           do not modify the License. You may add Your own attribution
#           as modifying the License.
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       the conditions stated in this License.
#       this License, without any additional terms or conditions.
#       the terms of any separate license agreement you may have executed
#    6. Trademarks. This License does not grant permission to use the trade
#       risks associated with Your exercise of permissions under this License.
#       result of this License or out of the use or inability to use the
#       License. However, in accepting such obligations, You may act only
#    APPENDIX: How to apply the Apache License to your work.
#       To apply the Apache License to your work, attach the following
#       same "printed page" as the copyright notice for easier
#    Copyright [yyyy] [name of copyright owner]
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#        http://www.apache.org/licenses/LICENSE-2.0
#    distributed under the License is distributed on an "AS IS" BASIS,
#    See the License for the specific language governing permissions and
#    limitations under the License.

import hashlib
import torch
from torch.utils.cpp_extension import load_inline
SK2UNPOOL32_EXPONENT_WINDOW = 8
SK2UNPOOL32_EXPONENT_VALUES = 128
SK2UNPOOL32_MAX_ESCAPE_DENOMINATOR = 200
SK2UNPOOL32_BASE4_REPLICATE = 16843009
SK2UNPOOL32_CUDA = '''\
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>
namespace nov1_sk2unpool32 {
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
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}


__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.shared.b64 st, [%0];\\n}\\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\\n}\\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\\n"
                 " selp.u32 %0, 1, 0, p;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K) {
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);
  const int gs0 = (crank * tst) / CL;
  const int nst = ((crank + 1) * tst) / CL - gs0;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, XBYr + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    __syncwarp();
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        mbar_wait_sleep(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {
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
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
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
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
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
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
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
  }

  if constexpr (CL == 1 && COMP && !HL && MT == 2 && WSK == 2 && NWR == 2 && (NT == 2 || NT == 4)) {
    float4* xb = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(ptab_s + pmax) + 128);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = wk ? acc[0][0][nt][e] : acc[0][1][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += wk ? acc[c][0][nt][e] : acc[c][1][nt][e];
      }
      xb[((wr * WSK + (1 - wk)) * NT + nt) * 32 + lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    if (wr == 0) named_bar(2, 64); else named_bar(3, 64);
    mbar_wait(cbar, 0);
    const int* map = reinterpret_cast<const int*>(ptab_s + ptab_s[0].y);
    const int col0 = map[wr * 8 * NT + t4 * 2 * NT];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok = wk * 16 + g + 8 * h;
      uint32_t pk[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const float4 pv = xb[((wr * WSK + wk) * NT + nt) * 32 + lane];
        float2 cs = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NESC; ++c) {
          const float2 q = *reinterpret_cast<const float2*>(corr + c * CSZ + tok * CP + (wr * NT + nt) * 8 + 2 * t4);
          cs.x += q.x;
          cs.y += q.y;
        }
        float r[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float sum = e ? cs.y : cs.x;
          float own = wk ? acc[0][1][nt][2 * h + e] : acc[0][0][nt][2 * h + e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) own += wk ? acc[c][1][nt][2 * h + e] : acc[c][0][nt][2 * h + e];
          const float other = h ? (e ? pv.w : pv.z) : (e ? pv.y : pv.x);
          r[e] = (sum + (wk ? other : own)) + (wk ? own : other);
        }
        __nv_bfloat162 b2 = __floats2bfloat162_rn(r[0], r[1]);
        pk[nt] = *reinterpret_cast<uint32_t*>(&b2);
      }
      if (tok < M) {
        OutT* o = out + (size_t)tok * N + col0;
        if constexpr (NT == 2)
          *reinterpret_cast<uint2*>(o) = make_uint2(pk[0], pk[1]);
        else
          *reinterpret_cast<uint4*>(o) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
    }
    return;
  }
  if constexpr (COMP) mbar_wait(cbar, 0);
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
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
    return;
  }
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
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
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
    if (COMP && ptab_s[0].y != 0)
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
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
}


static int make_xmap(CUtensorMap* mp, const void* ptr, int m, int rows, int units) {
  using Encode = decltype(&cuTensorMapEncodeTiled);
  static Encode fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
    if (e != cudaSuccess || !fn) return -90;
  }
  uint64_t dims[] = {64, (uint64_t)m, 64}, strides[] = {8192, 128};
  uint32_t box[] = {64, (uint32_t)rows, (uint32_t)units}, es[] = {1, 1, 1};
  return int(fn(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, strides, box, es,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int TOKR, int UPW, bool PK>
std::vector<int64_t> launch_t(uint64_t wp, uint64_t xp, uint64_t op, uint64_t ep, int pmax,
                              uint32_t base4, int m, uint64_t stream, bool query) {
  constexpr int MT = TOKR / 16, NT = 4, NWR = 2, WSK = 2, NSTAGE = 3, NW = 4, NESC = 3;
  constexpr int WBY = NW * UPW * NT * 768, XBY = WSK * UPW * TOKR * 128;
  constexpr int SST = (XBY + WBY + 1023) & ~1023, TOKS = 16 * MT, CP = 72;
  const size_t smem = 1024 + NSTAGE * SST + 16 * NSTAGE + 32 + NESC * ((TOKS * CP + 3) & ~3) * 4 + pmax * 8 + 128
                      + (size_t)NWR * WSK * NT * 32 * 16;
  auto kern = sk2_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,true,false,1,1,__nv_bfloat16,PK>;
  cudaFuncAttributes fa = {};
  int ast = int(cudaFuncGetAttributes(&fa, kern));
  int setup = int(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (query) {
    int blocks = 0;
    int ost = int(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, 256, smem));
    return {ast, setup, ost, fa.numRegs, (int64_t)fa.localSizeBytes, (int64_t)smem, blocks, 256, 128};
  }
  if (ast || setup) return {ast ? ast : setup};
  CUtensorMap map;
  int rc = make_xmap(&map, (void*)xp, m, PK ? m : TOKR, WSK * UPW);
  if (rc) return {rc};
  kern<<<128,256,smem,(cudaStream_t)stream>>>(map,(const uint8_t*)wp,(const __nv_bfloat16*)xp,
       (__nv_bfloat16*)op,(const int2*)ep,pmax,base4,m,8192,4096);
  return {int(cudaGetLastError())};
}
}
std::vector<int64_t> sk2unpool32_launch(int id,uint64_t wp,uint64_t xp,uint64_t op,uint64_t ep,int pmax,
                                uint32_t base4,int m,uint64_t stream,bool query) {
  if(id == 1) {
    if (m < 17 || m > 32) return {-95};
    return m < 32 ? nov1_sk2unpool32::launch_t<32,2,true>(wp,xp,op,ep,pmax,base4,m,stream,query)
                  : nov1_sk2unpool32::launch_t<32,2,false>(wp,xp,op,ep,pmax,base4,m,stream,query);
  }
  return {-99};
}
'''

def sk2unpool32_exponent_window(e71):
    hist = torch.bincount(e71.flatten(), minlength=SK2UNPOOL32_EXPONENT_VALUES)
    win = torch.stack([hist[b:b + SK2UNPOOL32_EXPONENT_WINDOW].sum() for b in range(SK2UNPOOL32_EXPONENT_VALUES - SK2UNPOOL32_EXPONENT_WINDOW + 1)])
    base = int(win.argmax())
    return (base, (e71 - base).clamp(0, SK2UNPOOL32_EXPONENT_WINDOW - 1))

def sk2unpool32_escapes(e71, base):
    return (e71 < base) | (e71 > base + SK2UNPOOL32_EXPONENT_WINDOW - 1)

def sk2unpool32_sk2_tileunits(w):
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def sk2unpool32_sk2_compress(w):
    n, k = w.shape
    tu = sk2unpool32_sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
    hi = bits >> 8
    low = bits & 255
    e71 = hi & 127
    sign = hi >> 7
    base, o = sk2unpool32_exponent_window(e71)
    code = sign << 3 | o
    esc = sk2unpool32_escapes(e71, base)
    if int(esc.sum()) > n * k // SK2UNPOOL32_MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = (n // 8, k // 64)
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | c8[..., 4:8] << 4
    w1 = c8[..., 8:12] | c8[..., 12:16] << 4
    codes = torch.cat([w0, w1], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    dec_bits = ((sign << 7 | base + o) << 8 | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool((wdec + delta == wtrue).all()):
        return None
    lane, v = (idx[:, 2], idx[:, 3])
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * (v >> 1 & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 65535).contiguous()
    return {'packed': packed, 'base4': base * SK2UNPOOL32_BASE4_REPLICATE, 'rows': rows, 'cols': cols, 'wbits': wbits}

def sk2unpool32_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + w // WSK * NT + nt
    unit = s * ups + w % WSK * UPW + uu
    return tub[tile, unit].contiguous()

def sk2unpool32_sk2_table(comp, n_cfg, R):
    dev = comp['rows'].device
    rows, cols, delta = (comp['rows'], comp['cols'], comp['wbits'])
    keep = rows < n_cfg
    rows, cols, delta = (rows[keep], cols[keep], delta[keep])
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, delta = (cta[order], rows[order], cols[order], delta[order])
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (rows % R << 16 | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return (tab.contiguous(), pmax)
SK2UNPOOL32_CPP = '#include <vector>\n#include <stdint.h>\n#include <pybind11/stl.h>\nstd::vector<int64_t> sk2unpool32_launch(int,uint64_t,uint64_t,uint64_t,uint64_t,int,uint32_t,int,uint64_t,bool);\n'

def sk2unpool32_build():
    return load_inline('nov1_sk2unpool32_' + hashlib.sha256((SK2UNPOOL32_CPP + SK2UNPOOL32_CUDA).encode()).hexdigest()[:12], SK2UNPOOL32_CPP, cuda_sources=SK2UNPOOL32_CUDA, functions=['sk2unpool32_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, extra_cuda_cflags=['-O3', '-std=c++20', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'])

def sk2_weight_warp_balance_perm_g(w, R, KST, NESC, G):
    import numpy as np
    n, k = w.shape
    nb, tb = n // R, R // G
    bits = w.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    e71 = ((bits >> 8) & 127).astype(np.uint8)
    hist = np.bincount(e71.ravel(), minlength=128)
    base = int(np.argmax(np.convolve(hist, np.ones(8, dtype=np.int64), 'valid')))
    esc = (e71 < base) | (e71 >= base + 8)
    stages = esc.reshape(n // G, G, k // KST, KST).sum((1, 3))
    totals = stages.sum(1)
    if int(totals.sum()) > w.numel() // 200:
        return None
    if int(totals.reshape(nb, tb).sum(1).max()) > 63:
        return None
    perwarp = np.stack([stages[:, j::NESC].sum(1) for j in range(NESC)], 1)
    ordered = np.lexsort((-totals, -perwarp.max(1)))
    stage_loads = np.zeros((nb, k // KST), dtype=np.int64)
    warp_loads = np.zeros((nb, NESC), dtype=np.int64)
    used = np.zeros(nb, dtype=np.int64)
    groups = np.empty((nb, tb), dtype=np.int64)
    for group in ordered:
        next_stage = stage_loads + stages[group]
        next_warp = warp_loads + perwarp[group]
        score = (16 * next_warp.max(1) ** 2 + 4 * (next_warp * next_warp).sum(1)
                 + (next_stage * next_stage).sum(1))
        score[used == tb] = np.iinfo(np.int64).max
        cta = int(np.argmin(score))
        groups[cta, used[cta]] = group
        used[cta] += 1
        stage_loads[cta] = next_stage[cta]
        warp_loads[cta] = next_warp[cta]
    assert np.array_equal(np.sort(groups.ravel()), np.arange(n // G))
    rows = (groups.reshape(-1, 1) * G + np.arange(G)).reshape(-1)
    return torch.from_numpy(rows).to(device=w.device)


def sk2unpool32_pack(w):
    if w.dtype != torch.bfloat16 or tuple(w.shape) != (8192, 4096):
        return None
    perm = sk2_weight_warp_balance_perm_g(w, 64, 256, 3, 16)
    if perm is None:
        return None
    assert torch.equal(torch.sort(perm).values, torch.arange(8192, device=w.device))
    rows = perm[sk2ep_lane_runs(8192, 64, 4, w.device)]
    work = w[rows].contiguous()
    comp = sk2unpool32_sk2_compress(work)
    if comp is None:
        return None
    p = comp['packed']
    lo = p[..., :512].reshape(1024, 64, 32, 16).to(torch.int32)
    cw = p[..., 512:].reshape(1024, 64, 32, 8).to(torch.int32)
    codes = torch.cat((cw[..., :4] & 15, cw[..., :4] >> 4, cw[..., 4:] & 15, cw[..., 4:] >> 4), -1)
    base = comp['base4'] & 255
    decoded = (((codes >> 3 << 7) | (base + (codes & 7))) << 8) | lo
    restored = decoded.view(1024, 64, 8, 4, 4, 2, 2).permute(0, 2, 1, 4, 5, 3, 6).reshape(8192, 4096)
    restored[comp['rows'], comp['cols']] = comp['wbits']
    actual = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    assert torch.equal(restored[torch.argsort(rows)], actual), 'independent complete packed-weight reconstruction'
    table, escape_pmax = sk2unpool32_sk2_table(comp, 8192, 64)
    if escape_pmax > 64:
        return None
    table, pmax = sk2qkv32_sk2_table_add_perm(table, escape_pmax, perm, 64)
    assert torch.equal(table[:, escape_pmax:escape_pmax + 32].flatten(), perm.to(torch.int32))
    stream = sk2unpool32_sk2_stream(p, 8192, 64, 4, 2, 2, 2)
    return dict(stream=stream, table=table, pmax=pmax, base4=comp['base4'], escapes=comp['rows'].numel(),
                escape_pmax=escape_pmax, perm=perm)

def sk2unpool32_prepare(weights):
    ext = sk2unpool32_build()
    plan = sk2unpool32_pack(weights['unpooler'])
    info = []
    if plan is not None:
        info = [list(ext.sk2unpool32_launch(1, 0, 0, 0, 0, plan['pmax'], plan['base4'], m, 0, True)) for m in (17, 32)]
        if any(len(r) != 9 or any(r[:3]) or r[4] or r[6] < 1 for r in info):
            plan = None
    return {'ext': ext, 'plan': plan, 'resources': info}

def sk2unpool32_run(x, state):
    plan = state['plan']
    if plan is None or x.ndim != 2:
        return None
    if (x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16
        or x.shape[1] != 4096 or x.device != plan['stream'].device or not 17 <= x.shape[0] <= 32):
        return None
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = state['ext'].sk2unpool32_launch(1, plan['stream'].data_ptr(), x.data_ptr(), out.data_ptr(),
                                      plan['table'].data_ptr(), plan['pmax'], plan['base4'], x.shape[0],
                                      torch.cuda.current_stream().cuda_stream, False)[0]
    if rc:
        raise RuntimeError(f'sk2unpool32 launch failed: {rc}')
    return out


# okc: problem=muse_bf16_proj
# Public Apache-2.0 source: vjeux/okc-2026
#                                  Apache License
#                         http://www.apache.org/licenses/
#       "License" shall mean the terms and conditions for use, reproduction,
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#       exercising permissions granted by this License.
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       of this License, Derivative Works shall not include works that remain
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       the copyright owner. For the purposes of this definition, "submitted"
#       designated in writing by the copyright owner as "Not a Contribution."
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       (except as stated in this section) patent license to make, have made,
#       where such license applies only to those patent claims licensable
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#           Derivative Works a copy of this License; and
#           that You distribute, all copyright, patent, trademark, and
#           do not modify the License. You may add Your own attribution
#           as modifying the License.
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       the conditions stated in this License.
#       this License, without any additional terms or conditions.
#       the terms of any separate license agreement you may have executed
#    6. Trademarks. This License does not grant permission to use the trade
#       risks associated with Your exercise of permissions under this License.
#       result of this License or out of the use or inability to use the
#       License. However, in accepting such obligations, You may act only
#    APPENDIX: How to apply the Apache License to your work.
#       To apply the Apache License to your work, attach the following
#       same "printed page" as the copyright notice for easier
#    Copyright [yyyy] [name of copyright owner]
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#        http://www.apache.org/licenses/LICENSE-2.0
#    distributed under the License is distributed on an "AS IS" BASIS,
#    See the License for the specific language governing permissions and
#    limitations under the License.

import hashlib
import torch
from torch.utils.cpp_extension import load_inline
SK2QKV32_EXPONENT_WINDOW = 8
SK2QKV32_EXPONENT_VALUES = 128
SK2QKV32_MAX_ESCAPE_DENOMINATOR = 200
SK2QKV32_BASE4_REPLICATE = 16843009
SK2QKV32_CUDA = '''\
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>
namespace nov1_sk2qkv32 {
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
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}


__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.shared.b64 st, [%0];\\n}\\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\\n}\\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\\n"
                 " selp.u32 %0, 1, 0, p;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K) {
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);
  const int gs0 = (crank * tst) / CL;
  const int nst = ((crank + 1) * tst) / CL - gs0;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, XBYr + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    __syncwarp();
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        mbar_wait_sleep(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {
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
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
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
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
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
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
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
  }

  if constexpr (COMP) mbar_wait(cbar, 0);
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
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
    return;
  }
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
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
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
    if (COMP && ptab_s[0].y != 0)
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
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
}


static int make_xmap(CUtensorMap* mp, const void* ptr, int m, int rows, int units) {
  using Encode = decltype(&cuTensorMapEncodeTiled);
  static Encode fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
    if (e != cudaSuccess || !fn) return -90;
  }
  uint64_t dims[] = {64, (uint64_t)m, 128}, strides[] = {16384, 128};
  uint32_t box[] = {64, (uint32_t)rows, (uint32_t)units}, es[] = {1, 1, 1};
  return int(fn(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, strides, box, es,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int TOKR, int UPW, bool PK>
std::vector<int64_t> launch_t(uint64_t wp, uint64_t xp, uint64_t op, uint64_t ep, int pmax,
                              uint32_t base4, int m, uint64_t stream, bool query) {
  constexpr int MT = TOKR / 16, NT = 3, NWR = 1, WSK = 4, NSTAGE = 4, NW = 4, NESC = 4;
  constexpr int WBY = NW * UPW * NT * 768, XBY = WSK * UPW * TOKR * 128;
  constexpr int SST = (XBY + WBY + 1023) & ~1023, TOKS = 16 * MT, CP = 25;
  const size_t smem = 1024 + NSTAGE * SST + 16 * NSTAGE + 32 + NESC * ((TOKS * CP + 3) & ~3) * 4 + pmax * 8 + 128;
  auto kern = sk2_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,true,false,1,1,__nv_bfloat16,PK>;
  cudaFuncAttributes fa = {};
  int ast = int(cudaFuncGetAttributes(&fa, kern));
  int setup = int(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (query) {
    int blocks = 0;
    int ost = int(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, 288, smem));
    return {ast, setup, ost, fa.numRegs, (int64_t)fa.localSizeBytes, (int64_t)smem, blocks, 288, 96};
  }
  if (ast || setup) return {ast ? ast : setup};
  CUtensorMap map;
  int rc = make_xmap(&map, (void*)xp, m, PK ? m : TOKR, WSK * UPW);
  if (rc) return {rc};
  kern<<<96,288,smem,(cudaStream_t)stream>>>(map,(const uint8_t*)wp,(const __nv_bfloat16*)xp,
       (__nv_bfloat16*)op,(const int2*)ep,pmax,base4,m,2304,8192);
  return {int(cudaGetLastError())};
}
}
std::vector<int64_t> sk2qkv32_launch(int id,uint64_t wp,uint64_t xp,uint64_t op,uint64_t ep,int pmax,
                                uint32_t base4,int m,uint64_t stream,bool query) {
  if(id == 1) {
    if (m < 17 || m > 32) return {-95};
    return m < 32 ? nov1_sk2qkv32::launch_t<32,2,true>(wp,xp,op,ep,pmax,base4,m,stream,query)
                  : nov1_sk2qkv32::launch_t<32,2,false>(wp,xp,op,ep,pmax,base4,m,stream,query);
  }
  return {-99};
}
'''

def sk2qkv32_exponent_window(e71):
    hist = torch.bincount(e71.flatten(), minlength=SK2QKV32_EXPONENT_VALUES)
    win = torch.stack([hist[b:b + SK2QKV32_EXPONENT_WINDOW].sum() for b in range(SK2QKV32_EXPONENT_VALUES - SK2QKV32_EXPONENT_WINDOW + 1)])
    base = int(win.argmax())
    return (base, (e71 - base).clamp(0, SK2QKV32_EXPONENT_WINDOW - 1))

def sk2qkv32_escapes(e71, base):
    return (e71 < base) | (e71 > base + SK2QKV32_EXPONENT_WINDOW - 1)

def sk2qkv32_sk2_tileunits(w):
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def sk2qkv32_sk2_compress(w):
    n, k = w.shape
    tu = sk2qkv32_sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
    hi = bits >> 8
    low = bits & 255
    e71 = hi & 127
    sign = hi >> 7
    base, o = sk2qkv32_exponent_window(e71)
    code = sign << 3 | o
    esc = sk2qkv32_escapes(e71, base)
    if int(esc.sum()) > n * k // SK2QKV32_MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = (n // 8, k // 64)
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | c8[..., 4:8] << 4
    w1 = c8[..., 8:12] | c8[..., 12:16] << 4
    codes = torch.cat([w0, w1], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    dec_bits = ((sign << 7 | base + o) << 8 | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool((wdec + delta == wtrue).all()):
        return None
    lane, v = (idx[:, 2], idx[:, 3])
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * (v >> 1 & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 65535).contiguous()
    return {'packed': packed, 'base4': base * SK2QKV32_BASE4_REPLICATE, 'rows': rows, 'cols': cols, 'wbits': wbits}

def sk2qkv32_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + w // WSK * NT + nt
    unit = s * ups + w % WSK * UPW + uu
    return tub[tile, unit].contiguous()

def sk2qkv32_sk2_table(comp, n_cfg, R):
    dev = comp['rows'].device
    rows, cols, delta = (comp['rows'], comp['cols'], comp['wbits'])
    keep = rows < n_cfg
    rows, cols, delta = (rows[keep], cols[keep], delta[keep])
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, delta = (cta[order], rows[order], cols[order], delta[order])
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (rows % R << 16 | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return (tab.contiguous(), pmax)
SK2QKV32_CPP = '#include <vector>\n#include <stdint.h>\n#include <pybind11/stl.h>\nstd::vector<int64_t> sk2qkv32_launch(int,uint64_t,uint64_t,uint64_t,uint64_t,int,uint32_t,int,uint64_t,bool);\n'

def sk2qkv32_build():
    return load_inline('nov1_sk2qkv32_' + hashlib.sha256((SK2QKV32_CPP + SK2QKV32_CUDA).encode()).hexdigest()[:12], SK2QKV32_CPP, cuda_sources=SK2QKV32_CUDA, functions=['sk2qkv32_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, extra_cuda_cflags=['-O3', '-std=c++20', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'])

def sk2qkv32_sk2_balance_perm(w, n_rows, R):
    wl = w[:n_rows]
    bits = wl.contiguous().view(torch.int16).to(torch.int32) & 65535
    e71 = bits >> 8 & 127
    base, _ = sk2qkv32_exponent_window(e71)
    cnt = sk2qkv32_escapes(e71, base).sum(1)
    G4 = 4
    tcnt = cnt.view(n_rows // G4, G4).sum(1)
    order = torch.argsort(tcnt, descending=True, stable=True)
    TB = R // G4
    nb = n_rows // R
    i = torch.arange(n_rows // G4, device=w.device)
    rnd, pos = (i // nb, i % nb)
    blk = torch.where(rnd % 2 == 0, pos, nb - 1 - pos)
    tperm = torch.empty(n_rows // G4, dtype=torch.long, device=w.device)
    tperm[blk * TB + rnd] = order
    return (tperm.view(-1, 1) * G4 + torch.arange(G4, device=w.device).view(1, G4)).reshape(-1)

def sk2qkv32_sk2_table_add_perm(tab, pmax, perm, R):
    ncta = tab.shape[0]
    pm2 = pmax + R // 2
    pm2 += pm2 % 2
    out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
    out[:, :pmax] = tab
    out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
    out[:, 0, 1] = pmax
    return (out.contiguous(), pm2)

def sk2qkv32_pack(w):
    if w.dtype != torch.bfloat16 or tuple(w.shape) != (2304, 8192):
        return None
    perm = sk2_weight_warp_balance_perm(w, 24, 512, 4, True)
    if perm is None:
        return None
    assert torch.equal(torch.sort(perm).values, torch.arange(2304, device=w.device))
    work = w[perm].contiguous()
    comp = sk2qkv32_sk2_compress(work)
    if comp is None:
        return None
    p = comp['packed']
    lo = p[..., :512].reshape(288, 128, 32, 16).to(torch.int32)
    cw = p[..., 512:].reshape(288, 128, 32, 8).to(torch.int32)
    codes = torch.cat((cw[..., :4] & 15, cw[..., :4] >> 4, cw[..., 4:] & 15, cw[..., 4:] >> 4), -1)
    base = comp['base4'] & 255
    decoded = ((((codes >> 3) << 7) | (base + (codes & 7))) << 8) | lo
    restored = decoded.view(288, 128, 8, 4, 4, 2, 2).permute(0, 2, 1, 4, 5, 3, 6).reshape(2304, 8192)
    restored[comp['rows'], comp['cols']] = comp['wbits']
    actual = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    assert torch.equal(restored[torch.argsort(perm)], actual), 'independent complete packed-weight reconstruction'
    table, escape_pmax = sk2qkv32_sk2_table(comp, 2304, 24)
    if escape_pmax > 64:
        return None
    table, pmax = sk2qkv32_sk2_table_add_perm(table, escape_pmax, perm, 24)
    assert torch.equal(table[:, escape_pmax:escape_pmax+12].flatten(), perm.to(torch.int32))
    stream = sk2qkv32_sk2_stream(p, 2304, 24, 3, 1, 4, 2)
    return dict(stream=stream, table=table, pmax=pmax, base4=comp['base4'],
                escapes=comp['rows'].numel(), escape_pmax=escape_pmax, perm=perm)


def sk2qkv32_resources(ext, plan, m):
    return list(ext.sk2qkv32_launch(1, 0, 0, 0, 0, plan['pmax'], plan['base4'], m, 0, True))


def sk2qkv32_prepare(weights):
    ext = sk2qkv32_build()
    plan = sk2qkv32_pack(weights['qkv_gate'])
    info = []
    if plan is not None:
        info = [sk2qkv32_resources(ext, plan, m) for m in (17, 32)]
        if any(len(r) != 9 or any(r[:3]) or r[4] or r[6] != 1 for r in info):
            plan = None
    return {'ext': ext, 'plan': plan, 'resources': info}


def sk2qkv32_run(x, layer, n, state):
    plan = state['plan']
    if plan is None or layer != 'qkv_gate' or n != 2304 or x.ndim != 2:
        return None
    if (x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16
        or x.shape[1] != 8192 or x.device != plan['stream'].device or not 17 <= x.shape[0] <= 32):
        return None
    out = torch.empty((x.shape[0], 2304), device=x.device, dtype=torch.bfloat16)
    rc = state['ext'].sk2qkv32_launch(1, plan['stream'].data_ptr(), x.data_ptr(), out.data_ptr(),
                                   plan['table'].data_ptr(), plan['pmax'], plan['base4'], x.shape[0],
                                   torch.cuda.current_stream().cuda_stream, False)[0]
    if rc:
        raise RuntimeError(f'sk2qkv32 launch failed: {rc}')
    return out




def sk2_weight_warp_balance_perm(w, R, KST, NESC, old_snake):
    import numpy as np
    n, k = w.shape
    nb, tb = n // R, R // 4
    bits = w.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    e71 = ((bits >> 8) & 127).astype(np.uint8)
    hist = np.bincount(e71.ravel(), minlength=128)
    base = int(np.argmax(np.convolve(hist, np.ones(8, dtype=np.int64), 'valid')))
    esc = (e71 < base) | (e71 >= base + 8)
    stages = esc.reshape(n // 4, 4, k // KST, KST).sum((1, 3))
    totals = stages.sum(1)
    if int(totals.sum()) > w.numel() // 200:
        return None
    if old_snake:
        order = np.argsort(-totals, kind='stable')
        i = np.arange(n // 4)
        rnd, pos = i // nb, i % nb
        block = np.where(rnd % 2 == 0, pos, nb - 1 - pos)
        old_groups = np.empty(n // 4, dtype=np.int64)
        old_groups[block * tb + rnd] = order
        old_cta_counts = totals[old_groups].reshape(nb, tb).sum(1)
    else:
        old_cta_counts = totals.reshape(nb, tb).sum(1)
    if int(old_cta_counts.max()) > 63:
        return None
    perwarp = np.stack([stages[:, j::NESC].sum(1) for j in range(NESC)], 1)
    ordered = np.lexsort((-totals, -perwarp.max(1)))
    stage_loads = np.zeros((nb, k // KST), dtype=np.int64)
    warp_loads = np.zeros((nb, NESC), dtype=np.int64)
    used = np.zeros(nb, dtype=np.int64)
    groups = np.empty((nb, tb), dtype=np.int64)
    for group in ordered:
        next_stage = stage_loads + stages[group]
        next_warp = warp_loads + perwarp[group]
        score = (16 * next_warp.max(1) ** 2 + 4 * (next_warp * next_warp).sum(1)
                 + (next_stage * next_stage).sum(1))
        score[used == tb] = np.iinfo(np.int64).max
        cta = int(np.argmin(score))
        groups[cta, used[cta]] = group
        used[cta] += 1
        stage_loads[cta] = next_stage[cta]
        warp_loads[cta] = next_warp[cta]
    assert np.array_equal(np.sort(groups.ravel()), np.arange(n // 4))
    rows = (groups.reshape(-1, 1) * 4 + np.arange(4)).reshape(-1)
    return torch.from_numpy(rows).to(device=w.device)


# okc: problem=muse_bf16_proj
# Base cgemv portions Copyright vjeux, Apache-2.0.
#                                  Apache License
#                         http://www.apache.org/licenses/
#       "License" shall mean the terms and conditions for use, reproduction,
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#       exercising permissions granted by this License.
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       of this License, Derivative Works shall not include works that remain
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       the copyright owner. For the purposes of this definition, "submitted"
#       designated in writing by the copyright owner as "Not a Contribution."
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       (except as stated in this section) patent license to make, have made,
#       where such license applies only to those patent claims licensable
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#           Derivative Works a copy of this License; and
#           that You distribute, all copyright, patent, trademark, and
#           do not modify the License. You may add Your own attribution
#           as modifying the License.
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       the conditions stated in this License.
#       this License, without any additional terms or conditions.
#       the terms of any separate license agreement you may have executed
#    6. Trademarks. This License does not grant permission to use the trade
#       risks associated with Your exercise of permissions under this License.
#       result of this License or out of the use or inability to use the
#       License. However, in accepting such obligations, You may act only
#    APPENDIX: How to apply the Apache License to your work.
#       To apply the Apache License to your work, attach the following
#       same "printed page" as the copyright notice for easier
#    Copyright [yyyy] [name of copyright owner]
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#        http://www.apache.org/licenses/LICENSE-2.0
#    distributed under the License is distributed on an "AS IS" BASIS,
#    See the License for the specific language governing permissions and
#    limitations under the License.



SMALL_BUNDLE_IVCG_CUDA = '''\
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <c10/cuda/CUDAGuard.h>
#include <vector>
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K, int NACC>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS][NACC];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) for(int a=0;a<NACC;++a) acc[r][a] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v[NACC]; for(int a=0;a<NACC;++a) v[a]=acc[r][a];
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v[0%NACC] = fmaf(__uint_as_float(p01 << 16), xg[0], v[0%NACC]); v[1%NACC] = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v[1%NACC]);
        v[2%NACC] = fmaf(__uint_as_float(p23 << 16), xg[2], v[2%NACC]); v[3%NACC] = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v[3%NACC]);
        v[4%NACC] = fmaf(__uint_as_float(p45 << 16), xg[4], v[4%NACC]); v[5%NACC] = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v[5%NACC]);
        v[6%NACC] = fmaf(__uint_as_float(p67 << 16), xg[6], v[6%NACC]); v[7%NACC] = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v[7%NACC]);
      }
      for(int a=0;a<NACC;++a) acc[r][a]=v[a];
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v=0.f; for(int a=0;a<NACC;++a) v+=acc[r][a];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

void invoke(at::Tensor L,at::Tensor C,at::Tensor x,at::Tensor tab,at::Tensor out,int64_t pmax,int64_t b4,int64_t cfg){
 const c10::cuda::CUDAGuard guard(x.device());
 auto st=at::cuda::getCurrentCUDAStream();int N=out.size(1);
 auto lp=L.data_ptr<uint8_t>();auto cp=C.data_ptr<uint8_t>();auto xp=(const __nv_bfloat16*)x.data_ptr();auto tp=(const int2*)tab.data_ptr<int>();auto op=(__nv_bfloat16*)out.data_ptr();
 cgemv_kernel<2,128,4096,4><<<N/2,160,0,st>>>(lp,cp,xp,tp,pmax,op,b4);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> resources(at::Tensor x) {
 const c10::cuda::CUDAGuard guard(x.device());
 auto fn=cgemv_kernel<2,128,4096,4>;cudaFuncAttributes a{};int blocks=0;
 C10_CUDA_CHECK(cudaFuncGetAttributes(&a,fn));
 C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,160,0));
 return {a.numRegs,(int64_t)a.localSizeBytes,(int64_t)a.sharedSizeBytes,blocks};
}
'''


SMALL_BUNDLE_IVCG_CPP = '#include <torch/extension.h>\n#include <vector>\nvoid invoke(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t);\nstd::vector<int64_t> resources(torch::Tensor);'


_SMALL_BUNDLE_IVCG_EXT = None


def small_bundle_ivcg_build():
    global _SMALL_BUNDLE_IVCG_EXT
    if _SMALL_BUNDLE_IVCG_EXT is None:
        _SMALL_BUNDLE_IVCG_EXT = load_inline('nov1_n16_ivcg_' + hashlib.sha256(SMALL_BUNDLE_IVCG_CUDA.encode()).hexdigest()[:16], cpp_sources=SMALL_BUNDLE_IVCG_CPP, cuda_sources=SMALL_BUNDLE_IVCG_CUDA, functions=['invoke', 'resources'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90,code=sm_90', '--ptxas-options=-v'])
    return _SMALL_BUNDLE_IVCG_EXT


def small_bundle_ivcg_unpack(p):
    low = p['L'].int()
    c = p['C'].int().view(1024, 512, 4)
    codes = torch.stack((c & 15, c >> 4), dim=2).reshape(1024, 4096)
    bits = low | (codes & 7) + p['base'] << 8 | (codes & 8) << 12
    records = p['tab'][:, 1:]
    idx = torch.arange(records.shape[1], device=low.device)[None, :]
    group, slot = (idx < p['tab'][:, 0, 0, None]).nonzero(as_tuple=True)
    en = records[group, slot]
    bits[group * 2 + (en[:, 0] >> 16), en[:, 0] & 65535] = en[:, 1]
    return bits


def small_bundle_ivcg_pack(w):
    p = {'weight': w.contiguous(), 'enabled': False}
    if w.shape != (1024, 4096) or w.dtype != torch.bfloat16 or (not w.is_cuda):
        return p
    b = w.view(torch.int16).int() & 65535
    high = b >> 8
    exponent = high & 127
    histogram = torch.bincount(exponent.flatten(), minlength=128)
    windows = torch.stack([histogram[i:i + 8].sum() for i in range(121)])
    base = int(windows.argmax())
    offset = (exponent - base).clamp(0, 7)
    escape = (exponent < base) | (exponent > base + 7)
    if not bool(torch.isfinite(w).all()) or int(escape.sum()) > w.numel() // 200:
        return p
    low = (b & 255).to(torch.uint8).contiguous()
    codes = (high >> 7 << 3 | offset).view(1024, 512, 8)
    nib = (codes[:, :, :4] | codes[:, :, 4:] << 4).to(torch.uint8).reshape(1024, 2048).contiguous()
    rows, cols = escape.nonzero(as_tuple=True)
    decoded = ((high[rows, cols] & 128 | base + offset[rows, cols]) << 8 | b[rows, cols] & 255).to(torch.int16).view(torch.bfloat16).float()
    truth = w[rows, cols].float()
    delta = truth - decoded
    if not bool((decoded + delta == truth).all()):
        return p
    group = rows // 2
    counts = torch.bincount(group, minlength=512)
    capacity = int(counts.max()) + 1
    start = counts.cumsum(0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[group] + 1
    tab = torch.zeros((512, capacity, 2), device=w.device, dtype=torch.int32)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[group, pos, 0] = (rows % 2 << 16 | cols).to(torch.int32)
    tab[group, pos, 1] = b[rows, cols]
    p.update(L=low, C=nib, tab=tab, pmax=capacity, base=base, base4=base * 16843009)
    if not torch.equal(small_bundle_ivcg_unpack(p), b):
        return {'weight': p['weight'], 'enabled': False}
    p['enabled'] = True
    return p


def small_bundle_ivcg_run(ext, p, x, out=None):
    supported = p['enabled'] and tuple(x.shape) == (1, 4096) and (x.dtype == torch.bfloat16) and x.is_cuda and (x.device == p['weight'].device) and x.is_contiguous() and (x.data_ptr() % 16 == 0)
    if not supported:
        return torch.nn.functional.linear(x, p['weight'])
    if out is None:
        out = torch.empty((1, 1024), device=x.device, dtype=torch.bfloat16)
    ext.invoke(p['L'], p['C'], x, p['tab'], out, p['pmax'], p['base4'], 0)
    return out



def small_bundle_ivcg_prepare(weights):
    ext = small_bundle_ivcg_build()
    plan = small_bundle_ivcg_pack(weights['unpooler'][:1024].contiguous())
    resources = []
    if plan['enabled']:
        resources = list(ext.resources(plan['weight']))
        if (len(resources) != 4 or resources[1] != 0
                or resources[2] != 40 or resources[3] < 4):
            plan = dict(plan, enabled=False)
    return {'ext': ext, 'plan': plan, 'resources': resources}


_small_bundle_previous_prepare = prepare
_small_bundle_previous_kernel_fn = kernel_fn


def prepare(weights):
    with ThreadPoolExecutor(1) as pool:
        ivcg_future = pool.submit(small_bundle_ivcg_prepare, weights)
        state = _small_bundle_previous_prepare(weights)
        state['small_bundle_ivcg'] = ivcg_future.result()
    return state


def kernel_fn(data, state):
    cfg, x = data['config'], data['x']
    if (cfg['layer'] == 'unpooler' and cfg['m'] == 1
            and cfg['n'] == 1024 and cfg['k'] == 4096
            and tuple(x.shape) == (1, 4096)):
        route = state['small_bundle_ivcg']
        return small_bundle_ivcg_run(route['ext'], route['plan'], x)
    return _small_bundle_previous_kernel_fn(data, state)


# (https://github.com/chenwainuo/okc, commit 3d418e1, Apache-2.0; muse_bf16_proj/submission.py "RS128", audits/
_OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))
_SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))


def _pack_nat(w):
    N, K = w.shape
    W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
    return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()


def _unc12(data, tab, esc, dv):
    T, KC = data.shape[:2]
    dev = data.device
    w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
    L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
    C = w[:, :, 2].permute(0, 1, 3, 2)
    off = (C[..., None] >> torch.tensor(_OS[dv], device=dev)) & 7
    sgn = (C[..., None] >> torch.tensor(_SS[dv], device=dev)) & 1
    tb = torch.tensor([(tab >> (8 * i)) & 255 for i in range(8)], device=dev)
    hi = ((tab & 255) + off if dv else tb[off]) | (sgn << 7)
    lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
    val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
    if len(esc):
        t, c, j, l, vv, x = esc.t()
        val[t, c, j, l, vv] ^= x << 8
    return val.int()


def _c12(fr, dv=1):
    T, KC = fr.shape[:2]
    dev = fr.device
    b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
    h7, sg = (b >> 8) & 127, b >> 15
    win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
    B = int(win.argmax())
    d = h7 - B
    inw = (d >= 0) & (d < 8)
    d = torch.where(inw, d, 0).long()
    C = ((d << torch.tensor(_OS[dv], device=dev)) | (sg.long() << torch.tensor(_SS[dv], device=dev))).sum(-1)
    C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
    lo = (b & 255).to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
    data = torch.stack((p0, p1, p2), 2).contiguous()
    ei = (~inw).nonzero()
    esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
    tab = B * 0x01010101 if dv else sum((B + i) << (8 * i) for i in range(8))
    if not torch.equal(_unc12(data, tab, esc, dv), b):
        return None
    return data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc


def _rqpack(w):
    N, K = w.shape
    c = _c12(_pack_nat(w), 1)
    if c is None or N % 128:
        return None
    data, tab, esc = c
    T, KC = data.shape[:2]
    lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
    return lay, tab, esc


def _rqunpack(lay, tab, esc, N, K):
    NB, KC = lay.shape[:2]
    data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
    v = _unc12(data, tab, esc, 1)
    W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)
    return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)


def _rqesc(esc6, NB, KC, KS, dev):
    G = KS * NB * 8
    if len(esc6):
        tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
        nb, wt = tile // 8, tile % 8
        s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
        ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
        u = ch - s0[ks]
        ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
        gw = (ks * NB + nb) * 8 + wt
        o = torch.argsort(gw * 65536 + u)
        gw, ent = gw[o], ent[o]
        rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
        cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
    else:
        cap = 32
    arr = torch.full((G * cap + 32,), 0xffffffff, dtype=torch.long, device=dev)
    if len(esc6):
        arr[gw * cap + rank] = ent
    arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
    return arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev)


def _rqesc2(esc6, NB, KC, KS, dev, CAPT=4):
    G = KS * NB * 8
    if not len(esc6):
        return torch.full((G * 32 * CAPT,), 0xffffffff, dtype=torch.int32, device=dev), 0
    tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
    nb, wt = tile // 8, tile % 8
    s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
    ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
    u = ch - s0[ks]
    ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
    slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
    o = torch.argsort(slot * 65536 + u)
    slot, ent = slot[o], ent[o]
    rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
    mx = int(rank.max()) + 1
    if mx > CAPT:
        return None, mx
    arr = torch.full((G * 32 * CAPT,), 0xffffffff, dtype=torch.long, device=dev)
    arr[slot * CAPT + rank] = ent
    return torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), mx


def _rqwg(n):
    nd = n // 2
    d = ", ".join("%%%d" % i for i in range(nd))
    a = ", ".join("%%%d" % (nd + i) for i in range(4))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
    return (("template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n"
             "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
             "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n\"\n"
             "    : %s\n    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(scd));\n}\n")
            % (n, nd, nd + 5, n, d, a, nd + 4, outs))


def _rqss(n):
    nd = n // 2
    d = ", ".join("%%%d" % i for i in range(nd))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
    return (("template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n"
             "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
             "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n\"\n"
             "    : %s\n    : \"l\"(da), \"l\"(db), \"r\"(scd));\n}\n")
            % (n, nd, nd + 2, n, d, nd, nd + 1, outs))


RQCU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;
  const uint32_t* esc;
  const uint32_t* esc2;
  int ecap;
  __nv_bfloat16* out;
  int* cnt;
  unsigned long long* prof;
  uint32_t* sink;
  int m, N, K, KC, NB, walias, ncnt;
  uint32_t Tb;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);
  rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);
}
__device__ __forceinline__ void rq_unit_ilp(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  const uint32_t hl0 = (q2.x & 0x87878787u) + Tb, hh0 = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  const uint32_t hl1 = (q2.y & 0x87878787u) + Tb, hh1 = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  const uint32_t hl2 = (q2.z & 0x87878787u) + Tb, hh2 = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  const uint32_t hl3 = (q2.w & 0x87878787u) + Tb, hh3 = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
  A[0] = rq_prmt(q0.x, hl0, 0x5140); A[1] = rq_prmt(q0.x, hl0, 0x7362);
  A[2] = rq_prmt(q0.y, hh0, 0x5140); A[3] = rq_prmt(q0.y, hh0, 0x7362);
  A[4] = rq_prmt(q0.z, hl1, 0x5140); A[5] = rq_prmt(q0.z, hl1, 0x7362);
  A[6] = rq_prmt(q0.w, hh1, 0x5140); A[7] = rq_prmt(q0.w, hh1, 0x7362);
  A[8] = rq_prmt(q1.x, hl2, 0x5140); A[9] = rq_prmt(q1.x, hl2, 0x7362);
  A[10] = rq_prmt(q1.y, hh2, 0x5140); A[11] = rq_prmt(q1.y, hh2, 0x7362);
  A[12] = rq_prmt(q1.z, hl3, 0x5140); A[13] = rq_prmt(q1.z, hl3, 0x7362);
  A[14] = rq_prmt(q1.w, hh3, 0x5140); A[15] = rq_prmt(q1.w, hh3, 0x7362);
}
__device__ __forceinline__ void rq_patch(uint32_t (&A)[16], uint32_t w) {
  if (w & 0x8000u) {
    const int r = (int)((w >> 8) & 15);
    const uint32_t xr = (w & 0x7fu) << (8 + ((w >> 7) & 1) * 16);
#pragma unroll
    for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
  }
}
__device__ __forceinline__ void rq_fix2(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
#pragma unroll
  for (int it = 0; it < 2; it++) {
    if (nxs == (uint32_t)seq) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
      const bool me = lane == (int)((nx >> 12) & 31);
#pragma unroll
      for (int i = 0; i < 16; i++) if (me && i == r) A[i] ^= xr;
      ++ei;
      if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
      nx = __shfl_sync(0xffffffffu, ec, ei & 31);
      nxs = nx >> 17;
    }
  }
}
__device__ __forceinline__ void rq_fix(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}
__device__ __forceinline__ void rq_fixp(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    uint32_t nxn = __shfl_sync(0xffffffffu, ec, (ei + 1) & 31);
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) { ec = __ldg(el + ei + lane); nxn = __shfl_sync(0xffffffffu, ec, 0); }
    nx = nxn;
    nxs = nx >> 17;
  }
}
__device__ __forceinline__ void rq_xor16(uint32_t (&A)[16], uint32_t nx) {
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16), r = (nx >> 8) & 15;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %16, 0;\n\t@p xor.b32 %0, %0, %17;\n\t"
      "setp.eq.u32 p, %16, 1;\n\t@p xor.b32 %1, %1, %17;\n\t"
      "setp.eq.u32 p, %16, 2;\n\t@p xor.b32 %2, %2, %17;\n\t"
      "setp.eq.u32 p, %16, 3;\n\t@p xor.b32 %3, %3, %17;\n\t"
      "setp.eq.u32 p, %16, 4;\n\t@p xor.b32 %4, %4, %17;\n\t"
      "setp.eq.u32 p, %16, 5;\n\t@p xor.b32 %5, %5, %17;\n\t"
      "setp.eq.u32 p, %16, 6;\n\t@p xor.b32 %6, %6, %17;\n\t"
      "setp.eq.u32 p, %16, 7;\n\t@p xor.b32 %7, %7, %17;\n\t"
      "setp.eq.u32 p, %16, 8;\n\t@p xor.b32 %8, %8, %17;\n\t"
      "setp.eq.u32 p, %16, 9;\n\t@p xor.b32 %9, %9, %17;\n\t"
      "setp.eq.u32 p, %16, 10;\n\t@p xor.b32 %10, %10, %17;\n\t"
      "setp.eq.u32 p, %16, 11;\n\t@p xor.b32 %11, %11, %17;\n\t"
      "setp.eq.u32 p, %16, 12;\n\t@p xor.b32 %12, %12, %17;\n\t"
      "setp.eq.u32 p, %16, 13;\n\t@p xor.b32 %13, %13, %17;\n\t"
      "setp.eq.u32 p, %16, 14;\n\t@p xor.b32 %14, %14, %17;\n\t"
      "setp.eq.u32 p, %16, 15;\n\t@p xor.b32 %15, %15, %17;\n\t}"
      : "+r"(A[0]), "+r"(A[1]), "+r"(A[2]), "+r"(A[3]), "+r"(A[4]), "+r"(A[5]), "+r"(A[6]), "+r"(A[7]),
        "+r"(A[8]), "+r"(A[9]), "+r"(A[10]), "+r"(A[11]), "+r"(A[12]), "+r"(A[13]), "+r"(A[14]), "+r"(A[15])
      : "r"(r), "r"(xr));
}
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
__device__ __forceinline__ void rq_xor16s(uint32_t (&A)[16], uint32_t nx) {
  const int r = (int)((nx >> 8) & 15);
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
  for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
}
__device__ __forceinline__ void rq_fixc(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
}
__device__ __forceinline__ void rq_fixv(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16s(A, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ void rq_fixw(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ void rq_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {
  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
}
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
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
__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
@@WGMMA@@

template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
struct RqC {
  static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;
  static constexpr int XBS = MS * XB, WBS = MS * WB;
  static constexpr int PTW = 68;
  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0);
};

template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
__global__ void __launch_bounds__((FL & 1024) ? 256 : 384, (FL & 3072) ? 2 : 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;
  constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;
  constexpr bool MRG = (FL & 64) != 0;
  constexpr bool RLAX = (FL & 128) != 0;
  constexpr bool NOE = (FL & 512) != 0;
  constexpr bool FX2 = (FL & 16384) != 0;
  constexpr bool WK = (FL & 32768) != 0;
  constexpr bool DILP = (FL & 4096) != 0;
  constexpr bool WPF = (FL & 8192) != 0;
  static_assert(!WK || (PRB == 0 && MS == 1), "WK: full kernel, MS == 1");  // ZI: in-kernel zeroing of out (no memset node)
  constexpr bool RES = PRB == 8 || PRB == 10;
  constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;
  constexpr bool WON = PRB != 7 && !RES;
  constexpr bool SELF = PRB == 5 || PRB == 6;
  constexpr bool HALF = (FL & 16) != 0;
  static_assert(!(FL & 65536) || (NT == 128 && GS == MS && (ST >= 5 && ST <= 8) && PRB == 0 && WM <= 1 && INS == 0 && (FL == 65538 || FL == 65539 || FL == 65570 || FL == 65571))
                || (NT == 256 && GS == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603), "EH backport approved M128/ST5-8/selfzero full-output variants only");
  constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
  constexpr bool H2 = (FL & 1024) != 0, F2 = (FL & 2048) != 0;
  static_assert(!H2 || HALF, "H2 needs HALF (64 W rows, one math warpgroup)");
  constexpr int PW = H2 ? 4 : 8;
  constexpr int MREG = H2 ? 128 : (F2 ? 96 : 232);
  constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;
  static_assert(MS == 1 || (GS == MS && !HALF), "MS > 1: GS == MS and no HALF");
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
  const uint32_t ptab = bars + 24 * ST + 16;
  uint32_t* const ptabp = (uint32_t*)(smem + (sbase - sraw) + ptab);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128 + 64 * hh;
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  const unsigned long long gt0 = INS ? rq_gt() : 0;
  constexpr bool CUR = (FL & 1048576) != 0, NOESC = (FL & 2097152) != 0, VOTE = (FL & 4194304) != 0,
                 VASM = (FL & 8388608) != 0;
  constexpr bool CURP = (FL & 33554432) != 0;
  const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
  constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;
  uint32_t ec = (warp < NW && !CUR) ? __ldg(el + lane) : 0u;
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (CUR && warp < NW)
    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * 32 + lane) * 4);
  uint32_t hs = E4.x >> 17;
  if (ESPLIT && EARLY) {
    if (warp == PW && lane == 0) {
      for (int i = 0; i < ST; i++) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(XON ? 2 : 1));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
      }
      asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == PW || (warp == PW + 1 && XON)) asm volatile("bar.sync 6, 64;\n" ::: "memory");
    if (warp == PW && lane == 0) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, WB);
        if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);
        else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s);
      }
    }
    if (warp == PW + 1 && lane == 0 && XON) {
      uint64_t px = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, XB);
        if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);
        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);
      }
    }
  } else if (tid == (EARLY ? PW * 32 : 0)) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"((XON ? 2 : 1) + (WK ? 1 : 0)));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (EARLY) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0, px = 0;
      if (HINT) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      }
      for (int s = 0; s < MS * ST && s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS, slot = (s / MS) % ST;
        rq_expect(full + 8 * slot, n * WB);
        rq_expect(full + 8 * slot, n * XB);
        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pw);
        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
        for (int j = 0; j < n; j++) {
          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, px);
          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
        }
      }
    }
  }
  if (tid == (PW + 2) * 32 && XON) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
  uint32_t ec0 = 0xffffffffu;
  if (WK && warp == PW + 3 && lane < 8) ec0 = __ldg(p.esc + (size_t)((ks * p.NB + nb) * 8 + (lane & 7)) * p.ecap);
  auto walk = [&]() {
    const int lw = lane & 7;
    const uint32_t* myel = p.esc + (size_t)((ks * p.NB + nb) * 8 + lw) * p.ecap;
    uint32_t* const tb0 = ptabp + lw * C::PTW;
    int ei = 0, slot = 0, r = 0;
    uint32_t ec = ec0, u0 = 0, u1 = 0;
    for (int s = 0; s < KCS; s++) {
      if (s >= ST) rq_wait((MRG ? wempty : xempty) + 8 * slot, (r & 1) ^ 1);
      uint32_t* const tb = tb0 + slot * 8 * C::PTW;
      if (lane < 8) {
        uint32_t q0 = tb[1], q1 = tb[2];
        while (q0) { const int l = __ffs((int)q0) - 1; tb[3 + l * 2] = 0u; q0 &= q0 - 1; }
        while (q1) { const int l = __ffs((int)q1) - 1; tb[4 + l * 2] = 0u; q1 &= q1 - 1; }
        tb[0] = 0u; tb[1] = 0u; tb[2] = 0u; u0 = u1 = 0u;
      }
      while (lane < 8 && (ec >> 17) == (uint32_t)s) {
        const int lf = (int)((ec >> 12) & 31), idx = (int)((u0 >> lf) & 1);
        tb[3 + lf * 2 + idx] = 0x8000u | (((ec >> 8) & 15u) << 8) | (((ec >> 7) & 1u) << 7) | (ec & 0x7fu);
        if (idx) u1 |= 1u << lf; else u0 |= 1u << lf;
        ++ei;
        ec = __ldg(myel + ei);
      }
      if (lane < 8) { tb[1] = u0; tb[2] = u1; tb[0] = (u0 | u1) ? 1u : 0u; }
      __syncwarp();
      if (lane == 0) rq_arrive(full + 8 * slot);
      if (++slot == ST) { slot = 0; r++; }
    }
  };
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0 && WON) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, n * WB);
        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pol);
        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF && !XON) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);
      if (INS) { p.prof[cta * 32 + 9] = tw; p.prof[cta * 32 + 15] = rq_gt(); }
    } else if (warp == PW + 1 && lane == 0 && XON) {
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : (MRG ? wempty : xempty)) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, n * XB);
        for (int j = 0; j < n; j++) {
          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);
          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
        }
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);
      if (INS) p.prof[cta * 32 + 10] = tw;
    } else if (ZI && warp >= PW + 2) {
      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic zero stores -> the TMA (async proxy) adds
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");  // not co-resident: fail loudly rather than reduce into unzeroed memory
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
      }
      if (WK && warp == PW + 3) walk();
    } else if (WK && warp == PW + 3) {
      walk();
    }
    return;
  }
  if constexpr (MREG == 232) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  else if constexpr (MREG == 128) asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n");
  if (SELF || (HALF && warp >= 4)) return;
  const int g = warp >> 2, w = warp & 3;
  int ei = 0;
  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];
  uint32_t A0[GS][16], A1[GS][16];
#pragma unroll
  for (int j = 0; j < GS; j++)
#pragma unroll
    for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;
  uint4 Q[GS][3];
#pragma unroll
  for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);
  uint32_t sink = 0;
  unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;
#define RQ_T0() do { if (INS) tq = clock64(); } while (0)
#define RQ_T1(i) do { if (INS) { const unsigned long long t_ = clock64(); pc[i] += t_ - tq; tq = t_; } } while (0)
  if (INS) { tq0 = clock64(); tq = tq0; }
  const unsigned long long gtl0 = INS ? rq_gt() : 0;
  unsigned long long gtw0 = 0;
  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;  // full rounds, all rounds
  auto ldr = [&](int G) {
#pragma unroll
    for (int j = 0; j < GS; j++) {
      const int s = GS * G + j;
      if (s < KCS) {
        const int slot = RES ? 0 : (s / MS) % ST;
        if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, ((s / MS) / ST) & 1);
        if (PRB != 1 && PRB != 2) {
          const uint32_t a = wl + slot * WBS + (s % MS) * WB;
          Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);
        }
      }
    }
    RQ_T1(1);
    if (!RES && !MRG) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) rq_arrive(wempty + 8 * (((GS * G + j) / MS) % ST));
      }
    }
    RQ_T1(2);
  };
  auto xrel = [&](int G) {
    if (!RES) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) {
          const uint32_t b = (MRG ? wempty : xempty) + 8 * (((GS * G + j) / MS) % ST);
          if (RLAX) rq_arrive_r(b); else rq_arrive(b);
        }
      }
    }
    RQ_T1(7);
  };
  auto dec = [&](int G, int ns, uint32_t (&A)[GS][16]) {
    if (INS) {
      uint32_t t = 0;
#pragma unroll
      for (int j = 0; j < GS; j++) t ^= Q[j][0].x ^ Q[j][0].w ^ Q[j][1].x ^ Q[j][1].w ^ Q[j][2].x ^ Q[j][2].w;
      asm volatile("" : "+r"(t));
      sink += t & 1;
      RQ_T1(4);
    }
#pragma unroll
    for (int j = 0; j < GS; j++) {
      if (j < ns) {
        if (PRB == 10) {
#pragma unroll
          for (int i = 0; i < 16; i++) A[j][i] = Tb + i * lane;
        } else {
          if constexpr (CURP) {
            uint32_t H[8];
            rq_hi8(Q[j][0], Q[j][1], Q[j][2], Tb, H);
            rq_fixp8(H, GS * G + j, E4, hs);
            rq_prmtA(Q[j][0], Q[j][1], H, A[j]);
          } else {
          const uint32_t* const tb = ptabp + ((((GS * G + j) / MS) % ST) * 8 + (warp & 7)) * C::PTW;
          const uint32_t ph = WK ? tb[0] : 0u, pw0 = WK ? tb[3 + lane * 2] : 0u, pw1 = WK ? tb[4 + lane * 2] : 0u;
          if (DILP) rq_unit_ilp(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          else rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          if (WK) {
            if (__builtin_expect(ph != 0u, 0)) { rq_patch(A[j], pw0); rq_patch(A[j], pw1); }
          } else if constexpr (CUR && VASM) rq_fixw(A[j], GS * G + j, E4, hs);
          else if constexpr (CUR && VOTE) rq_fixv(A[j], GS * G + j, E4, hs);
          else if constexpr (CUR) rq_fixc(A[j], GS * G + j, E4, hs);
          else if (NOE) { } else if (FX2) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          else if (WPF) rq_fixp(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          }
        }
      }
    }
    RQ_T1(3);
  };
  auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {
    constexpr int NS = decltype(NSC)::value;
    rq_facc<ND>(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < NS; j++) {
      const int s = GS * G + j;
      const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : ((s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);
#pragma unroll
      for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc<ND>(D);
    if (INS && G == 0) gtw0 = rq_gt();
    RQ_T1(5);
  };
  auto fa = [&](uint32_t (&A)[GS][16]) {
#pragma unroll
    for (int j = 0; j < GS; j++) rq_fa(A[j]);
  };
  if (PRB == 1 || PRB == 2 || PRB == 3) {
#pragma unroll 1
    for (int G = 0; G < NGT; G++) {
      ldr(G);
      if (PRB == 3) {
        dec(G, KCS - GS * G, A0);
#pragma unroll
        for (int j = 0; j < GS; j++)
#pragma unroll
          for (int i = 0; i < 16; i++) sink ^= A0[j][i];
      }
      if (PRB != 1) xrel(G);
    }
  } else if (PRB == 0 || PRB == 4 || RES) {
    uint32_t A2[GS][16];
#pragma unroll
    for (int j = 0; j < GS; j++)
#pragma unroll
      for (int i = 0; i < 16; i++) A2[j][i] = 0u;
    auto round = [&](int G, auto NSC, uint32_t (&A)[GS][16], uint32_t (&An)[GS][16], uint32_t (&Ap)[GS][16]) {
      if (WM == 0) {
        dec(G, decltype(NSC)::value, A);
        mma(G, NSC, A);
        if (G + 1 < NGT) ldr(G + 1);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      } else if (WM == 1) {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fa(A);
        RQ_T1(6);
        xrel(G);
      } else {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      }
    };
    using FULLR = std::integral_constant<int, GS>;
    using ONER = std::integral_constant<int, 1>;
    ldr(0);
    if (WM != 0) dec(0, GS, A0);
    int G = 0;
    if (WM == 2) {
      round(0, FULLR{}, A0, A1, A2);
      G = 1;
#pragma unroll 1
      for (; G + 2 < NGF; G += 3) { round(G, FULLR{}, A1, A2, A0); round(G + 1, FULLR{}, A2, A0, A1); round(G + 2, FULLR{}, A0, A1, A2); }
      if (G < NGF) { round(G, FULLR{}, A1, A2, A0); G++; }
      if (G < NGF) { round(G, FULLR{}, A2, A0, A1); G++; }
      if (GS > 1 && NGT > NGF) {
        const int b = G % 3;
        if (b == 0) round(G, ONER{}, A0, A1, A2);
        else if (b == 1) round(G, ONER{}, A1, A2, A0);
        else round(G, ONER{}, A2, A0, A1);
        G++;
      }
    } else {
      round(0, FULLR{}, A0, A1, A1);
      G = 1;
#pragma unroll 1
      for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }
      if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }
      if (GS > 1 && NGT > NGF) {
        if (G & 1) round(G, ONER{}, A1, A0, A0);
        else round(G, ONER{}, A0, A1, A1);
        G++;
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    rq_facc<ND>(D);
    fa(A0); fa(A1); fa(A2);
    if (WM != 1) xrel(NGT - 1);
  }
  if (INS) pc[0] = clock64() - tq0;
  const unsigned long long gtl1 = INS ? rq_gt() : 0;
  RQ_T0();
  if (PRB == 0 || PRB == 7) {
    if (PRB == 7) {
#pragma unroll
      for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;
    }
    if constexpr (FL & 65536) {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
    constexpr bool EH = (FL & 65536) != 0, EP = false;
    const bool issuer = (w == 0 && lane == 0);
    auto zpoll = [&]() {
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
    };
    if (EP && issuer) zpoll();
    auto stsm = [&](int pp) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    auto issue = [&](int tok0, uint32_t src) {
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
    };
    if (EH) {
#pragma unroll
      for (int pp = 0; pp < NT / 32; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (issuer) {
        if (!EP) zpoll();
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
#pragma unroll
      for (int pp = NT / 32; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (INS) ce[2] = clock64() - ce0;
        issue(NT / 2, slab + (NT / 2) * 128);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    } else {
#pragma unroll
      for (int pp = 0; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (!EP) zpoll();
        if (INS) ce[2] = clock64() - ce0;
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    } else {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int pp = 0; pp < NT / 16; pp++) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
    if (INS) ce[1] = clock64() - ce0;
    if (w == 0 && lane == 0) {
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        if (!EFENCE) asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      if (INS) ce[2] = clock64() - ce0;
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (INS) ce[3] = clock64() - ce0;
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if (INS) ce[4] = clock64() - ce0;
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    }
  } else {
    if (sink == 0x9e3779b9u || D[0] == 1.2345f) p.sink[0] = sink;
  }
  if (INS && w == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];
    if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }
  }
#undef RQ_T0
#undef RQ_T1
#endif
}

typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static RqEnc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RqEnc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  auto k = rq<NT, ST, GS, PRB, WM, INS, FL, MS>;
  if (info) {
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
    if (info == 4) {
      int nb = 0;
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, (FL & 1024) ? 256 : 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
      return nb;
    }
    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
  }
  if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
  if constexpr (NT == 32 && (ST == 4 || ST == 5) && FL == 52) {
    if (p.m != 32 || p.N != 8192 || p.K != 1024 || p.KC != 16 || KS != 1 || p.walias != 0) return -45;
  }
  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;
  RqTmap tx, to;
  int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
  if (r) return r;
  r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & 65536) ? NT / 2 : NT);
  if (r) return r;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3((FL & 1024) ? 256 : 384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor esc2, torch::Tensor cnt, int64_t KS,
              int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {
  RqP p = {};
  if (!info) {
    if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
    if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;
    const int64_t nl = KS * W.size(0) * 8;
    if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;
    if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
    p.ncnt = (int)cnt.numel();
    if (esc2.numel() && esc2.numel() < nl * 128) return -14;
    p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);
    p.esc2 = esc2.numel() ? (const uint32_t*)esc2.data_ptr() : nullptr;
    p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
    p.prof = prof.numel() >= 2 * KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;
    p.sink = (uint32_t*)sink.data_ptr();
    p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
    p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff);
  }
  switch (v) {
@@CASES@@
  }
  return -2;
}
"""


import threading as _lq_threading

_LQ_LAYERS = ("pooler", "unpooler", "qkv_gate")
_LQ_V = "d2s5hzwP"
_LQ_VARIANTS = [
    ("d2s5hzwP", 128, 5, 1, 0, 0, 0, 42999939),
    ("s4s5hz", 128, 5, 1, 0, 0, 0, 3),
    ("t32s5hzw", 32, 5, 1, 0, 0, 0, 9437187),
]
_LQ_KS = {"pooler": 4, "unpooler": 2, "qkv_gate": 7}
_LQ_CPP = ("int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
           "torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);")


def _lq_source():
    cases = "\n".join("    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);"
                      % (i, ", ".join(str(a) for a in v[1:8] + (1,))) for i, v in enumerate(_LQ_VARIANTS))
    return RQCU.replace("@@WGMMA@@", _rqwg(16) + _rqwg(32) + _rqwg(128) + _rqwg(256) + _rqss(128) + _rqss(256)) \
               .replace("@@CASES@@", cases)


def _lq_build():
    import hashlib
    src = _lq_source()
    tag = "bf16_large_rq_" + hashlib.sha256((src + _LQ_CPP).encode()).hexdigest()[:12]
    return load_inline(tag, cpp_sources=_LQ_CPP, cuda_sources=src, functions=["rqrun"],
                       extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG",
                                          "--expt-relaxed-constexpr"])


def _lq_call(state, p, x, out):
    return state["lq_ext"].rqrun(p["i"], p["lay"], x, out, p["esc"], p["esc2"], p["cnt"], p["KS"], p["tab"], 0,
                                 state["lq_prof"], state["lq_sink"], 0)


def _lq_validate(state, p, w, layer):
    dev, (n, K) = w.device, w.shape
    out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
    for start in (0, K // 2 - 64, K - 128):
        x = torch.zeros((128, K), dtype=torch.bfloat16, device=dev)
        x[torch.arange(128, device=dev), start + torch.arange(128, device=dev)] = 8.0
        if _lq_call(state, p, x, out) != 0:
            return False
        if not torch.equal(out, (w[:, start:start + 128].t() * 8.0).to(torch.bfloat16)):
            return False
    g = torch.Generator(device=dev).manual_seed(5150)
    errs = []
    for dist in ("normal", "outliers"):
        x = torch.randn((128, K), generator=g, device=dev)
        if dist == "outliers":
            x[:, torch.randperm(K, generator=g, device=dev)[: K // 100]] *= 30
        x = x.to(torch.bfloat16)
        if _lq_call(state, p, x, out) != 0:
            return False
        ref = x.double() @ w.double().t()
        lead = _lq_previous_kernel_fn({"x": x, "config": {"m": 128, "n": n, "k": K, "layer": layer}}, state)
        errs.append((dist, float((out.double() - ref).norm() / ref.norm()),
                     float((lead.double() - ref).norm() / ref.norm())))
    torch.cuda.synchronize()
    print("[large rq] %s rel L2 vs fp64: %s" % (layer, ", ".join("%s rq %.3e lead %.3e" % e for e in errs)))
    return all(e[1] < 5e-3 for e in errs) and int(p["cnt"].abs().sum()) == 0


_lq_previous_prepare = prepare
_lq_previous_kernel_fn = kernel_fn


def prepare(weights):
    if not _LQ_LAYERS:
        return _lq_previous_prepare(weights)
    box = {}

    def build():
        try:
            box["ext"] = _lq_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _lq_previous_prepare(weights)
    th.join()
    state["lq"] = {}
    if "ext" not in box:
        print("[large rq] build failed:", box.get("err"))
        return state
    state["lq_ext"] = box["ext"]
    dev = weights["qkv_gate"].device
    state["lq_prof"] = torch.empty(0, dtype=torch.int64, device=dev)
    state["lq_sink"] = torch.zeros(4, dtype=torch.int32, device=dev)
    names = [v[0] for v in _LQ_VARIANTS]
    for layer in _LQ_LAYERS:
        w = state[layer]
        n, K = w.shape
        pk = _rqpack(w)
        if pk is None or not torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
            print("[large rq] %s pack not exact" % layer)
            continue
        lay, tab, esc6 = pk
        KS = _LQ_KS[layer]
        esc = _rqesc(esc6, lay.shape[0], lay.shape[1], KS, dev)[0]
        esc2, mx2 = _rqesc2(esc6, lay.shape[0], lay.shape[1], KS, dev)
        v = _LQ_V if (esc2 is not None or _LQ_V != "d2s5hzwP") else "s4s5hz"
        if esc2 is None:
            esc2 = torch.empty(0, dtype=torch.int32, device=dev)
        p = {"i": names.index(v), "lay": lay, "esc": esc, "esc2": esc2, "KS": KS, "tab": tab, "n": n,
             "cnt": torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev)}
        ok = _lq_validate(state, p, w, layer)
        print("[large rq] %s variant %s esc %d max/lane %d validate %s" % (layer, v, len(esc6), mx2, ok))
        if ok:
            state["lq"][layer] = p
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    if cfg["m"] == 128:
        p = state.get("lq", {}).get(cfg["layer"])
        if p is not None and p["n"] == cfg["n"]:
            x = data["x"].contiguous()
            out = torch.empty((128, cfg["n"]), dtype=torch.bfloat16, device=x.device)
            if _lq_call(state, p, x, out) == 0:
                return out
    return _lq_previous_kernel_fn(data, state)


# Fixed cuBLASLt pin swaps (alygg77/okc-muse-spark-kernels, Apache-2.0, `_KLARGE_CONFIGS`: tile / custom / cluster 1x1,
_LG_LT_PINS = {
    "q256": (("qkv_gate", 256), (False, [66, 124, 35, 1, 0, 0, 11, 0])),
    "u256": (("unpooler", 256), (True, [66, 20, 35, 1, 0, 0, 11, 4])),
    "p128": (("pooler", 128), (True, [66, 15, 35, 1, 0, 0, 11, 4])),
}
for _lg_pin in ("q256",):
    _LTD[_LG_LT_PINS[_lg_pin][0]] = _LG_LT_PINS[_lg_pin][1]



_MQ_KS = 7
_MQ_V = "t32s5hzw"


def _mq_validate(state, p, w, m):
    dev, (n, K) = w.device, w.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    eye = torch.zeros((m, K), dtype=torch.bfloat16, device=dev)
    for start in range(0, K, m):
        cnt = min(m, K - start)
        eye.zero_()
        eye[torch.arange(cnt, device=dev), start + torch.arange(cnt, device=dev)] = 8.0
        if _lq_call(state, p, eye, out) != 0:
            return False
        if not torch.equal(out[:cnt], (w[:, start:start + cnt].t() * 8.0).to(torch.bfloat16)):
            print("[mid rq32] one-hot mismatch at column", start)
            return False
    g = torch.Generator(device=dev).manual_seed(5132)
    errs = []
    for dist in ("normal", "outliers"):
        x = torch.randn((m, K), generator=g, device=dev)
        if dist == "outliers":
            x[:, torch.randperm(K, generator=g, device=dev)[: K // 100]] *= 30
        x = x.to(torch.bfloat16)
        if _lq_call(state, p, x, out) != 0:
            return False
        ref = x.double() @ w.double().t()
        errs.append((dist, float((out.double() - ref).norm() / ref.norm())))
    torch.cuda.synchronize()
    print("[mid rq32] qkv_gate m=%d rel L2 vs fp64: %s" % (m, ", ".join("%s %.3e" % e for e in errs)))
    return all(e[1] < 5e-3 for e in errs) and int(p["cnt"].abs().sum()) == 0


_mq_previous_prepare = prepare
_mq_previous_kernel_fn = kernel_fn


def prepare(weights):
    state = _mq_previous_prepare(weights)
    state["mq"] = None
    if "lq_ext" not in state:
        return state
    w = state["qkv_gate"]
    n, K = w.shape
    dev = w.device
    base = state.get("lq", {}).get("qkv_gate")
    if base is not None and base["KS"] == _MQ_KS and base["esc2"].numel():
        lay, tab, esc, esc2 = base["lay"], base["tab"], base["esc"], base["esc2"]
    else:
        pk = _rqpack(w)
        if pk is None or not torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
            return state
        lay, tab, esc6 = pk
        esc = _rqesc(esc6, lay.shape[0], lay.shape[1], _MQ_KS, dev)[0]
        esc2, _ = _rqesc2(esc6, lay.shape[0], lay.shape[1], _MQ_KS, dev)
        if esc2 is None:
            return state
    p = {"i": [v[0] for v in _LQ_VARIANTS].index(_MQ_V), "lay": lay, "esc": esc, "esc2": esc2, "KS": _MQ_KS,
         "tab": tab, "n": n, "cnt": torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev)}
    try:
        ok = all(_mq_validate(state, p, w, m) for m in (32, 17))
    except Exception as e:
        print("[mid rq32] validation error:", e)
        ok = False
    if ok:
        state["mq"] = p
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    if cfg["layer"] == "qkv_gate" and 17 <= x.shape[0] <= 32:
        p = state.get("mq")
        if (p is not None and p["n"] == cfg["n"] and x.dtype == torch.bfloat16 and x.is_cuda and x.ndim == 2
                and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.shape[1] == p["lay"].shape[1] * 64):
            out = torch.empty((x.shape[0], cfg["n"]), dtype=torch.bfloat16, device=x.device)
            if _lq_call(state, p, x, out) == 0:
                return out
    return _mq_previous_kernel_fn(data, state)



# Apache-2.0, commit 6cae49a639ee6d14b929a5fd4a63c627f96d7dc0.
# CUDA from NathenFernandes/muse-bf16-proj, MIT, solution commit
# MIT License
# Copyright (c) 2026 Nathen Fernandes
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# The above copyright notice and this permission notice shall be included in all
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#                                  Apache License
#                         http://www.apache.org/licenses/
#       "License" shall mean the terms and conditions for use, reproduction,
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#       exercising permissions granted by this License.
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       of this License, Derivative Works shall not include works that remain
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       the copyright owner. For the purposes of this definition, "submitted"
#       designated in writing by the copyright owner as "Not a Contribution."
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       (except as stated in this section) patent license to make, have made,
#       where such license applies only to those patent claims licensable
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#           Derivative Works a copy of this License; and
#           that You distribute, all copyright, patent, trademark, and
#           do not modify the License. You may add Your own attribution
#           as modifying the License.
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       the conditions stated in this License.
#       this License, without any additional terms or conditions.
#       the terms of any separate license agreement you may have executed
#    6. Trademarks. This License does not grant permission to use the trade
#       risks associated with Your exercise of permissions under this License.
#       result of this License or out of the use or inability to use the
#       License. However, in accepting such obligations, You may act only
#    APPENDIX: How to apply the Apache License to your work.
#       To apply the Apache License to your work, attach the following
#       same "printed page" as the copyright notice for easier
#    Copyright [yyyy] [name of copyright owner]
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#        http://www.apache.org/licenses/LICENSE-2.0
#    distributed under the License is distributed on an "AS IS" BASIS,
#    See the License for the specific language governing permissions and
#    limitations under the License.

import hashlib as _o128_hashlib
_O128_ON = 1
_O128_CUDA = '''\

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace nov1_n16_ol {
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
OD void ol_mma128(float* a,uint64_t w,uint64_t x) {
      asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]) : "l"(w),"l"(x));
    }

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        if constexpr(BN==128) ol_mma128(a,aw,ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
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
int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
static int ol_launch_t(
int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query==1) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  if(query==2) return SMEM;
  if(query==3) {int blocks=0;int rc=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,128*TW+((PIPE&2)?128:0),SMEM);return rc?-rc:blocks;}
  if(query==4) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.sharedSizeBytes;}
  if(query==5) {int device=0,count=0;int rc=cudaGetDevice(&device);if(rc)return -rc;rc=cudaDeviceGetAttribute(&count,cudaDevAttrMultiProcessorCount,device);return rc?-rc:count;}

  CUtensorMap tw,tx;
  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {case 0: return ol_launch_t<128,128,4,3,1,1,1>(x,w,out,m,stream,query); default:return -99;}
}

}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query,int device) {
  if(id != 0 || m != 128 || query < 0 || query > 5) return -99;
  int rc=cudaSetDevice(device);if(rc)return query?-rc:rc;
  return nov1_n16_ol::ol_launch(id,x,w,out,m,stream,query);
}
'''
_O128_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int);'
_O128_NAME = 'bf16_o_ol128_' + _o128_hashlib.sha256((_O128_CUDA + str(_O128_ON)).encode()).hexdigest()[:12]


def _o128_build():
    return load_inline(_O128_NAME, cpp_sources=_O128_CPP, cuda_sources=_O128_CUDA, functions=['ol_launch'],
                       no_implicit_headers=True, with_pytorch_error_handling=False,
                       extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'])


def _o128_pack(weight):
    columns = torch.arange(64, device=weight.device)[None, :] ^ ((torch.arange(64, device=weight.device)[:, None] & 7) * 8)
    tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()


def _o128_inverse(packed):
    columns = torch.arange(64, device=packed.device)[None, :] ^ ((torch.arange(64, device=packed.device)[:, None] & 7) * 8)
    return packed.reshape(128, 16, 64, 64).gather(-1, columns.expand(128, 16, 64, 64)).permute(0, 2, 1, 3).contiguous().reshape(8192, 1024)


_o128_previous_prepare = prepare
_o128_previous_kernel_fn = kernel_fn


def prepare(weights):
    w = weights['o']
    ok = (_O128_ON and w.is_cuda and w.dtype == torch.bfloat16 and tuple(w.shape) == (8192, 1024))
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(_o128_build) if ok else None
        state = _o128_previous_prepare(weights)
        route = None
        if fut is not None:
            ext = fut.result()
            packed = _o128_pack(w.contiguous())
            if torch.equal(_o128_inverse(packed).view(torch.int16), w.contiguous().view(torch.int16)):
                dev = w.device.index
                q = [ext.ol_launch(0, 0, 0, 0, 128, torch.cuda.current_stream().cuda_stream, i, dev) for i in range(1, 6)]
                if min(q) >= 0 and q[0] % 10000 == 0 and q[2] >= 1 and q[2] * q[4] >= 128:
                    route = {'ext': ext, 'packed': packed, 'res': q}
        state['o128'] = route
    return state


def kernel_fn(data, state):
    cfg, x = data['config'], data['x']
    route = state.get('o128')
    if (route is not None and cfg['layer'] == 'o' and cfg['n'] == 8192 and x.ndim == 2 and x.shape[0] == 128
            and x.shape[1] == 1024 and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0):
        out = torch.empty((128, 8192), device=x.device, dtype=torch.bfloat16)
        rc = route['ext'].ol_launch(0, x.data_ptr(), route['packed'].data_ptr(), out.data_ptr(), 128,
                                    torch.cuda.current_stream().cuda_stream, 0, x.device.index)
        if rc:
            raise RuntimeError(f'o128 launch failed: {rc}')
        return out
    return _o128_previous_kernel_fn(data, state)


_O32_SK2 = 1
# Public Apache-2.0 source: vjeux/okc-2026
#                                  Apache License
#                         http://www.apache.org/licenses/
#       "License" shall mean the terms and conditions for use, reproduction,
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#       exercising permissions granted by this License.
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       of this License, Derivative Works shall not include works that remain
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       the copyright owner. For the purposes of this definition, "submitted"
#       designated in writing by the copyright owner as "Not a Contribution."
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       (except as stated in this section) patent license to make, have made,
#       where such license applies only to those patent claims licensable
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#           Derivative Works a copy of this License; and
#           that You distribute, all copyright, patent, trademark, and
#           do not modify the License. You may add Your own attribution
#           as modifying the License.
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       the conditions stated in this License.
#       this License, without any additional terms or conditions.
#       the terms of any separate license agreement you may have executed
#    6. Trademarks. This License does not grant permission to use the trade
#       risks associated with Your exercise of permissions under this License.
#       result of this License or out of the use or inability to use the
#       License. However, in accepting such obligations, You may act only
#    APPENDIX: How to apply the Apache License to your work.
#       To apply the Apache License to your work, attach the following
#       same "printed page" as the copyright notice for easier
#    Copyright [yyyy] [name of copyright owner]
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#        http://www.apache.org/licenses/LICENSE-2.0
#    distributed under the License is distributed on an "AS IS" BASIS,
#    See the License for the specific language governing permissions and
#    limitations under the License.

import hashlib
import torch
from torch.utils.cpp_extension import load_inline
VJEUXOTHER_EXPONENT_WINDOW = 8
VJEUXOTHER_EXPONENT_VALUES = 128
VJEUXOTHER_MAX_ESCAPE_DENOMINATOR = 200
VJEUXOTHER_BASE4_REPLICATE = 16843009
VJEUXOTHER_CUDA = '''\
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>
namespace nov1_vjeuxother {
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
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}


__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.shared.b64 st, [%0];\\n}\\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\\n}\\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\\n"
                 " selp.u32 %0, 1, 0, p;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K) {
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);
  const int gs0 = (crank * tst) / CL;
  const int nst = ((crank + 1) * tst) / CL - gs0;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, XBYr + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      __syncwarp();
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        mbar_wait_sleep(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {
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
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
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
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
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
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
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
  }

  if constexpr (CL == 1 && COMP && !HL && MT == 2 && WSK == 2 && NWR == 2 && (NT == 2 || NT == 4)) {
    float4* xb = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(ptab_s + pmax) + 128);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = wk ? acc[0][0][nt][e] : acc[0][1][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += wk ? acc[c][0][nt][e] : acc[c][1][nt][e];
      }
      xb[((wr * WSK + (1 - wk)) * NT + nt) * 32 + lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    if (wr == 0) named_bar(2, 64); else named_bar(3, 64);
    mbar_wait(cbar, 0);
    const int* map = reinterpret_cast<const int*>(ptab_s + ptab_s[0].y);
    const int col0 = map[wr * 8 * NT + t4 * 2 * NT];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok = wk * 16 + g + 8 * h;
      uint32_t pk[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const float4 pv = xb[((wr * WSK + wk) * NT + nt) * 32 + lane];
        float2 cs = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NESC; ++c) {
          const float2 q = *reinterpret_cast<const float2*>(corr + c * CSZ + tok * CP + (wr * NT + nt) * 8 + 2 * t4);
          cs.x += q.x;
          cs.y += q.y;
        }
        float r[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float sum = e ? cs.y : cs.x;
          float own = wk ? acc[0][1][nt][2 * h + e] : acc[0][0][nt][2 * h + e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) own += wk ? acc[c][1][nt][2 * h + e] : acc[c][0][nt][2 * h + e];
          const float other = h ? (e ? pv.w : pv.z) : (e ? pv.y : pv.x);
          r[e] = (sum + (wk ? other : own)) + (wk ? own : other);
        }
        __nv_bfloat162 b2 = __floats2bfloat162_rn(r[0], r[1]);
        pk[nt] = *reinterpret_cast<uint32_t*>(&b2);
      }
      if (tok < M) {
        OutT* o = out + (size_t)tok * N + col0;
        if constexpr (NT == 2)
          *reinterpret_cast<uint2*>(o) = make_uint2(pk[0], pk[1]);
        else
          *reinterpret_cast<uint4*>(o) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
    }
    return;
  }
  if constexpr (COMP) mbar_wait(cbar, 0);
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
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
    return;
  }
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
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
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
    if (COMP && ptab_s[0].y != 0)
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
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
}


static int make_xmap(CUtensorMap* mp, const void* ptr, int m, int rows, int units) {
  using Encode = decltype(&cuTensorMapEncodeTiled);
  static Encode fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
    if (e != cudaSuccess || !fn) return -90;
  }
  uint64_t dims[] = {64, (uint64_t)m, 16}, strides[] = {2048, 128};
  uint32_t box[] = {64, (uint32_t)rows, (uint32_t)units}, es[] = {1, 1, 1};
  return int(fn(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, strides, box, es,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int TOKR, int UPW, bool PK>
std::vector<int64_t> launch_t(uint64_t wp, uint64_t xp, uint64_t op, uint64_t ep, int pmax,
                              uint32_t base4, int m, uint64_t stream, bool query) {
  constexpr int MT = TOKR / 16, NT = 2, NWR = 2, WSK = 2, NSTAGE = 3, NW = 4, NESC = 3;
  constexpr int WBY = NW * UPW * NT * 768, XBY = WSK * UPW * TOKR * 128;
  constexpr int SST = (XBY + WBY + 1023) & ~1023, TOKS = 16 * MT, CP = 40;
  const size_t smem = 1024 + NSTAGE * SST + 16 * NSTAGE + 32 + NESC * ((TOKS * CP + 3) & ~3) * 4 + pmax * 8 + 128
                      + (size_t)NWR * WSK * NT * 32 * 16;
  auto kern = sk2_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,true,false,1,1,__nv_bfloat16,PK>;
  cudaFuncAttributes fa = {};
  int ast = int(cudaFuncGetAttributes(&fa, kern));
  int setup = int(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (query) {
    int blocks = 0;
    int ost = int(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, 256, smem));
    return {ast, setup, ost, fa.numRegs, (int64_t)fa.localSizeBytes, (int64_t)smem, blocks, 256, 256};
  }
  if (ast || setup) return {ast ? ast : setup};
  CUtensorMap map;
  int rc = make_xmap(&map, (void*)xp, m, PK ? m : TOKR, WSK * UPW);
  if (rc) return {rc};
  kern<<<256,256,smem,(cudaStream_t)stream>>>(map,(const uint8_t*)wp,(const __nv_bfloat16*)xp,
       (__nv_bfloat16*)op,(const int2*)ep,pmax,base4,m,8192,1024);
  return {int(cudaGetLastError())};
}
}
std::vector<int64_t> vjeuxother_launch(int id,uint64_t wp,uint64_t xp,uint64_t op,uint64_t ep,int pmax,
                                uint32_t base4,int m,uint64_t stream,bool query) {
  if(id == 1) {
    if (m < 17 || m > 32) return {-95};
    return m < 32 ? nov1_vjeuxother::launch_t<32,2,true>(wp,xp,op,ep,pmax,base4,m,stream,query)
                  : nov1_vjeuxother::launch_t<32,2,false>(wp,xp,op,ep,pmax,base4,m,stream,query);
  }
  return {-99};
}
'''

def vjeuxother_exponent_window(e71):
    hist = torch.bincount(e71.flatten(), minlength=VJEUXOTHER_EXPONENT_VALUES)
    win = torch.stack([hist[b:b + VJEUXOTHER_EXPONENT_WINDOW].sum() for b in range(VJEUXOTHER_EXPONENT_VALUES - VJEUXOTHER_EXPONENT_WINDOW + 1)])
    base = int(win.argmax())
    return (base, (e71 - base).clamp(0, VJEUXOTHER_EXPONENT_WINDOW - 1))

def vjeuxother_escapes(e71, base):
    return (e71 < base) | (e71 > base + VJEUXOTHER_EXPONENT_WINDOW - 1)

def vjeuxother_sk2_tileunits(w):
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def vjeuxother_sk2_compress(w):
    n, k = w.shape
    tu = vjeuxother_sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
    hi = bits >> 8
    low = bits & 255
    e71 = hi & 127
    sign = hi >> 7
    base, o = vjeuxother_exponent_window(e71)
    code = sign << 3 | o
    esc = vjeuxother_escapes(e71, base)
    if int(esc.sum()) > n * k // VJEUXOTHER_MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = (n // 8, k // 64)
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | c8[..., 4:8] << 4
    w1 = c8[..., 8:12] | c8[..., 12:16] << 4
    codes = torch.cat([w0, w1], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    dec_bits = ((sign << 7 | base + o) << 8 | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool((wdec + delta == wtrue).all()):
        return None
    lane, v = (idx[:, 2], idx[:, 3])
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * (v >> 1 & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 65535).contiguous()
    return {'packed': packed, 'base4': base * VJEUXOTHER_BASE4_REPLICATE, 'rows': rows, 'cols': cols, 'wbits': wbits}

def vjeuxother_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + w // WSK * NT + nt
    unit = s * ups + w % WSK * UPW + uu
    return tub[tile, unit].contiguous()

def vjeuxother_sk2_table(comp, n_cfg, R):
    dev = comp['rows'].device
    rows, cols, delta = (comp['rows'], comp['cols'], comp['wbits'])
    keep = rows < n_cfg
    rows, cols, delta = (rows[keep], cols[keep], delta[keep])
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, delta = (cta[order], rows[order], cols[order], delta[order])
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (rows % R << 16 | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return (tab.contiguous(), pmax)
VJEUXOTHER_CPP = '#include <vector>\n#include <stdint.h>\n#include <pybind11/stl.h>\nstd::vector<int64_t> vjeuxother_launch(int,uint64_t,uint64_t,uint64_t,uint64_t,int,uint32_t,int,uint64_t,bool);\n'

def vjeuxother_build():
    return load_inline('bf16_o_sk2o32_' + hashlib.sha256((VJEUXOTHER_CPP + VJEUXOTHER_CUDA + str(_O32_SK2)).encode()).hexdigest()[:12], VJEUXOTHER_CPP, cuda_sources=VJEUXOTHER_CUDA, functions=['vjeuxother_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, extra_cuda_cflags=['-O3', '-std=c++20', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'])

def vjeuxother_pack(w):
    if w.dtype != torch.bfloat16 or tuple(w.shape) != (8192, 1024):
        return None
    rows = sk2ep_lane_runs(8192, 32, 2, w.device)
    comp = vjeuxother_sk2_compress(w[rows].contiguous())
    if comp is None:
        return None
    p = comp['packed']
    lo = p[..., :512].reshape(1024, 16, 32, 16).to(torch.int32)
    cw = p[..., 512:].reshape(1024, 16, 32, 8).to(torch.int32)
    codes = torch.cat((cw[..., :4] & 15, cw[..., :4] >> 4, cw[..., 4:] & 15, cw[..., 4:] >> 4), -1)
    base = comp['base4'] & 255
    decoded = ((((codes >> 3) << 7) | (base + (codes & 7))) << 8) | lo
    restored = decoded.view(1024, 16, 8, 4, 4, 2, 2).permute(0, 2, 1, 4, 5, 3, 6).reshape(8192, 1024)
    restored[comp['rows'], comp['cols']] = comp['wbits']
    actual = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    assert torch.equal(restored[torch.argsort(rows)], actual), 'independent complete packed-weight reconstruction'
    table, pmax = vjeuxother_sk2_table(comp, 8192, 32)
    if pmax > 64:
        return None
    table, pmax = vjpool32_sk2_table_add_perm(table, pmax, torch.arange(8192, device=w.device), 32)
    stream = vjeuxother_sk2_stream(p, 8192, 32, 2, 2, 2, 2)
    return dict(stream=stream, table=table, pmax=pmax, base4=comp['base4'], escapes=comp['rows'].numel())

def vjeuxother_resources(ext, plan, m):
    return list(ext.vjeuxother_launch(1, 0, 0, 0, 0, plan['pmax'], plan['base4'], m, 0, True))

def vjeuxother_prepare(weights):
    ext = vjeuxother_build()
    plan = vjeuxother_pack(weights['o'])
    info = []
    if plan is not None:
        info = [vjeuxother_resources(ext, plan, m) for m in (17, 32)]
        if any(len(r) != 9 or any(r[:3]) or r[4] or r[6] < 2 for r in info):
            plan = None
    return {'ext': ext, 'plan': plan, 'resources': info}

def vjeuxother_run(x, layer, n, state):
    plan = state['plan']
    if plan is None or layer != 'o' or n != 8192 or x.ndim != 2:
        return None
    if (x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16
        or x.shape[1] != 1024 or x.device != plan['stream'].device or not 17 <= x.shape[0] <= 32):
        return None
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = state['ext'].vjeuxother_launch(1, plan['stream'].data_ptr(), x.data_ptr(), out.data_ptr(),
                                       plan['table'].data_ptr(), plan['pmax'], plan['base4'], x.shape[0],
                                       torch.cuda.current_stream().cuda_stream, False)[0]
    if rc:
        raise RuntimeError(f'vjeuxother launch failed: {rc}')
    return out



_sk2o32_previous_prepare = prepare
_sk2o32_previous_kernel_fn = kernel_fn


def _sk2o32_finish(ext, weights):
    plan = vjeuxother_pack(weights['o'])
    info = []
    if plan is not None:
        info = [vjeuxother_resources(ext, plan, m) for m in (17, 32)]
        if any(len(r) != 9 or any(r[:3]) or r[4] or r[6] < 2 for r in info):
            plan = None
    torch.cuda.empty_cache()
    return {'ext': ext, 'plan': plan, 'resources': info}


def prepare(weights):
    if not _O32_SK2:
        return _sk2o32_previous_prepare(weights)
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(vjeuxother_build)
        state = _sk2o32_previous_prepare(weights)
        ext = fut.result()
    state['sk2o32'] = _sk2o32_finish(ext, weights)
    return state


def kernel_fn(data, state):
    if _O32_SK2:
        cfg, x = data['config'], data['x']
        if cfg['layer'] == 'o' and 17 <= x.shape[0] <= 32:
            out = vjeuxother_run(x, cfg['layer'], cfg['n'], state['sk2o32'])
            if out is not None:
                return out
    return _sk2o32_previous_kernel_fn(data, state)



_NB_SCORED = frozenset((1, 8, 16, 32, 128, 256))
_NB_TABLE = {
    "qkv_gate": ((33, 255, "rs"),),
    "o": ((129, 215, "lin"),),
    "pooler": ((33, 224, "rs"),),
    "unpooler": ((33, 176, "rs"), (177, 239, "lin")),
}
_NB_GROUPS = ((48, 64, 80, 96), (112, 144, 160), (176, 192, 208), (224, 240, 256))
_NB_FL = 42999939


def _nb_route(layer, m):
    if m in _NB_SCORED:
        return None
    for lo, hi, route in _NB_TABLE.get(layer, ()):
        if lo <= m <= hi:
            return route
    return None


def _nb_source(nts):
    cases = "\n".join("    case %d: return rq_go<%d, 5, 1, 0, 0, 0, %d, 1>(p, x, out, (int)KS, (int)info);"
                      % (i, nt, _NB_FL) for i, nt in enumerate(nts))
    wg = "".join(_rqwg(n) for n in sorted(set(nts) | {16, 32, 128, 256})) + _rqss(128) + _rqss(256)
    return RQCU.replace("@@WGMMA@@", wg).replace("@@CASES@@", cases)


def _nb_build(nts):
    import hashlib
    src = _nb_source(nts)
    tag = "bf16_nearby_rs_" + hashlib.sha256((src + _LQ_CPP).encode()).hexdigest()[:12]
    return load_inline(tag, cpp_sources=_LQ_CPP, cuda_sources=src, functions=["rqrun"],
                       extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG",
                                          "--expt-relaxed-constexpr"])


def _nb_call(state, ext, i, p, x, out):
    return ext.rqrun(i, p["lay"], x, out, p["esc"], p["esc2"], p["cnt"], p["KS"], p["tab"], 0,
                     state["lq_prof"], state["lq_sink"], 0)


def _nb_validate(state, ext, i, p, w, m):
    dev, (n, K) = w.device, w.shape
    nch = (K + m - 1) // m
    eye = torch.zeros((nch, m, K), dtype=torch.bfloat16, device=dev)
    big = torch.empty((nch, m, n), dtype=torch.bfloat16, device=dev)
    r = torch.arange(K, device=dev)
    eye.view(nch * m, K)[r, r] = 8.0
    for c in range(nch):
        rc = _nb_call(state, ext, i, p, eye[c], big[c])
        if rc != 0:
            return False, "launch rc %d" % rc
    if not torch.equal(big.view(nch * m, n)[:K], (w.t() * 8.0).to(torch.bfloat16)):
        return False, "one-hot mismatch"
    del eye, big
    g = torch.Generator(device=dev).manual_seed(5133 + m)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    errs = []
    for dist in ("normal", "outliers"):
        x = torch.randn((m, K), generator=g, device=dev)
        if dist == "outliers":
            x[:, torch.randperm(K, generator=g, device=dev)[: K // 100]] *= 30
        x = x.to(torch.bfloat16)
        rc = _nb_call(state, ext, i, p, x, out)
        if rc != 0:
            return False, "launch rc %d" % rc
        ref = x.double() @ w.double().t()
        errs.append(float((out.double() - ref).norm() / ref.norm()))
    torch.cuda.synchronize()
    return all(e < 5e-3 for e in errs) and int(p["cnt"].abs().sum()) == 0, errs


_nb_previous_prepare = prepare
_nb_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build(gi):
        try:
            box[gi] = _nb_build(_NB_GROUPS[gi])
        except Exception as e:
            box[gi] = e
    ths = [_lq_threading.Thread(target=build, args=(gi,), daemon=True) for gi in range(len(_NB_GROUPS))]
    for th in ths:
        th.start()
    state = _nb_previous_prepare(weights)
    for th in ths:
        th.join()
    fit = {}
    for layer, p in state.get("lq", {}).items():
        hi = max((h for _, h, r in _NB_TABLE.get(layer, ()) if r == "rs"), default=0)
        if not hi or not p["esc2"].numel() or p["i"] != 0:
            continue
        cands = [(128, state["lq_ext"], 0)]
        for gi, nts in enumerate(_NB_GROUPS):
            ext = box.get(gi)
            if not hasattr(ext, "rqrun"):
                print("[nearby] rs group %s unavailable: %s" % (nts, ext))
                continue
            cands += [(nt, ext, i) for i, nt in enumerate(nts) if nt - 15 <= hi]
        fit[layer] = {}
        for nt, ext, i in cands:
            try:
                ok, info = _nb_validate(state, ext, i, p, state[layer], nt - 15)
            except Exception as e:
                ok, info = False, str(e)
            if ok:
                fit[layer][nt] = (ext, i)
            else:
                print("[nearby] rs%d %s validation failed: %s" % (nt, layer, info))
        print("[nearby] %s rs tiles %s" % (layer, sorted(fit[layer])))
    state["nb_fit"] = fit
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    layer, n, m = cfg["layer"], cfg["n"], x.shape[0]
    route = _nb_route(layer, m)
    if route == "rs":
        f = state["nb_fit"].get(layer)
        p = state.get("lq", {}).get(layer)
        nts = [nt for nt in f if nt >= m] if f else ()
        if (nts and p["n"] == n and x.dtype == torch.bfloat16 and x.is_cuda and x.ndim == 2 and x.is_contiguous()
                and x.data_ptr() % 16 == 0 and x.shape[1] == p["lay"].shape[1] * 64):
            ext, i = f[min(nts)]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            if _nb_call(state, ext, i, p, x, out) == 0:
                return out
        route = "lin"
    if route == "lin":
        return torch.nn.functional.linear(x, state[layer][:n])
    return _nb_previous_kernel_fn(data, state)


_G161_SCORED = frozenset((1, 8, 16, 32, 128, 256))
_G161_FL = 42999939
_G161_TABLE = {
    "qkv_gate": ((248, 255, ("lt", False, (66, 124, 35, 1, 0, 0, 11, 0))),
                 (257, 300, "rs")),
    "o": ((161, 164, ("lt", False, (66, 33, 35, 1, 0, 0, 12, 5))),
          (177, 192, ("lt", True, (66, 33, 35, 1, 0, 0, 11, 5)))),
    "pooler": ((257, 300, "rs"),),
    "unpooler": ((176, 192, ("lt", True, (66, 33, 35, 1, 0, 0, 11, 5))),
                 (208, 208, ("lt", True, (66, 21, 35, 1, 0, 0, 11, 4))),
                 (224, 224, ("lt", True, (66, 21, 35, 1, 0, 0, 11, 4)))),
}
_G161_GROUPS = ((272, 288, 304),)


def _g161_route(layer, m):
    if m in _G161_SCORED:
        return None
    for lo, hi, route in _G161_TABLE.get(layer, ()):
        if lo <= m <= hi:
            return route
    return None


_G161_TT = 1 << 30
_G161_TT_EDITS = (
    ("constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;",
     "constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;\n"
     "  static_assert(!(FL & 1073741824) || (!EARLY && !ESPLIT && !(FL & 65536) && !HALF && !(FL & 12) && !WK && PRB == 0 &&"
     " MS == 1 && NT % 16 == 0 && NT / 2 <= 256), \"g161 TT: plain full-output variants only\");"),
    ("          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);\n"
     "          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);\n",
     "          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);\n"
     "          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);\n"
     "          if constexpr ((FL & 1073741824) != 0) {  // g161 TT: second token half (x map box = NT / 2 rows)\n"
     "            if (HINT) rq_tileh(xring + slot * XBS + j * XB + (NT / 2) * 128, &tx, (s0 + s + j) * 64, NT / 2, full + 8 * slot, pol);\n"
     "            else rq_tile(xring + slot * XBS + j * XB + (NT / 2) * 128, &tx, (s0 + s + j) * 64, NT / 2, full + 8 * slot);\n"
     "          }\n"),
    ("for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);",
     "for (int q = 0; q < 4; q++) {\n"
     "        if constexpr ((FL & 1073741824) != 0) {  // g161 TT: tokens 0..NT/2-1 -> D[0..NT/4), NT/2..NT-1 -> D[NT/4..NT/2)\n"
     "          rq_wgmma<NT / 2>(*reinterpret_cast<float(*)[NT / 4]>(&D[0]), A[j] + 4 * q, d + 2 * q, (s | q) != 0);\n"
     "          rq_wgmma<NT / 2>(*reinterpret_cast<float(*)[NT / 4]>(&D[NT / 4]), A[j] + 4 * q, d + (uint64_t)((NT / 2) * 8) + 2 * q, (s | q) != 0);\n"
     "        } else {\n"
     "          rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);\n"
     "        }\n"
     "      }"),
    ('"r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");\n      asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");',
     '"r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");\n'
     '      if constexpr ((FL & 1073741824) != 0)  // g161 TT: second token half of the slab (out map box = NT / 2 rows)\n'
     '        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n"\n'
     '                     :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(NT / 2), "r"(slab + (NT / 2) * 128) : "memory");\n'
     '      asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");'),
    ("int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);",
     "int r = rq_map(&tx, x.data_ptr(), p.K, p.m, (FL & 1073741824) ? NT / 2 : NT);"),
    ("r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & 65536) ? NT / 2 : NT);",
     "r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & (65536 | 1073741824)) ? NT / 2 : NT);"),
)


def _g161_rqcu():
    src = RQCU
    for a, b in _G161_TT_EDITS:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    return src


def _g161_variant(nt):
    return (nt, 5, _G161_FL) if nt <= 256 else (nt, 4, _G161_FL | _G161_TT)


def _g161_source(nts):
    cases = "\n".join("    case %d: return rq_go<%d, %d, 1, 0, 0, 0, %d, 1>(p, x, out, (int)KS, (int)info);"
                      % ((i,) + _g161_variant(nt)) for i, nt in enumerate(nts))
    ns = {nt if nt <= 256 else nt // 2 for nt in nts} | {16, 32, 128, 256}
    wg = "".join(_rqwg(n) for n in sorted(ns)) + _rqss(128) + _rqss(256)
    return _g161_rqcu().replace("@@WGMMA@@", wg).replace("@@CASES@@", cases)


def _g161_build(nts):
    import hashlib
    src = _g161_source(nts)
    tag = "bf16_g161_rs_" + hashlib.sha256((src + _LQ_CPP).encode()).hexdigest()[:12]
    return load_inline(tag, cpp_sources=_LQ_CPP, cuda_sources=src, functions=["rqrun"],
                       extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG",
                                          "--expt-relaxed-constexpr"])


def _g161_call(state, ext, i, p, x, out):
    return ext.rqrun(i, p["lay"], x, out, p["esc"], p["esc2"], p["cnt"], p["KS"], p["tab"], 0,
                     state["lq_prof"], state["lq_sink"], 0)


def _g161_rs_validate(state, ext, i, p, w, m):
    dev, (n, K) = w.device, w.shape
    nch = (K + m - 1) // m
    eye = torch.zeros((nch, m, K), dtype=torch.bfloat16, device=dev)
    big = torch.empty((nch, m, n), dtype=torch.bfloat16, device=dev)
    r = torch.arange(K, device=dev)
    eye.view(nch * m, K)[r, r] = 8.0
    for c in range(nch):
        rc = _g161_call(state, ext, i, p, eye[c], big[c])
        if rc != 0:
            return False, "launch rc %d" % rc
    if not torch.equal(big.view(nch * m, n)[:K], (w.t() * 8.0).to(torch.bfloat16)):
        return False, "one-hot mismatch"
    del eye, big
    g = torch.Generator(device=dev).manual_seed(16100 + m)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    errs = []
    for dist in ("normal", "outliers"):
        x = torch.randn((m, K), generator=g, device=dev)
        if dist == "outliers":
            x[:, torch.randperm(K, generator=g, device=dev)[: K // 100]] *= 30
        x = x.to(torch.bfloat16)
        rc = _g161_call(state, ext, i, p, x, out)
        if rc != 0:
            return False, "launch rc %d" % rc
        ref = x.double() @ w.double().t()
        errs.append(float((out.double() - ref).norm() / ref.norm()))
    torch.cuda.synchronize()
    return all(e < 5e-3 for e in errs) and int(p["cnt"].abs().sum()) == 0, errs


def _g161_lt_check(state, layer, m, wt, cfg, onehot):
    w = state[layer]
    n, K = w.shape
    wv = state[layer + "_t"] if wt else w
    a = state["ext_lt"].lt_make(m, n, K, wt, wv.stride(0), torch.tensor(cfg, dtype=torch.int64))
    if not a.numel() or int(a[8]) > state["ltws"].numel():
        return None
    dev = w.device
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    g = torch.Generator(device=dev).manual_seed(16200 + m)
    x = torch.randn((m, K), generator=g, device=dev).to(torch.bfloat16)
    state["ext_lt"].lt_run(x, wv, out, state["ltws"], a, wt, n)
    ref = x.double() @ w.double().t()
    if not float((out.double() - ref).norm() / ref.norm()) < 5e-3:
        return None
    if onehot:
        r = torch.arange(K, device=dev)
        for c0 in range(0, K, m):
            c1 = min(K, c0 + m)
            x = torch.zeros((m, K), dtype=torch.bfloat16, device=dev)
            x[r[: c1 - c0], r[c0:c1]] = 8.0
            state["ext_lt"].lt_run(x, wv, out, state["ltws"], a, wt, n)
            if not torch.equal(out[: c1 - c0], (w[:, c0:c1].t() * 8.0).to(torch.bfloat16)):
                return None
    return a, wv


_g161_previous_prepare = prepare
_g161_previous_kernel_fn = kernel_fn


def prepare(weights):
    nts_all = sorted({nt for grp in _G161_GROUPS for nt in grp})
    box = {}

    def build(gi):
        try:
            box[gi] = _g161_build(_G161_GROUPS[gi])
        except Exception as e:
            box[gi] = e
    ths = [_lq_threading.Thread(target=build, args=(gi,), daemon=True) for gi in range(len(_G161_GROUPS))]
    for th in ths:
        th.start()
    state = _g161_previous_prepare(weights)
    for th in ths:
        th.join()
    for layer, rows in _G161_TABLE.items():
        if layer + "_t" not in state and any(isinstance(r, tuple) and r[1] for _, _, r in rows):
            state[layer + "_t"] = state[layer].t().contiguous()
    routes, fits = {}, {}
    for layer, rows in _G161_TABLE.items():
        n = state[layer].shape[0]
        fit = {}
        rs_ms = [m for lo, hi, r in rows if r == "rs" for m in range(lo, hi + 1) if m not in _G161_SCORED]
        p = state.get("lq", {}).get(layer)
        if rs_ms and p is not None and p["esc2"].numel() and p["i"] == 0:
            for gi, nts in enumerate(_G161_GROUPS):
                ext = box.get(gi)
                if not hasattr(ext, "rqrun"):
                    print("[g161] rs group %s unavailable: %s" % (nts, ext))
                    continue
                for i, nt in enumerate(nts):
                    need = [m for m in rs_ms if m <= nt and not any(m <= t < nt for t in nts_all)]
                    if not need:
                        continue
                    try:
                        ok, info = _g161_rs_validate(state, ext, i, p, state[layer], min(need))
                    except Exception as e:
                        ok, info = False, str(e)
                    if ok:
                        fit[nt] = (ext, i)
                    else:
                        print("[g161] rs%d %s validation failed: %s" % (nt, layer, info))
            print("[g161] %s rs tiles %s" % (layer, sorted(fit)))
        fits[layer] = fit
        checked = set()
        for lo, hi, r in rows:
            for m in range(lo, hi + 1):
                if m in _G161_SCORED:
                    continue
                rt = ("lin",)
                if r == "rs":
                    nts = [nt for nt in fit if nt >= m]
                    if nts:
                        rt = ("rs",) + fit[min(nts)] + (p,)
                elif r != "lin":
                    _, wt, cfg = r
                    key = (wt, tuple(cfg))
                    try:
                        got = _g161_lt_check(state, layer, m, wt, list(cfg), key not in checked)
                    except Exception as e:
                        print("[g161] lt %s m=%d error: %s" % (layer, m, e))
                        got = None
                    checked.add(key)
                    if got is not None:
                        rt = ("lt", got[0], got[1], wt)
                    else:
                        print("[g161] lt %s m=%d %s rejected -> lin" % (layer, m, list(cfg)))
                routes[(layer, m, n)] = rt
    torch.cuda.synchronize()
    state["g161"] = routes
    state["g161_fit"] = fits
    print("[g161] routes: %s" % ", ".join("%s %s" % (k, sum(1 for kk, v in routes.items() if v[0] == k))
                                          for k in ("rs", "lt", "lin")))
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    layer, n, m = cfg["layer"], cfg["n"], x.shape[0]
    rt = state.get("g161", {}).get((layer, m, n)) if 161 <= m <= 300 else None
    if rt is None:
        return _g161_previous_kernel_fn(data, state)
    if rt[0] == "rs":
        _, ext, i, p = rt
        if (x.dtype == torch.bfloat16 and x.is_cuda and x.ndim == 2 and x.is_contiguous() and x.data_ptr() % 16 == 0
                and x.shape[1] == p["lay"].shape[1] * 64):
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            if _g161_call(state, ext, i, p, x, out) == 0:
                return out
    elif rt[0] == "lt":
        _, a, wv, wt = rt
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext_lt"].lt_run(x.contiguous(), wv, out, state["ltws"], a, wt, n)
        return out
    return torch.nn.functional.linear(x, state[layer][:n])

E16_CPSSM_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define CPSSD __device__ __forceinline__

CPSSD int4 dd_cap2_b_cpssm_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

CPSSD uint4 dd_cap2_b_cpssm_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

CPSSD uint32_t dd_cap2_b_cpssm_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

CPSSD uint2 dd_cap2_b_cpssm_lde2(const uint32_t* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

CPSSD uint32_t dd_cap2_b_cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

CPSSD void dd_cap2_b_cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

CPSSD void dd_cap2_b_cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x5140u);
  a[1] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x7362u);
  a[2] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x5140u);
  a[3] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x7362u);
}


CPSSD void dd_cap2_b_cpssm_order_point(int m, void* p) {}

CPSSD uint32_t dd_cap2_b_cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

CPSSD uint32_t dd_cap2_b_cpssm_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

CPSSD uint32_t dd_cap2_b_cpssm_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

CPSSD void dd_cap2_b_cpssm_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

CPSSD void dd_cap2_b_cpssm_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

CPSSD void dd_cap2_b_cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

CPSSD void dd_cap2_b_cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

CPSSD bool dd_cap2_b_cpssm_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}



CPSSD void dd_cap2_b_cpssm_wait_bar(uint32_t bar) { while (!dd_cap2_b_cpssm_mbar_try(bar)) {} }

CPSSD void dd_cap2_b_cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

CPSSD float4 dd_cap2_b_cpssm_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

CPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
CPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }

template <int FMT> struct CpsSmFmt;
template <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
CPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < CpsSmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < CpsSmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      dd_cap2_b_cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      dd_cap2_b_cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      dd_cap2_b_cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      dd_cap2_b_cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

template <int NR>
CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

template <class Emit>
CPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  static_assert(DIAG == 0 && FMT <= 1 && RED == 0, "Only full-compute BF16 routes are enabled");
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = dd_cap2_b_cpssm_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        dd_cap2_b_cpssm_mbar_init(bar, 1);
        dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);
        dd_cap2_b_cpssm_fence_init();
      }
      dd_cap2_b_cpssm_cl_arrive();
    }

    uint2 my_e = make_uint2(0u, 0u);
    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde2(esc + ((size_t)gw * 32 + lane) * 2);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4* rawring = reinterpret_cast<int4*>(smem);
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0) {
        if (si < KU) {
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    dd_cap2_b_cpssm_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
        } else {
          if constexpr (CP > 0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if constexpr (CP > 0) stage_weights(si%CP,si+CP);
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
          if constexpr (C12) {
            static_assert(RT == 1 && NA == 1, "explain16: lane-local escapes assume RT 1, one A matrix");
            uint32_t e = my_e.x & 0xFFFFu;
            bool hit = ((e >> 12) & 15u) == (uint32_t)si && (e & 0x7Fu) != 0u;
            while (__any_sync(0xffffffffu, hit)) {
              const uint32_t xr = hit ? (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16) : 0u, reg = (e >> 8) & 15u;
#pragma unroll
              for (int r = 0; r < 16; ++r) A[0][r] ^= (reg == (uint32_t)r) ? xr : 0u;
              if (hit) { my_e.x = (my_e.x >> 16) | (my_e.y << 16); my_e.y >>= 16; }
              e = my_e.x & 0xFFFFu;
              hit = ((e >> 12) & 15u) == (uint32_t)si && (e & 0x7Fu) != 0u;
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) dd_cap2_b_cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          dd_cap2_b_cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) dd_cap2_b_cpssm_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + rawbytes);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
          if constexpr (RED == 2) {
            dd_cap2_b_cpssm_cl_wait();
            if (t < TV) {
              const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            dd_cap2_b_cpssm_cl_wait();
            const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
            dd_cap2_b_cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int dd_cap2_b_cpssm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    lc.numAttrs = 2;
  }
  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
  if (query == 4) return (int)sm;
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""


def e16_build():
    cases = []
    for i, inst in enumerate(_E16_INSTANCES):
        args = ", ".join(map(str, inst))
        cases.append(f"case {i}: return dd_cap2_b_cpssm_launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);")
    src = E16_CPSSM_CUDA.replace("@@CASES@@", "\n".join(cases))
    name = "bf16_explain16_cps_" + hashlib.sha256(src.encode()).hexdigest()[:12]
    return load_inline(name, dd_decodediet_CPSSM_CPP, cuda_sources=src, functions=["dd_cap2_b_cpssm_launch"],
                       extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


_E16_INSTANCES = [inst + (2,) for inst, cfg in _PUBLIC16_ROUTES.values()]
_E16_LAYERS = ('pooler',)


def _e16_tile_map(device):
    idx = torch.arange(16 * 64, device=device, dtype=torch.int64).view(16, 64)
    return idx.view(1, 2, 8, 1, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(32, 32)


def e16_plan(w, inst, cfg):
    wr, wk, ku, s = cfg
    rt = inst[2]
    if s != 1 or rt != 1 or ku > 16:
        return None
    packed = dd_decodediet_dd_cap2_b_cpssm_pack_format(w, 1)
    if packed is None:
        return None
    sp = dd_decodediet_dd_cap2_b_cpssm_stream(packed, rt, wr, wk, ku, s)
    if sp is None:
        return None
    n, k = w.shape
    nw = wr * wk
    gx = n // (wr * 16)
    er, ec, el, ev, x7, half = packed["esc"]
    if bool((half != 0).any()):
        return None
    bx, wri = er // wr, er % wr
    wki, si = ec // ku, ec % ku
    gw = bx * nw + wki * wr + wri
    ent = (si << 12) | ((ev // 2) << 8) | ((ev % 2) << 7) | x7.to(torch.int64)
    key = (gw * 32 + el) * 16 + si
    order = torch.argsort(key)
    lane_id, ent = (gw * 32 + el)[order], ent[order]
    rank = torch.arange(len(lane_id), device=w.device) - torch.searchsorted(lane_id, lane_id)
    if len(lane_id) and int(rank.max()) >= 4:
        return None
    lo = torch.zeros(gx * nw * 32, dtype=torch.int64, device=w.device)
    hi = torch.zeros(gx * nw * 32, dtype=torch.int64, device=w.device)
    lo.index_add_(0, lane_id[rank < 2], ent[rank < 2] << (16 * rank[rank < 2]))
    hi.index_add_(0, lane_id[rank >= 2], ent[rank >= 2] << (16 * (rank[rank >= 2] - 2)))
    words = torch.stack((lo, hi), 1).view(-1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()
    ue = dd_decodediet_dd_cap2_b_cpssm_units(w)[er, ec, el, ev].to(torch.int64)
    clamped = (ue & 0x80FF) | ((int(packed["t01"]) & 255) << 8)
    if not torch.equal(clamped ^ (x7.to(torch.int64) << 8), ue):
        return None
    tile = _e16_tile_map(w.device)[el, ev]
    col = ec * 64 + tile % 64
    return {"wp": sp["wp"], "esc": words, "t01": sp["t01"], "u01": sp["u01"], "fmt": 1, "n_esc": int(len(lane_id)),
            "max_warp_esc": int(torch.bincount(gw).max()) if len(gw) else 0, "max_lane_esc": int(rank.max()) + 1 if len(rank) else 0,
            "esc_cols": col.unique()}


def e16_plans(ext, weights):
    st = {"ext": ext, "plans": {}}
    for i, (layer, (inst, cfg)) in enumerate(_PUBLIC16_ROUTES.items()):
        if layer not in _E16_LAYERS:
            continue
        w = weights[layer]
        if w.dtype != torch.bfloat16 or tuple(w.shape) != (inst[8], inst[9]):
            continue
        sp = e16_plan(w, inst, cfg)
        if sp is not None:
            sp.update(inst_id=i, cfg=cfg, n=inst[8], k=inst[9])
            st["plans"][layer] = sp
    return st


def e16_run(x, layer, n, state):
    sp = state["plans"].get(layer)
    if (sp is None or x.ndim != 2 or not 9 <= x.shape[0] <= 16 or n != sp["n"]
            or x.shape[1] != sp["k"] or x.dtype != torch.bfloat16 or not x.is_cuda
            or not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp["wp"].device):
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = dd_decodediet_dd_cap2_b_cpssm_launch_raw(state["ext"], sp["inst_id"], sp, x, out, n, sp["cfg"])
    if rc:
        raise RuntimeError(f"explain16 public16 launch failed: {rc}")
    return out


_e16_previous_prepare = prepare
_e16_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = e16_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _e16_previous_prepare(weights)
    th.join()
    state["e16"] = None
    if "ext" in box:
        try:
            state["e16"] = e16_plans(box["ext"], weights)
        except Exception as e:
            print("[explain16] plan failed:", e)
    else:
        print("[explain16] build failed:", box.get("err"))
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    layer, m = cfg["layer"], x.shape[0]
    if layer in _E16_LAYERS and 9 <= m <= 16 and state.get("e16") is not None:
        out = e16_run(x, layer, cfg["n"], state["e16"])
        if out is not None:
            return out
    return _e16_previous_kernel_fn(data, state)




_P8DEEP_OPT = 64
_P8DEEP_PATCHES = (
    (
        """\
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
""",
        """\
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    static_assert(!(OPT & 64) || (ST == 1 && (OPT & 2)), "OPT 64: ST 1 with x at use");
    uint4 xq[MT][2];
    if constexpr ((OPT & 64) != 0) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K;
        xq[n][0] = public_p8_ldx(xp);
        xq[n][1] = public_p8_ldx(xp + 8);
      }
    }
""",
    ),
    (
        """\
            } else if constexpr (OPT & 2) {
""",
        """\
            } else if constexpr ((OPT & 64) != 0) {
              b[n][0] = xq[n][0].x; b[n][1] = xq[n][0].y; b[n][2] = xq[n][0].z; b[n][3] = xq[n][0].w;
              b[n][4] = xq[n][1].x; b[n][5] = xq[n][1].y; b[n][6] = xq[n][1].z; b[n][7] = xq[n][1].w;
            } else if constexpr (OPT & 2) {
""",
    ),
    (
        """\
                  if constexpr (HILO) public_p8_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
""",
        """\
                  if constexpr (HILO) public_p8_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
          if constexpr ((OPT & 64) != 0) {
            if (si + 1 < KU) {
#pragma unroll
              for (int n = 0; n < MT; ++n) {
                const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + (si + 1) * 64;
                xq[n][0] = public_p8_ldx(xp);
                xq[n][1] = public_p8_ldx(xp + 8);
              }
            }
          }
""",
    ),
)


def p8deep_source():
    src = PUBLIC_P8_CUDA_TEMPLATE
    for old, new in _P8DEEP_PATCHES:
        if src.count(old) != 1:
            return None
        src = src.replace(old, new)
    return src


def p8deep_build():
    template = p8deep_source()
    if template is None:
        raise RuntimeError("p8deep: public_p8 template anchors moved")
    inst = _PUBLIC_POOL8_INST[:14] + (_PUBLIC_POOL8_INST[14] | _P8DEEP_OPT,)
    instances = [inst, (0,) + inst[1:]]
    cases = []
    for i, it in enumerate(instances):
        args = ", ".join(str(v) for v in it)
        cases.append(f"    case {i}: return public_p8_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);")
    src = template.replace("@@CASES@@", "\n".join(cases))
    name = "bf16_p8deep_xn_" + hashlib.sha256((src + PUBLIC_P8_CPP).encode()).hexdigest()[:12]
    return load_inline(name, PUBLIC_P8_CPP, cuda_sources=src, functions=["public_p8_launch", "public_p8_router_launch"],
                       extra_cuda_cflags=["-O3", "-lineinfo"], no_implicit_headers=True,
                       with_pytorch_error_handling=False, verbose=False)


_p8deep_previous_prepare = prepare
_p8deep_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = p8deep_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _p8deep_previous_prepare(weights)
    th.join()
    state["p8deep"] = None
    pool = state.get("public_pool8")
    if "ext" in box and pool is not None and pool.get("plan") is not None:
        state["p8deep"] = {"ext": box["ext"], "plan": pool["plan"]}
    elif "ext" not in box:
        print("[p8deep] build failed:", box.get("err"))
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    if cfg["layer"] == "pooler" and 1 <= x.shape[0] <= 8 and state.get("p8deep") is not None:
        out = public_pool8_run(x, cfg["n"], state["p8deep"])
        if out is not None:
            return out
    return _p8deep_previous_kernel_fn(data, state)


_C11_CUDA = r"""
//
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

#define CD __device__ __forceinline__

CD int4 c11_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
CD uint2 c11_ldw2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
CD uint32_t c11_ldw1(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
CD uint32_t c11_ldp(const uint32_t* p, uint32_t ok) {
  uint32_t v = 0;
  asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %2, 0;\n@q ld.global.nc.L1::no_allocate.u32 %0, [%1];\n}\n"
               : "+r"(v) : "l"(p), "r"(ok));
  return v;
}
CD uint4 c11_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
CD uint32_t c11_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
CD uint32_t c11_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
template <int N>
CD uint32_t c11_rotl(uint32_t a) {
  if constexpr (N == 0) return a;
  else if constexpr (N > 0) return __funnelshift_l(a, a, N);
  else return __funnelshift_r(a, a, -N);
}
CD uint32_t c11_merge_n(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, 0x44444444, 0x72;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
CD uint32_t c11_sel(uint32_t a, uint32_t b, uint32_t m) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(m));
  return d;
}
CD void c11_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
CD void c11_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = c11_prmt(L0, low_high, 0x5140u);
  a[1] = c11_prmt(L0, low_high, 0x7362u);
  a[2] = c11_prmt(L1, high_high, 0x5140u);
  a[3] = c11_prmt(L1, high_high, 0x7362u);
}
CD void c11_patch(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
CD void c11_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

CD uint32_t c11_build_r(uint32_t p, uint32_t base, uint32_t lt, uint32_t lb) {
  const uint32_t b0 = __shfl_sync(0xffffffffu, p, base), b1 = __shfl_sync(0xffffffffu, p, base + 1u);
  const uint32_t s5 = 5u * ((uint32_t)__popc(b0 & lt) + 2u * (uint32_t)__popc(b1 & lt));
  const uint32_t wi = base + 2u + (s5 >> 5);
  const uint32_t lo = __shfl_sync(0xffffffffu, p, wi), hi = __shfl_sync(0xffffffffu, p, wi + 1u);
  const uint32_t win = __funnelshift_r(lo, hi, s5);
  const uint32_t r0 = (b0 | b1) & lb ? 1u << (win & 31u) : 0u;
  const uint32_t r1 = b1 & lb ? 1u << ((win >> 5) & 31u) : 0u;
  const uint32_t r2 = b0 & b1 & lb ? 1u << ((win >> 10) & 31u) : 0u;
  return r0 | r1 | r2;
}
CD uint32_t c11_nwords(uint32_t p, uint32_t base) {
  const uint32_t b0 = __shfl_sync(0xffffffffu, p, base), b1 = __shfl_sync(0xffffffffu, p, base + 1u);
  return 2u + ((5u * ((uint32_t)__popc(b0) + 2u * (uint32_t)__popc(b1)) + 31u) >> 5);
}
constexpr int C11_N = 4096, C11_K = 8192, C11_WR = 2, C11_WK = 16, C11_KU = 8, C11_NW = 32, C11_NT = 1024;
constexpr int C11_GRID = C11_N / (C11_WR * 16);
constexpr int C11_G = C11_GRID * C11_NW;

template <int FMT, int DIAG>
__global__ void __launch_bounds__(C11_NT) c11_gemv(const int4* __restrict__ wp, const uint32_t* __restrict__ pay,
                                                    const uint32_t* __restrict__ poff,
                                                    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                    const uint32_t* __restrict__ esc, int m, uint32_t T0, float oscale) {
  constexpr int N = C11_N, K = C11_K, WR = C11_WR, KU = C11_KU, NW = C11_NW, G = C11_G;
  constexpr bool S11 = FMT == 1;
  constexpr bool RO = DIAG & 1, NOFLIP = DIAG & 2, NOAPPLY = DIAG & 4, NOMMA = DIAG & 8;
  constexpr bool MAPLATE = (DIAG & 16) != 0;
  constexpr bool PAYLATE = (DIAG & 64) != 0;
  constexpr bool HEAD24 = (DIAG & 32) != 0;
  constexpr bool PAY = S11 && !NOFLIP;
  constexpr int UB = S11 ? 1408 : 1536;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gw = blockIdx.x * NW + warp;
  const int wk = warp / WR;
  const int c0 = wk * KU;
  uint32_t lt;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
  const uint32_t lb = 1u << lane;

  const char* wq = reinterpret_cast<const char*>(wp) + (size_t)gw * UB;
  constexpr size_t SSTR = (size_t)G * UB;
  const uint32_t* payl = pay + lane;
  const __nv_bfloat16* xrow = x + (size_t)min(lane >> 2, m - 1) * K + (size_t)c0 * 64 + (lane & 3) * 16;

  int4 w0, w1, wc;
  auto ldW = [&](int si) {
    const char* b = wq;
    wq += SSTR;
    w0 = c11_ldw(reinterpret_cast<const int4*>(b) + lane);
    w1 = c11_ldw(reinterpret_cast<const int4*>(b) + 32 + lane);
    if constexpr (S11) {
      const uint2 c2 = c11_ldw2(reinterpret_cast<const uint2*>(b + 1024) + lane);
      wc.x = (int)c2.x; wc.y = (int)c2.y;
      wc.z = (int)c11_ldw1(reinterpret_cast<const uint32_t*>(b + 1280) + lane);
      wc.w = 0;
    } else {
      wc = c11_ldw(reinterpret_cast<const int4*>(b) + 64 + lane);
    }
  };

  ldW(0);
  const uint32_t my_e = (RO && !S11) || (NOFLIP && !S11) ? 0xFFFFFFFFu
                        : (NOFLIP ? 0xFFFFFFFFu
                           : (S11 && HEAD24 ? c11_ldp(esc + (size_t)gw * 32 + lane, lane < 24 ? 1u : 0u) | (lane < 24 ? 0u : 0xFFFFFFFFu)
                                            : c11_lde(esc + (size_t)gw * 32 + lane)));
  const uint32_t my_off = PAY ? c11_ldp(poff + (size_t)gw * 8 + (lane & 7), 1u) : 0u;
  auto ldP = [&](int si) -> uint32_t {
    if constexpr (PAY) {
      const uint32_t o = __shfl_sync(0xffffffffu, my_off, si & 7);
      return c11_ldp(payl + (o >> 6), ((uint32_t)lane < (o & 63u)) & (si < KU) ? 1u : 0u);
    } else {
      return 0u;
    }
  };
  uint4 xq[2];
  if constexpr (!RO) {
    xq[0] = c11_ldx(xrow);
    xq[1] = c11_ldx(xrow + 8);
  }
  uint32_t pcur = 0, pbase = 0, R = 0, rbase = 0;
  if constexpr (PAY) {
    const uint32_t n0 = c11_nwords(my_e, 0u);
    rbase = n0 + c11_nwords(my_e, n0);
    if constexpr (!RO) R = c11_build_r(my_e, 0u, lt, lb);
    else R = my_e;
    pcur = my_e;
    pbase = n0;
  }
  const uint32_t ecap = S11 ? 32u - rbase : 32u;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t fold = 0;
  uint32_t nxt = (RO || NOFLIP) ? 0xFFFFFFFFu : __shfl_sync(0xffffffffu, my_e, rbase);
  uint32_t pnext = 0;
  int ep = 0;

#pragma unroll 1
  for (int si = 0; si < KU; ++si) {
    if constexpr (RO) {
      fold ^= (uint32_t)(w0.x ^ w0.y ^ w0.z ^ w0.w ^ w1.x ^ w1.y ^ w1.z ^ w1.w ^ wc.x ^ wc.y ^ wc.z ^ wc.w);
      if (si + 1 < KU) ldW(si + 1);
      if constexpr (PAY) {
        fold ^= pcur;
        pcur = pnext;
        pnext = ldP(si + 2);
      }
      continue;
    } else {
      uint32_t b[8];
      b[0] = xq[0].x; b[1] = xq[0].y; b[2] = xq[0].z; b[3] = xq[0].w;
      b[4] = xq[1].x; b[5] = xq[1].y; b[6] = xq[1].z; b[7] = xq[1].w;
      uint32_t A[16];
      if constexpr (S11) {
        uint32_t c0w = (uint32_t)wc.x, c1w = (uint32_t)wc.y, c2w = (uint32_t)wc.z;
        uint32_t c3w = c11_sel(c1w >> 1, c0w >> 2, 0x11111111u);
        c3w = c11_sel(c3w, c2w << 1, 0x88888888u);
        const uint32_t Rf = (NOFLIP || NOAPPLY) ? 0u : R;
        c0w = c11_merge_n(c0w, c11_rotl<2>(Rf));
        c1w = c11_merge_n(c1w, c11_rotl<1>(Rf));
        c2w = c11_merge_n(c2w, Rf);
        c3w = c11_merge_n(c3w, c11_rotl<-1>(Rf));
        c11_dec((uint32_t)w0.x, (uint32_t)w0.y, c0w, T0, A + 0);
        c11_dec((uint32_t)w0.z, (uint32_t)w0.w, c1w, T0, A + 4);
        c11_dec((uint32_t)w1.x, (uint32_t)w1.y, c2w, T0, A + 8);
        c11_dec((uint32_t)w1.z, (uint32_t)w1.w, c3w, T0, A + 12);
      } else {
        c11_dec((uint32_t)w0.x, (uint32_t)w0.y, (uint32_t)wc.x, T0, A + 0);
        c11_dec((uint32_t)w0.z, (uint32_t)w0.w, (uint32_t)wc.y, T0, A + 4);
        c11_dec((uint32_t)w1.x, (uint32_t)w1.y, (uint32_t)wc.z, T0, A + 8);
        c11_dec((uint32_t)w1.z, (uint32_t)w1.w, (uint32_t)wc.w, T0, A + 12);
      }
      if (si + 1 < KU) ldW(si + 1);
      if constexpr (PAY) {
        if constexpr (!PAYLATE) {
          if (si + 2 < KU) pnext = ldP(si + 2);
        }
        if constexpr (!MAPLATE) {
          const uint32_t Rb = (si + 1 < KU) ? c11_build_r(pcur, pbase, lt, lb) : 0u;
          if constexpr (NOAPPLY) fold ^= Rb;
          R = Rb;
        }
      }
      if constexpr (!NOFLIP) {
        if ((nxt >> 18) == (uint32_t)si) {
          do {
            if (lane == (int)((nxt >> 13) & 31u)) c11_patch(A, nxt);
            ++ep;
            nxt = (uint32_t)ep < ecap ? __shfl_sync(0xffffffffu, my_e, rbase + ep) : 0xFFFFFFFFu;
          } while ((nxt >> 18) == (uint32_t)si);
        }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if constexpr (NOMMA) fold ^= A[4 * q] ^ A[4 * q + 1] ^ A[4 * q + 2] ^ A[4 * q + 3] ^ b[2 * q] ^ b[2 * q + 1];
        else c11_mma(acc, A + 4 * q, b[2 * q], b[2 * q + 1]);
      }
      if (si + 1 < KU) {
        xq[0] = c11_ldx(xrow + (si + 1) * 64);
        xq[1] = c11_ldx(xrow + (si + 1) * 64 + 8);
      }
      if constexpr (PAY) {
        if constexpr (PAYLATE) {
          if (si + 2 < KU) pnext = ldP(si + 2);
        }
        if constexpr (MAPLATE) {
          const uint32_t Rb = (si + 1 < KU) ? c11_build_r(pcur, pbase, lt, lb) : 0u;
          if constexpr (NOAPPLY) fold ^= Rb;
          R = Rb;
        }
        pcur = pnext;
        pbase = 0;
      }
    }
  }

  if constexpr (RO || NOMMA) {
    acc[0] = __uint_as_float(fold & 0x3fffffffu);
  }
  if constexpr (RO) {
    if ((fold ^ R ^ pcur ^ my_e) == 0x9e3779b9u) out[0] = __float2bfloat16_rn(1.f);
    return;
  }
  if constexpr (NOAPPLY) {
    if (fold == 0x9e3779b9u) out[1] = __float2bfloat16_rn(1.f);
  }
  float4* part = reinterpret_cast<float4*>(smem);
  constexpr int NI = WR * 32;
  const int row0 = blockIdx.x * WR * 16;
  part[warp * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  for (int idx = tid; idx < NI; idx += C11_NT) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int p = 0; p < C11_WK; ++p) c11_add4(v, part[p * NI + idx]);
    const int ln = idx & 31, tile = idx >> 5;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c] * oscale);
    }
  }
}

template <int FMT, int DIAG>
static int c11_launch_t(int64_t wp, int64_t pay, int64_t poff, int64_t x, int64_t out, int64_t esc, int m, int64_t t0,
                        double oscale, int64_t stream, int query) {
  auto kern = c11_gemv<FMT, DIAG>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)(fa.localSizeBytes < 999 ? fa.localSizeBytes : 999);
  }
  if (m < 1 || m > 8) return -5;
  const int sm = C11_NW * 32 * 16;
  kern<<<C11_GRID, C11_NT, sm, (cudaStream_t)stream>>>(
      reinterpret_cast<const int4*>(wp), reinterpret_cast<const uint32_t*>(pay), reinterpret_cast<const uint32_t*>(poff),
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out),
      reinterpret_cast<const uint32_t*>(esc), m, (uint32_t)(t0 & 0xffffffff), (float)oscale);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int c11_launch(int inst, int64_t wp, int64_t pay, int64_t poff, int64_t x, int64_t out, int64_t esc, int m, int64_t t0,
               double oscale, int64_t stream, int query) {
  switch (inst) {
    case 0: return c11_launch_t<1, 0>(wp, pay, poff, x, out, esc, m, t0, oscale, stream, query);
    case 1: return c11_launch_t<1, 16>(wp, pay, poff, x, out, esc, m, t0, oscale, stream, query);
    default: return -99;
  }
}

"""
_C11_EARLY_MAX_M = 3
_C11_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\nint c11_launch(int inst, int64_t wp, int64_t pay, "
            "int64_t poff, int64_t x, int64_t out, int64_t esc, int m, int64_t t0, double oscale, int64_t stream, "
            "int query);\n")


_c11_N, _c11_K, _c11_WR, _c11_WK, _c11_KU, _c11_NW = 4096, 8192, 2, 16, 8, 32
_c11_GX = _c11_N // (_c11_WR * 16)
_c11_G = _c11_GX * _c11_NW
_c11_NIB = (0, 8, 16, 24, 4, 12, 20, 28)
_c11_SPOS = (7, 15, 23, 31, 11, 19, 27, 3)
_c11_NIBIDX = tuple(n // 4 for n in _c11_NIB)
_c11_HEAD_W = 24


def _c11_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)


def _c11_record_index(dev):
    si = torch.arange(_c11_KU, device=dev).view(_c11_KU, 1)
    gw = torch.arange(_c11_G, device=dev).view(1, _c11_G)
    cta, warp = gw // _c11_NW, gw % _c11_NW
    wri, wki = warp % _c11_WR, warp // _c11_WR
    tile = cta * _c11_WR + wri
    chunk = wki * _c11_KU + si
    return tile.expand(_c11_KU, _c11_G), chunk.expand(_c11_KU, _c11_G)


def _c11_to_i32(v):
    v = v.to(torch.int64) & 0xFFFFFFFF
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def _c11_choose(eh):
    hist = torch.bincount(eh.flatten(), minlength=128).double()
    best = None
    for b in range(0, 121):
        nrm = hist[b + 4:b + 8].sum()
        flp = hist[b:b + 4].sum()
        rare = hist.sum() - nrm - flp
        score = float(flp + 50 * rare)
        if best is None or score < best[0]:
            best = (score, b, float(flp), float(rare))
    return best[1], best[2], best[3]


def _c11_pack_s11(w, sc=None):
    if w.dtype != torch.bfloat16 or not w.is_cuda or tuple(w.shape) != (_c11_N, _c11_K):
        return None
    dev = w.device
    cands = (0, 1) if sc is None else (sc,)
    best = None
    for s in cands:
        ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
        if not torch.isfinite(ws.float()).all() or not torch.equal(ws.float(), w.float() * (2.0 ** s)):
            continue
        eh = (ws.view(torch.int16).to(torch.int32) >> 8) & 127
        base, flp, rare = _c11_choose(eh)
        sco = flp + 50 * rare
        if best is None or sco < best[0]:
            best = (sco, s, ws, base)
    if best is None:
        return None
    _, sc, ws, base = best
    v = _c11_units(ws)
    tile, chunk = _c11_record_index(dev)
    vr = v[tile, chunk]
    lo = vr & 255
    sign = (vr >> 15) & 1
    eh = (vr >> 8) & 127
    normal = (eh >= base + 4) & (eh <= base + 7)
    flipped = (eh >= base) & (eh <= base + 3)
    s = torch.where(normal, eh - base - 4, torch.where(flipped, eh - base, torch.zeros_like(eh)))
    jj = torch.arange(32, device=dev)
    g_of = jj // 8
    nib_of = torch.tensor(_c11_NIBIDX, device=dev)[jj % 8]
    rho_of = 4 * nib_of + g_of
    fl_rho = torch.zeros(_c11_KU, _c11_G, 32, 32, dtype=torch.bool, device=dev)
    fl_rho[..., rho_of] = flipped
    csum = torch.cumsum(fl_rho.to(torch.int32), dim=-1)
    keep_rho = fl_rho & (csum <= 3)
    nflip = keep_rho.sum(-1)
    keep = keep_rho[..., rho_of]
    rare = ~(normal | (flipped & keep))
    dec_eh = torch.where(flipped & keep, base + s, base + 4 + s)
    xor7 = (eh ^ dec_eh) & 127
    assert bool(((xor7 != 0) == rare).all())
    s4 = s.view(_c11_KU, _c11_G, 32, 4, 8).long()
    sg4 = sign.view(_c11_KU, _c11_G, 32, 4, 8).long()
    nib = torch.tensor(_c11_NIB, device=dev).long()
    pos = torch.tensor(_c11_SPOS, device=dev).long()
    cw = ((s4 << nib) + (sg4 << pos)).sum(-1)
    c3 = cw[..., 3]
    cw0 = cw[..., 0] | ((c3 & 0x11111111) << 2)
    cw1 = cw[..., 1] | ((c3 & 0x22222222) << 1)
    cw2 = cw[..., 2] | ((c3 & 0x88888888) >> 1)
    lo8 = lo.to(torch.uint8)
    rec = torch.empty(_c11_KU, _c11_G, 1408, dtype=torch.uint8, device=dev)
    rec[..., 0:512] = lo8[..., :16].reshape(_c11_KU, _c11_G, 512)
    rec[..., 512:1024] = lo8[..., 16:].reshape(_c11_KU, _c11_G, 512)
    c01 = torch.stack([_c11_to_i32(cw0), _c11_to_i32(cw1)], dim=-1).contiguous()
    rec[..., 1024:1280] = c01.view(torch.uint8).reshape(_c11_KU, _c11_G, 256)
    rec[..., 1280:1408] = _c11_to_i32(cw2).contiguous().view(torch.uint8).reshape(_c11_KU, _c11_G, 128)
    wp = rec.reshape(-1).contiguous()
    lanes = torch.arange(32, device=dev)
    b0 = ((nflip & 1).long() << lanes).sum(-1)
    b1 = (((nflip >> 1) & 1).long() << lanes).sum(-1)
    tot = nflip.sum(-1)
    nwords = 2 + (5 * tot + 31) // 32
    if int(nwords.max()) > 30:
        return None
    rid = (torch.arange(_c11_KU, device=dev).view(_c11_KU, 1) * _c11_G + torch.arange(_c11_G, device=dev).view(1, _c11_G))
    acc = torch.zeros(_c11_KU * _c11_G * 33, dtype=torch.int64, device=dev)
    acc[rid.reshape(-1) * 33 + 0] = b0.reshape(-1)
    acc[rid.reshape(-1) * 33 + 1] = b1.reshape(-1)
    start = torch.cumsum(nflip, -1) - nflip
    kidx = torch.cumsum(keep_rho.to(torch.int32), -1) - 1
    rr = torch.arange(32, device=dev).view(1, 1, 1, 32).expand(_c11_KU, _c11_G, 32, 32)
    bitpos = (64 + 5 * (start[..., None] + kidx))[keep_rho].long()
    recb = rid[..., None, None].expand(_c11_KU, _c11_G, 32, 32)[keep_rho].long() * 33
    val = rr[keep_rho].long()
    sh = bitpos & 31
    acc.scatter_add_(0, recb + (bitpos >> 5), (val << sh) & 0xFFFFFFFF)
    acc.scatter_add_(0, recb + (bitpos >> 5) + 1, val >> (32 - sh))
    payw = _c11_to_i32(acc.view(_c11_KU, _c11_G, 33)[..., :32])
    n0, n1 = nwords[0], nwords[1]
    if int((n0 + n1).max()) > _c11_HEAD_W:
        return None
    jj32 = torch.arange(32, device=dev).view(1, 32)
    gidx = torch.arange(_c11_G, device=dev).view(_c11_G, 1).expand(_c11_G, 32)
    head = torch.full((_c11_G, 32), -1, dtype=torch.int32, device=dev)
    m0 = jj32 < n0.view(_c11_G, 1)
    m1 = jj32 < n1.view(_c11_G, 1)
    head[gidx[m0], jj32.expand(_c11_G, 32)[m0]] = payw[0][m0]
    head[gidx[m1], (n0.view(_c11_G, 1) + jj32.expand(_c11_G, 32))[m1]] = payw[1][m1]
    nw2 = nwords[2:].reshape(-1)
    woff = torch.cumsum(nw2, 0) - nw2
    total_words = int(nw2.sum())
    mask = jj32 < nw2.view(-1, 1)
    pay32 = payw[2:].reshape(-1, 32)[mask].contiguous()
    poff = torch.zeros(_c11_KU, _c11_G, dtype=torch.int64, device=dev)
    poff[2:] = ((woff << 6) | nw2).view(_c11_KU - 2, _c11_G)
    poff = _c11_to_i32(poff.t().contiguous().view(-1))
    rbase = n0 + n1
    ri, rg, rl, rv = rare.nonzero().unbind(1)
    if rg.numel():
        counts = torch.bincount(rg, minlength=_c11_G)
        if int((counts + rbase).max()) > 32:
            return None
        order = torch.argsort(rg * 64 + ri)
        rg_s, ri_s, rl_s, rv_s = rg[order], ri[order], rl[order], rv[order]
        rank = torch.arange(len(rg_s), device=dev) - torch.searchsorted(rg_s, rg_s)
        x7 = xor7[ri_s, rg_s, rl_s, rv_s]
        entry = ri_s.long() << 18 | rl_s.long() << 13 | (rv_s // 2).long() << 8 | (rv_s % 2).long() << 7 | x7.long()
        head[rg_s, rbase[rg_s] + rank] = _c11_to_i32(entry)
        hw = rbase + counts
    else:
        hw = rbase
    if int(hw.max()) > _c11_HEAD_W:
        return None
    max_head = int(hw.max())
    head = head.contiguous().view(-1)
    pk = {"fmt": 1, "sc": sc, "base": base, "t0": base * 0x01010101, "oscale": 2.0 ** (-sc), "wp": wp, "pay": pay32,
          "poff": poff, "esc": head, "n_flip": int(flipped.sum()), "n_kept": int(nflip.sum()),
          "n_rare": int(rare.sum()), "max_rare": int(torch.bincount(rg, minlength=_c11_G).max()) if rg.numel() else 0,
          "max_words": int(nwords.max()), "pay_words": total_words, "max_head": max_head,
          "mean_head": float(hw.float().mean())}
    pk["bytes"] = wp.numel() + pay32.numel() * 4 + poff.numel() * 4 + pk["esc"].numel() * 4
    pk["read_bits_per_value"] = 8.0 * pk["bytes"] / (_c11_N * _c11_K)
    pk["bits_per_value"] = 8.0 * pk["bytes"] / (_c11_N * _c11_K)
    pk["stream_bits_per_value"] = 8.0 * (wp.numel() + pay32.numel() * 4) / (_c11_N * _c11_K)
    pk["records"] = vr
    return pk


def _c11_unpack_s11(pk):
    dev = pk["wp"].device
    base = pk["base"]
    rec = pk["wp"].view(_c11_KU, _c11_G, 1408)
    lo = torch.cat([rec[..., 0:512].reshape(_c11_KU, _c11_G, 32, 16), rec[..., 512:1024].reshape(_c11_KU, _c11_G, 32, 16)], -1).to(torch.int64)
    c01 = rec[..., 1024:1280].contiguous().view(torch.int32).view(_c11_KU, _c11_G, 32, 2).to(torch.int64) & 0xFFFFFFFF
    c2 = rec[..., 1280:1408].contiguous().view(torch.int32).view(_c11_KU, _c11_G, 32).to(torch.int64) & 0xFFFFFFFF
    cw0, cw1, cw2 = c01[..., 0], c01[..., 1], c2
    c3 = ((cw0 >> 2) & 0x11111111) | ((cw1 >> 1) & 0x22222222) | ((cw2 << 1) & 0x88888888)
    cw = torch.stack([cw0, cw1, cw2, c3], -1)
    nib = torch.tensor(_c11_NIB, device=dev).long()
    pos = torch.tensor(_c11_SPOS, device=dev).long()
    s = ((cw[..., None] >> nib) & 3).reshape(_c11_KU, _c11_G, 32, 32)
    sg = ((cw[..., None] >> pos) & 1).reshape(_c11_KU, _c11_G, 32, 32)
    head = pk["esc"].view(_c11_G, 32)
    payw = torch.zeros(_c11_KU, _c11_G, 32, dtype=torch.int32, device=dev)
    def popc(t):
        return sum(((t >> i) & 1) for i in range(32))
    def nwords_of(w):
        b0 = w[:, 0].to(torch.int64) & 0xFFFFFFFF
        b1 = w[:, 1].to(torch.int64) & 0xFFFFFFFF
        return 2 + (5 * (popc(b0) + 2 * popc(b1)) + 31) // 32
    jj32 = torch.arange(32, device=dev).view(1, 32)
    gidx = torch.arange(_c11_G, device=dev).view(_c11_G, 1).expand(_c11_G, 32)
    n0 = nwords_of(head)
    payw[0] = torch.where(jj32 < n0.view(_c11_G, 1), head, torch.zeros_like(head))
    src = (n0.view(_c11_G, 1) + jj32).clamp(max=31)
    h1 = head[gidx, src]
    n1 = nwords_of(h1)
    payw[1] = torch.where(jj32 < n1.view(_c11_G, 1), h1, torch.zeros_like(head))
    assert bool((n0 + n1 <= 32).all())
    rbase = n0 + n1
    poff = (pk["poff"].to(torch.int64) & 0xFFFFFFFF).view(_c11_G, _c11_KU).t()
    woff, nw = poff >> 6, poff & 63
    pay = pk["pay"]
    for si in range(2, _c11_KU):
        idx = (woff[si].view(_c11_G, 1) + jj32).clamp(max=pay.numel() - 1)
        payw[si] = torch.where(jj32 < nw[si].view(_c11_G, 1), pay[idx], torch.zeros_like(idx, dtype=torch.int32))
    pw = payw.to(torch.int64) & 0xFFFFFFFF
    hdr = pw[..., :2]
    lanes = torch.arange(32, device=dev)
    n = ((hdr[..., 0:1] >> lanes) & 1) | (((hdr[..., 1:2] >> lanes) & 1) << 1)
    start = torch.cumsum(n, -1) - n
    pw = torch.cat([pw, torch.zeros_like(pw[..., :1])], -1)
    R = torch.zeros(_c11_KU, _c11_G, 32, dtype=torch.int64, device=dev)
    for k in range(3):
        bp = 64 + 5 * (start + k)
        wi = (bp >> 5).clamp(max=31)
        sh = bp & 31
        lo_w = torch.gather(pw, 2, wi)
        hi_w = torch.gather(pw, 2, wi + 1)
        e = ((lo_w | (hi_w << 32)) >> sh) & 31
        R |= torch.where(n > k, 1 << e, torch.zeros_like(e))
    jj = torch.arange(32, device=dev)
    rho = 4 * torch.tensor(_c11_NIBIDX, device=dev)[jj % 8] + jj // 8
    flip = (R[..., None] >> rho) & 1
    eh = torch.where(flip == 1, base + s, base + 4 + s)
    val = sg << 15 | eh << 8 | lo
    hsl = (head.to(torch.int64) & 0xFFFFFFFF)
    ok = (jj32 >= rbase.view(_c11_G, 1)) & (hsl != 0xFFFFFFFF)
    esc = hsl
    gi = gidx[ok]
    e = esc[ok]
    si, ln, reg, half, x7 = e >> 18, (e >> 13) & 31, (e >> 8) & 31, (e >> 7) & 1, e & 127
    val[si, gi, ln, reg * 2 + half] ^= x7 << 8
    return val.to(torch.int32)


def _c11_build():
    name = "bf16_codec11_s11_" + hashlib.sha256((_C11_CUDA + _C11_CPP).encode()).hexdigest()[:12]
    return load_inline(name, _C11_CPP, cuda_sources=_C11_CUDA, functions=["c11_launch"],
                       extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _c11_plan(weights):
    w = weights.get("pooler")
    if w is None or w.dtype != torch.bfloat16 or not w.is_cuda or tuple(w.shape) != (_c11_N, _c11_K):
        return None
    pk = _c11_pack_s11(w.contiguous())
    if pk is None:
        return None
    recs = pk.pop("records")
    ok = torch.equal(_c11_unpack_s11(pk), recs)
    ws = _c11_units((w.float() * (2.0 ** pk["sc"])).to(torch.bfloat16))
    t, c = _c11_record_index(w.device)
    ok = ok and torch.equal(ws[t, c], recs)
    del recs, ws
    return pk if ok else None


def _c11_run(x, n, st):
    pk = st["plan"]
    if (x.ndim != 2 or not 1 <= x.shape[0] <= 8 or n != _c11_N or x.shape[1] != _c11_K
            or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16
            or x.device != pk["wp"].device):
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = st["ext"].c11_launch(0 if x.shape[0] <= _C11_EARLY_MAX_M else 1, pk["wp"].data_ptr(), pk["pay"].data_ptr(), pk["poff"].data_ptr(), x.data_ptr(),
                              out.data_ptr(), pk["esc"].data_ptr(), x.shape[0], pk["t0"], pk["oscale"],
                              torch.cuda.current_stream(x.device).cuda_stream, 0)
    if rc:
        raise RuntimeError(f"codec11 launch failed: {rc}")
    return out


_c11_previous_prepare = prepare
_c11_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = _c11_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _c11_previous_prepare(weights)
    plan = None
    try:
        plan = _c11_plan(weights)
    except Exception as e:
        print("[codec11] pack failed:", e)
    th.join()
    state["codec11"] = None
    if "ext" in box and plan is not None:
        state["codec11"] = {"ext": box["ext"], "plan": plan}
    elif "ext" not in box:
        print("[codec11] build failed:", box.get("err"))
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    if cfg["layer"] == "pooler" and 1 <= x.shape[0] <= 8 and state.get("codec11") is not None:
        out = _c11_run(x, cfg["n"], state["codec11"])
        if out is not None:
            return out
    return _c11_previous_kernel_fn(data, state)


# fork `scratch128` (Nov 4 2026): m = 128 qkv_gate / pooler / unpooler on the RS128 kernel above (RQCU, ported from
# chenwainuo/okc commit 3d418e1, Apache-2.0) with one consumer change, FL bit 26 (PRL):
_S128_PRL = 67108864
_S128_CTR = 1073741824
_S128_EDITS = (
    ("  constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;",
     "  constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;\n"
     "  constexpr bool PRL = (FL & 67108864) != 0;  // scratch128: relaxed W release after the decode\n"
     "  static_assert(!PRL || (MS == 1 && !MRG && PRB == 0 && !WK && (FL & 33554432)), \"PRL: CURP full kernels, MS 1\");"),
    ("    if (!RES && !MRG) {\n      __syncwarp();\n      if (lane == 0) {",
     "    if (!RES && !MRG && !PRL) {\n      __syncwarp();\n      if (lane == 0) {"),
    ("            rq_prmtA(Q[j][0], Q[j][1], H, A[j]);\n",
     "            rq_prmtA(Q[j][0], Q[j][1], H, A[j]);\n"
     "            if constexpr (PRL) {  // the PRMTs above consumed this stage's LDS results: its W slot is free\n"
     "              __syncwarp();\n"
     "              if (lane == 0) rq_arrive_r(wempty + 8 * ((GS * G + j) % ST));\n"
     "            }\n"),
)


_S128_CTR_EDITS = (
    ("  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;  // full rounds, all rounds\n",
     "  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;  // full rounds, all rounds\n"
     "  // wgbar CTR (FL bit 30): ring slot / phase as warp-uniform counters advanced once per round (no % ST, / ST)\n"
     "  constexpr bool CTR = (FL & 1073741824) != 0;\n"
     "  static_assert(!CTR || (MS == 1 && GS == 1 && WM == 0 && !WK && (PRB == 0 || PRB == 4)), \"CTR: WM 0, GS 1, MS 1\");\n"
     "  int l_sl = 0, l_ph = 0, c_sl = 0, p_sl = 0;  // slot + phase of the stage being loaded; slot issued; slot released\n"),
    ("        const int slot = RES ? 0 : (s / MS) % ST;\n"
     "        if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, ((s / MS) / ST) & 1);\n",
     "        const int slot = RES ? 0 : (CTR ? l_sl : (s / MS) % ST);\n"
     "        if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, CTR ? (uint32_t)l_ph : (uint32_t)(((s / MS) / ST) & 1));\n"),
    ("if (GS * G + j < KCS) rq_arrive(wempty + 8 * (((GS * G + j) / MS) % ST));",
     "if (GS * G + j < KCS) rq_arrive(wempty + 8 * (CTR ? l_sl : (((GS * G + j) / MS) % ST)));"),
    ("    RQ_T1(2);\n  };\n",
     "    if (CTR && GS * G < KCS) { if (++l_sl == ST) { l_sl = 0; l_ph ^= 1; } }\n    RQ_T1(2);\n  };\n"),
    ("(MRG ? wempty : xempty) + 8 * (((GS * G + j) / MS) % ST);",
     "(MRG ? wempty : xempty) + 8 * (CTR ? p_sl : (((GS * G + j) / MS) % ST));"),
    ("const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : ((s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);",
     "const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : (CTR ? c_sl : (s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);"),
    ("        if (G > 0) xrel(G - 1);\n      } else if (WM == 1) {",
     "        if (G > 0) xrel(G - 1);\n"
     "        if (CTR) { p_sl = c_sl; c_sl = (c_sl + 1 == ST) ? 0 : c_sl + 1; }\n"
     "      } else if (WM == 1) {"),
)

_S128_CTR_OPTIONAL = (
    ("rq_arrive_r(wempty + 8 * ((GS * G + j) % ST));",
     "rq_arrive_r(wempty + 8 * (CTR ? c_sl : (GS * G + j) % ST));"),
)


def _s128_source():
    rq = RQCU
    for a, b in _S128_EDITS + _S128_CTR_EDITS:
        assert rq.count(a) == 1, a[:60]
        rq = rq.replace(a, b)
    for a, b in _S128_CTR_OPTIONAL:
        assert rq.count(a) == 1, a[:60]
        rq = rq.replace(a, b)
    v = _LQ_VARIANTS[0]
    args = v[1:7] + (v[7] | _S128_PRL | _S128_CTR, 1)
    cases = "    case 0: return rq_go<%s>(p, x, out, (int)KS, (int)info);" % ", ".join(str(a) for a in args)
    return RQCU_S128_HEAD + rq.replace("@@WGMMA@@", _rqwg(16) + _rqwg(32) + _rqwg(128) + _rqwg(256) + _rqss(128)
                                       + _rqss(256)).replace("@@CASES@@", cases)


RQCU_S128_HEAD = "// scratch128 PRL + CTR build of the RS128 kernel (bf16_lead14.py RQCU; chenwainuo/okc 3d418e1, Apache-2.0)\n"


def _s128_build():
    import hashlib
    src = _s128_source()
    tag = "bf16_scratch128_pc_" + hashlib.sha256((src + _LQ_CPP).encode()).hexdigest()[:12]
    return load_inline(tag, cpp_sources=_LQ_CPP, cuda_sources=src, functions=["rqrun"],
                       extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG",
                                          "--expt-relaxed-constexpr"])


def _s128_call(state, p, x, out):
    return state["s128_ext"].rqrun(0, p["lay"], x, out, p["esc"], p["esc2"], p["cnt"], p["KS"], p["tab"], 0,
                                   state["lq_prof"], state["lq_sink"], 0)


def _s128_validate(state, p, w, layer):
    dev, (n, K) = w.device, w.shape
    out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
    for start in (0, K // 2 - 64, K - 128):
        x = torch.zeros((128, K), dtype=torch.bfloat16, device=dev)
        x[torch.arange(128, device=dev), start + torch.arange(128, device=dev)] = 8.0
        if _s128_call(state, p, x, out) != 0:
            return False
        if not torch.equal(out, (w[:, start:start + 128].t() * 8.0).to(torch.bfloat16)):
            return False
    g = torch.Generator(device=dev).manual_seed(12828)
    errs = []
    for dist in ("normal", "outliers"):
        x = torch.randn((128, K), generator=g, device=dev)
        if dist == "outliers":
            x[:, torch.randperm(K, generator=g, device=dev)[: K // 100]] *= 30
        x = x.to(torch.bfloat16)
        if _s128_call(state, p, x, out) != 0:
            return False
        ref = x.double() @ w.double().t()
        lead = _s128_previous_kernel_fn({"x": x, "config": {"m": 128, "n": n, "k": K, "layer": layer}}, state)
        errs.append((dist, float((out.double() - ref).norm() / ref.norm()),
                     float((lead.double() - ref).norm() / ref.norm())))
    torch.cuda.synchronize()
    print("[scratch128 pc] %s rel L2 vs fp64: %s" % (layer, ", ".join("%s pc %.3e lead %.3e" % e for e in errs)))
    return all(e[1] < 5e-3 for e in errs) and int(p["cnt"].abs().sum()) == 0


_s128_previous_prepare = prepare
_s128_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = _s128_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _s128_previous_prepare(weights)
    th.join()
    state["s128"] = {}
    if "ext" not in box:
        print("[scratch128 pc] build failed:", box.get("err"))
        return state
    if "lq_ext" not in state:
        return state
    state["s128_ext"] = box["ext"]
    d2 = [v[0] for v in _LQ_VARIANTS].index("d2s5hzwP")
    for layer, lp in state.get("lq", {}).items():
        if lp["i"] != d2 or not lp["esc2"].numel():
            continue
        p = dict(lp)
        p["cnt"] = torch.zeros_like(lp["cnt"])
        try:
            ok = _s128_validate(state, p, state[layer], layer)
        except Exception as e:
            print("[scratch128 pc] %s validation error: %s" % (layer, e))
            ok = False
        print("[scratch128 pc] %s validate %s" % (layer, ok))
        if ok:
            state["s128"][layer] = p
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    if cfg["m"] == 128:
        p = state.get("s128", {}).get(cfg["layer"])
        if p is not None and p["n"] == cfg["n"]:
            x = data["x"].contiguous()
            out = torch.empty((128, cfg["n"]), dtype=torch.bfloat16, device=x.device)
            if _s128_call(state, p, x, out) == 0:
                return out
    return _s128_previous_kernel_fn(data, state)


_C11U_CUDA = r"""
#define C11S 2
#define C11SC 1
#define C11FCAP 4096
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>
#ifndef C11S
#define C11S 0
#endif
#ifndef C11FLATE
#define C11FLATE 0
#endif
#ifndef C11ESPIN
#define C11ESPIN 0
#endif
#ifndef C11FL
#define C11FL 16
#endif
#ifndef C11FCAP
#define C11FCAP 8
#endif
#ifndef C11ABL
#define C11ABL 0
#endif
#ifndef C11SC
#define C11SC 1
#endif
namespace c11su32 {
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
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

__device__ __forceinline__ uint32_t c11_sel(uint32_t a, uint32_t b, uint32_t m) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(m));
  return d;
}
__device__ __forceinline__ uint32_t c11_merge_n(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, 0x44444444, 0x72;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void c11_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = prmt(L0, low_high, 0x5140u);
  a[1] = prmt(L0, low_high, 0x7362u);
  a[2] = prmt(L1, high_high, 0x5140u);
  a[3] = prmt(L1, high_high, 0x7362u);
}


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
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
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
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1) + (C11S == 2 || C11S == 5 ? 1 : 0)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K,
           const uint16_t* __restrict__ ftab) {
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? (C11S ? 704 : 768) : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU + (C11S >= 3 ? C11FL : 0);
  constexpr int WBYW = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);
  constexpr int C11MR = C11S == 3 ? NSTAGE : 4;
  constexpr int C11LU = NW * UPW * (NT / 2);
  unsigned char* c11base = reinterpret_cast<unsigned char*>(ptab_s + pmax) + 128 + NWR * WSK * NT * 32 * 16;
  uint16_t* ftab_s = reinterpret_cast<uint16_t*>(c11base);
  uint32_t* maps = reinterpret_cast<uint32_t*>(c11base + (C11S == 3 ? 0 : C11S >= 4 ? ((C11FL + 15) & ~15) : ((C11FCAP * 2 + 15) & ~15)));
  const uint32_t fbar = (uint32_t)__cvta_generic_to_shared(maps + C11MR * C11LU * 32);
  const uint32_t mapfull0 = fbar + 8, mapempty0 = fbar + 8 + 8 * C11MR;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);
  const int gs0 = (crank * tst) / CL;
  const int nst = ((crank + 1) * tst) / CL - gs0;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (C11S >= 3) {
      for (int i = 0; i < C11MR; ++i) mbar_init(mapfull0 + 8 * i, 1);
      if constexpr (C11S >= 4) mbar_init(fbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if constexpr (C11S >= 4) {
      mbar_expect_tx(fbar, C11FL);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ftab_s), ftab + (size_t)cta * (C11FL / 2), C11FL, fbar);
    }
    if constexpr (C11S == 2 && C11ABL != 5 && !C11FLATE) {
      mbar_init(fbar, 1);
      for (int i = 0; i < C11MR; ++i) { mbar_init(mapfull0 + 8 * i, 1); mbar_init(mapempty0 + 8 * i, NW); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(fbar, C11FCAP * 2);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ftab_s), ftab + (size_t)cta * C11FCAP, C11FCAP * 2, fbar);
    }
    if constexpr (C11S == 2 && C11ABL != 5 && C11FLATE) {
      mbar_init(fbar, 1);
      for (int i = 0; i < C11MR; ++i) { mbar_init(mapfull0 + 8 * i, 1); mbar_init(mapempty0 + 8 * i, NW); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, XBYr + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if constexpr (C11S == 2 && C11FLATE) {
      mbar_expect_tx(fbar, C11FCAP * 2);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ftab_s), ftab + (size_t)cta * C11FCAP, C11FCAP * 2, fbar);
    }
    if (COMP) {
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if constexpr (C11S == 5) {
    if (warp == NW + 1 + NESC) {
      auto build_map = [&](const uint16_t* fl, int sm) {
        uint32_t* mp = maps + (sm % C11MR) * C11LU * 32;
#pragma unroll
        for (int i = 0; i < C11LU; ++i) mp[i * 32 + lane] = 0u;
        __syncwarp();
        const int nfl = fl[0];
        for (int j = lane; j < nfl; j += 32) {
          const uint32_t e = fl[1 + j];
          atomicOr(mp + (e >> 5), 1u << (e & 31u));
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(mapfull0 + 8 * (sm % C11MR));
      };
      mbar_wait(fbar, 0);
      build_map(ftab_s, 0);
      for (int st = 0; st + 1 < nst; ++st) {
        const int slot = st % NSTAGE;
        mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
        build_map(reinterpret_cast<const uint16_t*>(gbase + slot * SST + XBY + WBYW), st + 1);
      }
      return;
    }
  }
  if constexpr (C11S == 2) {
    if (warp == NW + 1 + NESC) {
      if (C11ABL == 5) return;
      mbar_wait_sleep(fbar, 0);
      if (C11ABL == 1) return;
      for (int st = 0; st < nst; ++st) {
        const int ms = st % C11MR;
        if (st >= C11MR) mbar_wait_sleep(mapempty0 + 8 * ms, ((st / C11MR) - 1) & 1);
        uint32_t* mp = maps + ms * C11LU * 32;
#pragma unroll
        for (int i = 0; i < C11LU; ++i) mp[i * 32 + lane] = 0u;
        __syncwarp();
        const int a = ftab_s[gs0 + st], b = ftab_s[gs0 + st + 1];
        if (C11ABL != 2) {
          for (int j = a + lane; j < b; j += 32) {
            const uint32_t e = ftab_s[j];
            atomicOr(mp + (e >> 5), 1u << (e & 31u));
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(mapfull0 + 8 * ms);
      }
      return;
    }
  }
  if (warp >= NW + 1) {
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    __syncwarp();
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        if (C11ESPIN) mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
        else mbar_wait_sleep(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        if constexpr (C11S == 4) {
          auto build_map = [&](const uint16_t* fl, int sm) {
            uint32_t* mp = maps + (sm % C11MR) * C11LU * 32;
#pragma unroll
            for (int i = 0; i < C11LU; ++i) mp[i * 32 + lane] = 0u;
            __syncwarp();
            const int nfl = fl[0];
            for (int j = lane; j < nfl; j += 32) {
              const uint32_t e = fl[1 + j];
              atomicOr(mp + (e >> 5), 1u << (e & 31u));
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(mapfull0 + 8 * (sm % C11MR));
          };
          if (st == 0) {
            mbar_wait_sleep(fbar, 0);
            build_map(ftab_s, 0);
          }
          if (st + 1 < nst) build_map(reinterpret_cast<const uint16_t*>(xs + XBY + WBYW), st + 1);
        }
        if constexpr (C11S == 3) {
          uint32_t* mp = maps + slot * C11LU * 32;
#pragma unroll
          for (int i = 0; i < C11LU; ++i) mp[i * 32 + lane] = 0u;
          __syncwarp();
          const uint16_t* fl = reinterpret_cast<const uint16_t*>(xs + XBY + WBYW);
          const int nfl = fl[0];
          for (int j = lane; j < nfl; j += 32) {
            const uint32_t e = fl[1 + j];
            atomicOr(mp + (e >> 5), 1u << (e & 31u));
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(mapfull0 + 8 * slot);
        }
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * (C11S ? 1.0f / (float)(1 << C11SC) : 1.0f) * __bfloat162float(v);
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
    const uint32_t s0 = sbase + slot * SST;
    const uint32_t* mrow = maps + (st % C11MR) * C11LU * 32 + lane;
    if constexpr ((C11S == 2 && C11ABL != 1 && C11ABL != 5) || C11S >= 3) mbar_wait(mapfull0 + 8 * (st % C11MR), (st / C11MR) & 1);
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP && C11S) {
          if ((nt & 1) == 0) {
            const uint32_t pb = wb + (nt >> 1) * 1408;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(pb + lane * 16));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt + 1].x), "=r"(lw[nt + 1].y), "=r"(lw[nt + 1].z), "=r"(lw[nt + 1].w) : "r"(pb + 512 + lane * 16));
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(pb + 1024 + lane * 8));
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw[nt + 1].x) : "r"(pb + 1280 + lane * 4));
          }
        } else if constexpr (COMP) {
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
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP && C11S) {
#pragma unroll
        for (int p = 0; p < NT / 2; ++p) {
          const uint32_t c0w = cw[2 * p].x, c1w = cw[2 * p].y, c2w = cw[2 * p + 1].x;
          uint32_t c3w = c11_sel(c1w >> 1, c0w >> 2, 0x11111111u);
          c3w = c11_sel(c3w, c2w << 1, 0x88888888u);
          const uint32_t Rf = ((C11S == 2 && C11ABL != 3 && C11ABL != 5) || C11S >= 3) ? mrow[((warp * UPW + uu) * (NT / 2) + p) * 32] : 0u;
          c11_dec(lw[2 * p].x, lw[2 * p].y, c11_merge_n(c0w, __funnelshift_l(Rf, Rf, 2)), base4, &b[2 * p][0]);
          c11_dec(lw[2 * p].z, lw[2 * p].w, c11_merge_n(c1w, __funnelshift_l(Rf, Rf, 1)), base4, &b[2 * p][4]);
          c11_dec(lw[2 * p + 1].x, lw[2 * p + 1].y, c11_merge_n(c2w, Rf), base4, &b[2 * p + 1][0]);
          c11_dec(lw[2 * p + 1].z, lw[2 * p + 1].w, c11_merge_n(c3w, __funnelshift_r(Rf, Rf, 1)), base4, &b[2 * p + 1][4]);
        }
      } else if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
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
    if constexpr (C11S == 2 && C11ABL != 1 && C11ABL != 5) {
      __syncwarp();
      if (lane == 0) mbar_arrive(mapempty0 + 8 * (st % C11MR));
    }
  }

  if constexpr (C11S != 0) {
    constexpr float osc = 1.0f / (float)(1 << C11SC);
#pragma unroll
    for (int c = 0; c < NACC; ++c)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          acc[c][mt][nt][0] *= osc; acc[c][mt][nt][1] *= osc; acc[c][mt][nt][2] *= osc; acc[c][mt][nt][3] *= osc;
        }
  }
  if constexpr (CL == 1 && COMP && !HL && MT == 2 && WSK == 2 && NWR == 2 && (NT == 2 || NT == 4)) {
    float4* xb = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(ptab_s + pmax) + 128);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = wk ? acc[0][0][nt][e] : acc[0][1][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += wk ? acc[c][0][nt][e] : acc[c][1][nt][e];
      }
      xb[((wr * WSK + (1 - wk)) * NT + nt) * 32 + lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    if (wr == 0) named_bar(2, 64); else named_bar(3, 64);
    mbar_wait(cbar, 0);
    const int* map = reinterpret_cast<const int*>(ptab_s + ptab_s[0].y);
    const int col0 = map[wr * 8 * NT + t4 * 2 * NT];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok = wk * 16 + g + 8 * h;
      uint32_t pk[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const float4 pv = xb[((wr * WSK + wk) * NT + nt) * 32 + lane];
        float2 cs = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NESC; ++c) {
          const float2 q = *reinterpret_cast<const float2*>(corr + c * CSZ + tok * CP + (wr * NT + nt) * 8 + 2 * t4);
          cs.x += q.x;
          cs.y += q.y;
        }
        float r[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float sum = e ? cs.y : cs.x;
          float own = wk ? acc[0][1][nt][2 * h + e] : acc[0][0][nt][2 * h + e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) own += wk ? acc[c][1][nt][2 * h + e] : acc[c][0][nt][2 * h + e];
          const float other = h ? (e ? pv.w : pv.z) : (e ? pv.y : pv.x);
          r[e] = (sum + (wk ? other : own)) + (wk ? own : other);
        }
        __nv_bfloat162 b2 = __floats2bfloat162_rn(r[0], r[1]);
        pk[nt] = *reinterpret_cast<uint32_t*>(&b2);
      }
      if (tok < M) {
        OutT* o = out + (size_t)tok * N + col0;
        if constexpr (NT == 2)
          *reinterpret_cast<uint2*>(o) = make_uint2(pk[0], pk[1]);
        else
          *reinterpret_cast<uint4*>(o) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
    }
    return;
  }
  if constexpr (COMP) mbar_wait(cbar, 0);
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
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
    return;
  }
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
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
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
    if (COMP && ptab_s[0].y != 0)
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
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
}


static int make_xmap(CUtensorMap* mp, const void* ptr, int m, int rows, int units) {
  using Encode = decltype(&cuTensorMapEncodeTiled);
  static Encode fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
    if (e != cudaSuccess || !fn) return -90;
  }
  uint64_t dims[] = {64, (uint64_t)m, 64}, strides[] = {8192, 128};
  uint32_t box[] = {64, (uint32_t)rows, (uint32_t)units}, es[] = {1, 1, 1};
  return int(fn(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, strides, box, es,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int TOKR, int UPW, bool PK>
std::vector<int64_t> launch_t(uint64_t wp, uint64_t xp, uint64_t op, uint64_t ep, int pmax,
                              uint32_t base4, int m, uint64_t stream, bool query, uint64_t fp) {
  constexpr int MT = TOKR / 16, NT = 4, NWR = 2, WSK = 2, NSTAGE = 3, NW = 4, NESC = 3;
  constexpr int WBY = NW * UPW * NT * (C11S ? 704 : 768) + (C11S >= 3 ? C11FL : 0), XBY = WSK * UPW * TOKR * 128;
  constexpr int SST = (XBY + WBY + 1023) & ~1023, TOKS = 16 * MT, CP = 72;
  const size_t smem = 1024 + NSTAGE * SST + 16 * NSTAGE + 32 + NESC * ((TOKS * CP + 3) & ~3) * 4 + pmax * 8 + 128
                      + (size_t)NWR * WSK * NT * 32 * 16
                      + (C11S == 2 ? ((C11FCAP * 2 + 15) & ~15) + 4 * NW * UPW * (NT / 2) * 32 * 4 + 8 * (1 + 2 * 4) + 16 : 0)
                      + (C11S == 3 ? NSTAGE * NW * UPW * (NT / 2) * 32 * 4 + 8 * (1 + 2 * NSTAGE) + 16 : 0)
                      + (C11S >= 4 ? ((C11FL + 15) & ~15) + 4 * NW * UPW * (NT / 2) * 32 * 4 + 8 * (1 + 2 * 4) + 16 : 0);
  constexpr int NTH = (NW + 1 + NESC + (C11S == 2 || C11S == 5 ? 1 : 0)) * 32;
  auto kern = sk2_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,true,false,1,1,__nv_bfloat16,PK>;
  cudaFuncAttributes fa = {};
  int ast = int(cudaFuncGetAttributes(&fa, kern));
  int setup = int(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (query) {
    int blocks = 0;
    int ost = int(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, NTH, smem));
    return {ast, setup, ost, fa.numRegs, (int64_t)fa.localSizeBytes, (int64_t)smem, blocks, NTH, 128};
  }
  if (ast || setup) return {ast ? ast : setup};
  CUtensorMap map;
  int rc = make_xmap(&map, (void*)xp, m, PK ? m : TOKR, WSK * UPW);
  if (rc) return {rc};
  kern<<<128,NTH,smem,(cudaStream_t)stream>>>(map,(const uint8_t*)wp,(const __nv_bfloat16*)xp,
       (__nv_bfloat16*)op,(const int2*)ep,pmax,base4,m,8192,4096,(const uint16_t*)fp);
  return {int(cudaGetLastError())};
}
}
std::vector<int64_t> c11su32_launch(int id,uint64_t wp,uint64_t xp,uint64_t op,uint64_t ep,int pmax,
                                uint32_t base4,int m,uint64_t stream,bool query,uint64_t fp) {
  if(id == 1) {
    if (m < 17 || m > 32) return {-95};
    return m < 32 ? c11su32::launch_t<32,2,true>(wp,xp,op,ep,pmax,base4,m,stream,query,fp)
                  : c11su32::launch_t<32,2,false>(wp,xp,op,ep,pmax,base4,m,stream,query,fp);
  }
  return {-99};
}

"""
_C11U_CPP = ("#include <vector>\n#include <stdint.h>\n#include <pybind11/stl.h>\nstd::vector<int64_t> c11su32_launch(int,"
             "uint64_t,uint64_t,uint64_t,uint64_t,int,uint32_t,int,uint64_t,bool,uint64_t);\n")
_C11U_FCAP = 4096


_c11u_NIB = (0, 8, 16, 24, 4, 12, 20, 28)
_c11u_SPOS = (7, 15, 23, 31, 11, 19, 27, 3)
_c11u_NIBIDX = tuple(n // 4 for n in _c11u_NIB)


def _c11u_to_i32(v):
    v = v.to(torch.int64) & 0xFFFFFFFF
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def _c11u_choose(eh):
    hist = torch.bincount(eh.flatten(), minlength=128).double()
    best = None
    for b in range(0, 121):
        nrm = hist[b + 4:b + 8].sum()
        flp = hist[b:b + 4].sum()
        rare = hist.sum() - nrm - flp
        score = float(flp + 50 * rare)
        if best is None or score < best[0]:
            best = (score, b)
    return best[1]


def _c11u_choose_sc(w):
    best = None
    for sc in (0, 1):
        ws = (w.float() * (2.0 ** sc)).to(torch.bfloat16)
        if not torch.isfinite(ws.float()).all() or not torch.equal(ws.float(), w.float() * (2.0 ** sc)):
            continue
        ehw = (ws.view(torch.int16).to(torch.int32) >> 8) & 127
        b = _c11u_choose(ehw)
        hh = torch.bincount(ehw.flatten(), minlength=128)
        sco = int(hh[b:b + 4].sum()) + 50 * int(hh[:b].sum() + hh[b + 8:].sum())
        if best is None or sco < best[0]:
            best = (sco, sc, b)
    return None if best is None else best[1:]


def _c11u_rare_mask(w, sc, base):
    ws = (w.float() * (2.0 ** sc)).to(torch.bfloat16)
    ehw = (ws.view(torch.int16).to(torch.int32) >> 8) & 127
    return (ehw < base) | (ehw > base + 7)


def _c11u_balance_perm(w, esc_mask, R, KST, NESC, G):
    import numpy as np
    n, k = w.shape
    nb, tb = n // R, R // G
    esc = esc_mask.cpu().numpy()
    stages = esc.reshape(n // G, G, k // KST, KST).sum((1, 3))
    totals = stages.sum(1)
    if int(totals.sum()) > w.numel() // 200:
        return None
    if int(totals.reshape(nb, tb).sum(1).max()) > 63:
        return None
    perwarp = np.stack([stages[:, j::NESC].sum(1) for j in range(NESC)], 1)
    ordered = np.lexsort((-totals, -perwarp.max(1)))
    stage_loads = np.zeros((nb, k // KST), dtype=np.int64)
    warp_loads = np.zeros((nb, NESC), dtype=np.int64)
    used = np.zeros(nb, dtype=np.int64)
    groups = np.empty((nb, tb), dtype=np.int64)
    for group in ordered:
        next_stage = stage_loads + stages[group]
        next_warp = warp_loads + perwarp[group]
        score = (16 * next_warp.max(1) ** 2 + 4 * (next_warp * next_warp).sum(1)
                 + (next_stage * next_stage).sum(1))
        score[used == tb] = np.iinfo(np.int64).max
        cta = int(np.argmin(score))
        groups[cta, used[cta]] = group
        used[cta] += 1
        stage_loads[cta] = next_stage[cta]
        warp_loads[cta] = next_warp[cta]
    assert np.array_equal(np.sort(groups.ravel()), np.arange(n // G))
    rows = (groups.reshape(-1, 1) * G + np.arange(G)).reshape(-1)
    return torch.from_numpy(rows).to(device=w.device)


def _c11u_pack(work, tileunits, n, k, R=64, NT=4, NWR=2, WSK=2, UPW=2, scb=None, inline=False, ahead=False):
    dev = work.device
    best = None
    for sc in ((0, 1) if scb is None else (scb[0],)):
        ws = (work.float() * (2.0 ** sc)).to(torch.bfloat16)
        if not torch.isfinite(ws.float()).all() or not torch.equal(ws.float(), work.float() * (2.0 ** sc)):
            continue
        eh = (ws.view(torch.int16).to(torch.int32) >> 8) & 127
        base = _c11u_choose(eh) if scb is None else scb[1]
        h = torch.bincount(eh.flatten(), minlength=128)
        rare = int(h[:base].sum() + h[base + 8:].sum())
        flp = int(h[base:base + 4].sum())
        sco = flp + 50 * rare
        if best is None or sco < best[0]:
            best = (sco, sc, ws, base)
    if best is None:
        return None
    _, sc, ws, base = best
    tu = tileunits(ws).contiguous().view(torch.int16).to(torch.int32) & 65535
    pairs = torch.cat([tu[0::2], tu[1::2]], dim=-1)
    ncta, ups, NP = n // R, WSK * UPW, NT // 2
    nst = k // (64 * ups)
    NW = NWR * WSK
    gper = NW * UPW * NP
    s_ = torch.arange(nst, device=dev).view(nst, 1)
    g = torch.arange(ncta * gper, device=dev).view(1, -1)
    p, uu, wv, c = g % NP, (g // NP) % UPW, (g // (NP * UPW)) % NW, g // gper
    tp = c * (R // 16) + (wv // WSK) * NP + p
    unit = s_ * ups + (wv % WSK) * UPW + uu
    vr = pairs[tp.expand(nst, -1), unit.expand(nst, -1)]
    S, G = vr.shape[:2]
    lo = vr & 255
    sign = (vr >> 15) & 1
    eh = (vr >> 8) & 127
    normal = (eh >= base + 4) & (eh <= base + 7)
    flipped = (eh >= base) & (eh <= base + 3)
    lowr = eh < base
    highr = eh > base + 7
    s = torch.where(normal, eh - base - 4, torch.where(flipped, eh - base,
                    torch.where(highr, torch.full_like(eh, 3), torch.zeros_like(eh))))
    fbit = flipped | lowr
    s4 = s.view(S, G, 32, 4, 8).long()
    sg4 = sign.view(S, G, 32, 4, 8).long()
    nib = torch.tensor(_c11u_NIB, device=dev).long()
    pos = torch.tensor(_c11u_SPOS, device=dev).long()
    cw = ((s4 << nib) + (sg4 << pos)).sum(-1)
    c3 = cw[..., 3]
    cw0 = cw[..., 0] | ((c3 & 0x11111111) << 2)
    cw1 = cw[..., 1] | ((c3 & 0x22222222) << 1)
    cw2 = cw[..., 2] | ((c3 & 0x88888888) >> 1)
    lo8 = lo.to(torch.uint8)
    rec = torch.empty(S, G, 1408, dtype=torch.uint8, device=dev)
    rec[..., 0:512] = lo8[..., :16].reshape(S, G, 512)
    rec[..., 512:1024] = lo8[..., 16:].reshape(S, G, 512)
    rec[..., 1024:1280] = torch.stack([_c11u_to_i32(cw0), _c11u_to_i32(cw1)], dim=-1).contiguous().view(torch.uint8).reshape(S, G, 256)
    rec[..., 1280:1408] = _c11u_to_i32(cw2).contiguous().view(torch.uint8).reshape(S, G, 128)
    wp = rec.reshape(-1).contiguous()
    jj = torch.arange(32, device=dev)
    rho_of = 4 * torch.tensor(_c11u_NIBIDX, device=dev)[jj % 8] + jj // 8
    fl_rho = torch.zeros(S, G, 32, 32, dtype=torch.bool, device=dev)
    fl_rho[..., rho_of] = fbit
    fr = fl_rho.view(S, ncta, gper, 32, 32).permute(1, 0, 2, 3, 4).reshape(ncta, S, gper * 1024)
    cnt = fr.sum(-1)
    tot = cnt.sum(-1)
    fcap = 32 + int(tot.max())
    fcap = (fcap + 7) // 8 * 8
    if nst + 1 > 32:
        return None
    ftab = torch.zeros(ncta, fcap, dtype=torch.int64, device=dev)
    offs = 32 + torch.cumsum(cnt, -1) - cnt
    ftab[:, :nst] = offs
    ftab[:, nst] = 32 + tot
    ci, si, idx = fr.nonzero().unbind(1)
    rank = torch.arange(ci.numel(), device=dev) - torch.searchsorted(ci * S + si, ci * S + si) if ci.numel() else ci
    start = offs[ci, si]
    rank_in = torch.arange(ci.numel(), device=dev) - torch.searchsorted(ci * S + si, ci * S + si)
    ftab[ci, start + rank_in] = idx
    ftab16 = torch.where(ftab >= 32768, ftab - 65536, ftab).to(torch.int16).contiguous()
    rr = (lowr | highr)
    sI, gI, lI, vI = rr.nonzero().unbind(1)
    tile = 2 * tp.view(-1)[gI] + (vI >= 16).long()
    un = unit.expand(nst, -1)[sI, gI]
    v16 = vI % 16
    rows = tile * 8 + (lI >> 2)
    cols = un * 64 + 16 * (v16 >> 2) + 8 * ((v16 >> 1) & 1) + 2 * (lI & 3) + (v16 & 1)
    wbits = vr[sI, gI, lI, vI]
    fl = 0
    if inline:
        maxc = int(cnt.max())
        fl = ((1 + maxc) * 2 + 15) // 16 * 16
        blk = torch.zeros(S, ncta, fl // 2, dtype=torch.int64, device=dev)
        blk[:, :, 0] = cnt.t()
        blk[si, ci, 1 + rank_in] = idx
        blk16 = torch.where(blk >= 32768, blk - 65536, blk).to(torch.int16).contiguous().view(torch.uint8)
        blk16 = blk16.view(S, ncta, fl)
        wblk = rec.view(S, ncta, gper * 1408)
        if ahead:
            list0 = blk16[0].contiguous()
            nxt = torch.cat([blk16[1:], torch.zeros_like(blk16[:1])], dim=0)
            wp = torch.cat([wblk, nxt], dim=-1).reshape(-1).contiguous()
        else:
            list0 = None
            wp = torch.cat([wblk, blk16], dim=-1).reshape(-1).contiguous()
    return {"wp": wp, "ftab": ftab16, "fcap": fcap, "fl": fl, "ahead": ahead, "list0": list0 if inline else None, "rows": rows, "cols": cols, "wbits": wbits.to(torch.int32),
            "sc": sc, "base": base, "t0": base * 0x01010101, "records": vr, "fbit": fbit, "s": s,
            "n_flip": int(fbit.sum()), "n_rare": int(rr.sum()), "nst": nst, "ncta": ncta,
            "read_bits_per_value": 8.0 * (wp.numel() + ncta * fcap * 2) / (n * k)}


def _c11u_unpack(pk, R=64):
    vr = pk["records"]
    dev = vr.device
    S, G = vr.shape[:2]
    base, ncta = pk["base"], pk["ncta"]
    gper = G // ncta
    fl = pk.get("fl", 0)
    if fl:
        blocks = pk["wp"].view(S, ncta, gper * 1408 + fl)
        rec = blocks[..., :gper * 1408].reshape(S, G, 1408)
        inl = blocks[..., gper * 1408:].contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        if pk.get("ahead"):
            l0 = pk["list0"].contiguous().view(torch.int16).to(torch.int64).view(1, ncta, -1) & 0xFFFF
            inl = torch.cat([l0, inl[:-1]], dim=0)
    else:
        rec = pk["wp"].view(S, G, 1408)
    lo = torch.cat([rec[..., 0:512].reshape(S, G, 32, 16), rec[..., 512:1024].reshape(S, G, 32, 16)], -1).to(torch.int64)
    c01 = rec[..., 1024:1280].contiguous().view(torch.int32).view(S, G, 32, 2).to(torch.int64) & 0xFFFFFFFF
    c2 = rec[..., 1280:1408].contiguous().view(torch.int32).view(S, G, 32).to(torch.int64) & 0xFFFFFFFF
    cw0, cw1 = c01[..., 0], c01[..., 1]
    c3 = ((cw0 >> 2) & 0x11111111) | ((cw1 >> 1) & 0x22222222) | ((c2 << 1) & 0x88888888)
    cw = torch.stack([cw0, cw1, c2, c3], -1)
    nib = torch.tensor(_c11u_NIB, device=dev).long()
    pos = torch.tensor(_c11u_SPOS, device=dev).long()
    s = ((cw[..., None] >> nib) & 3).reshape(S, G, 32, 32)
    sg = ((cw[..., None] >> pos) & 1).reshape(S, G, 32, 32)
    ft = pk["ftab"].to(torch.int64) & 0xFFFF
    Rm = torch.zeros(ncta, S, gper * 32, dtype=torch.int64, device=dev)
    if fl:
        for st in range(S):
            cntv = inl[st, :, 0]
            for j in range(int(cntv.max())):
                e = inl[st, :, 1 + j]
                ok = j < cntv
                word, bit = e >> 5, e & 31
                Rm[:, st].scatter_reduce_(1, torch.where(ok, word, torch.zeros_like(word))[:, None],
                                          torch.where(ok, 1 << bit, torch.zeros_like(bit))[:, None], reduce="sum",
                                          include_self=True)
    for st in range(S if not fl else 0):
        a, b = ft[:, st], ft[:, st + 1]
        width = int((b - a).max())
        for j in range(width):
            ix = (a + j).clamp(max=ft.shape[1] - 1)
            e = ft.gather(1, ix[:, None])[:, 0]
            ok = (a + j) < b
            word, bit = e >> 5, e & 31
            Rm[:, st].scatter_reduce_(1, torch.where(ok, word, torch.zeros_like(word))[:, None],
                                      torch.where(ok, 1 << bit, torch.zeros_like(bit))[:, None], reduce="sum",
                                      include_self=True)
    R2 = Rm.view(ncta, S, gper, 32).permute(1, 0, 2, 3).reshape(S, G, 32)
    jj = torch.arange(32, device=dev)
    rho = 4 * torch.tensor(_c11u_NIBIDX, device=dev)[jj % 8] + jj // 8
    flip = (R2[..., None] >> rho) & 1
    eh = torch.where(flip == 1, base + s, base + 4 + s)
    val = (sg << 15 | eh << 8 | lo)
    return val.to(torch.int32)


def _c11u_build():
    name = "bf16_codec11_u32_" + hashlib.sha256((_C11U_CUDA + _C11U_CPP).encode()).hexdigest()[:12]
    return load_inline(name, _C11U_CPP, cuda_sources=_C11U_CUDA, functions=["c11su32_launch"],
                       extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _c11u_plan(ext, weights):
    w = weights.get("unpooler")
    if w is None or w.dtype != torch.bfloat16 or not w.is_cuda or tuple(w.shape) != (8192, 4096):
        return None
    w = w.contiguous()
    scb = _c11u_choose_sc(w)
    if scb is None or scb[0] != 1:
        return None
    perm = _c11u_balance_perm(w, _c11u_rare_mask(w, *scb), 64, 256, 3, 16)
    if perm is None or not torch.equal(torch.sort(perm).values, torch.arange(8192, device=w.device)):
        return None
    rows = perm[sk2ep_lane_runs(8192, 64, 4, w.device)]
    work = w[rows].contiguous()
    pk = _c11u_pack(work, sk2unpool32_sk2_tileunits, 8192, 4096, scb=scb)
    if pk is None or pk["fcap"] > _C11U_FCAP:
        return None
    vr = pk["records"]
    eh = (vr >> 8) & 127
    rare = (eh < pk["base"]) | (eh > pk["base"] + 7)
    clamp = ((vr >> 15) << 15) | (torch.clamp(eh, pk["base"], pk["base"] + 7) << 8) | (vr & 255)
    if not torch.equal(torch.where(rare, clamp, vr), _c11u_unpack(pk)):
        return None
    ws = (work.float() * 2.0).to(torch.bfloat16)
    if not torch.equal(ws.float(), work.float() * 2.0):
        return None
    wsb = ws.view(torch.int16).to(torch.int32) & 65535
    if not torch.equal(wsb[pk["rows"], pk["cols"]], pk["wbits"]):
        return None
    tu = sk2unpool32_sk2_tileunits(ws).contiguous().view(torch.int16).to(torch.int32) & 65535
    pairs = torch.cat([tu[0::2], tu[1::2]], dim=-1)
    g = torch.arange(128 * 16, device=w.device).view(1, -1)
    s = torch.arange(16, device=w.device).view(16, 1)
    p, uu, wv, c = g % 2, (g // 2) % 2, (g // 4) % 4, g // 16
    if not torch.equal(pairs[(c * 4 + (wv // 2) * 2 + p).expand(16, -1), (s * 4 + (wv % 2) * 2 + uu).expand(16, -1)], vr):
        return None
    etab, epmax = sk2unpool32_sk2_table({"rows": pk["rows"], "cols": pk["cols"], "wbits": pk["wbits"]}, 8192, 64)
    if epmax > 64:
        return None
    etab, pmax = sk2qkv32_sk2_table_add_perm(etab, epmax, perm, 64)
    ftab = torch.nn.functional.pad(pk["ftab"], (0, _C11U_FCAP - pk["fcap"])).contiguous()
    plan = {"wp": pk["wp"], "ftab": ftab, "etab": etab.contiguous(), "pmax": pmax, "t0": pk["t0"]}
    info = [list(ext.c11su32_launch(1, 0, 0, 0, 0, pmax, pk["t0"], m, 0, True, 0)) for m in (17, 32)]
    if any(len(r) != 9 or any(r[:3]) or r[4] or r[6] < 1 for r in info):
        return None
    return plan


def _c11u_run(x, st):
    plan = st["plan"]
    if (x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16
            or x.shape[1] != 4096 or x.device != plan["wp"].device or not 17 <= x.shape[0] <= 32):
        return None
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = st["ext"].c11su32_launch(1, plan["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), plan["etab"].data_ptr(),
                                  plan["pmax"], plan["t0"], x.shape[0], torch.cuda.current_stream(x.device).cuda_stream,
                                  False, plan["ftab"].data_ptr())[0]
    if rc:
        raise RuntimeError(f"codec11 unpooler m=17..32 launch failed: {rc}")
    return out


_c11u_previous_prepare = prepare
_c11u_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = _c11u_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _c11u_previous_prepare(weights)
    th.join()
    state["codec11_u32"] = None
    if "ext" in box:
        try:
            plan = _c11u_plan(box["ext"], weights)
            if plan is not None:
                state["codec11_u32"] = {"ext": box["ext"], "plan": plan}
        except Exception as e:
            print("[codec11 u32] plan failed:", e)
    else:
        print("[codec11 u32] build failed:", box.get("err"))
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    if cfg["layer"] == "unpooler" and 17 <= x.shape[0] <= 32 and state.get("codec11_u32") is not None:
        out = _c11u_run(x, state["codec11_u32"])
        if out is not None:
            return out
    return _c11u_previous_kernel_fn(data, state)


_S11R_FL = 9437187 | 33554432 | 67108864 | 1073741824


def _s11r_source():
    rq = RQCU
    for a, b in _S128_EDITS + _S128_CTR_EDITS:
        assert rq.count(a) == 1, a[:60]
        rq = rq.replace(a, b)
    for a, b in _S128_CTR_OPTIONAL:
        assert rq.count(a) == 1, a[:60]
        rq = rq.replace(a, b)
    cases = "    case 0: return rq_go<32, 5, 1, 0, 0, 0, %d, 1>(p, x, out, (int)KS, (int)info);" % _S11R_FL
    return ("// s11rs rs32 CURP + PRL + CTR build of the RS kernel (bf16_lead14.py RQCU; chenwainuo/okc 3d418e1, Apache-2.0)\n"
            + rq.replace("@@WGMMA@@", _rqwg(16) + _rqwg(32) + _rqwg(128) + _rqwg(256) + _rqss(128) + _rqss(256))
            .replace("@@CASES@@", cases))


def _s11r_build():
    import hashlib
    src = _s11r_source()
    tag = "bf16_s11rs_t32_" + hashlib.sha256((src + _LQ_CPP).encode()).hexdigest()[:12]
    return load_inline(tag, cpp_sources=_LQ_CPP, cuda_sources=src, functions=["rqrun"],
                       extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG",
                                          "--expt-relaxed-constexpr"])


def _s11r_call(state, p, x, out):
    return state["s11r_ext"].rqrun(0, p["lay"], x, out, p["esc"], p["esc2"], p["cnt"], p["KS"], p["tab"], 0,
                                   state["lq_prof"], state["lq_sink"], 0)


def _s11r_validate(state, p, w, m):
    dev, (n, K) = w.device, w.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    eye = torch.zeros((m, K), dtype=torch.bfloat16, device=dev)
    for start in range(0, K, m):
        cnt = min(m, K - start)
        eye.zero_()
        eye[torch.arange(cnt, device=dev), start + torch.arange(cnt, device=dev)] = 8.0
        if _s11r_call(state, p, eye, out) != 0:
            return False
        if not torch.equal(out[:cnt], (w[:, start:start + cnt].t() * 8.0).to(torch.bfloat16)):
            print("[s11rs t32] one-hot mismatch at column", start)
            return False
    g = torch.Generator(device=dev).manual_seed(11032)
    errs = []
    for dist in ("normal", "outliers"):
        x = torch.randn((m, K), generator=g, device=dev)
        if dist == "outliers":
            x[:, torch.randperm(K, generator=g, device=dev)[: K // 100]] *= 30
        x = x.to(torch.bfloat16)
        if _s11r_call(state, p, x, out) != 0:
            return False
        ref = x.double() @ w.double().t()
        prev = _s11r_previous_kernel_fn({"x": x, "config": {"m": m, "n": n, "k": K, "layer": "qkv_gate"}}, state)
        errs.append((dist, float((out.double() - ref).norm() / ref.norm()),
                     float((prev.double() - ref).norm() / ref.norm())))
    torch.cuda.synchronize()
    print("[s11rs t32] qkv_gate m=%d rel L2 vs fp64: %s" % (m, ", ".join("%s t32c %.3e prev %.3e" % e for e in errs)))
    return all(e[1] < 5e-3 for e in errs) and int(p["cnt"].abs().sum()) == 0


_s11r_previous_prepare = prepare
_s11r_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = _s11r_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _s11r_previous_prepare(weights)
    th.join()
    state["s11r"] = None
    if "ext" not in box:
        print("[s11rs t32] build failed:", box.get("err"))
        return state
    mq = state.get("mq")
    if mq is None or "lq_ext" not in state:
        return state
    state["s11r_ext"] = box["ext"]
    p = dict(mq)
    p["cnt"] = torch.zeros_like(mq["cnt"])
    try:
        ok = all(_s11r_validate(state, p, state["qkv_gate"], m) for m in (32, 17))
    except Exception as e:
        print("[s11rs t32] validation error:", e)
        ok = False
    print("[s11rs t32] validate", ok)
    if ok:
        state["s11r"] = p
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    if cfg["layer"] == "qkv_gate" and 17 <= x.shape[0] <= 32:
        p = state.get("s11r")
        if (p is not None and p["n"] == cfg["n"] and x.dtype == torch.bfloat16 and x.is_cuda and x.ndim == 2
                and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.shape[1] == p["lay"].shape[1] * 64):
            out = torch.empty((x.shape[0], cfg["n"]), dtype=torch.bfloat16, device=x.device)
            if _s11r_call(state, p, x, out) == 0:
                return out
    return _s11r_previous_kernel_fn(data, state)


_CTX_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
int64_t ctx_bind(int64_t dev) {
  return (int64_t)cudaSetDevice((int)dev);
}
"""


def _ctx_build():
    import hashlib
    return load_inline("bf16_audit_ctx_" + hashlib.sha256(_CTX_SRC.encode()).hexdigest()[:12], cpp_sources=_CTX_SRC,
                       functions=["ctx_bind"], with_cuda=True, extra_cflags=["-O2"], verbose=False)


_ctx_previous_prepare = prepare
_ctx_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = _ctx_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _ctx_previous_prepare(weights)
    th.join()
    state["ctx_ext"] = box.get("ext")
    if state["ctx_ext"] is None:
        print("[ctx] build failed:", box.get("err"))
    return state


def kernel_fn(data, state):
    ext = state.get("ctx_ext")
    if ext is not None:
        ext.ctx_bind(data["x"].get_device())
    return _ctx_previous_kernel_fn(data, state)


import hashlib as _s8_hashlib

import torch as _s8_torch
from torch.utils.cpp_extension import load_inline as _s8_load_inline

S8_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define S8D __device__ __forceinline__

S8D int4 s8_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

S8D uint4 s8_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

S8D uint32_t s8_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

S8D void s8_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

S8D uint32_t s8_spread(uint32_t f4) { return (f4 * 0x01020408u) & 0x08080808u; }

template <bool FLIP>
S8D void s8_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t f8, uint32_t (&a)[4]) {
  const uint32_t cm = C & 0x77777777u;
  uint32_t hl = s8_prmt(T0, T1, cm) | ((C << 4) & 0x80808080u);
  uint32_t hh = s8_prmt(T0, T1, cm >> 16) | (C & 0x80808080u);
  if (FLIP) {
    hl ^= s8_spread(f8 & 15u);
    hh ^= s8_spread(f8 >> 4);
  }
  a[0] = s8_prmt(L0, hl, 0x5140u);
  a[1] = s8_prmt(L0, hl, 0x7362u);
  a[2] = s8_prmt(L1, hh, 0x5140u);
  a[3] = s8_prmt(L1, hh, 0x7362u);
}

S8D uint4 s8_ldp(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
S8D uint32_t s8_flipmap(const uint4& pl, int lane) {
  const uint32_t lt = (1u << lane) - 1u;
  const uint32_t cnt = ((pl.x >> lane) & 1u) | (((pl.y >> lane) & 1u) << 1);
  if (cnt == 0u) return 0u;
  const uint32_t off = __popc(pl.x & lt) + 2u * __popc(pl.y & lt);
  const uint64_t by = (((uint64_t)pl.w << 32) | pl.z) >> (8u * off);
  uint32_t mp = 1u << (by & 31u);
  if (cnt > 1u) mp |= 1u << ((by >> 8) & 31u);
  if (cnt > 2u) mp |= 1u << ((by >> 16) & 31u);
  return mp;
}

template <bool FLIP>
S8D void s8_unit(float (&c)[4], const int4& u0, const int4& u1, const int4& u2, const uint32_t (&b)[8], uint32_t T0,
                 uint32_t T1, const uint4& pl, int lane) {
  const uint32_t L[8] = {(uint32_t)u0.x, (uint32_t)u0.y, (uint32_t)u0.z, (uint32_t)u0.w,
                         (uint32_t)u1.x, (uint32_t)u1.y, (uint32_t)u1.z, (uint32_t)u1.w};
  const uint32_t C[4] = {(uint32_t)u2.x, (uint32_t)u2.y, (uint32_t)u2.z, (uint32_t)u2.w};
  const uint32_t fm = FLIP ? s8_flipmap(pl, lane) : 0u;
  float cu[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uint32_t a[4];
    s8_dec<FLIP>(L[2 * q], L[2 * q + 1], C[q], T0, T1, (fm >> (8 * q)) & 255u, a);
    s8_mma(cu, a, b[2 * q], b[2 * q + 1]);
  }
  const int t = (int)(pl.w >> 24) - 128;
  const float su = __int_as_float((127 - 2 * t) << 23);
#pragma unroll
  for (int i = 0; i < 4; ++i) c[i] = fmaf(cu[i], su, c[i]);
}

S8D uint32_t s8_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
S8D uint32_t s8_mapa(uint32_t a, uint32_t r) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r));
  return d;
}
S8D void s8_bar_init(uint32_t b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
S8D void s8_bar_expect(uint32_t b, int n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
S8D void s8_bar_wait(uint32_t b, int ph) {
  asm volatile("{\n .reg .pred p;\n s8w:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra s8w;\n}" ::"r"(b), "r"(ph) : "memory");
}
S8D void s8_push(uint32_t dst, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
               ::"r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
S8D void s8_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

template <int S, int WK, int KU, int HS, int P, int DIAG>
__global__ void __launch_bounds__(WK * 32) s8r_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, const uint4* __restrict__ pay, int m,
                                                    uint32_t T0, uint32_t T1) {
  constexpr int K = 8192, KS = K / S, OWN = 32 / P, NJ = 6 / HS, CW = WK / HS, NH = 2 / HS;
  constexpr bool NORED = DIAG & 1;
  static_assert(KS == CW * KU * 64, "geometry");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x % S, rt = blockIdx.x / S;
  const int gw = (rank * 16 + rt) * WK + warp;
  const int cw = HS == 2 ? warp % CW : warp;
  __shared__ __align__(16) float4 recv[S * OWN];
  __shared__ __align__(16) float4 part[WK * 32];
  __shared__ __align__(8) uint64_t bar_s;
  const uint32_t bar = s8_smem(&bar_s);

  int4 w[KU][NJ];
  uint4 xv[KU][2], pl[KU][NH];
  const int kw = (rank * CW + cw) * KU * 64;
#pragma unroll
  for (int ku = 0; ku < KU; ++ku) {
#pragma unroll
    for (int j = 0; j < NJ; ++j) w[ku][j] = s8_ldw(wp + ((size_t)(ku * (S * 16 * WK) + gw) * NJ + j) * 32 + lane);
    const __nv_bfloat16* xp = x + (size_t)min(lane >> 2, m - 1) * K + kw + ku * 64 + (lane & 3) * 16;
    xv[ku][0] = s8_ldx(xp);
    xv[ku][1] = s8_ldx(xp + 8);
#pragma unroll
    for (int h = 0; h < NH; ++h) pl[ku][h] = s8_ldp(pay + (size_t)(ku * (S * 16 * WK) + gw) * NH + h);
  }
  if (!NORED && rank < P && tid == 0) {
    s8_bar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (!NORED) {
    if (rank < P && tid == 0) s8_bar_expect(bar, S * OWN * 16);
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int ku = 0; ku < KU; ++ku) {
    const uint32_t b[8] = {xv[ku][0].x, xv[ku][0].y, xv[ku][0].z, xv[ku][0].w,
                           xv[ku][1].x, xv[ku][1].y, xv[ku][1].z, xv[ku][1].w};
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      const bool fl = (DIAG & 4) || (!(DIAG & 2) && (pl[ku][h].x | pl[ku][h].y));
      if (fl) {
        s8_unit<true>(c, w[ku][3 * h], w[ku][3 * h + 1], w[ku][3 * h + 2], b, T0, T1, pl[ku][h], lane);
      } else {
        s8_unit<false>(c, w[ku][3 * h], w[ku][3 * h + 1], w[ku][3 * h + 2], b, T0, T1, pl[ku][h], lane);
      }
    }
  }
  const float4 cs = make_float4(c[0], c[1], c[2], c[3]);
  part[warp * 32 + lane] = cs;
  __syncthreads();
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
  if (tid < 32) {
    sum = part[tid];
#pragma unroll
    for (int k = 1; k < WK; ++k) s8_add4(sum, part[k * 32 + tid]);
  }
  if (NORED) {
    if (tid < 32 && rank == 0) {
      const int g = tid >> 2, t = (tid & 3) * 2, row = rt * 16 + g;
      if (t < m) { out[t * 256 + row] = sum.x; out[t * 256 + row + 8] = sum.z; }
      if (t + 1 < m) { out[(t + 1) * 256 + row] = sum.y; out[(t + 1) * 256 + row + 8] = sum.w; }
    }
    return;
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < 32) {
    const int dst = tid / OWN, local = tid % OWN;
    s8_push(s8_mapa(s8_smem(recv + rank * OWN + local), dst), sum, s8_mapa(bar, dst));
  }
  if (rank < P && tid < OWN) {
    s8_bar_wait(bar, 0);
    float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < S; ++k) s8_add4(tot, recv[k * OWN + tid]);
    const int v = rank * OWN + tid, g = v >> 2, t = (v & 3) * 2, row = rt * 16 + g;
    if (t < m) { out[t * 256 + row] = tot.x; out[t * 256 + row + 8] = tot.z; }
    if (t + 1 < m) { out[(t + 1) * 256 + row] = tot.y; out[(t + 1) * 256 + row + 8] = tot.w; }
  }
}

template <int S, int WK, int KU, int HS, int P, int DIAG>
int s8r_launch_t(int64_t wp, int64_t x, int64_t out, int64_t pay, int m, uint32_t T0, uint32_t T1, int64_t stream,
                 int pol, int query) {
  auto fn = s8r_kernel<S, WK, KU, HS, P, DIAG>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) { cudaGetLastError(); return -10; }
    return fa.numRegs * 10000 + (int)fa.localSizeBytes;
  }
  static bool configured = false;
  if (!configured) {
    if (S > 8) {
      cudaError_t rc = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      if (rc != cudaSuccess) { cudaGetLastError(); return -(int)rc; }
    }
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 * S);
  cfg.blockDim = dim3(WK * 32);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (!(DIAG & 1)) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = S; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
    if (pol) {
      at[na].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
      at[na].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)pol;
      ++na;
    }
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  if (query == 1) {
    int n = 0;
    cudaError_t rc = na ? cudaOccupancyMaxActiveClusters(&n, fn, &cfg)
                        : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fn, WK * 32, 0);
    if (rc != cudaSuccess) { cudaGetLastError(); return -(int)rc; }
    return n;
  }
  return (int)cudaLaunchKernelEx(&cfg, fn, (const int4*)wp, (const __nv_bfloat16*)x, (float*)out, (const uint4*)pay,
                                 m, T0, T1);
}

int s8r_launch(int64_t inst, int64_t wp, int64_t x, int64_t out, int64_t pay, int64_t m, int64_t T0, int64_t T1,
               int64_t stream, int64_t pol, int64_t query) {
  const uint32_t t0 = (uint32_t)T0, t1 = (uint32_t)T1;
  switch (inst) {
@@S8R_CASES@@
    default: return -99;
  }
}

template <int N, int K, int RTC, int S, int WPT, int KU, int ST, int DIAG>
__global__ void __launch_bounds__(RTC * WPT * 32, (N / 16 / RTC * S + 131) / 132) s8g_kernel(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
    const uint4* __restrict__ pay, int m, uint32_t T0, uint32_t T1) {
  constexpr int NW = RTC * WPT, KS = K / S, NI = RTC * 32, OWN = NI / S, G = N / 16 / RTC * S;
  constexpr bool NORED = (DIAG & 1) || S == 1;
  static_assert(KS == WPT * KU * 64 && KU % ST == 0 && NI % S == 0, "geometry");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x % S, rg = blockIdx.x / S;
  const int cw = warp % WPT;
  const int gw = blockIdx.x * NW + warp;
  __shared__ __align__(16) float4 recv[S > 1 ? S * OWN : 1];
  __shared__ __align__(16) float4 part[NW * 32];
  __shared__ __align__(8) uint64_t bar_s;
  const uint32_t bar = s8_smem(&bar_s);

  int4 w[ST][3];
  uint4 xv[ST][2], pl[ST];
  const __nv_bfloat16* xrow = x + (size_t)min(lane >> 2, m - 1) * K + rank * KS + cw * KU * 64 + (lane & 3) * 16;
  auto load = [&](int slot, int ku) {
#pragma unroll
    for (int j = 0; j < 3; ++j) w[slot][j] = s8_ldw(wp + ((size_t)(ku * G * NW + gw) * 3 + j) * 32 + lane);
    xv[slot][0] = s8_ldx(xrow + ku * 64);
    xv[slot][1] = s8_ldx(xrow + ku * 64 + 8);
    pl[slot] = s8_ldp(pay + (size_t)ku * G * NW + gw);
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  if (!NORED) {
    if (tid == 0) {
      s8_bar_init(bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (tid == 0) s8_bar_expect(bar, S * OWN * 16);
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int ku = 0; ku < KU; ++ku) {
    const int slot = ku % ST;
    const uint32_t b[8] = {xv[slot][0].x, xv[slot][0].y, xv[slot][0].z, xv[slot][0].w,
                           xv[slot][1].x, xv[slot][1].y, xv[slot][1].z, xv[slot][1].w};
    if ((DIAG & 4) || (!(DIAG & 2) && (pl[slot].x | pl[slot].y))) {
      s8_unit<true>(c, w[slot][0], w[slot][1], w[slot][2], b, T0, T1, pl[slot], lane);
    } else {
      s8_unit<false>(c, w[slot][0], w[slot][1], w[slot][2], b, T0, T1, pl[slot], lane);
    }
    if (ku + ST < KU) load(slot, ku + ST);
  }
  part[warp * 32 + lane] = make_float4(c[0], c[1], c[2], c[3]);
  __syncthreads();
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
  if (tid < NI) {
    const int t_rtl = tid >> 5, ln = tid & 31;
    sum = part[t_rtl * WPT * 32 + ln];
#pragma unroll
    for (int k = 1; k < WPT; ++k) s8_add4(sum, part[(t_rtl * WPT + k) * 32 + ln]);
  }
  if (NORED) {
    if (tid < NI && rank == 0) {
      const int t_rtl = tid >> 5, ln = tid & 31;
      const int g = ln >> 2, t = (ln & 3) * 2, row = (rg * RTC + t_rtl) * 16 + g;
      if (t < m) { out[t * N + row] = __float2bfloat16_rn(sum.x); out[t * N + row + 8] = __float2bfloat16_rn(sum.z); }
      if (t + 1 < m) {
        out[(t + 1) * N + row] = __float2bfloat16_rn(sum.y);
        out[(t + 1) * N + row + 8] = __float2bfloat16_rn(sum.w);
      }
    }
    return;
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < NI) {
    const int dst = tid / OWN, local = tid % OWN;
    s8_push(s8_mapa(s8_smem(recv + rank * OWN + local), dst), sum, s8_mapa(bar, dst));
  }
  if (tid < OWN) {
    s8_bar_wait(bar, 0);
    float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < S; ++k) s8_add4(tot, recv[k * OWN + tid]);
    const int v = rank * OWN + tid, t_rtl = v >> 5, ln = v & 31;
    const int g = ln >> 2, t = (ln & 3) * 2, row = (rg * RTC + t_rtl) * 16 + g;
    if (t < m) { out[t * N + row] = __float2bfloat16_rn(tot.x); out[t * N + row + 8] = __float2bfloat16_rn(tot.z); }
    if (t + 1 < m) {
      out[(t + 1) * N + row] = __float2bfloat16_rn(tot.y);
      out[(t + 1) * N + row + 8] = __float2bfloat16_rn(tot.w);
    }
  }
}

template <int N, int K, int RTC, int S, int WPT, int KU, int ST, int DIAG>
int s8g_launch_t(int64_t wp, int64_t x, int64_t out, int64_t pay, int m, uint32_t T0, uint32_t T1, int64_t stream,
                 int pol, int query) {
  auto fn = s8g_kernel<N, K, RTC, S, WPT, KU, ST, DIAG>;
  constexpr int NT = RTC * WPT * 32;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) { cudaGetLastError(); return -10; }
    return fa.numRegs * 10000 + (int)fa.localSizeBytes;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 16 / RTC * S);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (S > 1 && !(DIAG & 1)) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = S; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
    if (pol) {
      at[na].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
      at[na].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)pol;
      ++na;
    }
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  if (query == 1) {
    int n = 0;
    cudaError_t rc = na ? cudaOccupancyMaxActiveClusters(&n, fn, &cfg)
                        : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fn, NT, 0);
    if (rc != cudaSuccess) { cudaGetLastError(); return -(int)rc; }
    return n;
  }
  return (int)cudaLaunchKernelEx(&cfg, fn, (const int4*)wp, (const __nv_bfloat16*)x, (__nv_bfloat16*)out,
                                 (const uint4*)pay, m, T0, T1);
}

int s8g_launch(int64_t inst, int64_t wp, int64_t x, int64_t out, int64_t pay, int64_t m, int64_t T0, int64_t T1,
               int64_t stream, int64_t pol, int64_t query) {
  const uint32_t t0 = (uint32_t)T0, t1 = (uint32_t)T1;
  switch (inst) {
@@S8G_CASES@@
    default: return -99;
  }
}
"""

S8_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
          "int s8r_launch(int64_t inst, int64_t wp, int64_t x, int64_t out, int64_t pay, int64_t m, int64_t T0, "
          "int64_t T1, int64_t stream, int64_t pol, int64_t query);\n"
          "int s8g_launch(int64_t inst, int64_t wp, int64_t x, int64_t out, int64_t pay, int64_t m, int64_t T0, "
          "int64_t T1, int64_t stream, int64_t pol, int64_t query);")

S8R_INSTANCES = ((8, 16, 1, 1, 4, 0), (8, 16, 2, 2, 4, 0), (8, 8, 2, 1, 4, 0), (8, 16, 1, 1, 4, 2), (8, 16, 1, 1, 4, 4))
S8G_INSTANCES = (
    (8192, 1024, 2, 1, 8, 2, 2, 0),
    (8192, 1024, 1, 1, 8, 2, 2, 0),
    (1024, 4096, 1, 2, 32, 1, 1, 0),
    (1024, 4096, 1, 2, 16, 2, 2, 0),
    (4096, 8192, 2, 1, 16, 8, 2, 0),
    (2304, 8192, 1, 1, 16, 8, 2, 0),
    (8192, 1024, 2, 1, 8, 2, 2, 2),
    (8192, 1024, 2, 1, 8, 2, 2, 4),
)


def s8_source(instances=S8R_INSTANCES, ginstances=S8G_INSTANCES):
    cases = "\n".join(f"    case {i}: return s8r_launch_t<{', '.join(str(v) for v in inst)}>(wp, x, out, pay, (int)m, "
                      f"t0, t1, stream, (int)pol, (int)query);"
                      for i, inst in enumerate(instances))
    gcases = "\n".join(f"    case {i}: return s8g_launch_t<{', '.join(str(v) for v in inst)}>(wp, x, out, pay, (int)m, "
                       f"t0, t1, stream, (int)pol, (int)query);" for i, inst in enumerate(ginstances))
    return S8_CUDA.replace("@@S8R_CASES@@", cases).replace("@@S8G_CASES@@", gcases)


def s8_build(instances=S8R_INSTANCES, ginstances=S8G_INSTANCES):
    src = s8_source(instances, ginstances)
    name = "bf16_scratch8_" + _s8_hashlib.sha256((src + S8_CPP).encode()).hexdigest()[:12]
    return _s8_load_inline(name, S8_CPP, cuda_sources=src, functions=["s8r_launch", "s8g_launch"],
                           extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
                           no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


_S8_SIGN_POS = (3, 11, 19, 27, 7, 15, 23, 31)


def s8_units(w):
    n, k = w.shape
    bits = w.contiguous().view(_s8_torch.int16).to(_s8_torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)


def s8_codec(v):
    r, c = v.shape[:2]
    dev = v.device
    e = (v >> 7) & 255
    zero = (v & 0x7FFF) == 0
    if bool(((e == 0) & ~zero).any() | (e == 255).any()):
        return None
    top = _s8_torch.where(zero, _s8_torch.zeros_like(e), e >> 1).amax(dim=(2, 3))
    t = 15 - top
    e2 = _s8_torch.where(zero, e, e + 2 * t[..., None, None])
    if bool(((~zero) & ((e2 < 1) | (e2 > 254))).any()):
        return None
    v2 = (v & 0x807F) | (e2 << 7)
    hb = e2 >> 1
    flip = hb < 8
    d = _s8_torch.where(flip, hb, hb - 8)
    sign = (v >> 15) & 1
    nib = (_s8_torch.arange(8, device=dev) * 4).long()
    pos = _s8_torch.tensor(_S8_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _s8_torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(_s8_torch.int32)
    code = code.contiguous().view(_s8_torch.uint8).view(r, c, 32, 16)
    lo8 = (v2 & 255).to(_s8_torch.uint8)
    data = _s8_torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    return data, t, flip, v2


def s8_decode(data, flip):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = _s8_torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(_s8_torch.int32)
    code = p[:, :, 2].contiguous().view(_s8_torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = (_s8_torch.arange(8, device=dev) * 4).long()
    pos = _s8_torch.tensor(_S8_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    hb = (8 + d) ^ (flip.long() * 8)
    return ((sg << 15) | (hb << 8)).to(_s8_torch.int32) | lo


def s8_payload(flip, t):
    r, c = flip.shape[:2]
    dev = flip.device
    cnt = flip.sum(-1)
    if int(cnt.max()) > 3 or int(cnt.sum(-1).max()) > 7 or int(t.abs().max()) > 120:
        return None
    lanes = (1 << _s8_torch.arange(32, device=dev).long())
    bp0 = ((cnt & 1).long() * lanes).sum(-1)
    bp1 = (((cnt >> 1) & 1).long() * lanes).sum(-1)
    by = _s8_torch.zeros((r, c, 8), dtype=_s8_torch.int64, device=dev)
    ri, ci, li, vi = flip.nonzero(as_tuple=True)
    if len(ri):
        u = ri * c + ci
        rank = _s8_torch.arange(len(u), device=dev) - _s8_torch.searchsorted(u, u)
        by[ri, ci, rank] = vi.long()
    by[..., 7] = t.long() + 128
    w2 = (by[..., :4] << (8 * _s8_torch.arange(4, device=dev))).sum(-1)
    w3 = (by[..., 4:] << (8 * _s8_torch.arange(4, device=dev))).sum(-1)
    out = _s8_torch.stack([bp0, bp1, w2, w3], dim=-1)
    return _s8_torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(_s8_torch.int32).contiguous()


def s8_flipmaps(pay):
    p = pay.long() & 0xFFFFFFFF
    dev = pay.device
    lane = _s8_torch.arange(32, device=dev).long()
    cnt = ((p[..., 0:1] >> lane) & 1) | (((p[..., 1:2] >> lane) & 1) << 1)
    lt = (1 << lane) - 1

    def popc(v):
        return _s8_torch.stack([((v >> i) & 1) for i in range(32)], -1).sum(-1)
    off = popc(p[..., 0:1] & lt) + 2 * popc(p[..., 1:2] & lt)
    by = (p[..., 3:4] << 32) | p[..., 2:3]
    out = _s8_torch.zeros(cnt.shape + (32,), dtype=_s8_torch.bool, device=dev)
    for i in range(3):
        idx = (by >> (8 * (off + i)).clamp(max=63)) & 31
        sel = cnt > i
        out |= sel[..., None] & (_s8_torch.arange(32, device=dev) == idx[..., None])
    return out


def s8_encode(w):
    u = s8_units(w)
    cod = s8_codec(u)
    if cod is None:
        return None
    data, t, flip, v2 = cod
    pay = s8_payload(flip, t)
    if pay is None:
        return None
    dec = s8_decode(data, s8_flipmaps(pay))
    tp = (((pay[..., 3].long() & 0xFFFFFFFF) >> 24) - 128)[..., None, None]
    e = (dec >> 7) & 255
    unscaled = _s8_torch.where((dec & 0x7FFF) == 0, dec, (dec & 0x807F) | ((e - 2 * tp) << 7))
    if not _s8_torch.equal(dec, v2) or not _s8_torch.equal(unscaled, u):
        return None
    return data, pay


def s8_table():
    t = 0
    for i in range(8):
        t |= (8 + i) << (8 * i)
    return t & 0xFFFFFFFF, t >> 32


def s8r_pack(w, S=8, WK=16, KU=1, HS=1):
    if w.dtype != _s8_torch.float32 or tuple(w.shape) != (256, 8192) or not w.is_cuda:
        return None
    CW = WK // HS
    if S * CW * KU * 64 != 8192:
        return None
    hi = w.to(_s8_torch.bfloat16)
    lo = (w - hi.float()).to(_s8_torch.bfloat16)
    eh, el = s8_encode(hi), s8_encode(lo)
    if eh is None or el is None:
        return None
    data = _s8_torch.cat([eh[0], el[0]], dim=-1).view(16, 128, 6, 32, 16)
    pay = _s8_torch.stack([eh[1], el[1]], dim=2)
    if HS == 1:
        data = data.view(16, S, WK, KU, 6, 32, 16).permute(3, 1, 0, 2, 4, 5, 6).contiguous()
        pay = pay.view(16, S, WK, KU, 2, 4).permute(3, 1, 0, 2, 4, 5).contiguous()
    else:
        data = data.view(16, S, WK // 2, KU, 2, 3, 32, 16).permute(3, 1, 0, 4, 2, 5, 6, 7).contiguous()
        pay = pay.view(16, S, WK // 2, KU, 2, 4).permute(3, 1, 0, 4, 2, 5).contiguous()
    nflip = int((eh[1][..., :2] != 0).any(-1).sum() + (el[1][..., :2] != 0).any(-1).sum())
    return {"wp": data, "pay": pay, "T": s8_table(), "units_with_flips": nflip}


def s8r_call(ext, inst, plan, x, out, pol=0, query=0):
    t0, t1 = plan["T"]
    return ext.s8r_launch(inst, plan["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), plan["pay"].data_ptr(),
                          x.shape[0], t0, t1, _s8_torch.cuda.current_stream(x.device).cuda_stream, pol, query)


def s8g_pack(w, N, K, RTC, S, WPT, KU):
    if w.dtype != _s8_torch.bfloat16 or tuple(w.shape) != (N, K) or not w.is_cuda:
        return None
    KS = K // S
    if K % S or KS != WPT * KU * 64 or N % 16 or (N // 16) % RTC:
        return None
    enc = s8_encode(w)
    if enc is None:
        return None
    data, pay = enc
    NRG = N // 16 // RTC
    d = data.view(NRG, RTC, S, WPT, KU, 3, 32, 16).permute(4, 0, 2, 1, 3, 5, 6, 7).contiguous()
    p = pay.view(NRG, RTC, S, WPT, KU, 4).permute(4, 0, 2, 1, 3, 5).contiguous()
    return {"wp": d, "pay": p, "T": s8_table(), "N": N, "K": K,
            "units_with_flips": int((pay[..., :2] != 0).any(-1).sum())}


def s8g_call(ext, inst, plan, x, out, pol=0, query=0):
    t0, t1 = plan["T"]
    return ext.s8g_launch(inst, plan["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), plan["pay"].data_ptr(),
                          x.shape[0], t0, t1, _s8_torch.cuda.current_stream(x.device).cuda_stream, pol, query)

S8R_ROUTE = None
S8G_ROUTE_O = None
S8G_ROUTE_UNPOOL = (1024, 4096, 1, 2, 32, 1, 1, 0)
S8G_ROUTE_POOL = None
S8G_ROUTE_QKV = None


_S8_ROUTES = {k: v for k, v in (("router", ("r", S8R_ROUTE)), ("o", ("g", S8G_ROUTE_O)),
                                ("unpooler", ("g", S8G_ROUTE_UNPOOL)), ("pooler", ("g", S8G_ROUTE_POOL)),
                                ("qkv_gate", ("g", S8G_ROUTE_QKV))) if v[1] is not None}
_S8_RINST = tuple(v[1] for v in _S8_ROUTES.values() if v[0] == "r")
_S8_GINST = tuple(v[1] for v in _S8_ROUTES.values() if v[0] == "g")


def _s8_route_run(kind, ext, inst, plan, n, fp32):
    def run(x):
        out = _s8_torch.empty((x.shape[0], n), dtype=_s8_torch.float32 if fp32 else _s8_torch.bfloat16,
                              device=x.device)
        rc = (s8r_call if kind == "r" else s8g_call)(ext, inst, plan, x, out)
        if rc:
            raise RuntimeError(f"scratch8 launch failed: {rc}")
        return out
    return run


def _s8_validate(run, w_eff, k, seed=8088):
    dev = w_eff.device
    n = w_eff.shape[0]
    fp32 = w_eff.dtype == _s8_torch.float32
    wt = w_eff.t().contiguous()
    with _s8_torch.no_grad():
        xs = _s8_torch.zeros((k // 8, 8, k), dtype=_s8_torch.bfloat16, device=dev)
        cols = _s8_torch.arange(k, device=dev).view(k // 8, 8)
        xs.view(k, k)[_s8_torch.arange(k, device=dev), cols.flatten()] = 1.0
        outs = _s8_torch.empty((k // 8, 8, n), dtype=wt.dtype, device=dev)
        for i in range(k // 8):
            outs[i] = run(xs[i])
        _s8_torch.cuda.synchronize(dev)
        o2 = outs.view(k, n)
        if not _s8_torch.equal(o2, wt):
            bad = int((o2 != wt).any(1).sum())
            return False, f"one-hot sweep: {bad} of {k} columns differ"
        del xs, outs
        gen = _s8_torch.Generator(device=dev).manual_seed(seed)
        wf = w_eff.float()
        for dist in ("normal", "outliers"):
            x = _s8_torch.randn((8, k), generator=gen, device=dev)
            if dist == "outliers":
                x[:, _s8_torch.randperm(k, generator=gen, device=dev)[: max(1, k // 100)]] *= 30
            x = x.to(_s8_torch.bfloat16)
            ref = (x.double() @ wf.double().t())
            out = run(x).double()
            err = float((out - ref).norm() / ref.norm())
            if not err < (2e-5 if fp32 else 4e-3):
                return False, f"{dist} x: relative L2 {err:.3e}"
    return True, "ok"


def _s8_prepare_routes(weights, ext):
    routes = {}
    for layer, (kind, inst) in _S8_ROUTES.items():
        try:
            w = weights.get(layer)
            if kind == "r":
                S, WK, KU, HS = inst[:4]
                plan = s8r_pack(w, S=S, WK=WK, KU=KU, HS=HS)
                if plan is None:
                    print(f"[scratch8] {layer}: pack refused")
                    continue
                w_eff = w
                run = _s8_route_run("r", ext, _S8_RINST.index(inst), plan, 256, True)
                k = 8192
            else:
                N, K, RTC, S, WPT, KU = inst[:6]
                w_eff = w[:N].contiguous()
                plan = s8g_pack(w_eff, N, K, RTC, S, WPT, KU)
                if plan is None:
                    print(f"[scratch8] {layer}: pack refused")
                    continue
                run = _s8_route_run("g", ext, _S8_GINST.index(inst), plan, N, False)
                k = K
            ok, msg = _s8_validate(run, w_eff, k)
            print(f"[scratch8] {layer} m=8 route {kind}{inst}: {msg}")
            if ok:
                routes[layer] = (run, w_eff.shape[0] if kind == "g" else 256)
        except Exception as e:
            print(f"[scratch8] {layer}: {type(e).__name__}: {e}")
    return routes


_s8_previous_prepare = prepare
_s8_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = s8_build(_S8_RINST, _S8_GINST)
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _s8_previous_prepare(weights)
    th.join()
    state["s8"] = {}
    if "ext" in box:
        state["s8"] = _s8_prepare_routes(weights, box["ext"])
    else:
        print("[scratch8] build failed:", box.get("err"))
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    rt = state.get("s8", {}).get(cfg["layer"]) if x.shape[0] == 8 else None
    if (rt is not None and cfg["n"] == rt[1] and x.dtype == _s8_torch.bfloat16 and x.is_cuda and x.ndim == 2
            and x.is_contiguous() and x.data_ptr() % 16 == 0):
        ext = state.get("ctx_ext")
        if ext is not None:
            ext.ctx_bind(x.get_device())
        return rt[0](x)
    return _s8_previous_kernel_fn(data, state)


CODEC16_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

#define C16D __device__ __forceinline__

C16D uint4 codec16_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
C16D uint32_t codec16_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
C16D void codec16_cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
C16D void codec16_cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
C16D int4 codec16_lds4(uint32_t a) {
  int4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
C16D uint32_t codec16_lds1(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
C16D uint32_t codec16_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
template <int N>
C16D uint32_t codec16_rotl(uint32_t a) {
  if constexpr (N == 0) return a;
  else if constexpr (N > 0) return __funnelshift_l(a, a, N);
  else return __funnelshift_r(a, a, -N);
}
C16D uint32_t codec16_merge_n(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, 0x44444444, 0x72;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
C16D uint32_t codec16_sel(uint32_t a, uint32_t b, uint32_t m) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(m));
  return d;
}
C16D void codec16_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
C16D void codec16_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t rotated, low_high, high_high;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  asm("lop3.b32 %0, %1, %2, 0x87878787, 0xEC;" : "=r"(low_high) : "r"(C), "r"(T0));
  asm("lop3.b32 %0, %1, %2, 0x87878787, 0xEC;" : "=r"(high_high) : "r"(rotated), "r"(T0));
  a[0] = codec16_prmt(L0, low_high, 0x5140u);
  a[1] = codec16_prmt(L0, low_high, 0x7362u);
  a[2] = codec16_prmt(L1, high_high, 0x5140u);
  a[3] = codec16_prmt(L1, high_high, 0x7362u);
}

constexpr int CODEC16_RCAP = 12;

template <int WR, int WK, int N, int K, int CM>
__global__ void __launch_bounds__(256) codec16_gemv(const char* __restrict__ wp, const uint32_t* __restrict__ blkg,
                                                    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                    int m, uint32_t T0, float oscale, int cb) {
  constexpr int KU = 16, MT = 2, CP = 2, ST = 2, NW = WR * WK, NT = NW * 32;
  constexpr int GX = N / (WR * 16), G = GX * NW;
  constexpr int RB = 1408, SB = 1536;
  static_assert(K == WK * KU * 64, "geometry");
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gw = blockIdx.x * NW + warp;
  const int wk = warp / WR;
  const int c0 = wk * KU;
  constexpr int PO = CP * NW * SB, TO = PO + NW * MT * 512;
  unsigned char* rtab_g = smem + TO + warp * 2048;
  const uint32_t rtab = codec16_smem(rtab_g);
  const uint32_t bsm = codec16_smem(smem + PO) + warp * (MT * 512);

  {
    const char* bsrc = reinterpret_cast<const char*>(blkg + (size_t)gw * cb);
    for (int c = lane; c < cb / 4; c += 32) codec16_cp16(bsm + c * 16, bsrc + c * 16);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  const char* wq = wp + (size_t)gw * RB;
  constexpr size_t SSTR = (size_t)G * RB;
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  const uint32_t ring = codec16_smem(smem);
  auto stage = [&](int slot, int si) {
    const char* src = wq + (size_t)si * SSTR;
    const uint32_t dst = ring + (slot * NW + warp) * SB;
    codec16_cp16(dst + lane * 16, src + lane * 16);
    codec16_cp16(dst + 512 + lane * 16, src + 512 + lane * 16);
    codec16_cp16(dst + 1024 + lane * 16, src + 1024 + min(lane, 23) * 16);
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  stage(0, 0);
  stage(1, 1);
  uint4 xv[ST][MT][2];
  auto loadx = [&](int slot, int s) {
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
      xv[slot][n][0] = codec16_ldx(xp);
      xv[slot][n][1] = codec16_ldx(xp + 8);
    }
  };
  loadx(0, 0);
  loadx(1, 1);
#pragma unroll
  for (int q = 0; q < 4; ++q)
    asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(rtab + q * 512 + lane * 16), "r"(0u) : "memory");
  asm volatile("cp.async.wait_group 2;" ::: "memory");
  __syncwarp();
  {
    const int nf = (int)codec16_lds1(bsm + CODEC16_RCAP * 4);
    for (int j = lane; j < nf; j += 32) {
      uint32_t e;
      asm volatile("ld.shared.u16 %0, [%1];" : "=r"(e) : "r"(bsm + (CODEC16_RCAP + 1) * 4 + 2 * j) : "memory");
      atomicOr(reinterpret_cast<unsigned int*>(rtab_g + ((e >> 10) * 32 + ((e >> 5) & 31u)) * 4), 1u << (e & 31u));
    }
  }
  const uint32_t rw = lane < CODEC16_RCAP ? codec16_lds1(bsm + lane * 4) : 0xFFFFFFFFu;
  __syncwarp();

  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;

  auto stage_x = [&]() {
    const uint32_t e = __shfl_sync(0xffffffffu, rw, (lane >> 1) & 15);
    if (lane < 2 * CODEC16_RCAP && e != 0xFFFFFFFFu) {
      const uint32_t u = (e >> 26) & 15u, l = (e >> 21) & 31u, v = (e >> 16) & 31u;
      const int col = (c0 + (int)u) * 64 + (int)(l & 3u) * 16 + (int)(v >> 3) * 4 + (int)((v >> 2) & 1u) * 2;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const int tok = (lane & 1) * 8 + t;
        codec16_cp4(bsm + 64 + ((lane >> 1) * 16 + tok) * 4, x + (size_t)min(tok, m - 1) * K + col);
      }
    }
  };
  auto corrections_mma = [&]() {
    const uint32_t dhi = ((T0 & 0x7Fu) + 4u) << 8;
    const int nr = __popc(__ballot_sync(0xffffffffu, rw != 0xFFFFFFFFu));
    const uint32_t g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int p = 0; p < (CODEC16_RCAP + 7) / 8; ++p) {
      if (nr > 8 * p) {
        __syncwarp();
        uint32_t Af[4], B[MT][2];
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
          const int j = 8 * p + (int)t + 4 * hb;
          const uint32_t e = __shfl_sync(0xffffffffu, rw, j & 31);
          const bool ok = j < CODEC16_RCAP && e != 0xFFFFFFFFu;
          const uint32_t l = (e >> 21) & 31u, v = (e >> 16) & 31u, wt = e & 0xFFFFu;
          const uint32_t r = ((v >> 1) & 1u) * 8u + (l >> 2);
          const uint32_t pair = (((wt & 0x80FFu) | dhi) ^ 0x8000u) | (wt << 16);
          Af[2 * hb] = ok && r == g ? pair : 0u;
          Af[2 * hb + 1] = ok && r == g + 8u ? pair : 0u;
          const uint32_t sh = (v & 1u) ? 16u : 0u;
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            const uint32_t xv16 =
                (codec16_lds1(bsm + 64 + ((j % CODEC16_RCAP) * 16 + n * 8 + (int)g) * 4) >> sh) & 0xFFFFu;
            B[n][hb] = ok ? xv16 * 0x10001u : 0u;
          }
        }
#pragma unroll
        for (int n = 0; n < MT; ++n) codec16_mma(acc[n], Af, B[n][0], B[n][1]);
      }
    }
  };
  auto corrections = [&]() {
    __syncwarp();
    const uint32_t dhi = ((T0 & 0x7Fu) + 4u) << 8;
    const uint32_t q = rw != 0xFFFFFFFFu ? (rw >> 23) & 7u : 8u;
    uint32_t own = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const uint32_t bm = __ballot_sync(0xffffffffu, q == (uint32_t)g);
      if ((lane >> 2) == g) own = bm;
    }
    while (own) {
      const int j = __ffs(own) - 1;
      own &= own - 1;
      const uint32_t e = codec16_lds1(bsm + j * 4);
      const uint32_t v = (e >> 16) & 31u, wt = e & 0xFFFFu;
      const float ft = __uint_as_float(wt << 16), fd = __uint_as_float(((wt & 0x80FFu) | dhi) << 16);
      const int h = (v >> 1) & 1u;
      const uint32_t sh = (v & 1u) ? 16u : 0u;
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          const int tok = n * 8 + 2 * (lane & 3) + e2;
          const float xf = __uint_as_float((codec16_lds1(bsm + 64 + (j * 16 + tok) * 4) >> sh) << 16);
          float a = h ? acc[n][2 + e2] : acc[n][e2];
          a = fmaf(-fd, xf, a);
          a = fmaf(ft, xf, a);
          if (h) acc[n][2 + e2] = a;
          else acc[n][e2] = a;
        }
    }
  };
  auto step = [&](const int si, const int s, const bool refill, const int wg) {
    if (wg == 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
    else asm volatile("cp.async.wait_group 1;" ::: "memory");
    const uint32_t sb = ring + (s * NW + warp) * SB;
    const int4 w0 = codec16_lds4(sb + lane * 16), w1 = codec16_lds4(sb + 512 + lane * 16);
    uint32_t cw0 = codec16_lds1(sb + 1024 + lane * 4);
    uint32_t cw1 = codec16_lds1(sb + 1152 + lane * 4);
    uint32_t cw2 = codec16_lds1(sb + 1280 + lane * 4);
    const uint32_t R = codec16_lds1(rtab + (si * 32 + lane) * 4);
    uint32_t A[16];
    uint32_t c3w = codec16_sel(cw1 >> 1, cw0 >> 2, 0x11111111u);
    c3w = codec16_sel(c3w, cw2 << 1, 0x88888888u);
    cw0 = codec16_merge_n(cw0, codec16_rotl<2>(R));
    cw1 = codec16_merge_n(cw1, codec16_rotl<1>(R));
    cw2 = codec16_merge_n(cw2, R);
    const uint32_t cw3 = codec16_merge_n(c3w, codec16_rotl<-1>(R));
    codec16_dec((uint32_t)w0.x, (uint32_t)w0.y, cw0, T0, A + 0);
    codec16_dec((uint32_t)w0.z, (uint32_t)w0.w, cw1, T0, A + 4);
    codec16_dec((uint32_t)w1.x, (uint32_t)w1.y, cw2, T0, A + 8);
    codec16_dec((uint32_t)w1.z, (uint32_t)w1.w, cw3, T0, A + 12);
    if (refill) stage(s, si + CP);
    uint32_t b[MT][8];
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
      b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
    }
    if (refill) loadx(s, si + ST);
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int qq = 0; qq < 4; ++qq) codec16_mma(acc[n], A + 4 * qq, b[n][2 * qq], b[n][2 * qq + 1]);
  };
#pragma unroll 1
  for (int i = 0; i < KU / 2; i += ST) {
    step(i, 0, true, 1);
    step(i + 1, 1, true, 1);
  }
  stage_x();
#pragma unroll 1
  for (int i = KU / 2; i < 3 * KU / 4; i += ST) {
    step(i, 0, true, 1);
    step(i + 1, 1, true, 1);
  }
  if constexpr (CM == 1) corrections_mma();
  else corrections();
#pragma unroll 1
  for (int i = 3 * KU / 4; i < KU - ST; i += ST) {
    step(i, 0, true, 1);
    step(i + 1, 1, true, 1);
  }
  step(KU - 2, 0, false, 1);
  step(KU - 1, 1, false, 0);

  float4* part = reinterpret_cast<float4*>(smem + PO);
  constexpr int NI = WR * MT * 32;
  const int row0 = blockIdx.x * WR * 16;
#pragma unroll
  for (int n = 0; n < MT; ++n) part[(warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  __syncthreads();
  for (int idx = tid; idx < NI; idx += NT) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < WK; ++p) {
      const float4 qv = part[p * NI + idx];
      v.x += qv.x; v.y += qv.y; v.z += qv.z; v.w += qv.w;
    }
    const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c] * oscale);
    }
  }
}

template <int WR, int WK, int N, int K, int CM>
static int codec16_launch_t(int64_t wp, int64_t blk, int64_t x, int64_t out, int m, int64_t t0, double oscale, int cb,
                            int64_t stream, int query) {
  auto kern = codec16_gemv<WR, WK, N, K, CM>;
  constexpr int NW = WR * WK;
  if (cb * 4 > 1024 || cb % 4 || cb < 16) return -7;
  const size_t sm = (size_t)2 * NW * 1536 + (size_t)NW * 2 * 512 + (size_t)NW * 2048;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = optin - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
  }
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if (query == 3) { int v = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, NW * 32, sm); return v; }
  if (m < 1 || m > 16) return -5;
  kern<<<N / (WR * 16), NW * 32, sm, (cudaStream_t)stream>>>(
      reinterpret_cast<const char*>(wp), reinterpret_cast<const uint32_t*>(blk),
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out), m,
      (uint32_t)(t0 & 0xffffffff), (float)oscale, cb);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int codec16_launch(int inst, int64_t wp, int64_t blk, int64_t x, int64_t out, int m, int64_t t0, double oscale, int cb,
                   int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""
CODEC16_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\nint codec16_launch(int inst, int64_t wp, int64_t blk, "
               "int64_t x, int64_t out, int m, int64_t t0, double oscale, int cb, int64_t stream, int query);\n")
CODEC16_ROUTES = {"pooler": (0, 4096, 8192, 1, 8)}
import os as _codec16_os
if _codec16_os.environ.get("CODEC16_UNPOOLER", "1") == "1":
    CODEC16_ROUTES["unpooler"] = (1, 8192, 4096, 2, 4)
CODEC16_CM = {"pooler": int(_codec16_os.environ.get("CODEC16_PCM", "0")),
              "unpooler": int(_codec16_os.environ.get("CODEC16_UCM", "1"))}
CODEC16_SC = {"pooler": _codec16_os.environ.get("CODEC16_PSC", ""), "unpooler": _codec16_os.environ.get("CODEC16_USC", "")}
CODEC16_KU = 16
CODEC16_RCAP = 12
CODEC16_NIB = (0, 8, 16, 24, 4, 12, 20, 28)
CODEC16_SPOS = (7, 15, 23, 31, 11, 19, 27, 3)
CODEC16_NIBIDX = tuple(v // 4 for v in CODEC16_NIB)


def codec16_build():
    cases = []
    for layer, (inst, n, k, wr, wk) in (("pooler", (0, 4096, 8192, 1, 8)), ("unpooler", (1, 8192, 4096, 2, 4))):
        cases.append(f"    case {inst}: return codec16_launch_t<{wr}, {wk}, {n}, {k}, {CODEC16_CM[layer]}>(wp, blk, x, out, m, "
                     "t0, oscale, cb, stream, query);")
    src = CODEC16_CUDA.replace("@@CASES@@", "\n".join(cases))
    name = "bf16_codec16_p_" + hashlib.sha256((src + CODEC16_CPP).encode()).hexdigest()[:12]
    return load_inline(name, CODEC16_CPP, cuda_sources=src, functions=["codec16_launch"],
                       extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _codec16_i32(v):
    v = v.to(torch.int64) & 0xFFFFFFFF
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def _codec16_records(v, wr, wk):
    r, c = v.shape[:2]
    nw = wr * wk
    G = (r // wr) * nw
    dev = v.device
    si = torch.arange(CODEC16_KU, device=dev).view(CODEC16_KU, 1)
    gw = torch.arange(G, device=dev).view(1, G)
    cta, warp = gw // nw, gw % nw
    tile = (cta * wr + warp % wr).expand(CODEC16_KU, G)
    chunk = ((warp // wr) * CODEC16_KU + si).expand(CODEC16_KU, G)
    return v[tile, chunk]


def _codec16_window(eh):
    hist = torch.bincount(eh.flatten(), minlength=128).double().cpu()
    best = None
    for b in range(0, 121):
        nrm = hist[b + 4:b + 8].sum()
        flp = hist[b:b + 4].sum()
        rare = hist.sum() - nrm - flp
        score = float(flp + 50 * rare)
        if best is None or score < best[0]:
            best = (score, b)
    return best[1], best[0]


def codec16_pack(w, wr, wk, force_sc=""):
    if w.dtype != torch.bfloat16 or not w.is_cuda or w.dim() != 2:
        return None
    n, k = w.shape
    KU = CODEC16_KU
    if n % (wr * 16) or k != wk * KU * 64:
        return None
    G = (n // (wr * 16)) * wr * wk
    dev = w.device
    wf = w.float()
    best = None
    for s in ((0, 1) if force_sc == "" else (int(force_sc),)):
        ws = (wf * (2.0 ** s)).to(torch.bfloat16)
        if not torch.isfinite(ws.float()).all() or not torch.equal(ws.float(), wf * (2.0 ** s)):
            continue
        base, score = _codec16_window((ws.view(torch.int16).to(torch.int32) >> 8) & 127)
        if best is None or score < best[0]:
            best = (score, s, base)
    if best is None:
        return None
    _, sc, base = best
    j = (8 - base % 8) % 8
    sc, base = sc + 2 * j, base + j
    if base + 7 > 127:
        return None
    ws = (wf * (2.0 ** sc)).to(torch.bfloat16)
    if not torch.isfinite(ws.float()).all() or not torch.equal(ws.float(), wf * (2.0 ** sc)):
        return None
    del wf
    bits = ws.contiguous().view(torch.int16).to(torch.int32) & 65535
    units = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
    vr = _codec16_records(units, wr, wk)
    del units, bits
    lo = vr & 255
    sign = (vr >> 15) & 1
    eh = (vr >> 8) & 127
    normal = (eh >= base + 4) & (eh <= base + 7)
    flipped = (eh >= base) & (eh <= base + 3)
    rare = ~(normal | flipped)
    s = torch.where(normal, eh - base - 4, torch.where(flipped, eh - base, torch.zeros_like(eh)))
    nib = torch.tensor(CODEC16_NIB, device=dev).long()
    pos = torch.tensor(CODEC16_SPOS, device=dev).long()
    cw = ((s.view(KU, G, 32, 4, 8).long() << nib) + (sign.view(KU, G, 32, 4, 8).long() << pos)).sum(-1)
    c3 = cw[..., 3]
    cw0 = cw[..., 0] | ((c3 & 0x11111111) << 2)
    cw1 = cw[..., 1] | ((c3 & 0x22222222) << 1)
    cw2 = cw[..., 2] | ((c3 & 0x88888888) >> 1)
    lo8 = lo.to(torch.uint8)
    rec = torch.empty(KU, G, 1408, dtype=torch.uint8, device=dev)
    rec[..., 0:512] = lo8[..., :16].reshape(KU, G, 512)
    rec[..., 512:1024] = lo8[..., 16:].reshape(KU, G, 512)
    rec[..., 1024:1408] = torch.stack([_codec16_i32(cw0), _codec16_i32(cw1), _codec16_i32(cw2)], 2).contiguous() \
        .view(torch.uint8).view(KU, G, 384)
    wp = rec.view(-1).contiguous()
    del rec, cw, cw0, cw1, cw2, c3, lo8
    jj = torch.arange(32, device=dev)
    rho_of = 4 * torch.tensor(CODEC16_NIBIDX, device=dev)[jj % 8] + jj // 8
    fi, fg, fl, fv = flipped.nonzero().unbind(1)
    fe = (fi.long() << 10) | (fl.long() << 5) | rho_of[fv].long()
    order = torch.argsort(fg.long() * (1 << 14) + fe)
    fg_s, fe_s = fg[order].long(), fe[order]
    frank = torch.arange(len(fg_s), device=dev) - torch.searchsorted(fg_s, fg_s)
    nfl = torch.bincount(fg_s, minlength=G)
    nmax = int(nfl.max()) if len(fg_s) else 0
    ri, rg, rl, rv = rare.nonzero().unbind(1)
    ent = (ri.long() << 26) | (rl.long() << 21) | (rv.long() << 16) | vr[ri, rg, rl, rv].long()
    rorder = torch.argsort(rg.long() * 1024 + ri.long() * 32 + rl.long())
    rg_s, ent_s = rg[rorder].long(), ent[rorder]
    rrank = torch.arange(len(rg_s), device=dev) - torch.searchsorted(rg_s, rg_s)
    if len(rrank) and int(rrank.max()) >= CODEC16_RCAP:
        return None
    cb = (CODEC16_RCAP + 1 + (nmax + 1) // 2 + 3) // 4 * 4
    if cb * 4 > 1024:
        return None
    blk = torch.zeros(G, cb, dtype=torch.int64, device=dev)
    blk[:, :CODEC16_RCAP] = -1
    blk[rg_s, rrank] = ent_s
    blk[:, CODEC16_RCAP] = nfl
    blk.view(-1).index_add_(0, fg_s * cb + CODEC16_RCAP + 1 + frank // 2, fe_s << (16 * (frank % 2)))
    blk = _codec16_i32(blk).contiguous().view(-1)
    return {"wp": wp, "blk": blk, "cb": cb, "sc": sc, "base": base, "t0": base * 0x01010101, "oscale": 2.0 ** (-sc),
            "n": n, "k": k, "wr": wr, "wk": wk, "G": G, "records": vr,
            "n_flip": int(nfl.sum()), "n_rare": int(len(rg_s)),
            "bits": 8.0 * (wp.numel() + blk.numel() * 4) / (n * k)}


def codec16_unpack(pk):
    KU, G, cb, base = CODEC16_KU, pk["G"], pk["cb"], pk["base"]
    dev = pk["wp"].device
    rec = pk["wp"].view(KU, G, 1408)
    lo = torch.cat([rec[..., 0:512].reshape(KU, G, 32, 16), rec[..., 512:1024].reshape(KU, G, 32, 16)], -1).to(torch.int64)
    cws = rec[..., 1024:1408].contiguous().view(torch.int32).view(KU, G, 3, 32).to(torch.int64) & 0xFFFFFFFF
    cw0, cw1, cw2 = cws[:, :, 0], cws[:, :, 1], cws[:, :, 2]
    c3 = ((cw0 >> 2) & 0x11111111) | ((cw1 >> 1) & 0x22222222) | ((cw2 << 1) & 0x88888888)
    cw = torch.stack([cw0, cw1, cw2, c3], -1)
    nib = torch.tensor(CODEC16_NIB, device=dev).long()
    pos = torch.tensor(CODEC16_SPOS, device=dev).long()
    s = ((cw[..., None] >> nib) & 3).reshape(KU, G, 32, 32)
    sg = ((cw[..., None] >> pos) & 1).reshape(KU, G, 32, 32)
    blk = pk["blk"].view(G, cb).to(torch.int64) & 0xFFFFFFFF
    nfl = blk[:, CODEC16_RCAP]
    halves = torch.stack([blk[:, CODEC16_RCAP + 1:] & 0xFFFF, blk[:, CODEC16_RCAP + 1:] >> 16], -1).reshape(G, -1)
    ok = torch.arange(halves.shape[1], device=dev).view(1, -1) < nfl.view(G, 1)
    gi = torch.arange(G, device=dev).view(G, 1).expand_as(halves)[ok]
    e = halves[ok]
    R = torch.zeros(KU * G * 32, dtype=torch.int64, device=dev)
    R.index_add_(0, ((e >> 10) * G + gi) * 32 + ((e >> 5) & 31), torch.ones_like(e) << (e & 31))
    R = R.view(KU, G, 32)
    jj = torch.arange(32, device=dev)
    rho = 4 * torch.tensor(CODEC16_NIBIDX, device=dev)[jj % 8] + jj // 8
    flip = (R[..., None] >> rho) & 1
    val = sg << 15 | torch.where(flip == 1, base + s, base + 4 + s) << 8 | lo
    ent = blk[:, :CODEC16_RCAP]
    okr = ent != 0xFFFFFFFF
    gr = torch.arange(G, device=dev).view(G, 1).expand(G, CODEC16_RCAP)[okr]
    e = ent[okr]
    si, ln, v, wt = e >> 26, (e >> 21) & 31, (e >> 16) & 31, e & 0xFFFF
    if not bool((val[si, gr, ln, v] == ((wt & 0x80FF) | ((base + 4) << 8))).all()):
        return None
    val[si, gr, ln, v] = wt
    return val.to(torch.int32)


def codec16_plans(ext, weights):
    st = {"ext": ext, "plans": {}}
    for layer, (inst, n, k, wr, wk) in CODEC16_ROUTES.items():
        w = weights.get(layer)
        if w is None or w.dtype != torch.bfloat16 or tuple(w.shape) != (n, k):
            continue
        pk = codec16_pack(w, wr, wk, CODEC16_SC.get(layer, ""))
        if pk is None:
            continue
        recs = pk.pop("records")
        un = codec16_unpack(pk)
        exact = un is not None and bool(torch.equal(un, recs))
        del recs, un
        if not exact:
            print(f"[codec16] {layer}: unpack != W, keeping the leader's route")
            continue
        if ext.codec16_launch(inst, 0, 0, 0, 0, 16, pk["t0"], pk["oscale"], pk["cb"], 0, 2) < 0:
            continue
        pk["inst"] = inst
        st["plans"][layer] = pk
    return st


def codec16_run(x, layer, n, state):
    sp = state["plans"].get(layer)
    if (sp is None or x.ndim != 2 or not 9 <= x.shape[0] <= 16 or n != sp["n"] or x.shape[1] != sp["k"]
            or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16
            or x.device != sp["wp"].device):
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = state["ext"].codec16_launch(sp["inst"], sp["wp"].data_ptr(), sp["blk"].data_ptr(), x.data_ptr(),
                                     out.data_ptr(), x.shape[0], sp["t0"], sp["oscale"], sp["cb"],
                                     torch.cuda.current_stream().cuda_stream, 0)
    if rc:
        raise RuntimeError(f"codec16 launch failed: {rc}")
    return out


_codec16_previous_prepare = prepare
_codec16_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = codec16_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _codec16_previous_prepare(weights)
    th.join()
    state["codec16"] = None
    if "ext" in box:
        try:
            state["codec16"] = codec16_plans(box["ext"], weights)
            print("[codec16] S11-P routes:", {ly: "%.3f b/v, %d flips, %d rare" % (p["bits"], p["n_flip"], p["n_rare"])
                                             for ly, p in state["codec16"]["plans"].items()})
        except Exception as e:
            print("[codec16] plan failed:", e)
    else:
        print("[codec16] build failed:", box.get("err"))
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    layer = cfg["layer"]
    if layer in CODEC16_ROUTES and 9 <= x.shape[0] <= 16 and state.get("codec16") is not None:
        ext = state.get("ctx_ext")
        if ext is not None:
            ext.ctx_bind(x.get_device())
        out = codec16_run(x, layer, cfg["n"], state["codec16"])
        if out is not None:
            return out
    return _codec16_previous_kernel_fn(data, state)


# MIT, Copyright (c) 2026 Nathen Fernandes; _O128_CUDA) re-instantiated at BK 64 / ST 8 (k64 stages: a 24 KB first
import hashlib as _o128x_hashlib
import threading as _o128x_threading

_O128X_ON = 1
_O128X_VARIANT = "128,64,8,3,1,1,1,1"
_O128X_EDITS = (
    ("namespace nov1_n16_ol", "namespace o128x_ol"),
    ("nov1_n16_ol::ol_launch", "o128x_ol::ol_launch"),
    ("template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>\n__global__",
     "template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int TS>\n__global__"),
    ("const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,",
     "const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,const __grid_constant__ CUtensorMap to,"),
    ('''      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}''', '''      uint32_t d=TS ? base+cb*128+((((rb>>3)^(cb&7)))<<4) : base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
    if constexpr(TS) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
      if(tid==0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" :: "l"(&to),"r"(base),"r"(nt*R),"r"(mt*T) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
    }
  }
  if constexpr(!TS) {
    __syncthreads();
    for(int q=tid;q<T*(R/8);q+=TH) {
      int token=q/(R/8),row=(q%(R/8))*8;
      if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
    }
  }
}'''),
    ("template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>\nstatic int ol_launch_t(",
     '''int ol_omap(CUtensorMap* tm,const void* ptr,int m,int box) {  // out [m][8192] bf16, box {64 rows, box tokens}, SW128
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={8192,uint64_t(m)},stride[]={8192*2};
  uint32_t b[]={64,uint32_t(box)},es[]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int TS>
static int ol_launch_t('''),
    ("auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;", "auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW,TS>;"),
    ("rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;",
     "rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;\n  CUtensorMap to;\n  rc=ol_omap(&to,(void*)out,m,T);if(rc)return rc;"),
    ("fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,",
     "fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,to,(const uint8_t*)w,"),
    ("switch(id) {case 0: return ol_launch_t<128,128,4,3,1,1,1>(x,w,out,m,stream,query); default:return -99;}",
     "switch(id) {case 0: return ol_launch_t<" + _O128X_VARIANT + ">(x,w,out,m,stream,query); default:return -99;}"),
)


def _o128x_source():
    src = _O128_CUDA
    for old, new in _O128X_EDITS:
        if src.count(old) != 1:
            return None
        src = src.replace(old, new)
    return src


_O128X_CUDA = _o128x_source()
_O128X_NAME = ('bf16_o128x_ol_' + _o128x_hashlib.sha256((str(_O128X_CUDA) + str(_O128X_ON)).encode()).hexdigest()[:12])


def _o128x_build():
    return load_inline(_O128X_NAME, cpp_sources=_O128_CPP, cuda_sources=_O128X_CUDA, functions=['ol_launch'],
                       no_implicit_headers=True, with_pytorch_error_handling=False,
                       extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'])


def _o128x_validate(ext, route):
    dev = route['packed'].device
    gen = torch.Generator(device=dev).manual_seed(4242)
    xs = [torch.randn((128, 1024), generator=gen, device=dev).to(torch.bfloat16)]
    p = torch.zeros((128, 1024), device=dev)
    p[torch.arange(128, device=dev), torch.randint(1024, (128,), generator=gen, device=dev)] = 2.0 ** torch.randint(
        -3, 8, (128,), generator=gen, device=dev).float()
    xs.append(p.to(torch.bfloat16))
    stream = torch.cuda.current_stream().cuda_stream
    for x in xs:
        ref = torch.empty((128, 8192), device=dev, dtype=torch.bfloat16)
        out = torch.full((128, 8192), float('nan'), device=dev, dtype=torch.bfloat16)
        rc0 = route['ext'].ol_launch(0, x.data_ptr(), route['packed'].data_ptr(), ref.data_ptr(), 128, stream, 0, dev.index)
        rc1 = ext.ol_launch(0, x.data_ptr(), route['packed'].data_ptr(), out.data_ptr(), 128, stream, 0, dev.index)
        torch.cuda.synchronize()
        if rc0 or rc1 or not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
            return False
    return True


_o128x_previous_prepare = prepare
_o128x_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            if _O128X_ON and _O128X_CUDA is not None:
                box['ext'] = _o128x_build()
        except Exception as e:
            box['err'] = e
    th = _o128x_threading.Thread(target=build, daemon=True)
    th.start()
    state = _o128x_previous_prepare(weights)
    th.join()
    state['o128x'] = None
    base = state.get('o128')
    if 'ext' in box and base is not None:
        try:
            ext = box['ext']
            dev = base['packed'].device.index
            stream = torch.cuda.current_stream().cuda_stream
            q = [ext.ol_launch(0, 0, 0, 0, 128, stream, i, dev) for i in range(1, 6)]
            if min(q) >= 0 and q[0] % 10000 == 0 and q[2] >= 1 and q[2] * q[4] >= 128 and _o128x_validate(ext, base):
                state['o128x'] = {'ext': ext, 'packed': base['packed']}
            print(f"[o128x] ol BK64/ST8/TMA-store route: queries {q}, enabled {state['o128x'] is not None}")
        except Exception as e:
            print(f"[o128x] route disabled: {type(e).__name__}: {e}")
    elif 'err' in box:
        print(f"[o128x] build failed: {box['err']}")
    return state


def kernel_fn(data, state):
    cfg, x = data['config'], data['x']
    route = state.get('o128x')
    if (route is not None and cfg['layer'] == 'o' and cfg['n'] == 8192 and x.ndim == 2 and x.shape[0] == 128
            and x.shape[1] == 1024 and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0):
        out = torch.empty((128, 8192), device=x.device, dtype=torch.bfloat16)
        rc = route['ext'].ol_launch(0, x.data_ptr(), route['packed'].data_ptr(), out.data_ptr(), 128,
                                    torch.cuda.current_stream().cuda_stream, 0, x.device.index)
        if rc:
            raise RuntimeError(f'o128x launch failed: {rc}')
        return out
    return _o128x_previous_kernel_fn(data, state)


_C32P_CUDA = r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>
#ifndef C11S
#define C11S 0
#endif
#ifndef C11FLATE
#define C11FLATE 0
#endif
#ifndef C11ESPIN
#define C11ESPIN 0
#endif
#ifndef C11FL
#define C11FL 16
#endif
#ifndef C11FCAP
#define C11FCAP 8
#endif
#ifndef C11ABL
#define C11ABL 0
#endif
#define C11IN3 (C11S >= 3 && C11S <= 5)
#define C11IN4 (C11S >= 4 && C11S <= 5)
#ifndef C11MB
#define C11MB 0
#endif
#ifndef C11VAR
#define C11VAR 0
#endif
#ifndef C11OR
#define C11OR 0
#endif
#ifndef C11NACC
#define C11NACC 1
#endif
#ifndef C11NSTG
#define C11NSTG 0
#endif
#ifndef C11TLATE
#define C11TLATE 0
#endif
#ifndef C11TB
#define C11TB 16
#endif
#ifndef C11NST
#define C11NST 16
#endif
#ifndef C11G
#define C11G 32
#endif
#ifndef C11SC
#define C11SC 1
#endif
namespace c32sp32 {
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
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

__device__ __forceinline__ uint32_t c11_sel(uint32_t a, uint32_t b, uint32_t m) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(m));
  return d;
}
__device__ __forceinline__ uint32_t c11_merge_n(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, 0x44444444, 0x72;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void c11_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
#if C11OR
  uint32_t low_high, high_high;
  asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(low_high) : "r"(C), "r"(T0));
  asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(high_high) : "r"(rotated), "r"(T0));
#else
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
#endif
  a[0] = prmt(L0, low_high, 0x5140u);
  a[1] = prmt(L0, low_high, 0x7362u);
  a[2] = prmt(L1, high_high, 0x5140u);
  a[3] = prmt(L1, high_high, 0x7362u);
}


__device__ __forceinline__ uint32_t c32_lds_p(uint32_t addr, uint32_t pred) {
  uint32_t v = 0u;
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.shared.u32 %0, [%1];\n}\n" : "+r"(v) : "r"(addr), "r"(pred) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t c32_lds8_p32(uint32_t addr, uint32_t pred) {
  uint32_t v = 32u;
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.shared.u8 %0, [%1];\n}\n" : "+r"(v) : "r"(addr), "r"(pred) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t c32_bit(uint32_t b) {
  uint32_t d;
  asm("shl.b32 %0, %1, %2;" : "=r"(d) : "r"(1u), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t c32_lds16_p(uint32_t addr, uint32_t pred) {
  uint32_t v = 0u;
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.shared.u16 %0, [%1];\n}\n" : "+r"(v) : "r"(addr), "r"(pred) : "memory");
  return v;
}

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
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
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
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1) + (C11S == 2 || C11S == 5 ? 1 : 0)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K,
           const uint16_t* __restrict__ ftab) {
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? (C11S ? 704 : 768) : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU + (C11IN3 ? C11FL : 0) + (C11S == 6 || C11S == 7 ? C11MB : 0);
  constexpr int WBYW = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);
  constexpr int C11MR = C11S == 3 ? NSTAGE : 4;
  constexpr int C11LU = NW * UPW * (NT / 2);
  unsigned char* c11base = reinterpret_cast<unsigned char*>(ptab_s + pmax) + 128 + NWR * WSK * NT * 32 * 16;
  uint16_t* ftab_s = reinterpret_cast<uint16_t*>(c11base);
  uint32_t* maps = reinterpret_cast<uint32_t*>(c11base + (C11S == 3 ? 0 : C11IN4 ? ((C11FL + 15) & ~15) : ((C11FCAP * 2 + 15) & ~15)));
  const uint32_t fbar = (uint32_t)__cvta_generic_to_shared(maps + C11MR * C11LU * 32);
  const uint32_t mapfull0 = fbar + 8, mapempty0 = fbar + 8 + 8 * C11MR;
  const uint32_t c7t = (uint32_t)__cvta_generic_to_shared(c11base), c7bar = c7t + C11TB;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);
  const int gs0 = (crank * tst) / CL;
  const int nst = ((crank + 1) * tst) / CL - gs0;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (C11IN3) {
      for (int i = 0; i < C11MR; ++i) mbar_init(mapfull0 + 8 * i, 1);
      if constexpr (C11IN4) mbar_init(fbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if constexpr (C11IN4) {
      mbar_expect_tx(fbar, C11FL);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ftab_s), ftab + (size_t)cta * (C11FL / 2), C11FL, fbar);
    }
    if constexpr (C11S == 7 && !C11TLATE) {
      mbar_init(c7bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(c7bar, C11TB);
      bulk_g2s(c7t, reinterpret_cast<const uint8_t*>(ftab) + (size_t)cta * C11TB, C11TB, c7bar);
    }
    if constexpr (C11S == 7 && C11TLATE) mbar_init(c7bar, 1);
    if constexpr (C11S == 2 && C11ABL != 5 && !C11FLATE) {
      mbar_init(fbar, 1);
      for (int i = 0; i < C11MR; ++i) { mbar_init(mapfull0 + 8 * i, 1); mbar_init(mapempty0 + 8 * i, NW); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(fbar, C11FCAP * 2);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ftab_s), ftab + (size_t)cta * C11FCAP, C11FCAP * 2, fbar);
    }
    if constexpr (C11S == 2 && C11ABL != 5 && C11FLATE) {
      mbar_init(fbar, 1);
      for (int i = 0; i < C11MR; ++i) { mbar_init(mapfull0 + 8 * i, 1); mbar_init(mapempty0 + 8 * i, NW); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, XBYr + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if constexpr (C11S == 7 && C11TLATE) {
      mbar_expect_tx(c7bar, C11TB);
      bulk_g2s(c7t, reinterpret_cast<const uint8_t*>(ftab) + (size_t)cta * C11TB, C11TB, c7bar);
    }
    if constexpr (C11S == 2 && C11FLATE) {
      mbar_expect_tx(fbar, C11FCAP * 2);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ftab_s), ftab + (size_t)cta * C11FCAP, C11FCAP * 2, fbar);
    }
    if (COMP) {
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        uint32_t wby = WBY;
        if constexpr (C11S == 7 && C11VAR) {
          if (st >= NSTAGE) {
            if (st == NSTAGE) mbar_wait(c7bar, 0);
            uint32_t v;
            asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(c7t + (C11G == 1 ? 10 : C11G == 32 ? 6 : 12) * C11NST * NW * UPW * (NT / 2) + 2 * (gs0 + st)) : "memory");
            wby = v * 16u;
          }
        }
        if constexpr (C11S == 6 && C11VAR) {
          if (st >= NSTAGE) {
            uint32_t v;
            asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(s0 + XBY + WBYW + NW * UPW * (NT / 2) * (C11G == 32 ? 4 : 8)) : "memory");
            wby = v * 16u;
          }
        }
        mbar_expect_tx(full0 + 8 * slot, XBYr + wby);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, wby, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if constexpr (C11S == 5) {
    if (warp == NW + 1 + NESC) {
      auto build_map = [&](const uint16_t* fl, int sm) {
        uint32_t* mp = maps + (sm % C11MR) * C11LU * 32;
#pragma unroll
        for (int i = 0; i < C11LU; ++i) mp[i * 32 + lane] = 0u;
        __syncwarp();
        const int nfl = fl[0];
        for (int j = lane; j < nfl; j += 32) {
          const uint32_t e = fl[1 + j];
          atomicOr(mp + (e >> 5), 1u << (e & 31u));
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(mapfull0 + 8 * (sm % C11MR));
      };
      mbar_wait(fbar, 0);
      build_map(ftab_s, 0);
      for (int st = 0; st + 1 < nst; ++st) {
        const int slot = st % NSTAGE;
        mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
        build_map(reinterpret_cast<const uint16_t*>(gbase + slot * SST + XBY + WBYW), st + 1);
      }
      return;
    }
  }
  if constexpr (C11S == 2) {
    if (warp == NW + 1 + NESC) {
      if (C11ABL == 5) return;
      mbar_wait_sleep(fbar, 0);
      if (C11ABL == 1) return;
      for (int st = 0; st < nst; ++st) {
        const int ms = st % C11MR;
        if (st >= C11MR) mbar_wait_sleep(mapempty0 + 8 * ms, ((st / C11MR) - 1) & 1);
        uint32_t* mp = maps + ms * C11LU * 32;
#pragma unroll
        for (int i = 0; i < C11LU; ++i) mp[i * 32 + lane] = 0u;
        __syncwarp();
        const int a = ftab_s[gs0 + st], b = ftab_s[gs0 + st + 1];
        if (C11ABL != 2) {
          for (int j = a + lane; j < b; j += 32) {
            const uint32_t e = ftab_s[j];
            atomicOr(mp + (e >> 5), 1u << (e & 31u));
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(mapfull0 + 8 * ms);
      }
      return;
    }
  }
  if (warp >= NW + 1) {
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
    __syncwarp();
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        if (C11ESPIN) mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
        else mbar_wait_sleep(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        if constexpr (C11S == 4) {
          auto build_map = [&](const uint16_t* fl, int sm) {
            uint32_t* mp = maps + (sm % C11MR) * C11LU * 32;
#pragma unroll
            for (int i = 0; i < C11LU; ++i) mp[i * 32 + lane] = 0u;
            __syncwarp();
            const int nfl = fl[0];
            for (int j = lane; j < nfl; j += 32) {
              const uint32_t e = fl[1 + j];
              atomicOr(mp + (e >> 5), 1u << (e & 31u));
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(mapfull0 + 8 * (sm % C11MR));
          };
          if (st == 0) {
            mbar_wait_sleep(fbar, 0);
            build_map(ftab_s, 0);
          }
          if (st + 1 < nst) build_map(reinterpret_cast<const uint16_t*>(xs + XBY + WBYW), st + 1);
        }
        if constexpr (C11S == 3) {
          uint32_t* mp = maps + slot * C11LU * 32;
#pragma unroll
          for (int i = 0; i < C11LU; ++i) mp[i * 32 + lane] = 0u;
          __syncwarp();
          const uint16_t* fl = reinterpret_cast<const uint16_t*>(xs + XBY + WBYW);
          const int nfl = fl[0];
          for (int j = lane; j < nfl; j += 32) {
            const uint32_t e = fl[1 + j];
            atomicOr(mp + (e >> 5), 1u << (e & 31u));
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(mapfull0 + 8 * slot);
        }
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * (C11S ? 1.0f / (float)(1 << C11SC) : 1.0f) * __bfloat162float(v);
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

  constexpr int C32LPW = UPW * (NT / 2);
  constexpr int C32H = C11G == 32 ? 1 : 2;
  constexpr int C32HDR = (6 * C32H * C11LU + 15) & ~15;
  uint32_t c32lt, c32eq;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(c32lt));
  asm("mov.u32 %0, %%lanemask_eq;" : "=r"(c32eq));
  if constexpr (C11S == 7 && C11ABL != 1) mbar_wait(c7bar, 0);
  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    uint32_t c32p[C32LPW * C32H], c32o[(C32LPW * C32H + 1) / 2], r6[C32LPW];
    uint32_t c7a[C32LPW * C32H], c7q[C32LPW * C32H];
    if constexpr (C11S == 7 && C11G == 1 && C11ABL != 1) {
      const uint32_t pa = c7t + 4 * ((gs0 + st) * C11LU * 2 + warp * C32LPW * 2);
      const uint32_t oa = c7t + 8 * C11NST * C11LU + (gs0 + st) * C11LU * 2 + warp * C32LPW * 2;
      if constexpr (C32LPW == 4) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32p[0]), "=r"(c32p[1]), "=r"(c32p[2]), "=r"(c32p[3]) : "r"(pa) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32p[4]), "=r"(c32p[5]), "=r"(c32p[6]), "=r"(c32p[7]) : "r"(pa + 16) : "memory");
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c32o[0]), "=r"(c32o[1]) : "r"(oa) : "memory");
      } else {
        static_assert(C32LPW == 2, "c32 S1: 2 or 4 lane-units per warp");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32p[0]), "=r"(c32p[1]), "=r"(c32p[2]), "=r"(c32p[3]) : "r"(pa) : "memory");
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(c32o[0]) : "r"(oa) : "memory");
      }
#pragma unroll
      for (int j = 0; j < C32LPW; ++j) {
        const uint32_t ow = c32o[j >> 1] >> (16 * (j & 1));
        c7a[2 * j] = (ow & 0xFFu) + __popc(c32p[2 * j] & c32lt);
        c7a[2 * j + 1] = 4u * (((ow >> 8) & 0xFFu) + __popc(c32p[2 * j + 1] & c32lt));
        c7q[2 * j] = c32p[2 * j] & c32eq;
        c7q[2 * j + 1] = c32p[2 * j + 1] & c32eq;
      }
    }
    if constexpr (C11S == 7 && C11G != 1 && C11ABL != 1) {
      const uint32_t pa = c7t + 4 * ((gs0 + st) * C11LU * C32H + warp * C32LPW * C32H);
      const uint32_t oa = c7t + 4 * C11NST * C11LU * C32H + 2 * ((gs0 + st) * C11LU * C32H + warp * C32LPW * C32H);
      if constexpr (C32LPW * C32H == 8) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32p[0]), "=r"(c32p[1]), "=r"(c32p[2]), "=r"(c32p[3]) : "r"(pa) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32p[4]), "=r"(c32p[5]), "=r"(c32p[6]), "=r"(c32p[7]) : "r"(pa + 16) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32o[0]), "=r"(c32o[1]), "=r"(c32o[2]), "=r"(c32o[3]) : "r"(oa) : "memory");
      } else if constexpr (C32LPW * C32H == 4) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32p[0]), "=r"(c32p[1]), "=r"(c32p[2]), "=r"(c32p[3]) : "r"(pa) : "memory");
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c32o[0]), "=r"(c32o[1]) : "r"(oa) : "memory");
      } else {
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c32p[0]), "=r"(c32p[1]) : "r"(pa) : "memory");
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(c32o[0]) : "r"(oa) : "memory");
      }
#pragma unroll
      for (int e = 0; e < C32LPW * C32H; ++e) {
        const uint32_t off = (e & 1) ? (c32o[e >> 1] >> 16) : (c32o[e >> 1] & 0xFFFFu);
        c7a[e] = (off + __popc(c32p[e] & c32lt)) * (C11G == 32 ? 4u : 2u);
        c7q[e] = c32p[e] & c32eq;
      }
    }
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
    const uint32_t* mrow = maps + (st % C11MR) * C11LU * 32 + lane;
    const uint32_t c32hb = s0 + XBY + WBYW;
    if constexpr (C11S == 7 && C11ABL == 2) {
#pragma unroll
      for (int e = 0; e < C32LPW * C32H; ++e) asm volatile("" :: "r"(c7a[e]), "r"(c7q[e]));
#pragma unroll
      for (int j = 0; j < C32LPW; ++j) r6[j] = 0u;
    }
    if constexpr (C11S == 7 && C11ABL != 2) {
      if constexpr (C11ABL != 1) {
#pragma unroll
        for (int j = 0; j < C32LPW; ++j) {
          if constexpr (C11G == 32) {
            r6[j] = c32_lds_p(c32hb + c7a[j], c7q[j]);
          } else if constexpr (C11G == 1) {
            const uint32_t v1 = c32_lds8_p32(c32hb + c7a[2 * j], c7q[2 * j]);
            const uint32_t vm = c32_lds_p(c32hb + c7a[2 * j + 1], c7q[2 * j + 1]);
            r6[j] = vm | c32_bit(v1);
          } else {
            const uint32_t v0 = c32_lds16_p(c32hb + c7a[2 * j], c7q[2 * j]);
            const uint32_t v1 = c32_lds16_p(c32hb + c7a[2 * j + 1], c7q[2 * j + 1]);
            r6[j] = ((v0 | (v0 << 14)) & 0x33333333u) | ((v1 | (v1 << 18)) & 0xCCCCCCCCu);
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < C32LPW; ++j) r6[j] = 0u;
      }
    }
    if constexpr (C11S == 6 && C11ABL != 1) {
      const uint32_t pa = c32hb + warp * C32LPW * C32H * 4, oa = c32hb + C11LU * C32H * 4 + warp * C32LPW * C32H * 2;
      if constexpr (C32LPW * C32H == 8) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32p[0]), "=r"(c32p[1]), "=r"(c32p[2]), "=r"(c32p[3]) : "r"(pa) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32p[4]), "=r"(c32p[5]), "=r"(c32p[6]), "=r"(c32p[7]) : "r"(pa + 16) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32o[0]), "=r"(c32o[1]), "=r"(c32o[2]), "=r"(c32o[3]) : "r"(oa) : "memory");
      } else if constexpr (C32LPW * C32H == 4) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c32p[0]), "=r"(c32p[1]), "=r"(c32p[2]), "=r"(c32p[3]) : "r"(pa) : "memory");
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c32o[0]), "=r"(c32o[1]) : "r"(oa) : "memory");
      } else {
        static_assert(C32LPW * C32H == 2, "c32: 2, 4 or 8 entries per warp");
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c32p[0]), "=r"(c32p[1]) : "r"(pa) : "memory");
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(c32o[0]) : "r"(oa) : "memory");
      }
    }
    auto c32_masks = [&]() {
      if constexpr (C11S == 6 && C11ABL != 1) {
#pragma unroll
        for (int j = 0; j < C32LPW; ++j) {
          uint32_t r = 0u;
#pragma unroll
          for (int h = 0; h < C32H; ++h) {
            const int e = j * C32H + h;
            uint32_t off = (e & 1) ? (c32o[e >> 1] >> 16) : (c32o[e >> 1] & 0xFFFFu);
            if (e == 0) off = warp == 0 ? 0u : off;
            const uint32_t idx = off + __popc(c32p[e] & c32lt);
            if constexpr (C11G == 32) {
              r = c32_lds_p(c32hb + C32HDR + idx * 4u, c32p[e] & c32eq);
            } else {
              const uint32_t v = c32_lds16_p(c32hb + C32HDR + idx * 2u, c32p[e] & c32eq);
              r |= h == 0 ? ((v | (v << 14)) & 0x33333333u) : ((v | (v << 18)) & 0xCCCCCCCCu);
            }
          }
          r6[j] = r;
        }
      } else {
#pragma unroll
        for (int j = 0; j < C32LPW; ++j) r6[j] = 0u;
      }
    };
    if constexpr ((C11S == 2 && C11ABL != 1 && C11ABL != 5) || C11IN3) mbar_wait(mapfull0 + 8 * (st % C11MR), (st / C11MR) & 1);
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP && C11S) {
          if ((nt & 1) == 0) {
            const uint32_t pb = wb + (nt >> 1) * 1408;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(pb + lane * 16));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt + 1].x), "=r"(lw[nt + 1].y), "=r"(lw[nt + 1].z), "=r"(lw[nt + 1].w) : "r"(pb + 512 + lane * 16));
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(pb + 1024 + lane * 8));
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw[nt + 1].x) : "r"(pb + 1280 + lane * 4));
          }
        } else if constexpr (COMP) {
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
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      if (C11S != 7 && uu == 0) c32_masks();
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP && C11S) {
#pragma unroll
        for (int p = 0; p < NT / 2; ++p) {
          const uint32_t c0w = cw[2 * p].x, c1w = cw[2 * p].y, c2w = cw[2 * p + 1].x;
          uint32_t c3w = c11_sel(c1w >> 1, c0w >> 2, 0x11111111u);
          c3w = c11_sel(c3w, c2w << 1, 0x88888888u);
          if constexpr (C11S == 7 && C11ABL == 3) asm volatile("" :: "r"(r6[uu * (NT / 2) + p]));
          const uint32_t Rf = (C11S == 7 && C11ABL == 3) ? 0u : (C11S == 6 || C11S == 7) ? r6[uu * (NT / 2) + p]
                              : ((C11S == 2 && C11ABL != 3 && C11ABL != 5) || C11IN3) ? mrow[((warp * UPW + uu) * (NT / 2) + p) * 32] : 0u;
          c11_dec(lw[2 * p].x, lw[2 * p].y, c11_merge_n(c0w, __funnelshift_l(Rf, Rf, 2)), base4, &b[2 * p][0]);
          c11_dec(lw[2 * p].z, lw[2 * p].w, c11_merge_n(c1w, __funnelshift_l(Rf, Rf, 1)), base4, &b[2 * p][4]);
          c11_dec(lw[2 * p + 1].x, lw[2 * p + 1].y, c11_merge_n(c2w, Rf), base4, &b[2 * p + 1][0]);
          c11_dec(lw[2 * p + 1].z, lw[2 * p + 1].w, c11_merge_n(c3w, __funnelshift_r(Rf, Rf, 1)), base4, &b[2 * p + 1][4]);
        }
      } else if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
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
    if constexpr (C11S == 2 && C11ABL != 1 && C11ABL != 5) {
      __syncwarp();
      if (lane == 0) mbar_arrive(mapempty0 + 8 * (st % C11MR));
    }
  }

  if constexpr (C11S != 0) {
    constexpr float osc = 1.0f / (float)(1 << C11SC);
#pragma unroll
    for (int c = 0; c < NACC; ++c)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          acc[c][mt][nt][0] *= osc; acc[c][mt][nt][1] *= osc; acc[c][mt][nt][2] *= osc; acc[c][mt][nt][3] *= osc;
        }
  }
  if constexpr (CL == 1 && COMP && !HL && MT == 2 && WSK == 2 && NWR == 2 && (NT == 2 || NT == 4)) {
    float4* xb = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(ptab_s + pmax) + 128);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = wk ? acc[0][0][nt][e] : acc[0][1][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += wk ? acc[c][0][nt][e] : acc[c][1][nt][e];
      }
      xb[((wr * WSK + (1 - wk)) * NT + nt) * 32 + lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    if (wr == 0) named_bar(2, 64); else named_bar(3, 64);
    mbar_wait(cbar, 0);
    const int* map = reinterpret_cast<const int*>(ptab_s + ptab_s[0].y);
    const int col0 = map[wr * 8 * NT + t4 * 2 * NT];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok = wk * 16 + g + 8 * h;
      uint32_t pk[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const float4 pv = xb[((wr * WSK + wk) * NT + nt) * 32 + lane];
        float2 cs = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NESC; ++c) {
          const float2 q = *reinterpret_cast<const float2*>(corr + c * CSZ + tok * CP + (wr * NT + nt) * 8 + 2 * t4);
          cs.x += q.x;
          cs.y += q.y;
        }
        float r[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float sum = e ? cs.y : cs.x;
          float own = wk ? acc[0][1][nt][2 * h + e] : acc[0][0][nt][2 * h + e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) own += wk ? acc[c][1][nt][2 * h + e] : acc[c][0][nt][2 * h + e];
          const float other = h ? (e ? pv.w : pv.z) : (e ? pv.y : pv.x);
          r[e] = (sum + (wk ? other : own)) + (wk ? own : other);
        }
        __nv_bfloat162 b2 = __floats2bfloat162_rn(r[0], r[1]);
        pk[nt] = *reinterpret_cast<uint32_t*>(&b2);
      }
      if (tok < M) {
        OutT* o = out + (size_t)tok * N + col0;
        if constexpr (NT == 2)
          *reinterpret_cast<uint2*>(o) = make_uint2(pk[0], pk[1]);
        else
          *reinterpret_cast<uint4*>(o) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
    }
    return;
  }
  if constexpr (COMP) mbar_wait(cbar, 0);
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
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
    return;
  }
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
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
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
    if (COMP && ptab_s[0].y != 0)
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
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
}


static int make_xmap(CUtensorMap* mp, const void* ptr, int m, int rows, int units) {
  using Encode = decltype(&cuTensorMapEncodeTiled);
  static Encode fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
    if (e != cudaSuccess || !fn) return -90;
  }
  uint64_t dims[] = {64, (uint64_t)m, 128}, strides[] = {16384, 128};
  uint32_t box[] = {64, (uint32_t)rows, (uint32_t)units}, es[] = {1, 1, 1};
  return int(fn(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, strides, box, es,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int TOKR, int UPW, bool PK>
std::vector<int64_t> launch_t(uint64_t wp, uint64_t xp, uint64_t op, uint64_t ep, int pmax,
                              uint32_t base4, int m, uint64_t stream, bool query, uint64_t fp) {
  constexpr int MT = TOKR / 16, NT = 2, NWR = 2, WSK = 2, NSTAGE = C11NSTG ? C11NSTG : 5, NW = 4, NESC = 4;
  constexpr int WBY = NW * UPW * NT * (C11S ? 704 : 768) + (C11IN3 ? C11FL : 0) + (C11S == 6 || C11S == 7 ? C11MB : 0), XBY = WSK * UPW * TOKR * 128;
  constexpr int SST = (XBY + WBY + 1023) & ~1023, TOKS = 16 * MT, CP = 40;
  const size_t smem = 1024 + NSTAGE * SST + 16 * NSTAGE + 32 + NESC * ((TOKS * CP + 3) & ~3) * 4 + pmax * 8 + 128
                      + (size_t)NWR * WSK * NT * 32 * 16
                      + (C11S == 2 ? ((C11FCAP * 2 + 15) & ~15) + 4 * NW * UPW * (NT / 2) * 32 * 4 + 8 * (1 + 2 * 4) + 16 : 0)
                      + (C11S == 3 ? NSTAGE * NW * UPW * (NT / 2) * 32 * 4 + 8 * (1 + 2 * NSTAGE) + 16 : 0)
                      + (C11IN4 ? ((C11FL + 15) & ~15) + 4 * NW * UPW * (NT / 2) * 32 * 4 + 8 * (1 + 2 * 4) + 16 : 0)
                      + (C11S == 7 ? C11TB + 16 : 0);
  constexpr int NTH = (NW + 1 + NESC + (C11S == 2 || C11S == 5 ? 1 : 0)) * 32;
  auto kern = sk2_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,true,false,C11NACC,1,__nv_bfloat16,PK>;
  cudaFuncAttributes fa = {};
  int ast = int(cudaFuncGetAttributes(&fa, kern));
  int setup = int(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (query) {
    int blocks = 0;
    int ost = int(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, NTH, smem));
    return {ast, setup, ost, fa.numRegs, (int64_t)fa.localSizeBytes, (int64_t)smem, blocks, NTH, 128};
  }
  if (ast || setup) return {ast ? ast : setup};
  CUtensorMap map;
  int rc = make_xmap(&map, (void*)xp, m, PK ? m : TOKR, WSK * UPW);
  if (rc) return {rc};
  kern<<<128,NTH,smem,(cudaStream_t)stream>>>(map,(const uint8_t*)wp,(const __nv_bfloat16*)xp,
       (__nv_bfloat16*)op,(const int2*)ep,pmax,base4,m,4096,8192,(const uint16_t*)fp);
  return {int(cudaGetLastError())};
}
}
std::vector<int64_t> c32sp32_launch(int id,uint64_t wp,uint64_t xp,uint64_t op,uint64_t ep,int pmax,
                                uint32_t base4,int m,uint64_t stream,bool query,uint64_t fp) {
  if(id == 1) {
    if (m < 17 || m > 32) return {-95};
    return m < 32 ? c32sp32::launch_t<32,2,true>(wp,xp,op,ep,pmax,base4,m,stream,query,fp)
                  : c32sp32::launch_t<32,2,false>(wp,xp,op,ep,pmax,base4,m,stream,query,fp);
  }
  return {-99};
}
"""
_C32P_CPP = ("#include <vector>\n#include <stdint.h>\n#include <pybind11/stl.h>\nstd::vector<int64_t> c32sp32_launch(int,"
             "uint64_t,uint64_t,uint64_t,uint64_t,int,uint32_t,int,uint64_t,bool,uint64_t);\n")


_c32_NIB = (0, 8, 16, 24, 4, 12, 20, 28)
_c32_SPOS = (7, 15, 23, 31, 11, 19, 27, 3)
_c32_NIBIDX = tuple(n // 4 for n in _c32_NIB)


def _c32_to_i32(v):
    v = v.to(torch.int64) & 0xFFFFFFFF
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def _c32_choose(eh):
    hist = torch.bincount(eh.flatten(), minlength=128).double()
    best = None
    for b in range(0, 121):
        nrm = hist[b + 4:b + 8].sum()
        flp = hist[b:b + 4].sum()
        rare = hist.sum() - nrm - flp
        score = float(flp + 50 * rare)
        if best is None or score < best[0]:
            best = (score, b)
    return best[1]


def _c32_choose_sc(w):
    best = None
    for sc in (0, 1):
        ws = (w.float() * (2.0 ** sc)).to(torch.bfloat16)
        if not torch.isfinite(ws.float()).all() or not torch.equal(ws.float(), w.float() * (2.0 ** sc)):
            continue
        ehw = (ws.view(torch.int16).to(torch.int32) >> 8) & 127
        b = _c32_choose(ehw)
        hh = torch.bincount(ehw.flatten(), minlength=128)
        sco = int(hh[b:b + 4].sum()) + 50 * int(hh[:b].sum() + hh[b + 8:].sum())
        if best is None or sco < best[0]:
            best = (sco, sc, b)
    return None if best is None else best[1:]


def _c32_choose_sc_or(w):
    scb = _c32_choose_sc(w)
    if scb is None:
        return None
    j = (-scb[1]) % 8
    sc, base = scb[0] + 2 * j, scb[1] + j
    ws = (w.float() * (2.0 ** sc)).to(torch.bfloat16)
    if not torch.isfinite(ws.float()).all() or not torch.equal(ws.float(), w.float() * (2.0 ** sc)):
        return None
    ehw = (ws.view(torch.int16).to(torch.int32) >> 8) & 127
    if _c32_choose(ehw) != base:
        return None
    return sc, base


def _c32_rare_mask(w, sc, base):
    ws = (w.float() * (2.0 ** sc)).to(torch.bfloat16)
    ehw = (ws.view(torch.int16).to(torch.int32) >> 8) & 127
    return (ehw < base) | (ehw > base + 7)


def _c32_balance_perm(w, esc_mask, R, KST, NESC, G):
    import numpy as np
    n, k = w.shape
    nb, tb = n // R, R // G
    esc = esc_mask.cpu().numpy()
    stages = esc.reshape(n // G, G, k // KST, KST).sum((1, 3))
    totals = stages.sum(1)
    if int(totals.sum()) > w.numel() // 200:
        return None
    if int(totals.reshape(nb, tb).sum(1).max()) > 63:
        return None
    perwarp = np.stack([stages[:, j::NESC].sum(1) for j in range(NESC)], 1)
    ordered = np.lexsort((-totals, -perwarp.max(1)))
    stage_loads = np.zeros((nb, k // KST), dtype=np.int64)
    warp_loads = np.zeros((nb, NESC), dtype=np.int64)
    used = np.zeros(nb, dtype=np.int64)
    groups = np.empty((nb, tb), dtype=np.int64)
    for group in ordered:
        next_stage = stage_loads + stages[group]
        next_warp = warp_loads + perwarp[group]
        score = (16 * next_warp.max(1) ** 2 + 4 * (next_warp * next_warp).sum(1)
                 + (next_stage * next_stage).sum(1))
        score[used == tb] = np.iinfo(np.int64).max
        cta = int(np.argmin(score))
        groups[cta, used[cta]] = group
        used[cta] += 1
        stage_loads[cta] = next_stage[cta]
        warp_loads[cta] = next_warp[cta]
    assert np.array_equal(np.sort(groups.ravel()), np.arange(n // G))
    rows = (groups.reshape(-1, 1) * G + np.arange(G)).reshape(-1)
    return torch.from_numpy(rows).to(device=w.device)


def _c32__main(work, tileunits, n, k, R, NT, NWR, WSK, UPW, scb):
    dev = work.device
    sc, base = scb
    ws = (work.float() * (2.0 ** sc)).to(torch.bfloat16)
    if not torch.isfinite(ws.float()).all() or not torch.equal(ws.float(), work.float() * (2.0 ** sc)):
        return None
    tu = tileunits(ws).contiguous().view(torch.int16).to(torch.int32) & 65535
    pairs = torch.cat([tu[0::2], tu[1::2]], dim=-1)
    ncta, ups, NP = n // R, WSK * UPW, NT // 2
    nst = k // (64 * ups)
    NW = NWR * WSK
    gper = NW * UPW * NP
    s_ = torch.arange(nst, device=dev).view(nst, 1)
    g = torch.arange(ncta * gper, device=dev).view(1, -1)
    p, uu, wv, c = g % NP, (g // NP) % UPW, (g // (NP * UPW)) % NW, g // gper
    tp = c * (R // 16) + (wv // WSK) * NP + p
    unit = s_ * ups + (wv % WSK) * UPW + uu
    vr = pairs[tp.expand(nst, -1), unit.expand(nst, -1)]
    S, G = vr.shape[:2]
    lo = vr & 255
    sign = (vr >> 15) & 1
    eh = (vr >> 8) & 127
    normal = (eh >= base + 4) & (eh <= base + 7)
    flipped = (eh >= base) & (eh <= base + 3)
    lowr = eh < base
    highr = eh > base + 7
    s = torch.where(normal, eh - base - 4, torch.where(flipped, eh - base,
                    torch.where(highr, torch.full_like(eh, 3), torch.zeros_like(eh))))
    fbit = flipped | lowr
    s4 = s.view(S, G, 32, 4, 8).long()
    sg4 = sign.view(S, G, 32, 4, 8).long()
    nib = torch.tensor(_c32_NIB, device=dev).long()
    pos = torch.tensor(_c32_SPOS, device=dev).long()
    cw = ((s4 << nib) + (sg4 << pos)).sum(-1)
    c3 = cw[..., 3]
    cw0 = cw[..., 0] | ((c3 & 0x11111111) << 2)
    cw1 = cw[..., 1] | ((c3 & 0x22222222) << 1)
    cw2 = cw[..., 2] | ((c3 & 0x88888888) >> 1)
    lo8 = lo.to(torch.uint8)
    rec = torch.empty(S, G, 1408, dtype=torch.uint8, device=dev)
    rec[..., 0:512] = lo8[..., :16].reshape(S, G, 512)
    rec[..., 512:1024] = lo8[..., 16:].reshape(S, G, 512)
    rec[..., 1024:1280] = torch.stack([_c32_to_i32(cw0), _c32_to_i32(cw1)], dim=-1).contiguous().view(torch.uint8).reshape(S, G, 256)
    rec[..., 1280:1408] = _c32_to_i32(cw2).contiguous().view(torch.uint8).reshape(S, G, 128)
    jj = torch.arange(32, device=dev)
    rho_of = 4 * torch.tensor(_c32_NIBIDX, device=dev)[jj % 8] + jj // 8
    Rm = (fbit.to(torch.int64) << rho_of.view(1, 1, 1, 32)).sum(-1)
    rr = (lowr | highr)
    sI, gI, lI, vI = rr.nonzero().unbind(1)
    tile = 2 * tp.view(-1)[gI] + (vI >= 16).long()
    un = unit.expand(nst, -1)[sI, gI]
    v16 = vI % 16
    rows = tile * 8 + (lI >> 2)
    cols = un * 64 + 16 * (v16 >> 2) + 8 * ((v16 >> 1) & 1) + 2 * (lI & 3) + (v16 & 1)
    wbits = vr[sI, gI, lI, vI]
    return dict(vr=vr, rec=rec, Rm=Rm, fbit=fbit, rows=rows, cols=cols, wbits=wbits.to(torch.int32), sc=sc, base=base,
                ncta=ncta, nst=nst, gper=gper, n_flip=int(fbit.sum()), n_rare=int(rr.sum()))


def _c32__ceil16(v):
    return (v + 15) // 16 * 16


def _c32_hdr_bytes(gper, gran):
    return _c32__ceil16(6 * gper) if gran == 32 else _c32__ceil16(12 * gper)


def _c32_pack6(work, tileunits, n, k, R=64, NT=4, NWR=2, WSK=2, UPW=2, scb=None, nstage=3, gran=32, cap=None, table=False,
          pa=128, ca=16):
    if scb is None:
        scb = _c32_choose_sc(work)
        if scb is None:
            return None
    m = _c32__main(work, tileunits, n, k, R, NT, NWR, WSK, UPW, scb)
    if m is None:
        return None
    dev = work.device
    S, ncta, gper = m["nst"], m["ncta"], m["gper"]
    rec = m["rec"].view(S, ncta, gper * 1408)
    Rm = m["Rm"].view(S, ncta, gper, 32)
    sh = torch.arange(32, device=dev)
    if gran == 32:
        ent = Rm.unsqueeze(-2)
        esz = 4
    else:
        Ra = Rm & 0x33333333
        Rb = Rm & 0xCCCCCCCC
        cma = (Ra & 0x3333) | ((Ra >> 14) & 0xCCCC)
        cmb = (Rb & 0xCCCC) | ((Rb >> 18) & 0x3333)
        ent = torch.stack([cma, cmb], dim=-2)
        esz = 2
    pres = ent != 0
    H = ent.shape[-2]
    P = (pres.to(torch.int64) << sh).sum(-1)
    cnt = pres.sum(-1).reshape(S, ncta, gper * H)
    tot = cnt.sum(-1)
    off = torch.cumsum(cnt, -1) - cnt
    HDR = 0 if table else _c32_hdr_bytes(gper, gran)
    maxc = int(tot.max())
    if cap is None:
        cap = maxc
    if maxc > cap:
        return None
    WBYW = gper * 1408
    WBY = (WBYW + HDR + esz * cap + pa - 1) // pa * pa
    MB = WBY - WBYW
    copy = torch.clamp(((WBYW + HDR + esz * tot + ca - 1) // ca) * ca, max=WBY)
    copy_k = copy.clone()
    copy_k[:nstage] = WBY
    if int(copy.max()) // 16 >= 65536 or int(off.max()) >= 65536:
        return None
    blk = torch.zeros(S, ncta, WBY, dtype=torch.uint8, device=dev)
    blk[..., :WBYW] = rec
    T = None
    if table:
        TB = _c32__ceil16(6 * S * gper * H + 2 * S)
        T = torch.zeros(ncta, TB, dtype=torch.uint8, device=dev)
        T[:, :4 * S * gper * H] = _c32_to_i32(P.permute(1, 0, 2, 3).reshape(ncta, -1)).contiguous().view(torch.uint8).view(ncta, -1)
        o = off.permute(1, 0, 2).reshape(ncta, -1)
        T[:, 4 * S * gper * H:6 * S * gper * H] = torch.where(o >= 32768, o - 65536, o).to(torch.int16).contiguous().view(torch.uint8).view(ncta, -1)
        sz = (copy // 16).t().contiguous()
        T[:, 6 * S * gper * H:6 * S * gper * H + 2 * S] = torch.where(sz >= 32768, sz - 65536, sz).to(torch.int16).contiguous().view(torch.uint8).view(ncta, -1)
    else:
        hdr = torch.zeros(S, ncta, HDR, dtype=torch.uint8, device=dev)
        hdr[..., :4 * gper * H] = _c32_to_i32(P.reshape(S, ncta, gper * H)).contiguous().view(torch.uint8).view(S, ncta, -1)
        offw = off.clone()
        nxt = torch.zeros(S, ncta, dtype=torch.int64, device=dev)
        if S > nstage:
            nxt[:S - nstage] = copy[nstage:] // 16
        offw[..., 0] = nxt
        o16 = torch.where(offw >= 32768, offw - 65536, offw).to(torch.int16).contiguous().view(torch.uint8)
        hdr[..., 4 * gper * H:4 * gper * H + 2 * gper * H] = o16.view(S, ncta, -1)
        blk[..., WBYW:WBYW + HDR] = hdr
    flat = ent.reshape(S, ncta, gper * H * 32)
    pf = pres.reshape(S, ncta, gper * H * 32)
    rank = torch.cumsum(pf.to(torch.int64), -1) - 1
    si, ci, qi = pf.nonzero().unbind(1)
    vals = flat[si, ci, qi]
    if esz == 4:
        eb = _c32_to_i32(vals).view(torch.uint8).view(-1, 4)
    else:
        eb = torch.where(vals >= 32768, vals - 65536, vals).to(torch.int16).view(torch.uint8).view(-1, 2)
    pos = WBYW + HDR + esz * rank[si, ci, qi]
    for b in range(esz):
        blk[si, ci, pos + b] = eb[:, b]
    wp = blk.reshape(-1).contiguous()
    nval = n * k
    tb_bits = 0.0 if T is None else 8.0 * T.numel() / nval
    return {"pa": pa, "ca": ca, "wp": wp, "T": T, "TB": 0 if T is None else T.shape[1], "table": table, "WBY": WBY, "MB": MB, "HDR": HDR, "cap": cap, "maxc": maxc, "gran": gran, "nstage": nstage,
            "copy": copy, "copy_k": copy_k, "sc": m["sc"], "base": m["base"], "t0": m["base"] * 0x01010101,
            "records": m["vr"], "rows": m["rows"], "cols": m["cols"], "wbits": m["wbits"], "nst": S, "ncta": ncta,
            "gper": gper, "n_flip": m["n_flip"], "n_rare": m["n_rare"],
            "n_masks": int(tot.sum()), "mean_masks": float(tot.double().mean()), "lanes_present_frac": float(pres.double().mean()),
            "bits_stream": 8.0 * WBYW * S * ncta / nval,
            "bits_masks_exact": 8.0 * float((copy - WBYW).sum()) / nval + tb_bits,
            "bits_read": 8.0 * float(copy_k.sum()) / nval + tb_bits,
            "bits_read_fixed": 8.0 * WBY * S * ncta / nval + tb_bits}


def _c32_unpack6(pk):
    S, ncta, gper, base = pk["nst"], pk["ncta"], pk["gper"], pk["base"]
    WBY, HDR, gran = pk["WBY"], pk["HDR"], pk["gran"]
    WBYW = gper * 1408
    dev = pk["wp"].device
    blk = pk["wp"].view(S, ncta, WBY)
    rec = blk[..., :WBYW].reshape(S, ncta * gper, 1408)
    H = 1 if gran == 32 else 2
    if pk.get("table"):
        T = pk["T"]
        P = T[:, :4 * S * gper * H].contiguous().view(torch.int32).to(torch.int64).view(ncta, S, gper * H).permute(1, 0, 2).contiguous() & 0xFFFFFFFF
        off = (T[:, 4 * S * gper * H:6 * S * gper * H].contiguous().view(torch.int16).to(torch.int64).view(ncta, S, gper * H)
               .permute(1, 0, 2).contiguous() & 0xFFFF)
    else:
        P = blk[..., WBYW:WBYW + 4 * gper * H].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        off = blk[..., WBYW + 4 * gper * H:WBYW + 6 * gper * H].contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        off[..., 0] = 0
    sh = torch.arange(32, device=dev)
    lt = (1 << sh) - 1
    bitp = (P.unsqueeze(-1) >> sh) & 1
    rk = torch.stack([torch.bitwise_and(P, int(v)) for v in lt.tolist()], -1)
    pc = torch.zeros_like(rk)
    x = rk.clone()
    while bool((x != 0).any()):
        pc += x & 1
        x >>= 1
    idx = off.unsqueeze(-1) + pc
    esz = 4 if gran == 32 else 2
    mb = blk[..., WBYW + HDR:].contiguous()
    nent = mb.shape[-1] // esz
    if esz == 4:
        ents = mb[..., :nent * 4].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    else:
        ents = mb[..., :nent * 2].contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    gi = idx.clamp(max=nent - 1).reshape(S, ncta, -1)
    v = torch.gather(ents, 2, gi).view_as(idx)
    v = torch.where(bitp == 1, v, torch.zeros_like(v))
    if gran == 32:
        R2 = v.reshape(S, ncta * gper, 32)
    else:
        v = v.reshape(S, ncta, gper, 2, 32)
        c, d = v[..., 0, :], v[..., 1, :]
        Ra = (c | (c << 14)) & 0x33333333
        Rb = (d | (d << 18)) & 0xCCCCCCCC
        R2 = (Ra | Rb).reshape(S, ncta * gper, 32)
    G = ncta * gper
    lo = torch.cat([rec[..., 0:512].reshape(S, G, 32, 16), rec[..., 512:1024].reshape(S, G, 32, 16)], -1).to(torch.int64)
    c01 = rec[..., 1024:1280].contiguous().view(torch.int32).view(S, G, 32, 2).to(torch.int64) & 0xFFFFFFFF
    c2 = rec[..., 1280:1408].contiguous().view(torch.int32).view(S, G, 32).to(torch.int64) & 0xFFFFFFFF
    cw0, cw1 = c01[..., 0], c01[..., 1]
    c3 = ((cw0 >> 2) & 0x11111111) | ((cw1 >> 1) & 0x22222222) | ((c2 << 1) & 0x88888888)
    cw = torch.stack([cw0, cw1, c2, c3], -1)
    nib = torch.tensor(_c32_NIB, device=dev).long()
    pos = torch.tensor(_c32_SPOS, device=dev).long()
    s = ((cw[..., None] >> nib) & 3).reshape(S, G, 32, 32)
    sg = ((cw[..., None] >> pos) & 1).reshape(S, G, 32, 32)
    jj = torch.arange(32, device=dev)
    rho = 4 * torch.tensor(_c32_NIBIDX, device=dev)[jj % 8] + jj // 8
    flip = (R2[..., None] >> rho) & 1
    eh = torch.where(flip == 1, base + s, base + 4 + s)
    return (sg << 15 | eh << 8 | lo).to(torch.int32)


def _c32_check6(pk):
    vr = pk["records"]
    eh = (vr >> 8) & 127
    b = pk["base"]
    rare = (eh < b) | (eh > b + 7)
    clamp = ((vr >> 15) << 15) | (torch.clamp(eh, b, b + 7) << 8) | (vr & 255)
    return bool(torch.equal(torch.where(rare, clamp, vr), _c32_unpack6(pk)))


def _c32p_pack(weights):
    w = weights.get("pooler")
    if w is None or w.dtype != torch.bfloat16 or not w.is_cuda or tuple(w.shape) != (4096, 8192):
        return None
    w = w.contiguous()
    scb0, scbo = _c32_choose_sc(w), _c32_choose_sc_or(w)
    if scb0 is None or scbo is None:
        return None
    perm = _c32_balance_perm(w, _c32_rare_mask(w, *scb0), 32, 256, 4, 4)
    if perm is None or not torch.equal(torch.sort(perm).values, torch.arange(4096, device=w.device)):
        return None
    rows = perm[sk2ep_lane_runs(4096, 32, 2, w.device)]
    work = w[rows].contiguous()
    pk = _c32_pack6(work, vjpool32_sk2_tileunits, 4096, 8192, R=32, NT=2, scb=scbo, nstage=5, gran=32, table=True,
                    pa=128, ca=16)
    if pk is None or pk.get("T") is None or not _c32_check6(pk):
        return None
    ws = (work.float() * 2.0 ** scbo[0]).to(torch.bfloat16)
    if not torch.equal(ws.float(), work.float() * 2.0 ** scbo[0]):
        return None
    wsb = ws.view(torch.int16).to(torch.int32) & 65535
    if not torch.equal(wsb[pk["rows"], pk["cols"]], pk["wbits"]):
        return None
    etab, epmax = vjpool32_sk2_table({"rows": pk["rows"], "cols": pk["cols"], "wbits": pk["wbits"]}, 4096, 32)
    etab, pmax = vjpool32_sk2_table_add_perm(etab, epmax, perm, 32)
    defs = {"C11S": 7, "C11SC": scbo[0], "C11MB": pk["MB"], "C11VAR": 1, "C11G": 32, "C11ABL": 0, "C11TB": pk["TB"],
            "C11NST": pk["nst"], "C11TLATE": 0, "C11NSTG": 0, "C11NACC": 1, "C11OR": 1}
    return {"wp": pk["wp"], "T": pk["T"].contiguous(), "etab": etab.contiguous(), "pmax": pmax, "t0": pk["t0"],
            "defs": defs}


def _c32p_build(defs):
    src = "".join(f"#define {a} {b}\n" for a, b in defs.items()) + _C32P_CUDA
    name = "bf16_codec32b_p_" + hashlib.sha256((src + _C32P_CPP).encode()).hexdigest()[:12]
    return load_inline(name, _C32P_CPP, cuda_sources=src, functions=["c32sp32_launch"],
                       extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _c32p_run(x, st):
    p = st["plan"]
    if (x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16
            or x.shape[1] != 8192 or x.device != p["wp"].device or not 17 <= x.shape[0] <= 32):
        return None
    out = torch.empty((x.shape[0], 4096), device=x.device, dtype=torch.bfloat16)
    rc = st["ext"].c32sp32_launch(1, p["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), p["etab"].data_ptr(), p["pmax"],
                                  p["t0"], x.shape[0], torch.cuda.current_stream(x.device).cuda_stream, False,
                                  p["T"].data_ptr())[0]
    if rc:
        raise RuntimeError(f"codec32b pooler m=17..32 launch failed: {rc}")
    return out


def _c32p_validate(st, w):
    for m in (17, 24, 32):
        info = list(st["ext"].c32sp32_launch(1, 0, 0, 0, 0, st["plan"]["pmax"], st["plan"]["t0"], m, 0, True, 0))
        if len(info) < 7 or any(info[:3]) or info[4] or info[6] < 1:
            return False
        g = torch.Generator(device=w.device).manual_seed(4100 + m)
        x = torch.randn((m, 8192), generator=g, device=w.device).to(torch.bfloat16)
        x[0].zero_()
        x[0, 7 * m] = 2.0
        out = _c32p_run(x, st)
        torch.cuda.synchronize()
        ref = x.float() @ w.float().T
        if out is None or not torch.equal(out[0].float(), ref[0]):
            return False
        if float((out.float() - ref).norm() / ref.norm()) > 2e-3:
            return False
    return True


_c32p_previous_prepare = prepare
_c32p_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}
    try:
        box["pre"] = _c32p_pack(weights)
    except Exception as e:
        print("[codec32b pooler] pack failed:", e)

    def build():
        try:
            box["ext"] = _c32p_build(box["pre"]["defs"])
        except Exception as e:
            box["err"] = e
    th = None
    if box.get("pre") is not None:
        th = _lq_threading.Thread(target=build, daemon=True)
        th.start()
    state = _c32p_previous_prepare(weights)
    if th is not None:
        th.join()
    state["codec32b_p"] = None
    if "ext" in box:
        try:
            st = {"ext": box["ext"], "plan": box["pre"]}
            if _c32p_validate(st, weights["pooler"]):
                state["codec32b_p"] = st
            else:
                print("[codec32b pooler] validation failed; keeping the leader route")
        except Exception as e:
            print("[codec32b pooler] validation error:", e)
    elif box.get("pre") is not None:
        print("[codec32b pooler] build failed:", box.get("err"))
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    if cfg["layer"] == "pooler" and 17 <= x.shape[0] <= 32 and state.get("codec32b_p") is not None:
        ext = state.get("ctx_ext")
        if ext is not None:
            ext.ctx_bind(x.get_device())
        out = _c32p_run(x, state["codec32b_p"])
        if out is not None:
            return out
    return _c32p_previous_kernel_fn(data, state)


R32_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define R3D __device__ __forceinline__
R3D uint32_t r3w(const uint4& a, const uint4& b, int i) {
  const uint4& v = i < 4 ? a : b; const int j = i & 3;
  return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}
R3D uint32_t r3wi(const int4& a, const int4& b, int i) {
  const int4& v = i < 4 ? a : b; const int j = i & 3;
  return (uint32_t)(j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w);
}
template<int NC>
__global__ __launch_bounds__(256,2) void r32_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int NTM=3, BASE=32/NC, EXTRA=32%NC;
  static_assert(BASE+(EXTRA?1:0)<=NTM);
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x&15,cl=blockIdx.x>>4;
  const int NT=BASE+(cl<EXTRA?1:0), t0=cl*BASE+min(cl,EXTRA), g=lane>>2, t=lane&3;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* part=(float4*)sm;
  int4 w[NTM][4]; uint4 xr[4][2];
#pragma unroll
  for(int tk=0;tk<4;tk++) {
    const __nv_bfloat16* q=x+min(tk*8+g,m-1)*8192+rank*512+warp*64+t*16;
#pragma unroll
    for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xr[tk][h].x),"=r"(xr[tk][h].y),"=r"(xr[tk][h].z),"=r"(xr[tk][h].w):"l"(q+h*8));
  }
#pragma unroll
  for(int j=0;j<NTM;j++) {
    if(j<NT) {
#pragma unroll
      for(int p=0;p<4;p++) {
        const int4* q=wp+((((rank*32+t0+j)*8+warp)*4+p)*32+lane);
        asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[j][p].x),"=r"(w[j][p].y),"=r"(w[j][p].z),"=r"(w[j][p].w):"l"(q));
      }
    }
  }
  const int nz=m*NT*2, per=(nz+15)/16;
  if(tid<per && rank*per+tid<nz) {
    const int i=rank*per+tid;
    *(float4*)(out+i/(NT*2)*256+t0*8+i%(NT*2)*4)=make_float4(0,0,0,0);
    asm volatile("fence.acq_rel.cluster;" :::"memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[NTM][2][4]={};
#pragma unroll
  for(int j=0;j<NTM;j++) {
    if(j<NT) {
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int hl=0;hl<2;hl++) {
          const uint32_t b0=r3wi(w[j][2*hl],w[j][2*hl+1],2*q), b1=r3wi(w[j][2*hl],w[j][2*hl+1],2*q+1);
#pragma unroll
          for(int mt=0;mt<2;mt++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              :"+f"(c[j][mt][0]),"+f"(c[j][mt][1]),"+f"(c[j][mt][2]),"+f"(c[j][mt][3])
              :"r"(r3w(xr[2*mt][0],xr[2*mt][1],2*q)),"r"(r3w(xr[2*mt+1][0],xr[2*mt+1][1],2*q)),
               "r"(r3w(xr[2*mt][0],xr[2*mt][1],2*q+1)),"r"(r3w(xr[2*mt+1][0],xr[2*mt+1][1],2*q+1)),"r"(b0),"r"(b1));
        }
      }
#pragma unroll
      for(int mt=0;mt<2;mt++) part[(warp*NTM+j)*64+mt*32+lane]=make_float4(c[j][mt][0],c[j][mt][1],c[j][mt][2],c[j][mt][3]);
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  for(int s=tid;s<NT*64;s+=256) {
    const int jj=s>>6, si=s&63, ln=si&31, tok=(si>>5)*16+(ln>>2), r=(t0+jj)*8+(ln&3)*2;
    float4 a=part[jj*64+si];
#pragma unroll
    for(int k=1;k<8;k++) {const float4 b=part[(k*NTM+jj)*64+si]; a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w;}
    if(tok<m) asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" ::"l"(out+tok*256+r),"f"(a.x),"f"(a.y):"memory");
    if(tok+8<m) asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" ::"l"(out+(tok+8)*256+r),"f"(a.z),"f"(a.w):"memory");
  }
}

template<int NC,int POL>
static int r32_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=r32_kernel<NC>;
  constexpr int bytes=8*3*64*16;
  static bool configured=false;
  if(!configured) {
    auto rc=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(rc!=cudaSuccess) {cudaGetLastError(); return -int(rc);}
    configured=true;
  }
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*NC);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at[2];
  at[0].id=cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim={16,1,1};
  at[1].id=cudaLaunchAttributeClusterSchedulingPolicyPreference;
  at[1].val.clusterSchedulingPolicyPreference=(cudaClusterSchedulingPolicy)POL;
  cfg.attrs=at;
  cfg.numAttrs=2;
  if(query) {
    int n=0; auto rc=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);
    if(rc!=cudaSuccess) cudaGetLastError();
    return rc==cudaSuccess?n:-int(rc);
  }
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int r32_launch(int nc,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  if(nc==15) return r32_t<15,cudaClusterSchedulingPolicyLoadBalancing>(w,x,out,m,stream,query);
  if(nc==14) return r32_t<14,cudaClusterSchedulingPolicyDefault>(w,x,out,m,stream,query);
  return -99;
}
"""
_R32_CPP = "#include <stdint.h>\n#include <pybind11/pybind11.h>\nint r32_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n"


def _r32_build():
    name = "bf16_router32_" + hashlib.sha256((R32_CUDA + _R32_CPP).encode()).hexdigest()[:12]
    return load_inline(name, _R32_CPP, cuda_sources=R32_CUDA, functions=["r32_launch"],
                       extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _r32_run(x, st):
    out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
    rc = st["ext"].r32_launch(st["nc"], st["pk"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                              torch.cuda.current_stream(x.device).cuda_stream, 0)
    return None if rc else out


def _r32_setup(ext, w):
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        return None
    dev = w.device
    with torch.cuda.device(dev):
        w = w.contiguous()
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        pk = torch.stack([hi.reshape(32, 8, 16, 8, 4, 2, 8), lo.reshape(32, 8, 16, 8, 4, 2, 8)])
        st = {"ext": ext, "pk": pk.permute(3, 1, 4, 0, 6, 2, 5, 7).contiguous(), "dev": dev}
        y = torch.empty((32, 256), device=dev, dtype=torch.float32)
        for nc in (15, 14):
            if ext.r32_launch(nc, st["pk"].data_ptr(), w.data_ptr(), y.data_ptr(), 32,
                              torch.cuda.current_stream(dev).cuda_stream, 1) >= nc:
                st["nc"] = nc
                break
        else:
            return None
        gen = torch.Generator(device=dev).manual_seed(32)
        for m in (17, 24, 31, 32):
            x = torch.randn((m, 8192), generator=gen, device=dev).to(torch.bfloat16)
            x[1].zero_()
            x[1, 101 * m] = -8.0
            out = _r32_run(x, st)
            torch.cuda.synchronize(dev)
            ref = x.double() @ w.double().T
            if out is None or float((out.double() - ref).norm() / ref.norm()) > 1e-5:
                return None
            if float((out[1].double() - ref[1]).norm() / ref[1].norm()) > 1e-5:
                return None
    return st


_r32_previous_prepare = prepare
_r32_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = _r32_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _r32_previous_prepare(weights)
    th.join()
    state["router32"] = None
    try:
        if "ext" in box:
            state["router32"] = _r32_setup(box["ext"], weights.get("router"))
        print("[router32] m=17..32:", "%d clusters" % state["router32"]["nc"] if state["router32"] else
              "not enabled %s" % box.get("err", ""))
    except Exception as e:
        print("[router32] setup error:", e)
    return state


def kernel_fn(data, state):
    x, st = data["x"], state.get("router32")
    if (st is not None and data["config"]["layer"] == "router" and x.ndim == 2 and 17 <= x.shape[0] <= 32
            and x.shape[1] == 8192 and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0
            and x.device == st["dev"]):
        ext = state.get("ctx_ext")
        if ext is not None:
            ext.ctx_bind(x.get_device())
        out = _r32_run(x, st)
        if out is not None:
            return out
    return _r32_previous_kernel_fn(data, state)


_QH_CUDA = _C11_CUDA.split("constexpr int C11_N")[0] + r"""
CD uint32_t qh_sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CD uint32_t qh_mapa(uint32_t a, uint32_t r) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r)); return d;
}
template <int MT>
__global__ void __launch_bounds__(256, 5) qh_gemv(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                  __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                  int m, uint32_t T0, float osc) {
  constexpr int N = 2304, K = 8192, WK = 8, KU = 4, S = 4, NI = MT * 32, OWN = NI / S;
  constexpr uint32_t SSTR = 4608u * 1536u;
  __shared__ __align__(16) float4 part[WK * NI], recv[NI];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rb = blockIdx.x / S, ks = blockIdx.x % S;
  const int gw = blockIdx.x * WK + warp;
  const uint32_t xo = (uint32_t)(min(lane >> 2, m - 1) * K + (ks * WK + warp) * KU * 64 + (lane & 3) * 16);
  const uint32_t xo1 = (uint32_t)((min(8 + (lane >> 2), m - 1) - min(lane >> 2, m - 1)) * K);
  int4 w0, w1, wc;
  uint4 xq[MT][2];
  auto ldW = [&](int si) {
    const int4* b = reinterpret_cast<const int4*>(reinterpret_cast<const char*>(wp) + gw * 1536u + si * SSTR) + lane;
    w0 = c11_ldw(b);
    w1 = c11_ldw(b + 32);
    wc = c11_ldw(b + 64);
  };
  auto ldX = [&](int si) {
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      xq[n][0] = c11_ldx(x + xo + n * xo1 + si * 64);
      xq[n][1] = c11_ldx(x + xo + n * xo1 + si * 64 + 8);
    }
  };
  ldW(0);
  const uint32_t my_e = c11_lde(esc + (size_t)gw * 32 + lane);
  ldX(0);
  const uint32_t bar = qh_sa(&s_bar);
  if (tid == 0) {
    uint32_t c = 0;
    for (int i = 0; i < OWN; ++i) c += (((ks * OWN + i) >> 5) * 8 + 2 * ((ks * OWN + i) & 3) < m) ? 1u : 0u;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(1u) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((S - 1) * c * 16) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  uint32_t ep = 0;
#pragma unroll
  for (int si = 0; si < KU; ++si) {
    const uint32_t cw[4] = {(uint32_t)wc.x, (uint32_t)wc.y, (uint32_t)wc.z, (uint32_t)wc.w};
    const uint32_t L[8] = {(uint32_t)w0.x, (uint32_t)w0.y, (uint32_t)w0.z, (uint32_t)w0.w,
                           (uint32_t)w1.x, (uint32_t)w1.y, (uint32_t)w1.z, (uint32_t)w1.w};
    uint32_t nxt = __shfl_sync(0xffffffffu, my_e, ep);
    if ((nxt >> 18) != (uint32_t)si) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t A[4];
        c11_dec(L[2 * q], L[2 * q + 1], cw[q], T0, A);
#pragma unroll
        for (int n = 0; n < MT; ++n)
          c11_mma(acc[n], A, (q & 1) ? xq[n][q >> 1].z : xq[n][q >> 1].x, (q & 1) ? xq[n][q >> 1].w : xq[n][q >> 1].y);
      }
    } else {
      uint32_t A[16];
#pragma unroll
      for (int q = 0; q < 4; ++q) c11_dec(L[2 * q], L[2 * q + 1], cw[q], T0, A + 4 * q);
      do {
        if (lane == (int)((nxt >> 13) & 31u)) c11_patch(A, nxt);
        nxt = __shfl_sync(0xffffffffu, my_e, ++ep);
      } while ((nxt >> 18) == (uint32_t)si);
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int n = 0; n < MT; ++n)
          c11_mma(acc[n], A + 4 * q, (q & 1) ? xq[n][q >> 1].z : xq[n][q >> 1].x, (q & 1) ? xq[n][q >> 1].w : xq[n][q >> 1].y);
    }
    if (si + 1 < KU) {
      ldW(si + 1);
      ldX(si + 1);
    }
  }
#pragma unroll
  for (int n = 0; n < MT; ++n) part[(warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (tid < NI && (tid >> 5) * 8 + 2 * (tid & 3) < m) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int p = 0; p < WK; ++p) c11_add4(v, part[p * NI + tid]);
    const uint32_t ow = (uint32_t)(tid / OWN), dst = qh_sa(recv + ks * OWN + tid % OWN);
    if ((int)ow == ks) recv[ks * OWN + tid % OWN] = v;
    else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                      ::"r"(qh_mapa(dst, ow)), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(qh_mapa(bar, ow)) : "memory");
  }
  __syncthreads();
  const int idx = ks * OWN + tid;
  if (tid < OWN && (idx >> 5) * 8 + 2 * (idx & 3) < m) {
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                   " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int p = 0; p < S; ++p) c11_add4(v, recv[p * OWN + tid]);
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = (idx >> 5) * 8 + 2 * (idx & 3) + (c & 1);
      if (tok < m) out[(size_t)tok * N + rb * 16 + ((idx & 31) >> 2) + 8 * (c >> 1)] = __float2bfloat16_rn(vv[c] * osc);
    }
  }
}

int qh_launch(int mt, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t0, double osc, int64_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(576, 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 4; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  if (m < 1 || m > 8 * mt || mt < 1 || mt > 2) return -5;
  auto k = mt == 1 ? qh_gemv<1> : qh_gemv<2>;
  cudaLaunchKernelEx(&cfg, k, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), m,
                     (uint32_t)(t0 & 0xffffffff), (float)osc);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
"""
_QH_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qh_launch(int mt, int64_t wp, int64_t x, int64_t out, "
           "int64_t esc, int m, int64_t t0, double osc, int64_t stream);\n")
_QH_MS = tuple(range(1, 9))  # qkv_gate m = 1..8: the kernel's whole MT = 1 range (was m = 1 and 8 only)


def _qh_build():
    name = "bf16_qkvhi_" + hashlib.sha256((_QH_CUDA + _QH_CPP).encode()).hexdigest()[:12]
    return load_inline(name, _QH_CPP, cuda_sources=_QH_CUDA, functions=["qh_launch"],
                       extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _qh_plan(w):
    if w is None or w.dtype != torch.bfloat16 or not w.is_cuda or tuple(w.shape) != (2304, 8192):
        return None
    best = None
    for sc in (0, 1):
        ws = (w.float() * 2.0 ** sc).to(torch.bfloat16)
        if not torch.isfinite(ws.float()).all() or not torch.equal(ws.float(), w.float() * 2.0 ** sc):
            continue
        v = _c11_units(ws)
        data, base, esc = alt_q8_c12_bytes(v)
        if torch.equal(alt_q8_c12_unpack(data, base, esc), v) and (best is None or len(esc[0]) < len(best[2][0])):
            best = (data, base, esc, sc)
    if best is None:
        return None
    data, base, (er, ec, el, ev, x7), sc = best
    dev = w.device
    si = torch.arange(4, device=dev).view(4, 1)
    gw = torch.arange(4608, device=dev).view(1, 4608)
    chunk = ((gw // 8 % 4) * 8 + gw % 8) * 4 + si
    wp = data.view(-1, 1536)[((gw // 32) * 128 + chunk).reshape(-1)].contiguous().view(-1)
    g = (er * 4 + ec // 32) * 8 + ec // 4 % 8
    ent = (ec % 4).long() << 18 | el.long() << 13 | (ev // 2).long() << 8 | (ev % 2).long() << 7 | x7.long()
    o = torch.argsort(g.long() * 8 + ec % 4)
    g, ent = g[o].long(), ent[o]
    rk = torch.arange(len(g), device=dev) - torch.searchsorted(g, g)
    if len(g) and int(rk.max()) >= 31:
        return None
    head = torch.full((4608, 32), -1, dtype=torch.int64, device=dev)
    head[g, rk] = torch.where(ent >= 2 ** 31, ent - 2 ** 32, ent)
    return {"wp": wp, "esc": head.to(torch.int32).contiguous().view(-1), "t0": base * 0x01010101, "osc": 2.0 ** -sc}


def _qh_run(x, st):
    m = x.shape[0]
    if (m not in _QH_MS or x.ndim != 2 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 or not x.is_cuda
            or not x.is_contiguous() or x.data_ptr() % 16 or x.device != st["wp"].device):
        return None
    out = torch.empty((m, 2304), device=x.device, dtype=torch.bfloat16)
    rc = st["ext"].qh_launch(1 if m <= 8 else 2, st["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), st["esc"].data_ptr(),
                             m, st["t0"], st["osc"], torch.cuda.current_stream(x.device).cuda_stream)
    if rc:
        raise RuntimeError(f"qkvhi launch failed: {rc}")
    return out


def _qh_validate(st, w):
    dev, s = w.device, torch.cuda.current_stream(w.device).cuda_stream
    for mt in sorted({1 if m <= 8 else 2 for m in _QH_MS}):
        mm = 8 * mt
        o = torch.empty((mm, 2304), device=dev, dtype=torch.bfloat16)
        eye = torch.eye(mm, device=dev, dtype=torch.bfloat16)
        for k0 in range(0, 8192, mm):
            xo = torch.zeros((mm, 8192), device=dev, dtype=torch.bfloat16)
            xo[:, k0:k0 + mm] = eye
            if st["ext"].qh_launch(mt, st["wp"].data_ptr(), xo.data_ptr(), o.data_ptr(), st["esc"].data_ptr(), mm,
                                   st["t0"], st["osc"], s) or not torch.equal(o, w[:, k0:k0 + mm].t()):
                return False
    g = torch.Generator(device=dev).manual_seed(4242)
    for m in _QH_MS:
        for amp in (1.0, 30.0):
            xr = torch.randn((m, 8192), generator=g, device=dev)
            xr[:, ::97] *= amp
            xr = xr.to(torch.bfloat16)
            ref = xr.double() @ w.double().t()
            o = _qh_run(xr, st)
            if o is None or not float((o.double() - ref).norm() / ref.norm()) < 3e-3:
                return False
    return True


_qh_previous_prepare = prepare
_qh_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = _qh_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _qh_previous_prepare(weights)
    th.join()
    state["qkvhi"] = None
    try:
        w = weights.get("qkv_gate")
        plan = _qh_plan(w.contiguous()) if w is not None else None
        if plan is not None and "ext" in box:
            plan["ext"] = box["ext"]
            if _qh_validate(plan, w.contiguous()):
                state["qkvhi"] = plan
            else:
                print("[qkvhi] validation failed; keeping the leader route")
        elif "ext" not in box:
            print("[qkvhi] build failed:", box.get("err"))
    except Exception as e:
        print("[qkvhi] prepare error:", e)
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    if cfg["layer"] == "qkv_gate" and cfg["n"] == 2304 and state.get("qkvhi") is not None:
        out = _qh_run(x, state["qkvhi"])
        if out is not None:
            return out
    return _qh_previous_kernel_fn(data, state)



# fork `qkv256` (Nov 4 2026): qkv_gate at m = 248..256 on the RS kernel (RQCU above, ported from chenwainuo/okc commit
# 3d418e1, Apache-2.0) at NT = 256 tokens per CTA, 18 row blocks x KS 7 = 126 CTAs, with fork scratch128's PRL + CTR
# The route runs RT inside the EH epilogue (FL bit 16, ported from upstream rs128b): each warpgroup stmatrixes and
_Q256_RT_EDITS = (
    ("  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0);",
     "  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0)\n"
     "                              + ((FL & 16777216) ? 256 : 0);  // qkv256 QST: lab globaltimer stamps"),
    ("  const unsigned long long gt0 = INS ? rq_gt() : 0;\n",
     "  const unsigned long long gt0 = INS ? rq_gt() : 0;\n"
     "  constexpr bool QST = (FL & 16777216) != 0;  // qkv256 lab: globaltimer stamps in smem, copied out at the end\n"
     "  const uint32_t qst = sraw + C::SMEM - 256;\n"
     "#define QS_(th, slot) do { if (QST && threadIdx.x == (th)) { unsigned long long t_; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t_) :: \"memory\"); asm volatile(\"st.shared.u64 [%0], %1;\\n\" :: \"r\"(qst + 8u * (slot)), \"l\"(t_) : \"memory\"); } } while (0)\n"
     "#define QS(slot) QS_(0, slot)\n"
     "#define QS1(slot) QS_(128, slot)\n"
     "  if (QST && threadIdx.x == 0) for (int i = 0; i < 32; i++) asm volatile(\"st.shared.u64 [%0], %1;\\n\" :: \"r\"(qst + 8u * i), \"l\"(0ull) : \"memory\");\n"
     "  QS(11);\n"),
    ("  const unsigned long long gtl0 = INS ? rq_gt() : 0;\n",
     "  const unsigned long long gtl0 = INS ? rq_gt() : 0;\n  QS(12);\n"),
    ("  int l_sl = 0, l_ph = 0, c_sl = 0, p_sl = 0;  // slot + phase of the stage being loaded; slot issued; slot released\n",
     "  int l_sl = 0, l_ph = 0, c_sl = 0, p_sl = 0;  // slot + phase of the stage being loaded; slot issued; slot released\n"
     "  // qkv256 RT (FL bits 27..29): row-staggered tail of RTK k64 stages\n"
     "  constexpr int RTK = (FL >> 27) & 7;\n"
     "  constexpr bool RT = RTK > 0;\n"
     "  static_assert(!RT || (CTR && (PRB == 0 || PRB == 4) && !HALF), \"RT: CTR kernels, no HALF\");\n"
     "  const int RKM = KCS - RTK;  // RT: first tail stage\n"
),
    ("    constexpr int NS = decltype(NSC)::value;\n    rq_facc<ND>(D);\n",
     "    constexpr int NS = decltype(NSC)::value;\n"
     "    if constexpr (RT) {  // warpgroup 1 issues its tail only after warpgroup 0 issued all of its own\n"
     "      if (g == 1 && G == RKM) {\n"
     "        asm volatile(\"bar.sync 7, 256;\\n\" ::: \"memory\");\n"
     "        QS1(20);\n"
     "      }\n"
     "    }\n"
     "    rq_facc<ND>(D);\n"),
    ("    if (INS && G == 0) gtw0 = rq_gt();\n    RQ_T1(5);\n",
     "    if constexpr (RT) {\n"
     "      if (g == 0 && G == KCS - 1) {\n"
     "        asm volatile(\"bar.arrive 7, 256;\\n\" ::: \"memory\");\n"
     "        QS(16);\n"
     "      }\n"
     "    }\n"
     "    if (G == 0) QS(25);\n"
     "    if (INS && G == 0) gtw0 = rq_gt();\n    RQ_T1(5);\n"),
    ("        if (G + 1 < NGT) ldr(G + 1);\n        asm volatile(\"wgmma.wait_group.sync.aligned 1;\\n\" ::: \"memory\");\n",
     "        if (G + 1 < NGT) ldr(G + 1);\n        asm volatile(\"wgmma.wait_group.sync.aligned 1;\\n\" ::: \"memory\");\n"
     "        if constexpr (RT) {  // warpgroup 1 retired stage RKM - 1: its x slot may now take warpgroup 0's slab\n"
     "          if (g == 1 && G == RKM && PRB == 0) asm volatile(\"bar.arrive 8, 256;\\n\" ::: \"memory\");\n"
     "        }\n"),
    ("  if (INS) pc[0] = clock64() - tq0;\n",
     "  if (INS) pc[0] = clock64() - tq0;\n  QS(13);\n  QS1(14);\n"),
    ("    asm volatile(\"bar.sync 1, %0;\\n\" :: \"r\"(NW * 32) : \"memory\");  // both WGs retired every wgmma: the x ring is free\n"
     "    if (INS) ce[0] = clock64() - ce0;\n"
     "    const uint32_t slab = xring + g * XB;\n"
     "    const int j = lane >> 3, rr = lane & 7;\n"
     "#pragma unroll\n"
     "    for (int pp = 0; pp < NT / 16; pp++) {",
     "    uint32_t slab = xring + g * XB;\n"
     "    if constexpr (RT) {  // warpgroup 0 stages into the dead slot of stage RKM - 1, warpgroup 1 into that of KCS - 1\n"
     "      if (g == 0) {\n"
     "        QS(17);\n"
     "        asm volatile(\"bar.arrive 9, 256;\\n\" ::: \"memory\");\n"
     "        asm volatile(\"bar.sync 8, 256;\\n\" ::: \"memory\");\n"
     "        slab = xring + ((RKM - 1) % ST) * XBS;\n"
     "      } else {\n"
     "        QS1(21);\n"
     "        asm volatile(\"bar.sync 9, 256;\\n\" ::: \"memory\");\n"
     "        slab = xring + ((KCS - 1) % ST) * XBS;\n"
     "      }\n"
     "    } else {\n"
     "      asm volatile(\"bar.sync 1, %0;\\n\" :: \"r\"(NW * 32) : \"memory\");  // both WGs retired every wgmma: the x ring is free\n"
     "    }\n"
     "    if (INS) ce[0] = clock64() - ce0;\n"
     "    const int j = lane >> 3, rr = lane & 7;\n"
     "#pragma unroll\n"
     "    for (int pp = 0; pp < NT / 16; pp++) {"),
    ("      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)\n"
     "        uint32_t f = 0;\n"
     "        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile(\"ld.acquire.cta.shared.u32 %0, [%1];\\n\" : \"=r\"(f) : \"r\"(zflag) : \"memory\");\n"
     "        if (!f) asm volatile(\"trap;\");\n"
     "        if (!EFENCE) asm volatile(\"fence.proxy.async.global;\\n\" ::: \"memory\");\n"
     "      }\n",
     "      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)\n"
     "        uint32_t f = 0;\n"
     "        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile(\"ld.acquire.cta.shared.u32 %0, [%1];\\n\" : \"=r\"(f) : \"r\"(zflag) : \"memory\");\n"
     "        if (!f) asm volatile(\"trap;\");\n"
     "        if (!EFENCE) asm volatile(\"fence.proxy.async.global;\\n\" ::: \"memory\");\n"
     "      }\n"
     "      if (g == 0) QS(29); else QS1(30);\n"),
    ("      asm volatile(\"cp.async.bulk.commit_group;\\n\" ::: \"memory\");\n"
     "      if (INS) ce[3] = clock64() - ce0;\n"
     "      asm volatile(\"cp.async.bulk.wait_group.read 0;\\n\" ::: \"memory\");\n"
     "      if (INS) ce[4] = clock64() - ce0;\n",
     "      asm volatile(\"cp.async.bulk.commit_group;\\n\" ::: \"memory\");\n"
     "      if (g == 0) QS(18); else QS1(22);\n"
     "      if (INS) ce[3] = clock64() - ce0;\n"
     "      asm volatile(\"cp.async.bulk.wait_group.read 0;\\n\" ::: \"memory\");\n"
     "      if (g == 0) QS(19); else QS1(23);\n"
     "      if (INS) ce[4] = clock64() - ce0;\n"),
    ("#undef RQ_T0\n",
     "  QS(15);\n"
     "  QS1(24);\n"
     "  if (QST && (threadIdx.x == 0 || threadIdx.x == 128) && p.prof) {  // thread 128 owns slots 14, 20..24, 30\n"
     "    const unsigned long long qc = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;\n"
     "    for (int i = 0; i < 32; i++) {\n"
     "      const bool mine = (i == 14 || (i >= 20 && i <= 24) || i == 27 || i == 30) == (threadIdx.x == 128);\n"
     "      if (!mine) continue;\n"
     "      unsigned long long v;\n"
     "      asm volatile(\"ld.shared.u64 %0, [%1];\\n\" : \"=l\"(v) : \"r\"(qst + 8u * i) : \"memory\");\n"
     "      p.prof[qc * 32 + i] = v;\n"
     "    }\n"
     "  }\n"
     "#undef QS\n#undef QS1\n#undef QS_\n"
     "#undef RQ_T0\n"),
    ('|| (NT == 256 && GS == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603), "EH backport approved',
     '|| (NT == 256 && GS == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603) || ((FL >> 27) & 7), "EH backport approved'),
    ('    asm volatile("bar.sync 1, %0;\\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free\n    if (INS) ce[0] = clock64() - ce0;\n    const uint32_t slab = xring + g * XB;\n    const int j = lane >> 3, rr = lane & 7;\n',
     '    uint32_t slab = xring + g * XB;\n    if constexpr (RT) {\n      if (g == 0) {\n        QS(17);\n        asm volatile("bar.arrive 9, 256;\\n" ::: "memory");\n        asm volatile("bar.sync 8, 256;\\n" ::: "memory");\n        slab = xring + ((RKM - 1) % ST) * XBS;\n      } else {\n        QS1(21);\n        asm volatile("bar.sync 9, 256;\\n" ::: "memory");\n        slab = xring + ((KCS - 1) % ST) * XBS;\n      }\n    } else {\n      asm volatile("bar.sync 1, %0;\\n" :: "r"(NW * 32) : "memory");\n    }\n    if (INS) ce[0] = clock64() - ce0;\n    const int j = lane >> 3, rr = lane & 7;\n'),
    ('        if (!EP) zpoll();\n        issue(0, slab);\n        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n',
     '        if (!EP) zpoll();\n        issue(0, slab);\n        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n        if (g == 0) QS(26); else QS1(27);\n'),
    ('        issue(NT / 2, slab + (NT / 2) * 128);\n        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n',
     '        issue(NT / 2, slab + (NT / 2) * 128);\n        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n        if (g == 0) QS(18); else QS1(22);\n'),
    ('        asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n        if (INS) ce[4] = clock64() - ce0;\n      }\n    } else {',
     '        asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n        if (g == 0) QS(19); else QS1(23);\n        if (INS) ce[4] = clock64() - ce0;\n      }\n    } else {'),
    ("  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;\n",
     "  if (((FL >> 27) & 7) && (((FL >> 27) & 7) > ST - 1 || p.KC / KS < ((FL >> 27) & 7) + 2)) return -49;  // qkv256 RT\n"
     "  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;\n"),
)
_Q256_FL = _LQ_VARIANTS[0][7] | _S128_PRL | _S128_CTR | 65536 | (4 << 27)
_Q256_KS = 7
_Q256_M = (248, 256)
_Q256_HEAD = "// qkv256 RT build of the RS kernel (bf16_lead14.py RQCU + scratch128 PRL / CTR; chenwainuo/okc 3d418e1, Apache-2.0)\n"


def _q256_rq():
    rq = RQCU
    for a, b in _S128_EDITS + _S128_CTR_EDITS + _S128_CTR_OPTIONAL + _Q256_RT_EDITS:
        assert rq.count(a) == 1, a[:60]
        rq = rq.replace(a, b)
    return rq


def _q256_source(variants=None):
    variants = variants or [(256, 5, 1, 0, 0, 0, _Q256_FL, 1)]
    cases = "\n".join("    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);" % (i, ", ".join(str(a) for a in v))
                      for i, v in enumerate(variants))
    return _Q256_HEAD + _q256_rq().replace("@@WGMMA@@", _rqwg(16) + _rqwg(32) + _rqwg(128) + _rqwg(256) + _rqss(128)
                                           + _rqss(256)).replace("@@CASES@@", cases)


def _q256_build(variants=None, tag="bf16_qkv256_rt_"):
    import hashlib
    src = _q256_source(variants)
    name = tag + hashlib.sha256((src + _LQ_CPP).encode()).hexdigest()[:12]
    return load_inline(name, cpp_sources=_LQ_CPP, cuda_sources=src, functions=["rqrun"],
                       extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG",
                                          "--expt-relaxed-constexpr"])


def _q256_plan(w):
    n, K = w.shape
    dev = w.device
    pk = _rqpack(w)
    if pk is None or not torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
        return None
    lay, tab, esc6 = pk
    esc = _rqesc(esc6, lay.shape[0], lay.shape[1], _Q256_KS, dev)[0]
    esc2, mx = _rqesc2(esc6, lay.shape[0], lay.shape[1], _Q256_KS, dev)
    if esc2 is None:
        return None
    return {"lay": lay, "tab": tab, "esc": esc, "esc2": esc2, "n": n, "nesc": len(esc6), "mx": mx,
            "cnt": torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev),
            "prof": torch.empty(0, dtype=torch.int64, device=dev), "sink": torch.zeros(4, dtype=torch.int32, device=dev)}


def _q256_call(ext, p, x, out, v=0, prof=None):
    return ext.rqrun(v, p["lay"], x, out, p["esc"], p["esc2"], p["cnt"], _Q256_KS, p["tab"], 0,
                     p["prof"] if prof is None else prof, p["sink"], 0)


def _q256_validate(ext, p, w, state):
    dev, (n, K) = w.device, w.shape
    for m in (256, 249):
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        for start in (0, K // 2 - 128, K - m):
            x = torch.zeros((m, K), dtype=torch.bfloat16, device=dev)
            x[torch.arange(m, device=dev), start + torch.arange(m, device=dev)] = 8.0
            if _q256_call(ext, p, x, out) != 0:
                return False
            if not torch.equal(out, (w[:, start:start + m].t() * 8.0).to(torch.bfloat16)):
                print("[qkv256] m=%d one-hot mismatch at column %d" % (m, start))
                return False
        g = torch.Generator(device=dev).manual_seed(25600 + m)
        errs = []
        for dist in ("normal", "outliers"):
            x = torch.randn((m, K), generator=g, device=dev)
            if dist == "outliers":
                x[:, torch.randperm(K, generator=g, device=dev)[: K // 100]] *= 30
            x = x.to(torch.bfloat16)
            if _q256_call(ext, p, x, out) != 0:
                return False
            ref = x.double() @ w.double().t()
            lead = _q256_previous_kernel_fn({"x": x, "config": {"m": m, "n": n, "k": K, "layer": "qkv_gate"}}, state)
            errs.append((dist, float((out.double() - ref).norm() / ref.norm()),
                         float((lead.double() - ref).norm() / ref.norm())))
        torch.cuda.synchronize()
        print("[qkv256] m=%d rel L2 vs fp64: %s" % (m, ", ".join("%s rt %.3e lead %.3e" % e for e in errs)))
        if not all(e[1] < 5e-3 for e in errs) or int(p["cnt"].abs().sum()) != 0:
            return False
    return True


_q256_previous_prepare = prepare
_q256_previous_kernel_fn = kernel_fn


def prepare(weights):
    box = {}

    def build():
        try:
            box["ext"] = _q256_build()
        except Exception as e:
            box["err"] = e
    th = _lq_threading.Thread(target=build, daemon=True)
    th.start()
    state = _q256_previous_prepare(weights)
    th.join()
    state["qkv256"] = None
    if "ext" not in box:
        print("[qkv256] build failed:", box.get("err"))
        return state
    try:
        w = weights["qkv_gate"].contiguous()
        lp = state.get("lq", {}).get("qkv_gate")
        if lp is not None and lp["KS"] == _Q256_KS and lp["esc2"].numel() and lp["n"] == w.shape[0]:
            p = {k: lp[k] for k in ("lay", "tab", "esc", "esc2", "n")}
            p.update(cnt=torch.zeros_like(lp["cnt"]), prof=torch.empty(0, dtype=torch.int64, device=w.device),
                     sink=torch.zeros(4, dtype=torch.int32, device=w.device))
        else:
            p = _q256_plan(w)
        ok = p is not None and _q256_validate(box["ext"], p, w, state)
    except Exception as e:
        print("[qkv256] validation error:", e)
        ok = False
    print("[qkv256] qkv_gate m=%d..%d RT route" % _Q256_M, "on" if ok else "off")
    if ok:
        p["ext"] = box["ext"]
        state["qkv256"] = p
    return state


def kernel_fn(data, state):
    cfg, x = data["config"], data["x"]
    p = state.get("qkv256")
    if (p is not None and cfg["layer"] == "qkv_gate" and _Q256_M[0] <= x.shape[0] <= _Q256_M[1] and cfg["n"] == p["n"]
            and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == 8192):
        ctx = state.get("ctx_ext")
        if ctx is not None:
            ctx.ctx_bind(x.get_device())
        x = x.contiguous()
        out = torch.empty((x.shape[0], p["n"]), dtype=torch.bfloat16, device=x.device)
        if _q256_call(p["ext"], p, x, out) == 0:
            return out
    return _q256_previous_kernel_fn(data, state)
