"""Muse Spark router and dense projections on OKC kernel-track kernels (serving piece P2).

Everything reads the weights SGLang registers, in place (natural row-major [N, K]): no repack, no second copy,
and every shape not listed keeps the stock path.

  router T <= 8:        router_fp32() (FP32 x, FP32 weight, FP32 FMA, cluster split-K) is NOT hooked: at 297e54fd the
                        server runs Muse Spark with TF32 matmuls, stock's T <= 8 router is a 13.7 us TF32 GEMM, ours
                        is 12.5 us and differs from stock by 2e-4 (it is more precise), so stock keeps it.
  router 8 < T <= 128:  stock's split2 numerics (hi = bf16(w), lo = bf16(w - hi), BF16 x, FP32 accumulate), the
                        hi/lo split done in registers from the FP32 weight feeding mma.sync A fragments directly
                        (the k order inside each 32-wide step is permuted identically on A and B); cluster split-K.
  qkv_gate / pooler, T = 112..128 / 240..256: pinned cuBLASLt algorithms on the natural weight where they beat
                        cuBLAS's own pick (measured in the judge image, cuBLASLt 13.1.1).

Lineage: the kernel-track muse_bf16_proj submissions (rt14 / rf3 router kernels, lt14 cuBLASLt pins). The
compressed 12/14-bit small-m projection kernels of that line need a repacked second weight copy and are not used.
Written for this patch by josemiguel (OKC 2026). Disable with SGLANG_OKC_PROJ=0.
"""

import hashlib
import logging
import os
import threading

import torch

_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <vector>
namespace cg = cooperative_groups;

namespace okcp {

__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

// stock split2: hi = bf16(w), lo = bf16(w - float(hi)), both round-to-nearest-even
__device__ __forceinline__ void split2(float w0, float w1, uint32_t& h, uint32_t& l) {
  h = bf2(w0, w1);
  l = bf2(w0 - __uint_as_float(h << 16), w1 - __uint_as_float(h & 0xffff0000u));
}

// Router split2: out[m, 256] (fp32) = x[m, K] (bf16) @ (hi + lo)^T with hi = bf16(W), lo = bf16(W - hi), W the FP32
// router weight in its natural [N, K] layout, split in registers. grid (N / (16 RT), KS, ceil(m / (8 MT))),
// cluster (1, KS, 1), block 32 RT KW. Warp (rt, kw) owns rows [16 (bx RT + rt), +16) and k [ks Kc + kw Kw, +Kw).
// Lane (g, t) loads 8 consecutive k of rows g and g + 8 per 32-wide step: logical mma k (2t, 2t+1, 2t+8, 2t+9) ->
// physical 8t + (0..3) for the first mma and 8t + (4..7) for the second, applied to A (W) and B (x) alike, so the
// loaded registers are the A fragments as they are. U steps double-buffered in registers.
template <int MT, int U>
__global__ void __launch_bounds__(512) rs_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                                                 float* __restrict__ out, int m, int N, int K, int Kc, int RT, int KW) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int TOK = MT * 8;
  const int XS = Kc + 32;  // padded token row (bf16): rows 64 B apart mod 128 -> conflict-free 16 B reads
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
  float* red = reinterpret_cast<float*>(smem + (size_t)TOK * XS * 2);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rt = warp % RT, kw = warp / RT;
  const int KS = gridDim.y, ks = blockIdx.y;
  const int tok0 = blockIdx.z * TOK, kc0 = ks * Kc;
  const int Kw = Kc / KW, kb = kw * Kw, steps = Kw / 32;
  const int row0 = (blockIdx.x * RT + rt) * 16;
  const float* wg = w + (size_t)(row0 + g) * K + kc0 + kb + 8 * t;
  const float* wg8 = wg + (size_t)8 * K;

  const int nvec = Kc >> 3;
  for (int i = tid; i < TOK * nvec; i += blockDim.x) {
    const int r = i / nvec, c = i - r * nvec, tk = tok0 + r;
    if (tk < m) cp16(xs + r * XS + 8 * c, x + (size_t)tk * K + kc0 + 8 * c);
    else *reinterpret_cast<uint4*>(xs + r * XS + 8 * c) = make_uint4(0, 0, 0, 0);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  uint4 cur[U][2][2];
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      cur[u][0][q] = ldg16(wg + u * 32 + 4 * q);
      cur[u][1][q] = ldg16(wg8 + u * 32 + 4 * q);
    }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();

  float acc[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const __nv_bfloat16* xl = xs + g * XS + kb + 8 * t;
  for (int s = 0; s < steps; s += U) {
    uint4 nxt[U][2][2];
    const bool more = s + U < steps;
    if (more) {
#pragma unroll
      for (int u = 0; u < U; ++u)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          nxt[u][0][q] = ldg16(wg + (s + U + u) * 32 + 4 * q);
          nxt[u][1][q] = ldg16(wg8 + (s + U + u) * 32 + 4 * q);
        }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      uint32_t A[2][4], L[2][4];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 p = cur[u][h][0], q = cur[u][h][1];
        split2(__uint_as_float(p.x), __uint_as_float(p.y), A[h][0], L[h][0]);
        split2(__uint_as_float(p.z), __uint_as_float(p.w), A[h][1], L[h][1]);
        split2(__uint_as_float(q.x), __uint_as_float(q.y), A[h][2], L[h][2]);
        split2(__uint_as_float(q.z), __uint_as_float(q.w), A[h][3], L[h][3]);
      }
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        const uint4 X = *reinterpret_cast<const uint4*>(xl + j * 8 * XS + (s + u) * 32);
        mma(acc[j], A[0][0], A[1][0], A[0][1], A[1][1], X.x, X.y);
        mma(acc[j], A[0][2], A[1][2], A[0][3], A[1][3], X.z, X.w);
        mma(acc[j], L[0][0], L[1][0], L[0][1], L[1][1], X.x, X.y);
        mma(acc[j], L[0][2], L[1][2], L[0][3], L[1][3], X.z, X.w);
      }
    }
    if (more) {
#pragma unroll
      for (int u = 0; u < U; ++u)
#pragma unroll
        for (int q = 0; q < 2; ++q) { cur[u][0][q] = nxt[u][0][q]; cur[u][1][q] = nxt[u][1][q]; }
    }
  }

  // partials: red[kw][rt][tok][16]
  const int E = RT * TOK * 16;
  float* mine = red + (size_t)(kw * RT + rt) * TOK * 16;
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const int tk = 8 * j + 2 * t;
    mine[tk * 16 + g] = acc[j][0];
    mine[(tk + 1) * 16 + g] = acc[j][1];
    mine[tk * 16 + g + 8] = acc[j][2];
    mine[(tk + 1) * 16 + g + 8] = acc[j][3];
  }
  __syncthreads();
  for (int e = tid; e < E; e += blockDim.x) {
    float v = red[e];
    for (int q = 1; q < KW; ++q) v += red[q * E + e];
    red[e] = v;
  }
  if (KS == 1) {
    __syncthreads();
  } else {
    cg::this_cluster().sync();
  }
  cg::cluster_group cl = cg::this_cluster();
  for (int e = ks * blockDim.x + tid; e < E; e += KS * blockDim.x) {
    float v = red[e];
    if (KS > 1) {
      v = 0.f;
      for (int q = 0; q < KS; ++q) v += cl.map_shared_rank(red, q)[e];
    }
    const int row = e & 15, rest = e >> 4, tk = rest % TOK, r2 = rest / TOK;
    const int tok = tok0 + tk;
    if (tok < m) {
      out[(size_t)tok * N + (size_t)(blockIdx.x * RT + r2) * 16 + row] = v;
    }
  }
  if (KS > 1) cl.sync();
}

// FP32 router for m <= 8: out[m, N] = x[m, K] (fp32) @ W[N, K]^T (fp32), FP32 FMA.
// grid (N / (R NW), KS), cluster (1, KS, 1), block 32 NW. Warp owns R rows and the CTA's k range; lane k = 4 lane + 128 i.
template <int R>
__global__ void __launch_bounds__(256) rf_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                 float* __restrict__ out, int m, int N, int K, int Kc) {
  extern __shared__ __align__(16) float fs[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, NW = blockDim.x >> 5;
  const int KS = gridDim.y, ks = blockIdx.y, kc0 = ks * Kc;
  float* red = fs + 8 * Kc;
  const int row0 = (blockIdx.x * NW + warp) * R;
  const float* wr = w + (size_t)row0 * K + kc0;
  float4 wv[R][4];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint4 v = ldg16(wr + (size_t)r * K + 4 * lane + 128 * u);
      wv[r][u] = make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
    }
  const int nv = Kc >> 2;
  for (int i = tid; i < 8 * nv; i += blockDim.x) {
    const int r = i / nv, c = i - r * nv;
    if (r < m) cp16(fs + r * Kc + 4 * c, x + (size_t)r * K + kc0 + 4 * c);
    else *reinterpret_cast<float4*>(fs + r * Kc + 4 * c) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  float acc[R][8];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[r][j] = 0.f;
  for (int i0 = 0; i0 < Kc; i0 += 512) {
    float4 nw[R][4];
    const bool more = i0 + 512 < Kc;
    if (more) {
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint4 v = ldg16(wr + (size_t)r * K + i0 + 512 + 4 * lane + 128 * u);
          nw[r][u] = make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
        }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float4 xv = *reinterpret_cast<const float4*>(fs + j * Kc + i0 + 4 * lane + 128 * u);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float a = acc[r][j];
          a = fmaf(wv[r][u].x, xv.x, a); a = fmaf(wv[r][u].y, xv.y, a);
          a = fmaf(wv[r][u].z, xv.z, a); a = fmaf(wv[r][u].w, xv.w, a);
          acc[r][j] = a;
        }
      }
    if (more) {
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int u = 0; u < 4; ++u) wv[r][u] = nw[r][u];
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = acc[r][j];
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == r * 8 + j) red[(warp * R + r) * 8 + j] = v;
    }
  if (KS == 1) __syncthreads();
  else cg::this_cluster().sync();
  cg::cluster_group cl = cg::this_cluster();
  const int E = NW * R * 8;
  for (int e = ks * blockDim.x + tid; e < E; e += KS * blockDim.x) {
    float v = red[e];
    if (KS > 1) {
      v = 0.f;
      for (int q = 0; q < KS; ++q) v += cl.map_shared_rank(red, q)[e];
    }
    const int j = e & 7, rr = e >> 3;
    if (j < m) out[(size_t)j * N + blockIdx.x * NW * R + rr] = v;
  }
  if (KS > 1) cl.sync();
}

template <typename Kern, typename... Args>
static void launch(Kern kern, dim3 grid, dim3 block, size_t smem, int cl, Args... args) {
  if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = cl;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);
  TORCH_CHECK(e == cudaSuccess, "okc_muse_proj launch: ", cudaGetErrorString(e));
}

}  // namespace okcp

torch::Tensor rs_mm(torch::Tensor x, torch::Tensor w, int64_t RT, int64_t KW, int64_t KS) {
  const int m = x.size(0), K = x.size(1), N = w.size(0);
  constexpr int U = 2;
  const int MT = m >= 32 ? 4 : (m + 7) / 8, TOK = 8 * MT, Kc = K / KS;
  TORCH_CHECK(w.scalar_type() == at::kFloat && x.scalar_type() == at::kBFloat16 && w.size(1) == K && K % KS == 0 &&
              Kc % (KW * 32 * U) == 0 && N % (16 * RT) == 0 && RT * KW <= 16, "okc rs_mm: bad config");
  auto out = torch::empty({m, N}, x.options().dtype(at::kFloat));
  const size_t smem = (size_t)TOK * (Kc + 32) * 2 + (size_t)KW * RT * TOK * 16 * 4;
  dim3 grid(N / (16 * RT), KS, (m + TOK - 1) / TOK), block(32 * RT * KW);
  const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const float* wp = w.data_ptr<float>();
  float* op = out.data_ptr<float>();
#define OKC_RS(MT_) okcp::launch(okcp::rs_kernel<MT_, U>, grid, block, smem, (int)KS, xp, wp, op, m, N, K, Kc, (int)RT, (int)KW)
  if (MT == 1) { OKC_RS(1); } else if (MT == 2) { OKC_RS(2); } else if (MT == 3) { OKC_RS(3); } else { OKC_RS(4); }
#undef OKC_RS
  return out;
}

torch::Tensor rf_mm(torch::Tensor x, torch::Tensor w, int64_t NW, int64_t KS) {
  const int m = x.size(0), K = x.size(1), N = w.size(0);
  constexpr int R = 2;
  TORCH_CHECK(m <= 8 && K % KS == 0 && (K / KS) % 512 == 0 && N % (R * NW) == 0, "okc rf_mm: bad config");
  auto out = torch::empty({m, N}, x.options());
  const int Kc = K / KS;
  const size_t smem = (size_t)8 * Kc * 4 + (size_t)NW * R * 8 * 4;
  okcp::launch(okcp::rf_kernel<R>, dim3(N / (R * NW), KS), dim3(32 * NW), smem, (int)KS,
               (const float*)x.data_ptr(), (const float*)w.data_ptr(), (float*)out.data_ptr(), m, N, K, Kc);
  return out;
}

"""

_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <memory>
#include <vector>
torch::Tensor rs_mm(torch::Tensor x, torch::Tensor w, int64_t RT, int64_t KW, int64_t KS);
torch::Tensor rf_mm(torch::Tensor x, torch::Tensor w, int64_t NW, int64_t KS);
// ---- cuBLASLt pinned algorithms on the natural weight (layout 0: D^T = W x^T col-major; layout 1: row-major D = x W^T)
static cublasLtHandle_t lt_handle() { static cublasLtHandle_t h = nullptr; if (!h) cublasLtCreate(&h); return h; }
struct LtPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
  int m, n, k, layout;
  std::vector<cublasLtMatmulAlgo_t> algos;
  LtPlan(int m_, int n_, int k_, int layout_) : m(m_), n(n_), k(k_), layout(layout_) {
    cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const bool row = layout & 1;
    cublasOperation_t ta = row ? CUBLAS_OP_N : CUBLAS_OP_T, tb = row ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    if (row) {
      cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, m, k, k);
      cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, n, k, k);
      cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, m, n, n);
      cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
      for (auto l : {a, b, d}) cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o));
    } else {
      cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k);
      cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k);
      cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, n, m, n);
    }
  }
};
static std::vector<std::shared_ptr<LtPlan>> lt_plans;
static bool lt_setc(cublasLtMatmulAlgo_t& al, int i, int64_t v) {
  if (i >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&al, (cublasLtMatmulAlgoConfigAttributes_t)i, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }
  uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&al, (cublasLtMatmulAlgoConfigAttributes_t)i, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;
}
static std::vector<int64_t> lt_getc(const cublasLtMatmulAlgo_t& al) {
  std::vector<int64_t> c(9, 0);
  for (int i = 0; i < 9; ++i) {
    size_t wr = 0;
    if (i >= 7) { uint16_t x = 0; cublasLtMatmulAlgoConfigGetAttribute(&al, (cublasLtMatmulAlgoConfigAttributes_t)i, &x, sizeof(x), &wr); c[i] = x; }
    else { uint32_t x = 0; cublasLtMatmulAlgoConfigGetAttribute(&al, (cublasLtMatmulAlgoConfigAttributes_t)i, &x, sizeof(x), &wr); c[i] = x; }
  }
  return c;
}
int64_t lt_plan(int64_t m, int64_t n, int64_t k, int64_t layout) { lt_plans.push_back(std::make_shared<LtPlan>(m, n, k, layout)); return lt_plans.size() - 1; }
int64_t lt_add(int64_t p, std::vector<int64_t> c) {
  LtPlan& P = *lt_plans[p];
  cublasLtMatmulAlgo_t al;
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, (int)c[0], &al) != CUBLAS_STATUS_SUCCESS) return -1;
  for (int i = 1; i < 9; ++i) if (!lt_setc(al, i, c[i]) && c[i] != 0) return -2;
  cublasLtMatmulHeuristicResult_t r;
  if (cublasLtMatmulAlgoCheck(lt_handle(), P.op, P.a, P.b, P.d, P.d, &al, &r) != CUBLAS_STATUS_SUCCESS || r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize) return -3;
  P.algos.push_back(al);
  return P.algos.size() - 1;
}
std::vector<std::vector<int64_t>> lt_heur(int64_t p, int64_t count) {
  LtPlan& P = *lt_plans[p];
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t ws = 0;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  std::vector<cublasLtMatmulHeuristicResult_t> res(count);
  int got = 0;
  cublasLtMatmulAlgoGetHeuristic(lt_handle(), P.op, P.a, P.b, P.d, P.d, pref, (int)count, res.data(), &got);
  cublasLtMatmulPreferenceDestroy(pref);
  std::vector<std::vector<int64_t>> out;
  for (int i = 0; i < got; ++i) if (res[i].state == CUBLAS_STATUS_SUCCESS) out.push_back(lt_getc(res[i].algo));
  return out;
}
torch::Tensor lt_run(int64_t p, int64_t idx, torch::Tensor x, torch::Tensor w) {
  LtPlan& P = *lt_plans[p];
  auto out = torch::empty({P.m, P.n}, x.options());
  float alpha = 1.f, beta = 0.f;
  const void* A = (P.layout & 1) ? x.data_ptr() : w.data_ptr();
  const void* B = (P.layout & 1) ? w.data_ptr() : x.data_ptr();
  cublasStatus_t s = cublasLtMatmul(lt_handle(), P.op, &alpha, A, P.a, B, P.b, &beta, out.data_ptr(), P.d, out.data_ptr(), P.d,
                                    &P.algos[idx], nullptr, 0, c10::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "okc lt_run: cublasLtMatmul ", (int)s);
  return out;
}
int64_t lt_version() { return (int64_t)cublasLtGetVersion(); }
"""

# Off unless asked for. Never launched inside breakable (deduplicated) prefill graph captures; these launches broke SGLang's CUDA-graph dedup groups in-model (2026-11-10).
ENABLED = os.environ.get("SGLANG_OKC_PROJ", "0") not in ("0", "false", "False")
logger = logging.getLogger(__name__)

# router split2, m upper bound -> (RT, KW, KS); picked by serving/tests/test_p2_proj.py --sweep
ROUTER_SPLIT_CFG = ((32, (2, 8, 8)), (64, (4, 4, 8)), (128, (4, 4, 4)))
ROUTER_SPLIT_MAX_M = 128
ROUTER_FP32_CFG = (4, 8)       # (NW, KS), m <= 8
# (N, K, m range) -> (layout, cuBLASLt config [algo id, tile, splitK, reduction, swizzle, custom, stages, inner, cluster])
LT_TABLE = {
    (2304, 8192, 128): (0, (66, 92, 1, 0, 0, 0, 35, 0, 5)),    # qkv_gate
    (2304, 8192, 256): (0, (66, 124, 1, 0, 0, 0, 35, 0, 2)),
    (4096, 8192, 128): (1, (66, 134, 1, 0, 0, 2, 35, 0, 7)),   # pooler
    (4096, 8192, 256): (0, (66, 183, 1, 0, 0, 2, 35, 0, 9)),
}
LT_M = {112: 128, 120: 128, 128: 128, 240: 256, 248: 256, 256: 256}   # m -> the pin it uses (136 on the 128 pin is 2x slower)
LT_SKIP = {(2304, 8192, 112)}  # qkv_gate at 112 tokens: the 128 pin is 1 us slower than cuBLAS's pick
LT_VERSION = 130101            # cuBLASLt version the table was measured with; any other keeps cuBLAS's pick

_LIB = None
_LOCK = threading.Lock()
_LT = {}
_PREBUILD = []


def _lib():
    global _LIB
    if _LIB is None:
        with _LOCK:
            if _LIB is None:
                from torch.utils.cpp_extension import load_inline
                tag = hashlib.sha1((_SRC + _CPP).encode()).hexdigest()[:12]
                _LIB = load_inline(
                    name=f"okc_muse_proj_{tag}", cpp_sources=_CPP, cuda_sources=_SRC,
                    functions=["rs_mm", "rf_mm", "lt_plan", "lt_add", "lt_heur", "lt_run", "lt_version"],
                    extra_cflags=["-O3"], extra_ldflags=["-lcublasLt"],
                    extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                    with_cuda=True, verbose=False)
    return _LIB


def _in_breakable_capture():
    """True while a breakable (prefill, dedup'ed) CUDA graph segment is being captured."""
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import breakable_cuda_graph as bcg
        return bcg._current_capture_var.get() is not None
    except Exception:  # noqa: BLE001
        return True  # cannot tell: keep stock kernels inside any graph


def _usable(x):
    return (ENABLED and x.is_cuda and not torch.compiler.is_compiling() and not _in_breakable_capture()
            and torch.cuda.get_device_capability(x.device) == (9, 0))


def _fail(e):
    """A build or plan failure turns the module off for the process; callers keep the stock path."""
    global ENABLED
    ENABLED = False
    logger.warning("OKC muse projections disabled (stock GEMMs kept): %s", e)
    return None


def _prebuild_main():
    try:
        _lib()
    except Exception as e:  # noqa: BLE001
        _fail(e)


def prebuild_async() -> None:
    """Compile once per process in the background (idempotent), overlapping weight loading."""
    if _PREBUILD or not ENABLED or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return
    _PREBUILD.append(threading.Thread(target=_prebuild_main, name="okc-proj-build", daemon=True))
    _PREBUILD[0].start()


def _lt_entry(n, k, m):
    key = (n, k, m)
    if key in _LT:
        return _LT[key]
    ent = None
    cfg = None if key in LT_SKIP else LT_TABLE.get((n, k, LT_M.get(m)))
    if cfg is not None:
        lib = _lib()
        if lib.lt_version() == LT_VERSION:
            p = lib.lt_plan(m, n, k, cfg[0])
            idx = lib.lt_add(p, list(cfg[1]))
            ent = (p, idx) if idx >= 0 else None
    _LT[key] = ent
    return ent


def linear(x, weight):
    """x [m, K] bf16 @ weight[N, K]^T (bf16) on a pinned cuBLASLt algorithm, or None for the stock path."""
    if (x.dim() != 2 or x.shape[0] not in LT_M or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not x.is_contiguous() or not weight.is_contiguous() or x.shape[1] != weight.shape[1]
            or (weight.shape[0], weight.shape[1], LT_M[x.shape[0]]) not in LT_TABLE or not _usable(x)):
        return None
    try:
        ent = _lt_entry(weight.shape[0], weight.shape[1], x.shape[0])
        if ent is None:
            return None
        return _lib().lt_run(ent[0], ent[1], x, weight)
    except Exception as e:  # noqa: BLE001
        return _fail(e)


def router_fp32(x, weight):
    """Stock's T <= 8 router: FP32 x [m, K] @ FP32 weight^T, FP32 out; None for the stock path."""
    if (x.dim() != 2 or x.dtype != torch.float32 or weight.dtype != torch.float32 or not 1 <= x.shape[0] <= 8
            or not x.is_contiguous() or not weight.is_contiguous() or x.shape[1] != weight.shape[1] or not _usable(x)):
        return None
    return _lib().rf_mm(x, weight, *ROUTER_FP32_CFG)


def router_split2(x, weight):
    """Stock's split2 router (BF16 x, hi/lo BF16 weights, FP32 accumulate) for 8 < m <= 128; None otherwise."""
    if (x.dim() != 2 or weight.dtype != torch.float32 or not 8 < x.shape[0] <= ROUTER_SPLIT_MAX_M
            or x.shape[1] != weight.shape[1] or not weight.is_contiguous() or not _usable(x)):
        return None
    try:
        cfg = next(c for mm, c in ROUTER_SPLIT_CFG if x.shape[0] <= mm)
        return _lib().rs_mm(x.to(torch.bfloat16).contiguous(), weight, *cfg)
    except Exception as e:  # noqa: BLE001
        return _fail(e)


def warmup(device=None):
    """Build the extension and the cuBLASLt plans eagerly (before CUDA graph capture)."""
    if not ENABLED or not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (9, 0):
        return
    _lib()
    for n, k, _ in LT_TABLE:
        for m in LT_M:
            if (n, k, LT_M[m]) in LT_TABLE:
                _lt_entry(n, k, m)
