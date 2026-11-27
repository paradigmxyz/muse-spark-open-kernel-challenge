# okc: problem=muse_bf16_proj
"""Dense projections for Muse Spark Open.

m <= 32 (decode and 8-token verify): a CUDA tensor-core GEMV, on losslessly compressed weights
(12 bits per BF16 weight: raw low byte + sign/exponent-window code, exact fp32 corrections for
out-of-window weights) where that is faster, else on plain BF16. Weights are repacked in prepare()
into mma A-fragment order so every lane streams its own 16B per fragment; one CTA owns a 16-row
block, its warps split K and reduce through smem (optionally split across CTAs with a
semaphore-fused reduction). The router runs on a BF16 hi+lo split of its FP32 weights with FP32
accumulation, fused into one launch.
m > 32: cuBLAS for the dense layers; the router uses a fused hi+lo Triton GEMM (TMA, semaphore
split-K)."""

from typing import TypedDict

import torch

try:
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

try:
    from torch.utils.cpp_extension import load_inline
except Exception:  # pragma: no cover
    load_inline = None


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


CUDA_SRC = r'''
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ void mma16816(float (&d)[4], uint4 a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// One CTA = one 16-row block x a K-range; its NW warps split that range, reduced through smem.
// S > 1 additionally splits K across CTAs (semaphore-fused reduction by the last CTA).
// PIPE: 0/3 = load a batch, then compute it (3 also sets minBlocks=1 for the register allocator);
// 1/2 = software-pipelined (next batch's loads issued before this batch is computed); 2 also caps
// registers so two CTAs fit per SM.
template <int NW, int U, int NB, bool DUAL, int PIPE>
__global__ void __launch_bounds__(NW * 32, (PIPE == 2 ? 2 : PIPE == 3 ? 1 : 0))
gemv_kernel(const bf16* __restrict__ x, const uint4* __restrict__ w, const uint4* __restrict__ w2,
            void* __restrict__ out, float4* __restrict__ ws, int* __restrict__ sem, int M, int N,
            int K, int S) {
  static_assert(NW >= NB, "need at least NB warps for the final reduction");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int rb = blockIdx.x, sidx = blockIdx.y;
  const int KB = K / 32, KBS = KB / S, KBW = KBS / NW;
  const int kb0 = sidx * KBS + warp * KBW;
  const size_t woff = ((size_t)rb * KB + kb0) * 64 + lane;
  const uint4* wp = w + woff;
  const uint4* wp2 = DUAL ? (w2 + woff) : nullptr;
  const bf16* xr[NB];
#pragma unroll
  for (int nb = 0; nb < NB; nb++) {
    int tok = min(nb * 8 + g, M - 1);
    xr[nb] = x + (size_t)tok * K + kb0 * 32 + t * 8;
  }
  float acc[NB][4];
#pragma unroll
  for (int nb = 0; nb < NB; nb++) acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.f;

  if constexpr (PIPE == 0 || PIPE == 3) {
    for (int i = 0; i < KBW; i += U) {
      uint4 a[U][2], b[DUAL ? U : 1][2];
#pragma unroll
      for (int u = 0; u < U; u++) {
        a[u][0] = ld_stream(wp + (size_t)(i + u) * 64);
        a[u][1] = ld_stream(wp + (size_t)(i + u) * 64 + 32);
        if (DUAL) {
          b[u][0] = ld_stream(wp2 + (size_t)(i + u) * 64);
          b[u][1] = ld_stream(wp2 + (size_t)(i + u) * 64 + 32);
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
          uint4 xv = __ldg((const uint4*)(xr[nb] + (i + u) * 32));
          mma16816(acc[nb], a[u][0], xv.x, xv.y);
          mma16816(acc[nb], a[u][1], xv.z, xv.w);
          if (DUAL) {
            mma16816(acc[nb], b[u][0], xv.x, xv.y);
            mma16816(acc[nb], b[u][1], xv.z, xv.w);
          }
        }
      }
    }
  } else {
    uint4 a[U][2], b[DUAL ? U : 1][2];
#pragma unroll
    for (int u = 0; u < U; u++) {
      a[u][0] = ld_stream(wp + (size_t)u * 64);
      a[u][1] = ld_stream(wp + (size_t)u * 64 + 32);
      if (DUAL) {
        b[u][0] = ld_stream(wp2 + (size_t)u * 64);
        b[u][1] = ld_stream(wp2 + (size_t)(u) * 64 + 32);
      }
    }
    for (int i = 0; i < KBW; i += U) {
      uint4 xv[U][NB];
#pragma unroll
      for (int u = 0; u < U; u++)
#pragma unroll
        for (int nb = 0; nb < NB; nb++) xv[u][nb] = __ldg((const uint4*)(xr[nb] + (i + u) * 32));
      uint4 na[U][2], nbb[DUAL ? U : 1][2];
      if (i + U < KBW) {
#pragma unroll
        for (int u = 0; u < U; u++) {
          na[u][0] = ld_stream(wp + (size_t)(i + U + u) * 64);
          na[u][1] = ld_stream(wp + (size_t)(i + U + u) * 64 + 32);
          if (DUAL) {
            nbb[u][0] = ld_stream(wp2 + (size_t)(i + U + u) * 64);
            nbb[u][1] = ld_stream(wp2 + (size_t)(i + U + u) * 64 + 32);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
          mma16816(acc[nb], a[u][0], xv[u][nb].x, xv[u][nb].y);
          mma16816(acc[nb], a[u][1], xv[u][nb].z, xv[u][nb].w);
          if (DUAL) {
            mma16816(acc[nb], b[u][0], xv[u][nb].x, xv[u][nb].y);
            mma16816(acc[nb], b[u][1], xv[u][nb].z, xv[u][nb].w);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        a[u][0] = na[u][0]; a[u][1] = na[u][1];
        if (DUAL) { b[u][0] = nbb[u][0]; b[u][1] = nbb[u][1]; }
      }
    }
  }

  __shared__ float4 red[NW][NB * 32];
  __shared__ int s_last;
#pragma unroll
  for (int nb = 0; nb < NB; nb++) red[warp][nb * 32 + lane] = make_float4(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3]);
  __syncthreads();
  float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
  const bool active = tid < NB * 32;
  if (active) {
#pragma unroll
    for (int wi = 0; wi < NW; wi++) {
      float4 v = red[wi][tid];
      r.x += v.x; r.y += v.y; r.z += v.z; r.w += v.w;
    }
  }

  if (S > 1) {
    if (active) ws[(size_t)(rb * S + sidx) * (NB * 32) + tid] = r;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(&sem[rb], 1) == S - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (active) {
      r = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int s = 0; s < S; s++) {
        float4 v = __ldcg(ws + (size_t)(rb * S + s) * (NB * 32) + tid);
        r.x += v.x; r.y += v.y; r.z += v.z; r.w += v.w;
      }
    }
    if (tid == 0) sem[rb] = 0;
  }

  if (active) {
    const int nb = tid >> 5;
    float rr[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int q = 0; q < 4; q++) {
      int tok = nb * 8 + 2 * t + (q & 1);
      int row = rb * 16 + g + ((q >> 1) << 3);
      if (tok < M) {
        if (DUAL) ((float*)out)[(size_t)tok * N + row] = rr[q];
        else ((bf16*)out)[(size_t)tok * N + row] = __float2bfloat16_rn(rr[q]);
      }
    }
  }
}

template <int NW, int U, int NB, bool DUAL, int PIPE>
static void launch(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out,
                   torch::Tensor ws, torch::Tensor sem, int N, int K, int S) {
  dim3 grid(N / 16, S);
  gemv_kernel<NW, U, NB, DUAL, PIPE><<<grid, NW * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const bf16*)x.data_ptr(), (const uint4*)w.data_ptr(), DUAL ? (const uint4*)w2.data_ptr() : nullptr,
      out.data_ptr(), (float4*)ws.data_ptr(), (int*)sem.data_ptr(), (int)x.size(0), N, K, S);
}

#define C3(NW_, U_, NB_, D_, P_) if (NW == NW_ && U == U_ && NB == NB_ && dual == D_ && P == P_) { launch<NW_, U_, NB_, D_, P_>(x, w, w2, out, ws, sem, N, K, S); return; }
void gemv(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws, torch::Tensor sem,
          int64_t N, int64_t K, int64_t NW, int64_t S, int64_t U, int64_t NB, bool dual, int64_t P) {
  C3(4, 2, 1, false, 0)
  C3(4, 2, 1, false, 3)
  C3(4, 2, 1, true, 2)
  C3(4, 2, 2, false, 0)
  C3(4, 2, 4, false, 0)
  C3(4, 4, 1, false, 2)
  C3(8, 2, 1, false, 3)
  C3(8, 2, 1, true, 0)
  C3(8, 2, 2, false, 0)
  C3(8, 2, 2, true, 0)
  C3(8, 2, 2, true, 3)
  C3(8, 2, 4, true, 0)
  C3(8, 4, 1, false, 2)
  C3(16, 2, 1, false, 2)
  C3(16, 2, 1, false, 3)
  C3(16, 2, 4, true, 3)
  C3(16, 4, 1, true, 3)
  C3(16, 8, 1, false, 3)
  C3(16, 8, 2, false, 0)
  C3(16, 8, 4, false, 0)
  TORCH_CHECK(false, "unsupported gemv config");
}

__device__ __forceinline__ uint4 ldz_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void mmaz(float (&d)[4], uint4 a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmtz(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t or_and(uint32_t a, uint32_t b, uint32_t c) {  // a | (b & c)
  uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r;
}

// S0/S1: low bytes of weights 0-3 / 4-7 of one A fragment; Q: their codes + signs (layout in the
// module doc)
__device__ __forceinline__ uint4 decz(uint32_t S0, uint32_t S1, uint32_t Q, uint32_t TL, uint32_t TH) {
  uint32_t H0 = or_and(prmtz(TL, TH, Q & 0x7777u), Q, 0x80808080u);
  uint32_t H1 = or_and(prmtz(TL, TH, (Q >> 16) & 0x7777u), Q << 4, 0x80808080u);
  uint4 a;
  a.x = prmtz(S0, H0, 0x5140u);
  a.y = prmtz(S0, H0, 0x7362u);
  a.z = prmtz(S1, H1, 0x5140u);
  a.w = prmtz(S1, H1, 0x7362u);
  return a;
}

// One CTA = one 16-row block x a K-range (blockIdx.y of S). NW streaming warps split the range;
// warp NW applies the exception corrections for the CTA's rows and K-range. PIPE as in gemv_cuda:
// 0/3 plain (3: minBlocks 1), 1/2 software-pipelined (2: minBlocks 2).
template <int NW, int UG, int NB, int PIPE>
__global__ void __launch_bounds__((NW + 1) * 32, (PIPE == 2 ? 2 : PIPE == 3 ? 1 : 0))
gemvz_kernel(const bf16* __restrict__ x, const uint4* __restrict__ w, const int2* __restrict__ esc,
             int capr, bf16* __restrict__ out, float4* __restrict__ ws, int* __restrict__ sem,
             int M, int N, int K, int S, uint32_t TL, uint32_t TH, int dbg) {
  static_assert(NW >= NB, "need at least NB warps for the final reduction");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int rb = blockIdx.x, sidx = blockIdx.y;
  const int KG = K / 64, KGS = KG / S, KGW = KGS / NW;
  __shared__ float4 red[NW][NB * 32];
  __shared__ float ecorr[16][NB * 8 + 1];
  __shared__ int s_last;

  if (warp == NW) {
    // exception corrections: lane -> (row r, tokens p, p+2, ...); fixed order, so deterministic
    const int r = lane & 15, p = lane >> 4;
    const int klo = sidx * KGS * 64, khi = klo + KGS * 64;
    float ea[NB * 4];
#pragma unroll
    for (int q = 0; q < NB * 4; q++) ea[q] = 0.f;
    if (!(dbg & 1)) {
      const int2* ep = esc + (size_t)(rb * 16 + r) * capr;
#pragma unroll 4
      for (int j = 0; j < capr; j++) {
        const int2 e = __ldg(ep + j);
        if (e.y != 0 && e.x >= klo && e.x < khi) {
          const float d = __int_as_float(e.y);
#pragma unroll
          for (int q = 0; q < NB * 4; q++) {
            const int tok = p + 2 * q;
            if (tok < M) ea[q] += d * __bfloat162float(x[(size_t)tok * K + e.x]);
          }
        }
      }
    }
#pragma unroll
    for (int q = 0; q < NB * 4; q++) ecorr[r][p + 2 * q] = ea[q];
  } else {
    const int g0 = sidx * KGS + warp * KGW;
    const uint4* wp = w + ((size_t)rb * KG + g0) * 96 + lane;
    const bf16* xr[NB];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
      int tok = min(nb * 8 + g, M - 1);
      xr[nb] = x + (size_t)tok * K + g0 * 64 + t * 8;
    }
    float acc[NB][4];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.f;

    if constexpr (PIPE == 0 || PIPE == 3) {
      for (int i = 0; i < KGW; i += UG) {
        uint4 A0[UG], A1[UG], B[UG];
#pragma unroll
        for (int u = 0; u < UG; u++) {
          const uint4* p = wp + (size_t)(i + u) * 96;
          A0[u] = ldz_stream(p);
          A1[u] = ldz_stream(p + 32);
          B[u] = ldz_stream(p + 64);
        }
#pragma unroll
        for (int u = 0; u < UG; u++) {
          uint4 xa[NB], xb[NB];
#pragma unroll
          for (int nb = 0; nb < NB; nb++) {
            xa[nb] = __ldg((const uint4*)(xr[nb] + (i + u) * 64));
            xb[nb] = __ldg((const uint4*)(xr[nb] + (i + u) * 64 + 32));
          }
          const uint4 f0 = decz(A0[u].x, A0[u].y, B[u].x, TL, TH);
          const uint4 f1 = decz(A0[u].z, A0[u].w, B[u].y, TL, TH);
          const uint4 f2 = decz(A1[u].x, A1[u].y, B[u].z, TL, TH);
          const uint4 f3 = decz(A1[u].z, A1[u].w, B[u].w, TL, TH);
#pragma unroll
          for (int nb = 0; nb < NB; nb++) {
            mmaz(acc[nb], f0, xa[nb].x, xa[nb].y);
            mmaz(acc[nb], f1, xa[nb].z, xa[nb].w);
            mmaz(acc[nb], f2, xb[nb].x, xb[nb].y);
            mmaz(acc[nb], f3, xb[nb].z, xb[nb].w);
          }
        }
      }
    } else {
      uint4 A0[UG], A1[UG], B[UG];
#pragma unroll
      for (int u = 0; u < UG; u++) {
        const uint4* p = wp + (size_t)u * 96;
        A0[u] = ldz_stream(p);
        A1[u] = ldz_stream(p + 32);
        B[u] = ldz_stream(p + 64);
      }
      for (int i = 0; i < KGW; i += UG) {
        uint4 xa[UG][NB], xb[UG][NB];
#pragma unroll
        for (int u = 0; u < UG; u++)
#pragma unroll
          for (int nb = 0; nb < NB; nb++) {
            xa[u][nb] = __ldg((const uint4*)(xr[nb] + (i + u) * 64));
            xb[u][nb] = __ldg((const uint4*)(xr[nb] + (i + u) * 64 + 32));
          }
        uint4 nA0[UG], nA1[UG], nB[UG];
        if (i + UG < KGW) {
#pragma unroll
          for (int u = 0; u < UG; u++) {
            const uint4* p = wp + (size_t)(i + UG + u) * 96;
            nA0[u] = ldz_stream(p);
            nA1[u] = ldz_stream(p + 32);
            nB[u] = ldz_stream(p + 64);
          }
        }
#pragma unroll
        for (int u = 0; u < UG; u++) {
          const uint4 f0 = decz(A0[u].x, A0[u].y, B[u].x, TL, TH);
          const uint4 f1 = decz(A0[u].z, A0[u].w, B[u].y, TL, TH);
          const uint4 f2 = decz(A1[u].x, A1[u].y, B[u].z, TL, TH);
          const uint4 f3 = decz(A1[u].z, A1[u].w, B[u].w, TL, TH);
#pragma unroll
          for (int nb = 0; nb < NB; nb++) {
            mmaz(acc[nb], f0, xa[u][nb].x, xa[u][nb].y);
            mmaz(acc[nb], f1, xa[u][nb].z, xa[u][nb].w);
            mmaz(acc[nb], f2, xb[u][nb].x, xb[u][nb].y);
            mmaz(acc[nb], f3, xb[u][nb].z, xb[u][nb].w);
          }
        }
#pragma unroll
        for (int u = 0; u < UG; u++) { A0[u] = nA0[u]; A1[u] = nA1[u]; B[u] = nB[u]; }
      }
    }

#pragma unroll
    for (int nb = 0; nb < NB; nb++) red[warp][nb * 32 + lane] = make_float4(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3]);
  }
  __syncthreads();
  float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
  const bool active = tid < NB * 32;
  const int nbo = tid >> 5;
  if (active) {
#pragma unroll
    for (int wi = 0; wi < NW; wi++) {
      float4 v = red[wi][tid];
      r.x += v.x; r.y += v.y; r.z += v.z; r.w += v.w;
    }
    r.x += ecorr[g][nbo * 8 + 2 * t];
    r.y += ecorr[g][nbo * 8 + 2 * t + 1];
    r.z += ecorr[g + 8][nbo * 8 + 2 * t];
    r.w += ecorr[g + 8][nbo * 8 + 2 * t + 1];
  }

  if (S > 1) {
    if (active) ws[(size_t)(rb * S + sidx) * (NB * 32) + tid] = r;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(&sem[rb], 1) == S - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (active) {
      r = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int s = 0; s < S; s++) {
        float4 v = __ldcg(ws + (size_t)(rb * S + s) * (NB * 32) + tid);
        r.x += v.x; r.y += v.y; r.z += v.z; r.w += v.w;
      }
    }
    if (tid == 0) sem[rb] = 0;
  }
  if (active) {
    float rr[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int q = 0; q < 4; q++) {
      int tok = nbo * 8 + 2 * t + (q & 1);
      int row = rb * 16 + g + ((q >> 1) << 3);
      if (tok < M) out[(size_t)tok * N + row] = __float2bfloat16_rn(rr[q]);
    }
  }
}

template <int NW, int UG, int NB, int PIPE>
static void launchz(torch::Tensor x, torch::Tensor w, torch::Tensor esc, int capr, torch::Tensor out,
                    torch::Tensor ws, torch::Tensor sem, int N, int K, int S, uint32_t TL,
                    uint32_t TH, int dbg) {
  dim3 grid(N / 16, S);
  gemvz_kernel<NW, UG, NB, PIPE><<<grid, (NW + 1) * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const bf16*)x.data_ptr(), (const uint4*)w.data_ptr(), (const int2*)esc.data_ptr(), capr,
      (bf16*)out.data_ptr(), (float4*)ws.data_ptr(), (int*)sem.data_ptr(), (int)x.size(0), N, K, S,
      TL, TH, dbg);
}

#define Z3(NW_, U_, NB_, P_) if (NW == NW_ && UG == U_ && NB == NB_ && P == P_) { launchz<NW_, U_, NB_, P_>(x, w, esc, (int)capr, out, ws, sem, (int)N, (int)K, (int)S, (uint32_t)TL, (uint32_t)TH, (int)dbg); return; }
void gemvz(torch::Tensor x, torch::Tensor w, torch::Tensor esc, int64_t capr, torch::Tensor out,
           torch::Tensor ws, torch::Tensor sem, int64_t N, int64_t K, int64_t NW, int64_t S,
           int64_t UG, int64_t NB, int64_t P, int64_t TL, int64_t TH, int64_t dbg) {
  Z3(4, 1, 2, 1)
  Z3(4, 1, 4, 3)
  Z3(4, 2, 1, 3)
  Z3(4, 2, 2, 3)
  Z3(8, 1, 4, 3)
  Z3(8, 2, 2, 0)
  Z3(8, 2, 2, 3)
  Z3(16, 1, 1, 2)
  TORCH_CHECK(false, "unsupported gemvz config");
}
'''


if _HAS_TRITON:

    @triton.jit
    def _epilogue(acc, out_ptr, ws_ptr, sem_ptr, M, N, pid_n, pid_k, pid_m, grid_n, offs_n, offs_m,
                  BN: tl.constexpr, BM: tl.constexpr, SPLIT: tl.constexpr, OUT_F32: tl.constexpr,
                  ATOM: tl.constexpr = False):
        m_mask = offs_m[None, :] < M
        if ATOM:
            # split-K partials are atomically added into a zeroed fp32 [M, N] buffer; the last CTA
            # of the tile copies it out and re-zeroes it (no serial S-way read)
            tile = pid_m * grid_n + pid_n
            a_ptrs = ws_ptr + offs_m[None, :] * N + offs_n[:, None]
            tl.atomic_add(a_ptrs, acc, mask=m_mask, sem="relaxed")
            tl.debug_barrier()
            cnt = tl.atomic_add(sem_ptr + tile, 1, sem="acq_rel")
            if cnt == SPLIT - 1:
                res = tl.load(a_ptrs, mask=m_mask, other=0.0, cache_modifier=".cg")
                o_ptrs = out_ptr + offs_m[None, :] * N + offs_n[:, None]
                if OUT_F32:
                    tl.store(o_ptrs, res, mask=m_mask)
                else:
                    tl.store(o_ptrs, res.to(tl.bfloat16), mask=m_mask)
                tl.store(a_ptrs, tl.zeros((BN, BM), dtype=tl.float32), mask=m_mask)
                tl.atomic_xchg(sem_ptr + tile, 0)
        else:
            if SPLIT == 1:
                res = acc
            else:
                tile = pid_m * grid_n + pid_n
                base = ws_ptr + (tile * SPLIT + pid_k) * (BN * BM)
                tl.store(base + tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :], acc)
                tl.debug_barrier()
                cnt = tl.atomic_add(sem_ptr + tile, 1, sem="acq_rel")
                res = acc
            if SPLIT == 1:
                do_out = True
            else:
                do_out = cnt == SPLIT - 1
            if do_out:
                if SPLIT > 1:
                    res = tl.zeros((BN, BM), dtype=tl.float32)
                    for s in tl.static_range(SPLIT):
                        b2 = ws_ptr + (tile * SPLIT + s) * (BN * BM)
                        res += tl.load(b2 + tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :],
                                       cache_modifier=".cg")
                    tl.atomic_xchg(sem_ptr + tile, 0)
                o_ptrs = out_ptr + offs_m[None, :] * N + offs_n[:, None]
                if OUT_F32:
                    tl.store(o_ptrs, res, mask=m_mask)
                else:
                    tl.store(o_ptrs, res.to(tl.bfloat16), mask=m_mask)

    @triton.jit
    def _proj_kernel(
        x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, sem_ptr,
        M, N, K,
        BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
        DUAL: tl.constexpr, OUT_F32: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)
        grid_n = tl.num_programs(0)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_k = tl.arange(0, BK)
        k_per = K // SPLIT
        k0 = pid_k * k_per
        w_ptrs = w_ptr + offs_n[:, None] * K + (k0 + offs_k)[None, :]
        x_ptrs = x_ptr + offs_m[None, :] * K + (k0 + offs_k)[:, None]
        m_mask = offs_m[None, :] < M
        acc = tl.zeros((BN, BM), dtype=tl.float32)
        if DUAL:
            w2_ptrs = w2_ptr + offs_n[:, None] * K + (k0 + offs_k)[None, :]
        for _ in range(0, k_per, BK):
            xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
            w = tl.load(w_ptrs)
            acc = tl.dot(w, xt, acc)
            if DUAL:
                w2 = tl.load(w2_ptrs)
                acc = tl.dot(w2, xt, acc)
                w2_ptrs += BK
            w_ptrs += BK
            x_ptrs += BK
        _epilogue(acc, out_ptr, ws_ptr, sem_ptr, M, N, pid_n, pid_k, pid_m, grid_n, offs_n, offs_m,
                  BN, BM, SPLIT, OUT_F32)

    @triton.jit
    def _proj_tma_kernel(
        x_desc, w_desc, w2_desc, out_ptr, ws_ptr, sem_ptr,
        M, N, K,
        BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
        DUAL: tl.constexpr, OUT_F32: tl.constexpr, NS: tl.constexpr, ATOM: tl.constexpr = False,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)
        grid_n = tl.num_programs(0)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_m = pid_m * BM + tl.arange(0, BM)
        k_per = K // SPLIT
        k0 = pid_k * k_per
        acc = tl.zeros((BN, BM), dtype=tl.float32)
        for k in tl.range(k0, k0 + k_per, BK, num_stages=NS):
            xt = tl.trans(x_desc.load([pid_m * BM, k]))
            w = w_desc.load([pid_n * BN, k])
            acc = tl.dot(w, xt, acc)
            if DUAL:
                w2 = w2_desc.load([pid_n * BN, k])
                acc = tl.dot(w2, xt, acc)
        _epilogue(acc, out_ptr, ws_ptr, sem_ptr, M, N, pid_n, pid_k, pid_m, grid_n, offs_n, offs_m,
                  BN, BM, SPLIT, OUT_F32, ATOM)


# (layer, m) -> (NW, S, U, P): warps per CTA, K-splits across CTAs, loads in flight per warp,
# software-pipeline mode
CTABLE: dict = {('o', 1): (4, 1, 4, 2),
                ('o', 8): (4, 1, 2, 3),
                ('o', 16): (8, 1, 2, 0),
                ('o', 32): None,
                ('pooler', 1): (8, 1, 2, 3),
                ('pooler', 8): (8, 1, 2, 3),
                ('pooler', 16): (16, 1, 8, 0),
                ('pooler', 32): (16, 1, 8, 0),
                ('qkv_gate', 1): (8, 1, 4, 2),
                ('qkv_gate', 8): (16, 1, 2, 2),
                ('qkv_gate', 16): (16, 1, 8, 0),
                ('qkv_gate', 32): None,
                ('router', 1): (16, 4, 4, 3),
                ('router', 8): (4, 16, 2, 2),
                ('router', 16): (8, 16, 2, 3),
                ('router', 32): (16, 8, 2, 3),
                ('unpooler', 1): (16, 1, 2, 3),
                ('unpooler', 8): (16, 1, 8, 3),
                ('unpooler', 16): None,
                ('unpooler', 32): None}

# (layer, m) -> (NW, S, UG, P) for the compressed-weight GEMV (UG = 64-wide K groups in flight per
# warp)
ZTABLE: dict = {('o', 1): (4, 1, 2, 3),
                ('o', 8): (4, 1, 2, 3),
                ('o', 16): (8, 1, 2, 0),
                ('pooler', 1): (16, 1, 1, 2),
                ('pooler', 8): (16, 1, 1, 2),
                ('pooler', 16): (8, 1, 2, 3),
                ('pooler', 32): (8, 1, 1, 3),
                ('qkv_gate', 1): (16, 1, 1, 2),
                ('qkv_gate', 8): (16, 1, 1, 2),
                ('qkv_gate', 16): (4, 4, 1, 1),
                ('unpooler', 16): (4, 1, 2, 3),
                ('unpooler', 32): (4, 1, 1, 3)}

# (layer, m) -> (BN, BM, BK, SPLIT, num_warps, num_stages, tma, atom)
TABLE: dict = {('pooler', 128): (64, 128, 128, 2, 4, 4, 1, 0),
               ('router', 128): (64, 128, 128, 16, 4, 3, 1, 1),
               ('router', 256): (64, 64, 128, 8, 4, 3, 1, 1)}

WS_FLOATS = 8 * 1024 * 1024
_MOD = None
_LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")


def _cuda():
    global _MOD
    if _MOD is None:
        _MOD = load_inline(
            "okc_gemv_proj",
            cpp_sources="#include <torch/extension.h>\nvoid gemv(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws, torch::Tensor sem, int64_t N, int64_t K, int64_t NW, int64_t S, int64_t U, int64_t NB, bool dual, int64_t P);\n"
            "void gemvz(torch::Tensor x, torch::Tensor w, torch::Tensor esc, int64_t capr, torch::Tensor out, torch::Tensor ws, torch::Tensor sem, int64_t N, int64_t K, int64_t NW, int64_t S, int64_t UG, int64_t NB, int64_t P, int64_t TL, int64_t TH, int64_t dbg);",
            cuda_sources=CUDA_SRC, functions=["gemv", "gemvz"],
            extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
    return _MOD


def _pack(w: torch.Tensor) -> torch.Tensor:
    """[N, K] bf16 -> [RB, KB, step, lane(g,t), (j,h,e)]: each lane's 16B is one m16n8k16 A
    fragment."""
    n, k = w.shape
    return w.reshape(n // 16, 2, 8, k // 32, 4, 2, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()


def nb_of(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4


def pack_z(w: torch.Tensor, nwin: int = 8):
    """bf16 [N, K] -> dict(w=packed uint8 [RB, K/64, 3, 32, 16], esc=int32 [N, capr, 2] (k, fp32
    delta bits), capr, TL, TH, base, nesc). Lossless: decoded + delta == w exactly."""
    assert w.dtype == torch.bfloat16 and nwin == 8
    n, k = w.shape
    assert n % 16 == 0 and k % 64 == 0
    rb, kb = n // 16, k // 32
    dev = w.device

    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (bits >> 8) & 0x7F
    h = torch.bincount(e7.flatten(), minlength=128)
    c = torch.cat([torch.zeros(1, dtype=h.dtype, device=dev), torch.cumsum(h, 0)])
    cover = c[nwin:] - c[:-nwin]
    base = int(torch.argmax(cover))
    code = (e7 - base).clamp(0, nwin - 1)
    sign = bits >> 15
    low = bits & 0xFF

    dbits = (sign << 15) | ((base + code) << 8) | low
    dbits = torch.where(dbits >= 32768, dbits - 65536, dbits).to(torch.int16)
    dec = dbits.view(torch.bfloat16)
    del dbits, e7, bits

    # exception lists: per row, (k, fp32 value) entries summing to w - decoded. The fp32 difference
    # is exact unless |w| is ~2^-16 below the window; then a second entry carries the fp32 residual.
    d64 = w.double() - dec.double()
    d32 = d64.float()
    res = (d64 - d32.double()).float()
    i1, i2 = (d32 != 0).nonzero(), (res != 0).nonzero()
    rows = torch.cat([i1[:, 0], i2[:, 0]])
    ks = torch.cat([i1[:, 1], i2[:, 1]])
    vals = torch.cat([d32[i1[:, 0], i1[:, 1]], res[i2[:, 0], i2[:, 1]]])
    del d64, d32, res

    order = torch.argsort(rows * k + ks, stable=True)
    rows, ks, vals = rows[order], ks[order], vals[order]
    cnt = torch.bincount(rows, minlength=n)
    capr = max(1, int(cnt.max()) if len(rows) else 1)
    start = torch.cumsum(cnt, 0) - cnt
    pos = torch.arange(len(rows), device=dev) - start[rows]
    esc = torch.zeros(n, capr, 2, dtype=torch.int32, device=dev)
    esc[rows, pos, 0] = ks.to(torch.int32)
    esc[rows, pos, 1] = vals.contiguous().view(torch.int32)

    def perm(a):  # [N, K] -> [RB, G, f(4), lane(32), i(8)] in mma A-fragment order
        p = a.reshape(rb, 2, 8, kb, 4, 2, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7)  # RB, KB, j, g, t, h, rh, e
        return p.reshape(rb, kb // 2, 4, 32, 8)

    lowp = perm(low.to(torch.uint8))
    A = lowp.permute(0, 1, 3, 2, 4).reshape(rb, kb // 2, 32, 2, 16).permute(0, 1, 3, 2, 4)  # RB, G, sec, lane, 16

    codp = perm(code.to(torch.int64))
    sgnp = perm(sign.to(torch.int64))
    csh = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], device=dev, dtype=torch.int64)
    ssh = torch.tensor([7, 15, 23, 31, 3, 11, 19, 27], device=dev, dtype=torch.int64)
    q = (codp << csh).sum(-1) + (sgnp << ssh).sum(-1)  # [RB, G, 4, 32]
    q = torch.where(q >= 2 ** 31, q - 2 ** 32, q).to(torch.int32)
    B = q.permute(0, 1, 3, 2).contiguous().view(torch.uint8).reshape(rb, kb // 2, 1, 32, 16)

    packed = torch.cat([A, B], 2).contiguous()
    lut = [base + j for j in range(8)]
    TL = sum(lut[j] << (8 * j) for j in range(4))
    TH = sum(lut[4 + j] << (8 * j) for j in range(4))
    return {"w": packed, "esc": esc.contiguous(), "capr": capr, "TL": TL, "TH": TH, "base": base,
            "nesc": int(len(rows))}


def prepare(weights: Weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = lo.contiguous()
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        state["p_" + name] = _pack(state[name])
    state["p_unpooler_s"] = _pack(state["unpooler"][:1024].contiguous())
    state["p_router_hi"] = _pack(state["router_hi"])
    state["p_router_lo"] = _pack(state["router_lo"])

    for (layer, m) in ZTABLE:
        key = "z_" + layer + ("_s" if layer == "unpooler" and m <= 8 else "")
        if key not in state:
            state[key] = pack_z(state[layer][:1024].contiguous() if key == "z_unpooler_s"
                                else state[layer])

    dev = r.device
    state["ws"] = torch.empty(WS_FLOATS, dtype=torch.float32, device=dev)
    state["sem"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    state["racc"] = torch.zeros(256 * 8192, dtype=torch.float32, device=dev)  # zeroed split-K acc
    state["desc"] = {}

    try:
        _cuda()
        state["_cuda_ok"] = True
    except Exception:
        state["_cuda_ok"] = False

    # compile everything the tables (and defaults) can hit, outside the timed calls
    ms = {m for (_, m) in CTABLE} | {m for (_, m) in TABLE} | {1, 8, 16, 32, 128, 256}
    for layer in _LAYERS:
        k = state[layer].shape[1]
        for m in sorted(ms):
            n = 1024 if layer == "unpooler" and m <= 8 else state[layer].shape[0]
            kernel_fn({"x": torch.zeros(m, k, dtype=torch.bfloat16, device=dev),
                       "config": {"m": m, "n": n, "k": k, "layer": layer}}, state)
    torch.cuda.synchronize()
    return state


def _desc(state, name, t, block):
    key = (name, tuple(block))
    d = state["desc"].get(key)
    if d is None:
        d = state["desc"][key] = TensorDescriptor.from_tensor(t, block_shape=list(block))
    return d


def _launch(x, name, w, w2, out, state, N, K, cfg):
    bn, bm, bk, split, nw, ns, tma = cfg[:7]
    atom = len(cfg) > 7 and cfg[7] and split > 1
    M = x.shape[0]
    grid = (N // bn, split, triton.cdiv(M, bm))
    if tma:
        xd = TensorDescriptor.from_tensor(x, block_shape=[bm, bk])
        wd = _desc(state, name, w, [bn, bk])
        w2d = _desc(state, name + "2", w2, [bn, bk]) if w2 is not None else wd
        _proj_tma_kernel[grid](
            xd, wd, w2d, out, state["racc"] if atom else state["ws"], state["sem"], M, N, K,
            BN=bn, BM=bm, BK=bk, SPLIT=split, DUAL=w2 is not None,
            OUT_F32=out.dtype == torch.float32, NS=ns, ATOM=bool(atom),
            num_warps=nw, num_stages=ns,
        )
        return
    _proj_kernel[grid](
        x, w, w2, out, state["ws"], state["sem"], M, N, K,
        BN=bn, BM=bm, BK=bk, SPLIT=split, DUAL=w2 is not None,
        OUT_F32=out.dtype == torch.float32,
        num_warps=nw, num_stages=ns,
    )


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
    m = x.shape[0]
    router = layer == "router"
    if _HAS_TRITON and (layer, m) in TABLE:
        out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16,
                          device=x.device)
        if router:
            _launch(x, "router_hi", state["router_hi"], state["router_lo"], out, state, n, k,
                    TABLE[(layer, m)])
        else:
            _launch(x, layer, state[layer], None, out, state, n, k, TABLE[(layer, m)])
        return out

    zc = ZTABLE.get((layer, m)) if state.get("_cuda_ok", True) else None
    if zc is not None:
        z = state["z_" + layer + ("_s" if layer == "unpooler" and m <= 8 else "")]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _cuda().gemvz(x, z["w"], z["esc"], z["capr"], out, state["ws"], state["sem"], n, k,
                      zc[0], zc[1], zc[2], nb_of(m), zc[3], z["TL"], z["TH"], 0)
        return out

    if (m <= 32 and state.get("_cuda_ok", True)
            and CTABLE.get((layer, m), 0) is not None):
        nb = 1 if m <= 8 else 2 if m <= 16 else 4
        nw, s, u, p = CTABLE.get((layer, m)) or ((8, 8, 2, 0) if router else (4, 1, 2, 0))
        out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16,
                          device=x.device)
        if router:
            w, w2 = state["p_router_hi"], state["p_router_lo"]
        else:
            w, w2 = (state["p_unpooler_s" if layer == "unpooler" and n < 8192 else "p_" + layer],
                     state["ws"])
        _cuda().gemv(x, w, w2, out, state["ws"], state["sem"], n, k, nw, s, u, nb, router, p)
        return out

    if router:
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        return acc + torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return x @ state[layer][:n].t()
