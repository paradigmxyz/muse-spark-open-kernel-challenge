"""Register-direct small-m BF16 GEMV (m <= 16) for the plans in PLAN, reading the stock row-major weight."""

from __future__ import annotations

import hashlib

import torch

NOTICE = """Small-m GEMV kernel adapted from NathenFernandes/muse-bf16-proj commit 86aff75e (v18), MIT license;
changed to read the stock row-major weight layout.

MIT License

Copyright (c) 2026 Nathen Fernandes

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
"""

PLAN = {
    (2304, 8192, 1): 0,
    (2304, 8192, 2): 1,
    (512, 8192, 1): 2,
    (512, 8192, 2): 3,
    (1024, 4096, 1): 4,
    (1024, 4096, 2): 5,
}

CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int sm_launch(int inst, int64_t wp, int64_t x, int64_t out, int m, int64_t stream);
"""

CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

#define SMD __device__ __forceinline__

SMD int4 sm_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint4 sm_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD void sm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __noinline__ void sm_never(void* p) { asm volatile("trap;"); }

SMD void sm_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) sm_never(p);
}

SMD uint32_t sm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMD uint32_t sm_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SMD uint32_t sm_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SMD void sm_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SMD void sm_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SMD void sm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMD void sm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void sm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SMD void sm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SMD bool sm_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

SMD uint64_t sm_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

SMD void sm_wait_bar(uint32_t bar) {
  if (sm_mbar_try(bar)) return;
  const uint64_t t0 = sm_gtime();
  while (!sm_mbar_try(bar))
    if (sm_gtime() - t0 > 20000000ull) __trap();
}

SMD void sm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

template <class Emit>
SMD void sm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) sm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

template <int MT, int RT, int ST, int RED, int N, int K, int WR, int WK, int KU, int S>
__global__ void __launch_bounds__(256) sm_gemv(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                               __nv_bfloat16* __restrict__ out, int m) {
  constexpr int NW = WR * WK, nt = NW * 32;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int rt0 = (blockIdx.x * WR + wr) * RT;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  const int TV = min(4 * MT, (m + 1) >> 1);
  const uint32_t bar = sm_smem_u32(&s_bar);
  uint32_t rank = 0;
  if constexpr (RED == 2) {
    rank = sm_rank();
    if (rank == 0 && tid == 0) {
      sm_mbar_init(bar, 1);
      sm_mbar_expect(bar, (uint32_t)((S - 1) * NW) * RT * TV * 128u);
      sm_fence_init();
    }
    sm_cl_arrive();
  }
  const int4* wq = wp + ((size_t)(rt0 * 16 + (lane >> 2)) * K + (size_t)c0 * 64) / 8 + (lane & 3);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 8;
  int4 w[ST][RT][4];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int j = 0; j < RT; ++j) {
      const int4* p = wq + (size_t)j * 2 * K + (size_t)s * 8;
      w[slot][j][0] = sm_ldw(p);
      w[slot][j][1] = sm_ldw(p + 4);
      w[slot][j][2] = sm_ldw(p + K);
      w[slot][j][3] = sm_ldw(p + K + 4);
    }
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
      xv[slot][n][0] = sm_ldx(xp);
      xv[slot][n][1] = sm_ldx(xp + 32);
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  sm_order_point(m, out);

  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][n][c] = 0.f;

#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      uint32_t A[RT][16];
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        const int4* v = w[s][j];
        A[j][0] = (uint32_t)v[0].x; A[j][1] = (uint32_t)v[2].x; A[j][2] = (uint32_t)v[0].y; A[j][3] = (uint32_t)v[2].y;
        A[j][4] = (uint32_t)v[0].z; A[j][5] = (uint32_t)v[2].z; A[j][6] = (uint32_t)v[0].w; A[j][7] = (uint32_t)v[2].w;
        A[j][8] = (uint32_t)v[1].x; A[j][9] = (uint32_t)v[3].x; A[j][10] = (uint32_t)v[1].y; A[j][11] = (uint32_t)v[3].y;
        A[j][12] = (uint32_t)v[1].z; A[j][13] = (uint32_t)v[3].z; A[j][14] = (uint32_t)v[1].w; A[j][15] = (uint32_t)v[3].w;
      }
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
        b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
      }
      if (si + ST < KU) load(s, si + ST);
      sm_order_point(m, out);
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int q = 0; q < 4; ++q) sm_mma(acc[j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    }
  }

  const int RB = WR * RT * 16;
  const int row0 = blockIdx.x * RB;
  if constexpr (RED == 0 && WK == 1) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
          const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
          if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(acc[j][n][c]);
        }
    return;
  } else if constexpr (RED == 0) {
    auto emit_full = [&](int idx, float4 v) {
      const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
        const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
      }
    };
    float4* part = reinterpret_cast<float4*>(smem);
    const int NI = WR * RT * MT * 32;
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
        part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
            make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
    __syncthreads();
    sm_reduce(part, NI, WK, NI, tid, nt, emit_full);
  } else {
    auto emit_compact = [&](int idx, float4 v) {
      const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = 2 * t + (c & 1);
        const int row = row0 + tile * 16 + g + 8 * (c >> 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
      }
    };
    const int NIc = WR * RT * TV * 8;
    const int t = lane & 3, g = lane >> 2;
    float4* recv = reinterpret_cast<float4*>(smem);
    sm_cl_wait();
    if (t < TV) {
      const uint32_t rbar = sm_mapa(bar, 0);
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const int tn = n * 4 + t;
          if (tn < TV) {
            const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
            float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
            const float4 v = make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
            if (rank == 0) *dst = v;
            else sm_st_async4(sm_mapa(sm_smem_u32(dst), 0), v, rbar);
          }
        }
    }
    if (rank != 0) return;
    __syncthreads();
    sm_wait_bar(bar);
    sm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
  }
}

template <int MT, int RT, int ST, int RED, int N, int K, int WR, int WK, int KU, int S>
static int sm_launch_t(int64_t wp, int64_t x, int64_t out, int m, int64_t stream) {
  static_assert(N % (WR * RT * 16) == 0 && S * WK * KU * 64 == K && KU % ST == 0, "plan");
  static_assert(RED == 0 ? S == 1 : (S >= 2 && S <= 16), "plan");
  auto kern = sm_gemv<MT, RT, ST, RED, N, K, WR, WK, KU, S>;
  constexpr int NW = WR * WK;
  if (m < 1 || m > MT * 8) return -5;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  const size_t sm = RED == 0 ? (WK > 1 ? (size_t)NW * RT * MT * 512 : 0) : (size_t)S * NW * RT * TV * 128;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    int dev = 0, smem_cap = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&smem_cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    max_dyn = smem_cap - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (RED != 0) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / (WR * RT * 16), S, 1);
  lc.blockDim = dim3(NW * 32, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (RED != 0) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<__nv_bfloat16*>(out), m);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int sm_launch(int inst, int64_t wp, int64_t x, int64_t out, int m, int64_t stream) {
  switch (inst) {
    case 0: return sm_launch_t<1, 1, 1, 2, 2304, 8192, 1, 4, 8, 4>(wp, x, out, m, stream);
    case 1: return sm_launch_t<2, 1, 1, 2, 2304, 8192, 1, 4, 8, 4>(wp, x, out, m, stream);
    case 2: return sm_launch_t<1, 1, 2, 2, 512, 8192, 1, 4, 4, 8>(wp, x, out, m, stream);
    case 3: return sm_launch_t<2, 1, 2, 2, 512, 8192, 1, 4, 4, 8>(wp, x, out, m, stream);
    case 4: return sm_launch_t<1, 1, 2, 2, 1024, 4096, 1, 4, 4, 4>(wp, x, out, m, stream);
    case 5: return sm_launch_t<2, 1, 2, 2, 1024, 4096, 1, 4, 4, 4>(wp, x, out, m, stream);
    default: return -99;
  }
}
"""


def build():
    from torch.utils.cpp_extension import load_inline

    name = (
        "muse_spark_dense_sm90_"
        + hashlib.sha256((CPP + CUDA).encode()).hexdigest()[:12]
    )
    return load_inline(
        name,
        CPP,
        cuda_sources=CUDA,
        functions=["sm_launch"],
        extra_cuda_cflags=["-O3"],
        no_implicit_headers=True,
        with_pytorch_error_handling=False,
        verbose=False,
    )


def plan(n: int, k: int, m: int):
    if not 1 <= m <= 16:
        return None
    return PLAN.get((n, k, 1 if m <= 8 else 2))


def run(ext, inst: int, x: torch.Tensor, w: torch.Tensor, m: int):
    if x.data_ptr() % 16 or w.data_ptr() % 16:
        return None
    out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=x.device)
    if ext.sm_launch(
        inst,
        w.data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        m,
        torch.cuda.current_stream().cuda_stream,
    ):
        return None
    return out
