# okc: problem=muse_bf16_proj
"""This file computes Muse Spark Open dense projections with GEMV, mma.sync, wgmma and CUTLASS kernels, or cuBLAS where faster."""

import os
from typing import TypedDict

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # Holds bfloat16 [2304, 8192].
    o: torch.Tensor         # Holds bfloat16 [8192, 1024].
    pooler: torch.Tensor    # Holds bfloat16 [4096, 8192].
    unpooler: torch.Tensor  # Holds bfloat16 [8192, 4096].
    router: torch.Tensor    # Holds float32 [256, 8192].


class Config(TypedDict):
    m: int
    n: int      # This sets the output width, which the unpooler cuts to 1024 up to 8 tokens (this GPU's slice).
    k: int
    layer: str  # This names the weight: "qkv_gate", "o", "pooler", "unpooler" or "router".


class Inputs(TypedDict):
    x: torch.Tensor  # Holds bfloat16 [m, k].
    config: Config


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef PROJ_PDL
#define PROJ_PDL 1
#endif

#define DEV __device__ __forceinline__

DEV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory"); }
DEV void mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n" :: "r"(bar), "r"(par) : "memory");
}
DEV void st_async4(uint32_t dst, uint32_t bar, float4 v) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_x(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
// Build the descriptor of a K-major operand with 128-byte swizzled rows in 1024-byte groups.
DEV uint64_t sdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV void mma(float* c, uint4 a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// These PDL helpers let the next kernel start early and make this kernel wait for the previous kernel.
template <bool ON = PROJ_PDL> DEV void pdl_wait() { if constexpr (ON) asm volatile("griddepcontrol.wait;" ::: "memory"); }
template <bool ON = PROJ_PDL> DEV void pdl_launch() { if constexpr (ON) asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
static cudaLaunchAttribute pdl_attr(bool enabled = PROJ_PDL) {
  cudaLaunchAttribute a = {};
  a.id = enabled ? cudaLaunchAttributeProgrammaticStreamSerialization : cudaLaunchAttributeIgnore;
  a.val.programmaticStreamSerializationAllowed = enabled;
  return a;
}
DEV void bar_cons(int n) { asm volatile("bar.sync 1, %0;" :: "r"(n) : "memory"); }

// Return the slot of output (row, tok) in one warp's accumulator fragments, which are lane-fastest.
template <int NT> DEV int frag_index(int row, int tok) {
  const int c = ((row >> 3) & 1) * 2 + (tok & 1);
  const int lane = (row & 7) * 4 + ((tok & 7) >> 1);
  return (((row >> 4) * NT + (tok >> 3)) * 4 + c) * 32 + lane;
}

WGMMA_DEFS

DEV uint32_t ocm_pick(uint4 v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
// Lanes hold the first 32 records of a warp table, and later records come from memory.
DEV int2 rec_at(int2 mine, const int2* __restrict__ tab, int e, int ecap) {
  int2 r = make_int2(__shfl_sync(0xFFFFFFFFu, mine.x, e & 31), __shfl_sync(0xFFFFFFFFu, mine.y, e & 31));
  if (e >= 32) r = e < ecap ? __ldg(tab + e) : make_int2(-1, 0);
  return r;
}

template <bool F32OUT> DEV void store4(void* out, size_t idx, float4 v) {
  if constexpr (F32OUT) {
    *(float4*)((float*)out + idx) = v;
  } else {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *(uint32_t*)&lo;
    u.y = *(uint32_t*)&hi;
    *(uint2*)((__nv_bfloat16*)out + idx) = u;
  }
}

// Each CTA computes 64*WGR weight rows over one K slice, plus RR router rows on four extra warps.
template <int WGR, int N, int KB, int XREP, int C, bool F32OUT, int RR>
__global__ void __launch_bounds__(128 * WGR + (RR > 0 ? 128 : 0) + 32, 1)
wg_kernel(const __grid_constant__ CUtensorMap xmap, const __nv_bfloat16* __restrict__ wp, void* __restrict__ out,
          int m, int Nout, int K, int ld_rg, int stages, int xstages, const __nv_bfloat16* __restrict__ rwp,
          float* __restrict__ rout) {
  constexpr int NCT = WGR * 128;
  constexpr int RG = 64 * WGR;
  constexpr int KCX = 64 * KB, KCW = KCX * XREP;
  constexpr int SB = RG * KCW * 2;
  constexpr int XBOX = N * 128;
  constexpr int XB = KB * XBOX;
  constexpr int NACC = N / 2;
  constexpr int RB = RR * 2 * (KCX + 8) * 2, RW = RR > 0 ? 4 : 0;
  // Each cluster rank sums RS output rows from one partial buffer per source rank.
  constexpr int RS = RG / C, RSP = RS + 4;
  constexpr bool ASYNC_RED = C > 1 && RR == 0 && !F32OUT && N == 32;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)smem;
  uint64_t* empty = full + 16;
  uint64_t* xfull = empty + 16;
  uint64_t* xempty = xfull + 16;
  uint64_t* rbar = xempty + 16;
  uint8_t* ring = smem + 1024;
  uint8_t* xring = ring + stages * SB;
  uint8_t* rring = xring + xstages * XB;
  float* rred = (float*)(rring + stages * RB);
  float* recv = ASYNC_RED ? (float*)rring : (float*)ring;

  const int rg = blockIdx.x / C, rank = blockIdx.x % C, tt = blockIdx.y;
  const int ns = K / KCX / C, ks0 = rank * ns;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok0 = tt * N;
  const int nval = min(N, m - tok0);

  if (threadIdx.x == 0) {
    for (int s = 0; s < stages; ++s) { mbar_init(sa(&full[s]), 1); mbar_init(sa(&empty[s]), WGR * 4 + RW); }
    for (int s = 0; s < xstages; ++s) { mbar_init(sa(&xfull[s]), 1); mbar_init(sa(&xempty[s]), WGR * 4 + RW); }
    if constexpr (ASYNC_RED) {
      mbar_init(sa(rbar), 1);
      mbar_expect(sa(rbar), C * ((nval + 1) & ~1) * RS * 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_launch();
  // Remote DSMEM accesses need every cluster CTA running, so all threads arrive here and wait before the first one.
  if constexpr (C > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  if (warp == WGR * 4 + RW) {
    if (lane == 0) {
      // Weights stream through L2 once, but every row group rereads the x tiles, so x stays resident.
      uint64_t pol, xpol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(xpol));
      const __nv_bfloat16* src = wp + ((size_t)ks0 * ld_rg + rg) * (RG * KCW);
      const size_t step = (size_t)ld_rg * (RG * KCW);
      const __nv_bfloat16* rsrc = rwp + ((size_t)ks0 * ld_rg + rg) * (RR * 2 * (KCX + 8));
      // The x ring is shallower, so the producer issues each x tile lag steps after its weights.
      const int lag = stages - xstages, pre = min(max(lag, 1), ns);
      int s = 0, par = 1, xs = 0, xpar = 1;
      auto issue_w = [&]() {
        mbar_wait(sa(&empty[s]), par);
        mbar_expect(sa(&full[s]), SB + RB);
        bulk_g2s(sa(ring + s * SB), src, SB, sa(&full[s]), pol);
        if constexpr (RR > 0) {
          bulk_g2s(sa(rring + s * RB), rsrc, RB, sa(&full[s]), pol);
          rsrc += (size_t)ld_rg * (RR * 2 * (KCX + 8));
        }
        src += step;
        if (++s == stages) { s = 0; par ^= 1; }
      };
      // The weight stages that precede the first x tile need no activations, so they go out before the wait.
      for (int j = 0; j < pre; ++j) issue_w();
      pdl_wait();
      for (int j = 0; j < ns + lag; ++j) {
        if (j >= pre && j < ns) issue_w();
        const int jx = j - lag;
        if (jx >= 0) {
          mbar_wait(sa(&xempty[xs]), xpar);
          mbar_expect(sa(&xfull[xs]), XB);
#pragma unroll
          for (int kx = 0; kx < KB; ++kx)
            tma_x(sa(xring + xs * XB + kx * XBOX), &xmap, (ks0 + jx) * KCX + kx * 64, tok0, sa(&xfull[xs]), xpol);
          if (++xs == xstages) { xs = 0; xpar ^= 1; }
        }
      }
    }
    return;
  }

  if constexpr (RR > 0) {
    if (warp >= WGR * 4) {
      // Each router warp runs mma.sync on every fourth k16 step of the RR hi rows and RR lo rows.
      constexpr int NT8 = N / 8, RS2 = (KCX + 8) * 2;
      const int rw = warp - WGR * 4;
      float racc[NT8][4];
#pragma unroll
      for (int i = 0; i < NT8; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) racc[i][k] = 0.f;
      pdl_wait();
      int s = 0, par = 0, xs = 0, xpar = 0;
      for (int j = 0; j < ns; ++j) {
        mbar_wait(sa(&full[s]), par);
        mbar_wait(sa(&xfull[xs]), xpar);
        const uint32_t xt = sa(xring + xs * XB), wt = sa(rring + s * RB);
        for (int kk = rw; kk < KCX / 16; kk += 4) {
          // Rows 8-15 of the A tile repeat rows 0-7, and the code ignores their outputs.
          uint4 a;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(wt + (lane & 7) * RS2 + kk * 32 + (lane >> 4) * 16));
          const int kx = kk >> 2, c = (kk & 3) * 2 + ((lane >> 3) & 1);
#pragma unroll
          for (int nt = 0; nt < NT8; nt += 2) {
            const int tok = nt * 8 + (lane >> 4) * 8 + (lane & 7);
            uint32_t b0, b1, b2, b3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(xt + kx * XBOX + tok * 128 + ((c ^ (tok & 7)) << 4)));
            mma(racc[nt], a, b0, b1);
            mma(racc[nt + 1], a, b2, b3);
          }
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(sa(&empty[s]));
          mbar_arrive(sa(&xempty[xs]));
        }
        if (++s == stages) { s = 0; par ^= 1; }
        if (++xs == xstages) { xs = 0; xpar ^= 1; }
      }
      // Rank 0 receives each warp's sums of hi rows 0-3 and lo rows 4-7.
      if constexpr (C > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      const int g = lane >> 2, t = lane & 3;
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float v = racc[nt][h] + __shfl_down_sync(0xFFFFFFFFu, racc[nt][h], 16);
          if (g < RR) {
            uint32_t a = sa(rred + ((rank * 4 + rw) * RR + g) * N + nt * 8 + 2 * t + h);
            if constexpr (C > 1) {
              asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(a) : "r"(0));
              asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory");
            } else {
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory");
            }
          }
        }
      }
      if constexpr (C > 1) {
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      } else {
        asm volatile("bar.sync 3, 128;" ::: "memory");
      }
      if (rank == 0) {
        for (int idx = threadIdx.x - WGR * 128; idx < RR * N; idx += 128) {
          const int row = idx / N, tok = idx % N;
          if (tok < nval) {
            float v = 0.f;
            for (int r = 0; r < C * 4; ++r) v += rred[(r * RR + row) * N + tok];
            rout[(size_t)(tok0 + tok) * (ld_rg * RR) + rg * RR + row] = v;
          }
        }
      }
      return;
    }
  }

  pdl_wait();
  const int wr = warp >> 2;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;

  int s = 0, par = 0, prev = -1, xs = 0, xpar = 0, xprev = -1;
  const uint32_t ring_a = sa(ring), xring_a = sa(xring);
  for (int j = 0; j < ns; ++j) {
    mbar_wait(sa(&full[s]), par);
    mbar_wait(sa(&xfull[xs]), xpar);
    const uint32_t st = ring_a + s * SB, xt = xring_a + xs * XB;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int kx = 0; kx < KB; ++kx) {
      const uint64_t db = sdesc(xt + kx * XBOX);
#pragma unroll
      for (int r = 0; r < XREP; ++r) {
        const uint64_t da = sdesc(st + ((r * KB + kx) * WGR + wr) * 8192);
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) wgmma_n<N>(acc, da + 2 * k16, db + 2 * k16);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (prev >= 0 && lane == 0) {
      mbar_arrive(sa(&empty[prev]));
      mbar_arrive(sa(&xempty[xprev]));
    }
    prev = s;
    xprev = xs;
    if (++s == stages) { s = 0; par ^= 1; }
    if (++xs == xstages) { xs = 0; xpar ^= 1; }
  }
  if constexpr (ASYNC_RED) {
    // Result operands keep register reads after matrix completion.
    asm volatile("wgmma.wait_group.sync.aligned 0;"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
                   "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
                   "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
                   "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15])
                 :: "memory");
  } else {
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  }
  // Ring reuse requires a fence between asynchronous reads and generic stores.
  if constexpr (!ASYNC_RED) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if constexpr (!ASYNC_RED)
      asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    bar_cons(NCT);
  }

  // Each warp sends its fragments to the cluster rank that owns those output rows.
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int row = wr * 64 + (warp & 3) * 16 + h * 8 + g;
    const int owner = row / RS, lrow = row % RS;
    uint32_t base = sa(recv + rank * (N * RSP) + lrow), bar = sa(rbar);
    if constexpr (C > 1) asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(base) : "r"(owner));
    if constexpr (ASYNC_RED) asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(bar) : "r"(owner));
#pragma unroll
    for (int jn = 0; jn < N / 8; ++jn) {
      const int tok = jn * 8 + 2 * t;
      const uint32_t a0 = base + (tok * RSP) * 4, a1 = a0 + RSP * 4;
      if constexpr (ASYNC_RED) {
        const float x0 = acc[jn * 4 + h * 2], x1 = acc[jn * 4 + h * 2 + 1];
        const float4 v0 = make_float4(x0, __shfl_down_sync(0xFFFFFFFFu, x0, 4),
                                     __shfl_down_sync(0xFFFFFFFFu, x0, 8), __shfl_down_sync(0xFFFFFFFFu, x0, 12));
        const float4 v1 = make_float4(x1, __shfl_down_sync(0xFFFFFFFFu, x1, 4),
                                     __shfl_down_sync(0xFFFFFFFFu, x1, 8), __shfl_down_sync(0xFFFFFFFFu, x1, 12));
        if ((g & 3) == 0 && tok < nval) {
          st_async4(a0, bar, v0);
          st_async4(a1, bar, v1);
        }
      } else if (tok < nval) {
        if constexpr (C > 1) {
          asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a0), "f"(acc[jn * 4 + h * 2]) : "memory");
          asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a1), "f"(acc[jn * 4 + h * 2 + 1]) : "memory");
        } else {
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(a0), "f"(acc[jn * 4 + h * 2]) : "memory");
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(a1), "f"(acc[jn * 4 + h * 2 + 1]) : "memory");
        }
      }
    }
  }
  if constexpr (ASYNC_RED) {
    mbar_wait(sa(rbar), 0);
  } else if constexpr (C > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    bar_cons(NCT);
  }
  for (int idx = threadIdx.x; idx < nval * (RS / 4); idx += NCT) {
    const int tok = idx / (RS / 4), row = (idx % (RS / 4)) * 4;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < C; ++r) {
      const float4 b = *(const float4*)(recv + r * (N * RSP) + tok * RSP + row);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    store4<F32OUT>(out, (size_t)(tok0 + tok) * Nout + rg * RG + rank * RS + row, a);
  }
}

// Each CTA computes 16*RT weight rows over one cluster-rank K slice with eight compute warps.
template <int RT, int NT, int KBX, int XREP, int C, bool F32OUT>
__global__ void __launch_bounds__(320, 1)
proj_kernel(const __nv_bfloat16* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
            int m, int N, int K, int ld_rg, int stages) {
  constexpr int RG = 16 * RT, T = 8 * NT;
  constexpr int KCX = 256 * KBX, KCW = KCX * XREP;
  constexpr int SB = RG * KCW * 2;
  // Padding puts the two rows of one LDS.128 phase in different bank halves.
  constexpr int XS = KCX * 2 + 64;
  constexpr int XB = T * XS;
  constexpr int CLBYTES = C > 1 ? C * RG * T * 4 : 0;

  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* wfull = (uint64_t*)smem;
  uint64_t* xfull = wfull + 16;
  uint64_t* empty = xfull + 16;
  float* cl = (float*)(smem + 384);
  uint8_t* ring = smem + 384 + CLBYTES;
  uint8_t* xring = ring + stages * SB;

  const int rg = blockIdx.x / C, rank = blockIdx.x % C, tt = blockIdx.y;
  const int ns = K / KCX / C, ks0 = rank * ns;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok0 = tt * T;
  const int nval = min(T, m - tok0);

  if (threadIdx.x == 0) {
    for (int s = 0; s < stages; ++s) {
      mbar_init(sa(&wfull[s]), 1);
      mbar_init(sa(&xfull[s]), 32);
      mbar_init(sa(&empty[s]), 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_launch();
  // Remote DSMEM accesses need every cluster CTA running, so all threads arrive here and wait before the first one.
  if constexpr (C > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  // Warp 8 bulk-copies weight stages, and warp 9 copies x tiles with cp.async.
  if (warp == 8) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const __nv_bfloat16* src = wp + ((size_t)ks0 * ld_rg + rg) * (RG * KCW);
      const size_t step = (size_t)ld_rg * (RG * KCW);
      int s = 0, par = 1;
      for (int j = 0; j < ns; ++j) {
        mbar_wait(sa(&empty[s]), par);
        mbar_expect(sa(&wfull[s]), SB);
        bulk_g2s(sa(ring + s * SB), src, SB, sa(&wfull[s]), pol);
        src += step;
        if (++s == stages) { s = 0; par ^= 1; }
      }
    }
    return;
  }
  // Only the weight warp may run before the previous kernel ends.
  pdl_wait();
  if (warp == 9) {
    const __nv_bfloat16* src = x + (size_t)tok0 * K + (size_t)ks0 * KCX;
    int s = 0, par = 1;
    for (int j = 0; j < ns; ++j) {
      mbar_wait(sa(&empty[s]), par);
      const uint32_t dst = sa(xring + s * XB);
      for (int idx = lane; idx < nval * (KCX / 8); idx += 32) {
        const int row = idx / (KCX / 8), ch = idx % (KCX / 8);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + row * XS + ch * 16),
                     "l"(src + (size_t)row * K + (size_t)j * KCX + ch * 8) : "memory");
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(sa(&xfull[s])) : "memory");
      if (++s == stages) { s = 0; par ^= 1; }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  const int g = lane >> 2, t = lane & 3;
  float acc[RT][NT][4];
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[i][q][c] = 0.f;

  int s = 0, par = 0;
  const uint32_t ring_a = sa(ring), xring_a = sa(xring);
  for (int j = 0; j < ns; ++j) {
    mbar_wait(sa(&xfull[s]), par);
    mbar_wait(sa(&wfull[s]), par);
    const uint32_t st = ring_a + s * SB, xt = xring_a + s * XB;
#pragma unroll
    for (int i = 0; i < KBX; ++i) {
      uint4 b[NT];
#pragma unroll
      for (int q = 0; q < NT; ++q) b[q] = lds128(xt + (q * 8 + g) * XS + (warp + 8 * i) * 64 + t * 16);
#pragma unroll
      for (int r = 0; r < XREP; ++r) {
        const int wb = r * 8 * KBX + warp + 8 * i;
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
          const uint32_t ap = st + ((wb * RT + rt) * 32 + lane) * 32;
          const uint4 a0 = lds128(ap), a1 = lds128(ap + 16);
#pragma unroll
          for (int q = 0; q < NT; ++q) { mma(acc[rt][q], a0, b[q].x, b[q].y); mma(acc[rt][q], a1, b[q].z, b[q].w); }
        }
      }
    }
    // This fence orders the warp's generic reads before the next bulk copy overwrites the stage.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(sa(&empty[s]));
    if (++s == stages) { s = 0; par ^= 1; }
  }

  // Warps reduce their partials through the drained ring buffer in fragment order.
  bar_cons(256);
  float* red = (float*)ring;
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int c = 0; c < 4; ++c) red[warp * (RG * T) + ((i * NT + q) * 4 + c) * 32 + lane] = acc[i][q][c];
  bar_cons(256);
  if constexpr (C > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  const int ctid = threadIdx.x;
  for (int idx = ctid; idx < nval * (RG / 4); idx += 256) {
    const int tok = idx / (RG / 4), row = (idx % (RG / 4)) * 4;
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int f = frag_index<NT>(row + e, tok);
      float a = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) a += red[w * (RG * T) + f];
      v[e] = a;
    }
    const float4 p = make_float4(v[0], v[1], v[2], v[3]);
    if constexpr (C == 1) {
      store4<F32OUT>(out, (size_t)(tok0 + tok) * N + rg * RG + row, p);
    } else {
      uint32_t dst = sa(cl + rank * (RG * T) + tok * RG + row);
      asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(dst));
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(dst), "f"(p.x), "f"(p.y), "f"(p.z), "f"(p.w) : "memory");
    }
  }
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    for (int idx = ctid; idx < nval * (RG / 4); idx += 256) {
      const int tok = idx / (RG / 4), row = (idx % (RG / 4)) * 4;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int r = 0; r < C; ++r) {
        const float4 b = *(const float4*)(cl + r * (RG * T) + tok * RG + row);
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      }
      store4<F32OUT>(out, (size_t)(tok0 + tok) * N + rg * RG + row, a);
    }
  }
}

template <int RT, int NT, int KBX, int XREP, int C, bool F32OUT>
void launch_mma(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t ld_rg, int64_t budget) {
  constexpr int RG = 16 * RT, T = 8 * NT, KCX = 256 * KBX, SB = RG * KCX * XREP * 2;
  constexpr int XB = T * (KCX * 2 + 64);
  constexpr int CLBYTES = C > 1 ? C * RG * T * 4 : 0;
  const int m = x.size(0), K = x.size(1);
  const int ns = K / KCX / C;
  TORCH_CHECK(ns * KCX * C == K && N % RG == 0, "shape does not fit the tile plan");
  const int stages = std::max(1, std::min<int>({16, ns, (int)((budget - 384 - CLBYTES) / (SB + XB))}));
  const int smem = 384 + CLBYTES + std::max(stages * (SB + XB), 8 * RG * T * 4);
  auto kern = proj_kernel<RT, NT, KBX, XREP, C, F32OUT>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((N / RG) * C, (m + T - 1) / T);
  cfg.blockDim = dim3(320);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = C;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cudaLaunchAttribute attrs[2] = {pdl_attr(), attr};
  cfg.attrs = attrs;
  cfg.numAttrs = C > 1 ? 2 : 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
                                             out.data_ptr(), m, (int)N, K, (int)ld_rg, stages);
  TORCH_CHECK(err == cudaSuccess, "proj_kernel launch failed: ", cudaGetErrorString(err));
}

// Each CTA owns whole rows, so threads issue all weight loads first and need no cross-CTA reduction.
template <typename WT, int RPC, int TPR, int CPT>
__global__ void __launch_bounds__(256) gemv1_kernel(const WT* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                    void* __restrict__ out, int K) {
  constexpr int E = 16 / sizeof(WT), G = 256 / TPR, WPG = TPR / 32;
  const int t = threadIdx.x, grp = t / TPR, tr = t % TPR;
  const int row0 = blockIdx.x * (G * RPC) + grp;
  // Only FP32 rows issue weight loads before the wait, because only they run faster in that order.
  if constexpr (sizeof(WT) == 2) { pdl_launch(); pdl_wait(); }
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint4 wv[RPC][CPT];
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
    for (int j = 0; j < CPT; ++j) {
      const WT* p = w + (size_t)(row0 + G * r) * K + (size_t)(tr + TPR * j) * E;
      asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                   : "=r"(wv[r][j].x), "=r"(wv[r][j].y), "=r"(wv[r][j].z), "=r"(wv[r][j].w) : "l"(p), "l"(pol));
    }
  if constexpr (sizeof(WT) == 4) { pdl_launch<true>(); pdl_wait<true>(); }
  float acc[RPC];
#pragma unroll
  for (int r = 0; r < RPC; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < CPT; ++j) {
    float xf[E];
    const __nv_bfloat16* xp = x + (size_t)(tr + TPR * j) * E;
    if constexpr (E == 8) {
      const uint4 xv = __ldg((const uint4*)xp);
      const __nv_bfloat162* h = (const __nv_bfloat162*)&xv;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
    } else {
      const uint2 xv = __ldg((const uint2*)xp);
      const __nv_bfloat162* h = (const __nv_bfloat162*)&xv;
#pragma unroll
      for (int e = 0; e < 2; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
    }
#pragma unroll
    for (int r = 0; r < RPC; ++r) {
      if constexpr (E == 8) {
        const __nv_bfloat162* h = (const __nv_bfloat162*)&wv[r][j];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(h[e]);
          acc[r] = fmaf(f.x, xf[2 * e], acc[r]);
          acc[r] = fmaf(f.y, xf[2 * e + 1], acc[r]);
        }
      } else {
        const float* f = (const float*)&wv[r][j];
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[r] = fmaf(f[e], xf[e], acc[r]);
      }
    }
  }
  __shared__ float red[8][RPC];
#pragma unroll
  for (int r = 0; r < RPC; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if ((t & 31) == 0) red[t >> 5][r] = v;
  }
  __syncthreads();
  if (t < G * RPC) {
    const int g2 = t / RPC, r = t % RPC;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < WPG; ++k) v += red[g2 * WPG + k][r];
    const int row = blockIdx.x * (G * RPC) + g2 + G * r;
    if constexpr (E == 4) ((float*)out)[row] = v;
    else ((__nv_bfloat16*)out)[row] = __float2bfloat16_rn(v);
  }
}

template <typename WT, int RPC, int TPR, int CPT>
void launch_gemv(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t N) {
  const int K = x.size(1);
  TORCH_CHECK(x.size(0) == 1 && K == TPR * CPT * (int)(16 / sizeof(WT)) && N % (256 / TPR * RPC) == 0,
              "shape does not fit the GEMV plan");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / (256 / TPR * RPC));
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr = pdl_attr(PROJ_PDL || sizeof(WT) == 4);
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, gemv1_kernel<WT, RPC, TPR, CPT>, (const WT*)w.data_ptr(),
                                             (const __nv_bfloat16*)x.data_ptr(), out.data_ptr(), K);
  TORCH_CHECK(err == cudaSuccess, "gemv1_kernel launch failed: ", cudaGetErrorString(err));
}

// A cluster splits K over 16*RT rows, and each 16-byte register load is half an mma A fragment.
template <int RT, int NT, int U, int C, int NW>
__global__ void __launch_bounds__(NW * 32) rg_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                     __nv_bfloat16* __restrict__ out, int m, int N, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x / C, rank = blockIdx.x % C;
  const int KB = K / 32, KW = KB / C / NW, kb0 = (rank * NW + warp) * KW;
  constexpr int FR = RT * NT * 4 * 32;
  __shared__ __align__(16) float red[NW * FR];
  __shared__ __align__(16) float cl[C * FR];
  __shared__ __align__(8) uint64_t rbar;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  pdl_launch();
  pdl_wait();
  // Remote DSMEM accesses need every cluster CTA running, so all threads arrive here and wait before the first one.
  if constexpr (C > 1) {
    // The barrier on rank zero counts completion bytes for all partial sums.
    if (threadIdx.x == 0 && rank == 0) {
      mbar_init(sa(&rbar), 1);
      mbar_expect(sa(&rbar), C * FR * 4);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[RT][NT][4];
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[i][q][c] = 0.f;
  const uint4* wbase = wp + ((size_t)rg * KB + kb0) * RT * 64 + lane;
  for (int b0 = 0; b0 < KW; b0 += U) {
    uint4 a[U][RT][2], bx[U][NT];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4* p = wbase + ((size_t)(b0 + u) * RT + i) * 64 + h * 32;
          asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                       : "=r"(a[u][i][h].x), "=r"(a[u][i][h].y), "=r"(a[u][i][h].z), "=r"(a[u][i][h].w) : "l"(p), "l"(pol));
        }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int q = 0; q < NT; ++q) {
        const int tok = q * 8 + g;
        bx[u][q] = tok < m ? __ldg((const uint4*)(x + (size_t)tok * K + (size_t)(kb0 + b0 + u) * 32 + t * 8)) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int q = 0; q < NT; ++q) {
          mma(acc[i][q], a[u][i][0], bx[u][q].x, bx[u][q].y);
          mma(acc[i][q], a[u][i][1], bx[u][q].z, bx[u][q].w);
        }
  }
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int c = 0; c < 4; ++c) red[warp * FR + ((i * NT + q) * 4 + c) * 32 + lane] = acc[i][q][c];
  __syncthreads();
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    for (int i = threadIdx.x; i < FR / 4; i += NW * 32) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 r = *(const float4*)(red + w * FR + 4 * i);
        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
      }
      uint32_t dst = sa(cl + rank * FR + 4 * i), bar = sa(&rbar);
      asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(dst));
      asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(bar));
      st_async4(dst, bar, v);
    }
    if (rank != 0) return;
    mbar_wait(sa(&rbar), 0);
  } else {
    for (int e = threadIdx.x; e < FR; e += NW * 32) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red[w * FR + e];
      cl[e] = v;
    }
    __syncthreads();
  }
  for (int e = threadIdx.x; e < FR; e += NW * 32) {
    float v = 0.f;
#pragma unroll
    for (int r = 0; r < C; ++r) v += cl[r * FR + e];
    const int ln = e & 31, c = (e >> 5) & 3, q = (e >> 7) % NT, i = (e >> 7) / NT;
    const int row = rg * RT * 16 + i * 16 + (ln >> 2) + (c >> 1) * 8, tok = q * 8 + (ln & 3) * 2 + (c & 1);
    if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(v);
  }
}

template <int RT, int NT, int U, int C, int NW>
void launch_rg(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t N) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK((K / 32) % (C * NW * U) == 0 && m <= NT * 8 && N % (RT * 16) == 0, "shape does not fit the rg plan");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / (RT * 16) * C);
  cfg.blockDim = dim3(NW * 32);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = C;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cudaLaunchAttribute attrs[2] = {pdl_attr(), attr};
  cfg.attrs = attrs;
  cfg.numAttrs = C > 1 ? 2 : 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, rg_kernel<RT, NT, U, C, NW>, (const uint4*)wp.data_ptr(),
                                             (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, (int)N, K);
  TORCH_CHECK(err == cudaSuccess, "rg_kernel launch failed: ", cudaGetErrorString(err));
}

// Cluster c of Q owns router units c, c + Q, ..., and cluster rank r handles K slice r.
template <int NT, int NU>
__global__ void __launch_bounds__(256, 1)
rk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int m) {
  constexpr int T = NT * 8, RB = 8 * NU * T * 8;
  extern __shared__ __align__(16) float rk_smem[];
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cl = blockIdx.x / 16, rank = blockIdx.x % 16, Q = gridDim.x / 16;
  const int L = NU * m * 8, LP = (L + 63) & ~63, SEG = LP / 16, P = (m + T - 1) / T;
  float* red = rk_smem;
  float* part = red + 2 * RB;
  float* recv = part + LP;
  // Passes of T tokens reuse the weight registers, which hold k32 blocks kb0 and kb0 + 1 of each unit.
  const int kb0 = rank * 16 + warp * 2;
  uint4 bx[2][NT], bn[2][NT];
  auto load_x = [&](uint4 (&b)[2][NT], int tok0) {
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
#pragma unroll
      for (int q = 0; q < NT; ++q) {
        const int tok = tok0 + q * 8 + g;
        b[kb][q] = tok < m ? __ldg((const uint4*)(x + (size_t)tok * 8192 + (size_t)(kb0 + kb) * 32 + t * 8)) : make_uint4(0, 0, 0, 0);
      }
  };
  // The x loads go first, because measured runs show that the weight stream delays them otherwise.
  pdl_wait();
  load_x(bx, 0);
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint4 a[NU][2][2];
#pragma unroll
  for (int j = 0; j < NU; ++j) {
    const int u = cl + j * Q;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        a[j][kb][s] = make_uint4(0, 0, 0, 0);
        if (u < 32) {
          const uint4* p = wp + (((size_t)u * 256 + kb0 + kb) * 2 + s) * 32 + lane;
          asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                       : "=r"(a[j][kb][s].x), "=r"(a[j][kb][s].y), "=r"(a[j][kb][s].z), "=r"(a[j][kb][s].w) : "l"(p), "l"(pol));
        }
      }
  }
  if (threadIdx.x == 0) {
    mbar_init(sa(&rbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect(sa(&rbar), LP * 4);
  }
  __syncthreads();
  pdl_launch();
  // Remote DSMEM accesses need every cluster CTA running, so all threads arrive here and wait before the first one.
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  for (int p = 0; p < P; ++p) {
    if (p + 1 < P) load_x(bn, (p + 1) * T);
    float acc[NU][NT][4];
#pragma unroll
    for (int j = 0; j < NU; ++j)
#pragma unroll
      for (int q = 0; q < NT; ++q)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][q][c] = 0.f;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
#pragma unroll
      for (int j = 0; j < NU; ++j)
#pragma unroll
        for (int q = 0; q < NT; ++q) {
          mma(acc[j][q], a[j][kb][0], bx[kb][q].x, bx[kb][q].y);
          mma(acc[j][q], a[j][kb][1], bx[kb][q].z, bx[kb][q].w);
        }
    // Rows g and g + 8 hold the hi and lo parts of column g of each unit.
    float* rb = red + (p & 1) * RB;
#pragma unroll
    for (int j = 0; j < NU; ++j)
#pragma unroll
      for (int q = 0; q < NT; ++q)
#pragma unroll
        for (int e = 0; e < 2; ++e) rb[((warp * NU + j) * T + q * 8 + 2 * t + e) * 8 + g] = acc[j][q][e] + acc[j][q][2 + e];
    __syncthreads();
    if (P == 1) break;
    for (int i = threadIdx.x; i < NU * T * 2; i += 256) {
      const int j = i / (T * 2), tl = (i / 2) % T, col = (i & 1) * 4, tok = p * T + tl;
      if (tok < m) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const float4 r = *(const float4*)(rb + ((w * NU + j) * T + tl) * 8 + col);
          v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
        }
        *(float4*)(part + (j * m + tok) * 8 + col) = v;
      }
    }
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
#pragma unroll
      for (int q = 0; q < NT; ++q) bx[kb][q] = bn[kb][q];
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  // Rank e / SEG receives element e of every CTA partial and sums the 16 copies.
  for (int i = threadIdx.x; i < LP / 4; i += 256) {
    const int e = 4 * i;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (e < L) {
      if (P == 1) {
        const int j = e / (m * 8), tok = (e / 8) % m, col = e % 8;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const float4 r = *(const float4*)(red + ((w * NU + j) * T + tok) * 8 + col);
          v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
        }
      } else {
        v = *(const float4*)(part + e);
      }
    }
    uint32_t dst = sa(recv + rank * SEG + e % SEG), bar = sa(&rbar);
    asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(dst) : "r"(e / SEG));
    asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(bar) : "r"(e / SEG));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
  }
  mbar_wait(sa(&rbar), 0);
  for (int e = threadIdx.x; e < SEG; e += 256) {
    const int ge = rank * SEG + e;
    if (ge < L) {
      const int j = ge / (m * 8), tok = (ge / 8) % m, col = ge % 8, u = cl + j * Q;
      float v = 0.f;
#pragma unroll
      for (int r = 0; r < 16; ++r) v += recv[r * SEG + e];
      if (u < 32) out[(size_t)tok * 256 + u * 8 + col] = v;
    }
  }
}

// Over half of the shared memory keeps one CTA per SM, so each 16-CTA cluster gets 16 whole SMs.
static int rk_smem_bytes(int nt, int nu, int m) { return std::max((2 * 8 * nu * nt * 64 + 2 * ((nu * m * 8 + 63) & ~63)) * 4, 116 * 1024); }

template <int NT, int NU>
static cudaLaunchConfig_t rk_config(int q, int smem, cudaLaunchAttribute* attrs) {
  cudaFuncSetAttribute(rk_kernel<NT, NU>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(rk_kernel<NT, NU>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(q * 16);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attrs[0] = pdl_attr();
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = 16;
  attrs[1].val.clusterDim.y = 1;
  attrs[1].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  return cfg;
}

// The count of 16-CTA clusters that fit at one CTA per SM depends on the GPC sizes of the GPU.
int64_t rk_clusters() {
  static int q = -1;
  if (q < 0) {
    cudaLaunchAttribute attrs[2];
    const cudaLaunchConfig_t cfg = rk_config<1, 4>(1, rk_smem_bytes(1, 4, 1), attrs);
    TORCH_CHECK(cudaOccupancyMaxActiveClusters(&q, rk_kernel<1, 4>, &cfg) == cudaSuccess, "cluster occupancy query failed");
  }
  return q;
}

template <int NT, int NU>
void launch_rk(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int q) {
  const int m = x.size(0), smem = rk_smem_bytes(NT, NU, m);
  TORCH_CHECK(smem <= 227 * 1024, "router partials do not fit in shared memory");
  cudaLaunchAttribute attrs[2];
  const cudaLaunchConfig_t cfg = rk_config<NT, NU>(q, smem, attrs);
  const cudaError_t err = cudaLaunchKernelEx(&cfg, rk_kernel<NT, NU>, (const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
                                             out.data_ptr<float>(), m);
  TORCH_CHECK(err == cudaSuccess, "rk_kernel launch failed: ", cudaGetErrorString(err));
}

template <int NT>
void launch_rk_nt(torch::Tensor wp, torch::Tensor x, torch::Tensor out) {
  const int q = std::min<int>(rk_clusters(), 8), nu = (32 + q - 1) / q;
  if (nu == 4) return launch_rk<NT, 4>(wp, x, out, q);
  if (nu == 5) return launch_rk<NT, 5>(wp, x, out, q);
  TORCH_CHECK(nu == 6, "too few 16-CTA clusters fit for the router kernel");
  launch_rk<NT, 6>(wp, x, out, q);
}

void run_rk(torch::Tensor wp, torch::Tensor x, torch::Tensor out) {
  const int m = x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && out.size(1) == 256, "only the router shape is built");
  if (m <= 8) return launch_rk_nt<1>(wp, x, out);
  if (m <= 16) return launch_rk_nt<2>(wp, x, out);
  launch_rk_nt<4>(wp, x, out);
}

DEV uint32_t cmg_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
// The rotated fields let both compressed kernels share one fragment decoder.
DEV uint4 cmg_dec8(uint32_t lo0, uint32_t lo1, uint32_t nib, uint32_t eb) {
  constexpr uint32_t M = 0x87008700u;
  uint4 o;
  o.x = (nib & M) + cmg_prmt(lo0, 0u, 0x4140) + eb;
  o.y = (__funnelshift_l(nib, nib, 4) & M) + cmg_prmt(lo0, 0u, 0x4342) + eb;
  o.z = (__funnelshift_l(nib, nib, 8) & M) + cmg_prmt(lo1, 0u, 0x4140) + eb;
  o.w = (__funnelshift_l(nib, nib, 12) & M) + cmg_prmt(lo1, 0u, 0x4342) + eb;
  return o;
}

// Each lane decodes 12-bit weight codes into mma A fragments, and warp NW builds the exception corrections.
template <int RT, int NT, int U, int C, int NW>
__global__ void __launch_bounds__(NW * 32 + 32, RT == 1 && NT == 1 ? 5 : 3) crg_kernel(const uint4* __restrict__ lop, const int* __restrict__ eoff, const int* __restrict__ eidx,
                                                      const uint32_t* __restrict__ eval, uint32_t base,
                                                      const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                      int m, int N, int K, const uint4* __restrict__ rwp,
                                                      float* __restrict__ rout, int rtiles) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int rank = blockIdx.x % C;
  int rg = blockIdx.x / C;
  const int KB = K / 32, KW = KB / C / NW, kb0 = (rank * NW + warp) * KW;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  pdl_launch();
  pdl_wait();
  constexpr int FR = RT * NT * 4 * 32;
  __shared__ __align__(16) float red[NW * FR];
  __shared__ __align__(16) float cl[C * FR];
  __shared__ float cf[FR];
  __shared__ float cv[FR];
  __shared__ __align__(8) uint64_t rbar;
  // The completion barrier replaces the cluster release after compressed partial stores.
  if constexpr (C > 1) {
    if (rg >= rtiles) {
      if (threadIdx.x == 0 && rank == 0) {
        mbar_init(sa(&rbar), 1);
        mbar_expect(sa(&rbar), C * FR * 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      __syncthreads();
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if constexpr (RT == 1) {
    // The first rtiles row groups compute router tiles, which hold 8 hi rows and then their 8 lo rows.
    if (rg < rtiles) {
     if (warp < NW) {
      float acc[NT][4];
#pragma unroll
      for (int q = 0; q < NT; ++q)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[q][c] = 0.f;
      const uint4* wbase = rwp + ((size_t)rg * KB + kb0) * 64 + lane;
      for (int b0 = 0; b0 < KW; b0 += U) {
        uint4 a[U][2], bx[U][NT];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint4* p = wbase + (size_t)(b0 + u) * 64 + h * 32;
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(a[u][h].x), "=r"(a[u][h].y), "=r"(a[u][h].z), "=r"(a[u][h].w) : "l"(p), "l"(pol));
          }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
          for (int q = 0; q < NT; ++q) {
            const int tok = q * 8 + g;
            bx[u][q] = tok < m ? __ldg((const uint4*)(x + (size_t)tok * K + (size_t)(kb0 + b0 + u) * 32 + t * 8)) : make_uint4(0, 0, 0, 0);
          }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
          for (int q = 0; q < NT; ++q) {
            mma(acc[q], a[u][0], bx[u][q].x, bx[u][q].y);
            mma(acc[q], a[u][1], bx[u][q].z, bx[u][q].w);
          }
      }
#pragma unroll
      for (int q = 0; q < NT; ++q)
#pragma unroll
        for (int c = 0; c < 4; ++c) red[warp * FR + (q * 4 + c) * 32 + lane] = acc[q][c];
     }
      __syncthreads();
      if constexpr (C > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      for (int e = threadIdx.x; warp < NW && e < FR; e += NW * 32) {
        float v = 0.f;
#pragma unroll
        for (int w8 = 0; w8 < NW; ++w8) v += red[w8 * FR + e];
        if constexpr (C == 1) {
          cl[e] = v;
        } else {
          uint32_t dst = sa(cl + rank * FR + e);
          asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(dst));
          asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(dst), "f"(v) : "memory");
        }
      }
      if constexpr (C > 1) {
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (rank != 0) return;
      } else {
        __syncthreads();
      }
      // Slots c, c + 2 hold rows g, g + 8, the hi and lo parts of router row g.
      for (int e = threadIdx.x; warp < NW && e < FR; e += NW * 32) {
        const int ln = e & 31, c = (e >> 5) & 3, q = (e >> 7) % NT;
        if (c >= 2) continue;
        float v = 0.f;
#pragma unroll
        for (int r = 0; r < C; ++r) v += cl[r * FR + e] + cl[r * FR + e + 64];
        const int tok = q * 8 + (ln & 3) * 2 + (c & 1);
        if (tok < m) rout[(size_t)tok * (rtiles * 8) + rg * 8 + (ln >> 2)] = v;
      }
      return;
    }
  }
  rg -= rtiles;
  if (warp == NW) {
    // Rank 0 sums -x*d in cf and x*v in cv while the other warps stream the weights.
    if (rank == 0) {
      for (int e = lane; e < FR; e += 32) cf[e] = cv[e] = 0.f;
      __syncwarp();
      const int e0 = eoff[rg], ne = eoff[rg + 1] - e0;
      for (int b = 0; b < ne; b += 32) {
        // Lane j holds record b + j, and each lane reads x of its own token.
        const int nb = min(32, ne - b);
        const int id = lane < nb ? eidx[e0 + b + lane] : 0;
        const uint32_t vd = lane < nb ? eval[e0 + b + lane] : 0u;
        for (int j0 = 0; j0 < nb; j0 += 4) {
          float xv[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int k = __shfl_sync(0xFFFFFFFFu, id, (j0 + j) & 31) & 0xFFFF;
            xv[j] = lane < m && j0 + j < nb ? __bfloat162float(x[(size_t)lane * K + k]) : 0.f;
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int r = __shfl_sync(0xFFFFFFFFu, id, (j0 + j) & 31) >> 16;
            const uint32_t w = __shfl_sync(0xFFFFFFFFu, vd, (j0 + j) & 31);
            const float v = __uint_as_float(w << 16), d = __uint_as_float(w & 0xffff0000u);
            if (lane < m && j0 + j < nb) {
              const int f = frag_index<NT>(r, lane);
              // Products within a factor of 2^8 of each other have an exact FP32 difference.
              if (fabsf(v) >= fabsf(d) * 0x1p-8f && fabsf(v) <= fabsf(d) * 0x1p8f) {
                cf[f] += xv[j] * v - xv[j] * d;
              } else {
                cf[f] -= xv[j] * d;
                cv[f] += xv[j] * v;
              }
            }
          }
        }
      }
    }
  } else {
  float acc[RT][NT][4];
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[i][q][c] = 0.f;
  const size_t blk0 = ((size_t)rg * KB + kb0) * RT;
  for (int b0 = 0; b0 < KW; b0 += U) {
    uint4 lo[U][RT], bx[U][NT];
    uint2 nw[U][RT];
    const size_t blk = blk0 + (size_t)b0 * RT;
    ldcomp<U * RT>(lop + blk * 48 + lane, (const uint2*)(lop + blk * 48 + 32) + lane, pol, &lo[0][0], &nw[0][0]);
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int q = 0; q < NT; ++q) {
        const int tok = q * 8 + g;
        bx[u][q] = tok < m ? __ldg((const uint4*)(x + (size_t)tok * K + (size_t)(kb0 + b0 + u) * 32 + t * 8)) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int i = 0; i < RT; ++i) {
        const uint4 a0 = cmg_dec8(lo[u][i].x, lo[u][i].y, nw[u][i].x, base);
        const uint4 a1 = cmg_dec8(lo[u][i].z, lo[u][i].w, nw[u][i].y, base);
#pragma unroll
        for (int q = 0; q < NT; ++q) {
          mma(acc[i][q], a0, bx[u][q].x, bx[u][q].y);
          mma(acc[i][q], a1, bx[u][q].z, bx[u][q].w);
        }
      }
  }
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int c = 0; c < 4; ++c) red[warp * FR + ((i * NT + q) * 4 + c) * 32 + lane] = acc[i][q][c];
  }
  __syncthreads();
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    for (int i = threadIdx.x; warp < NW && i < FR / 4; i += NW * 32) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 r = *(const float4*)(red + w * FR + 4 * i);
        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
      }
      uint32_t dst = sa(cl + rank * FR + 4 * i), bar = sa(&rbar);
      asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(dst));
      asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(bar));
      st_async4(dst, bar, v);
    }
    if (rank != 0) return;
    mbar_wait(sa(&rbar), 0);
  } else {
    for (int e = threadIdx.x; warp < NW && e < FR; e += NW * 32) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red[w * FR + e];
      cl[e] = v;
    }
    __syncthreads();
  }
  for (int e = threadIdx.x; warp < NW && e < FR; e += NW * 32) {
    float v = 0.f;
#pragma unroll
    for (int r = 0; r < C; ++r) v += cl[r * FR + e];
    v += cf[e] + cv[e];
    const int ln = e & 31, c = (e >> 5) & 3, q = (e >> 7) % NT, i = (e >> 7) / NT;
    const int row = rg * RT * 16 + i * 16 + (ln >> 2) + (c >> 1) * 8, tok = q * 8 + (ln & 3) * 2 + (c & 1);
    if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(v);
  }
}

template <int RT, int NT, int U, int C, int NW>
void launch_crg(torch::Tensor blocks, torch::Tensor eoff, torch::Tensor eidx, torch::Tensor eval, int64_t base, torch::Tensor x,
                torch::Tensor out, int64_t N, const uint4* rwp = nullptr, float* rout = nullptr, int rtiles = 0) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK((K / 32) % (C * NW * U) == 0 && m <= NT * 8 && N % (RT * 16) == 0, "shape does not fit the crg plan");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((N / (RT * 16) + rtiles) * C);
  cfg.blockDim = dim3(NW * 32 + 32);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = C;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cudaLaunchAttribute attrs[2] = {pdl_attr(), attr};
  cfg.attrs = attrs;
  cfg.numAttrs = C > 1 ? 2 : 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, crg_kernel<RT, NT, U, C, NW>, (const uint4*)blocks.data_ptr(),
                                             eoff.data_ptr<int>(), eidx.data_ptr<int>(),
                                             (const uint32_t*)eval.data_ptr(), (uint32_t)base,
                                             (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, (int)N, K,
                                             rwp, rout, rtiles);
  TORCH_CHECK(err == cudaSuccess, "crg_kernel launch failed: ", cudaGetErrorString(err));
}

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static EncodeTiled encode_fn() {
  static EncodeTiled fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q) == cudaSuccess && fn,
                "cuTensorMapEncodeTiled is unavailable");
  }
  return fn;
}

template <int WGR, int N, int KB, int XREP, int C, bool F32OUT, int RR>
void launch_wg(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t Nout, int64_t ld_rg, int64_t budget, int64_t xdepth,
               const __nv_bfloat16* rwp, float* rout) {
  // Each weight stage also holds router rows, and router partial sums need C * 4 * RR * N floats.
  constexpr int RG = 64 * WGR, KCX = 64 * KB, SB = RG * KCX * XREP * 2 + RR * 2 * (KCX + 8) * 2;
  constexpr int XB = KB * N * 128;
  constexpr int RECV = C * N * (RG / C + 4) * 4;
  constexpr bool ASYNC_RED = C > 1 && RR == 0 && !F32OUT && N == 32;
  const int m = x.size(0), K = x.size(1);
  const int ns = K / KCX / C;
  TORCH_CHECK(ns * KCX * C == K && Nout % RG == 0, "shape does not fit the tile plan");
  const int fixed = 2048 + C * 4 * RR * N * 4;
  // The x ring holds at most xdepth stages, and the weight ring takes the remaining budget.
  const int xstages = std::max(1, std::min<int>({(int)xdepth, ns, (int)((budget - fixed) / (SB + XB))}));
  const int stages = std::max(xstages, std::min<int>({16, ns, (int)((budget - fixed - xstages * XB) / SB)}));
  // The consumer frees a stage after it issues the next one, so it needs two stages.
  TORCH_CHECK(xstages >= 2 || ns == 1, "shared memory budget too small for two pipeline stages");
  const int stream = stages * SB + xstages * XB;
  const int smem = fixed + (ASYNC_RED ? stream + RECV : std::max(stream, RECV));
  TORCH_CHECK(smem <= 227 * 1024, "reduction buffer does not fit in shared memory");
  CUtensorMap map;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)N};
  const cuuint32_t estr[2] = {1, 1};
  TORCH_CHECK(encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "tensor map encoding failed");
  auto kern = wg_kernel<WGR, N, KB, XREP, C, F32OUT, RR>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (C > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((Nout / RG) * C, (m + N - 1) / N);
  cfg.blockDim = dim3(WGR * 128 + (RR > 0 ? 128 : 0) + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = C;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cudaLaunchAttribute attrs[2] = {pdl_attr(), attr};
  cfg.attrs = attrs;
  cfg.numAttrs = C > 1 ? 2 : 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, map, (const __nv_bfloat16*)wp.data_ptr(), out.data_ptr(), m,
                                             (int)Nout, K, (int)ld_rg, stages, xstages, rwp, rout);
  TORCH_CHECK(err == cudaSuccess, "wg_kernel launch failed: ", cudaGetErrorString(err));
}

// The cmg kernel streams 12-bit weights through a private cp.async ring per warp and decodes them into mma A fragments.
DEV void cmg_cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
// One CTA computes 16 weight rows for up to 8*T tokens, and warp w handles 64-column chunks [w*C/WK, (w+1)*C/WK).
template <int T, int WK, int NS, int MINB, bool DIVISIBLE>
__global__ void __launch_bounds__(WK * 32, MINB)
cmg_kernel(const uint4* __restrict__ wq, const int2* __restrict__ wrec, int ecap,
           const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int m, int n, int K, uint32_t eb) {
  constexpr int SLOT = 1536;
  extern __shared__ __align__(16) uint8_t cmg_smem[];
  float* red = (float*)(cmg_smem + WK * NS * SLOT);
  const int rg = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int C = K / 64, c0 = DIVISIBLE ? warp * (C / WK) : warp * C / WK;
  // The divisible path gives every warp the same chunk count.
  const int nc = DIVISIBLE ? C / WK : (warp + 1) * C / WK - c0;
  const uint4* src = wq + ((size_t)rg * C + c0) * 96 + lane;
  const uint32_t ring = sa(cmg_smem + warp * NS * SLOT) + lane * 16;
  int issued = 0;
  auto issue = [&]() {
    if (issued < nc) {
      const uint32_t d = ring + (issued % NS) * SLOT;
      const uint4* sp = src + (size_t)issued * 96;
      cmg_cp16(d, sp);
      cmg_cp16(d + 512, sp + 32);
      cmg_cp16(d + 1024, sp + 64);
    }
    ++issued;
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < NS - 1; ++i) issue();
  // The exception table of this warp sits at a fixed address, so its load overlaps the first ring stage.
  const int2* tab = wrec + (size_t)(rg * WK + warp) * ecap;
  const int2 mine = lane < ecap ? __ldg(tab + lane) : make_int2(-1, 0);
  int ne = 0, nk = 0;
  pdl_wait();
  const int g = lane >> 2, q = lane & 3;
  const __nv_bfloat16* xrow[T];
#pragma unroll
  for (int i = 0; i < T; ++i) xrow[i] = x + (size_t)min(i * 8 + g, m - 1) * K + c0 * 64 + q * 16;
  float acc[T][4];
#pragma unroll
  for (int i = 0; i < T; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  // Activations for chunk c + 1 load while chunk c computes, so their L2 latency stays off the critical path.
  uint4 xn[T][2];
#pragma unroll
  for (int i = 0; i < T; ++i) {
    xn[i][0] = __ldg((const uint4*)xrow[i]);
    xn[i][1] = __ldg((const uint4*)xrow[i] + 1);
  }
  const uint8_t* ringp = cmg_smem + warp * NS * SLOT + lane * 16;
  for (int c = 0; c < nc; ++c) {
    asm volatile("cp.async.wait_group %0;" :: "n"(NS - 2) : "memory");
    issue();
    uint4 xv[T][2];
#pragma unroll
    for (int i = 0; i < T; ++i) {
      xv[i][0] = xn[i][0];
      xv[i][1] = xn[i][1];
      if (c + 1 < nc) {
        xn[i][0] = __ldg((const uint4*)(xrow[i] + (c + 1) * 64));
        xn[i][1] = __ldg((const uint4*)(xrow[i] + (c + 1) * 64) + 1);
      }
    }
    const uint8_t* st = ringp + (c % NS) * SLOT;
    const uint4 l01 = *(const uint4*)st, l23 = *(const uint4*)(st + 512), nb = *(const uint4*)(st + 1024);
    const uint4 a[4] = {cmg_dec8(l01.x, l01.y, nb.x, eb), cmg_dec8(l01.z, l01.w, nb.y, eb), cmg_dec8(l23.x, l23.y, nb.z, eb),
                        cmg_dec8(l23.z, l23.w, nb.w, eb)};
#pragma unroll
    for (int i = 0; i < T; ++i) {
      const uint32_t* xw = (const uint32_t*)xv[i];
      // Lane q holds columns 16q..16q+15 of the chunk for both operands, so step k pairs A words with x words.
#pragma unroll
      for (int k = 0; k < 4; ++k) mma(acc[i], a[k], xw[4 * (k >> 1) + (k & 1) * 2], xw[4 * (k >> 1) + (k & 1) * 2 + 1]);
    }
    // Each exception of this chunk adds -d*x and then v*x, with x from the lane that holds the chunk column.
    if (c == 0) nk = (rec_at(mine, tab, 0, ecap).x & 0xFFFF) >> 6;
    for (; nk == c0 + c; nk = (rec_at(mine, tab, ++ne, ecap).x & 0xFFFF) >> 6) {
      const int2 r = rec_at(mine, tab, ne, ecap);
      const int re = (r.x >> 16) & 15, cl = r.x & 63;
      const float tv = __uint_as_float((uint32_t)r.y << 16), dv = __uint_as_float((uint32_t)r.y & 0xFFFF0000u);
#pragma unroll
      for (int i = 0; i < T; ++i)
#pragma unroll
        for (int jl = 0; jl < 2; ++jl) {
          const uint32_t xp = __shfl_sync(0xFFFFFFFFu, ocm_pick((cl & 8) ? xv[i][1] : xv[i][0], (cl >> 1) & 3), (2 * q + jl) * 4 + (cl >> 4));
          const float xe = __uint_as_float((cl & 1 ? xp >> 16 : xp) << 16);
#pragma unroll
          for (int jh = 0; jh < 2; ++jh) {
            const bool hit = g == (re & 7) && (re >> 3) == jh;
            acc[i][jh * 2 + jl] = fmaf(hit ? -dv : 0.f, xe, acc[i][jh * 2 + jl]);
            acc[i][jh * 2 + jl] = fmaf(hit ? tv : 0.f, xe, acc[i][jh * 2 + jl]);
          }
        }
    }
  }
  pdl_launch();
  if (warp > 0) {
#pragma unroll
    for (int i = 0; i < T; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) red[(((warp - 1) * T + i) * 4 + j) * 32 + lane] = acc[i][j];
  }
  __syncthreads();
  if (warp > 0) return;
#pragma unroll
  for (int w = 1; w < WK; ++w)
#pragma unroll
    for (int i = 0; i < T; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] += red[(((w - 1) * T + i) * 4 + j) * 32 + lane];
  // Fragment slot j holds row g + 8*(j >> 1) and token 8i + 2q + (j & 1).
#pragma unroll
  for (int i = 0; i < T; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = g + 8 * (j >> 1), tok = i * 8 + 2 * q + (j & 1);
      if (tok < m) out[(size_t)tok * n + rg * 16 + row] = __float2bfloat16_rn(acc[i][j]);
    }
}

template <int T, int WK, int NS, int MINB>
void launch_cmg(torch::Tensor wq, torch::Tensor wrec, int64_t ecap, torch::Tensor x, torch::Tensor out, int64_t eb) {
  const int m = x.size(0), K = x.size(1), n = out.size(1);
  TORCH_CHECK(m <= 8 * T && K % 64 == 0 && n % 16 == 0 && wrec.numel() == (int64_t)n / 16 * WK * ecap * 2, "cmg shape");
  const int smem = WK * NS * 1536 + (WK - 1) * T * 128 * 4;
  auto kern = K % (64 * WK) == 0 ? cmg_kernel<T, WK, NS, MINB, true>
                               : cmg_kernel<T, WK, NS, MINB, false>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 16);
  cfg.blockDim = dim3(WK * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[1] = {pdl_attr()};
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wq.data_ptr(), (const int2*)wrec.data_ptr(), (int)ecap,
                                             (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, n, K, (uint32_t)eb);
  TORCH_CHECK(err == cudaSuccess, "cmg_kernel launch failed: ", cudaGetErrorString(err));
}

DEV uint4 ocm_ldw(const void* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}

// Each ocm warp decodes one 64-column chunk of 16*TR rows from 12-bit pieces held in registers.
// A region holds TR fragment tiles, a header (count, global offset) and ECAP inline exception records.
template <int T, int TR, int MINB, int ECAP>
__global__ void __launch_bounds__(512, MINB)
ocm_kernel(const uint8_t* __restrict__ wq, const int2* __restrict__ exc, const __nv_bfloat16* __restrict__ x,
           __nv_bfloat16* __restrict__ out, int m, int n, uint32_t eb) {
  constexpr int WK = 16, K = 1024, REG = TR * 1536 + 16 + 8 * ECAP, FR = TR * T * 128;
  extern __shared__ __align__(16) uint8_t ocm_smem[];
  float* red = (float*)ocm_smem;
  const int blk = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  // The x loads issue first, so their DRAM reads queue ahead of the weight stream.
  pdl_wait();
  uint4 xv[T][2];
#pragma unroll
  for (int i = 0; i < T; ++i) {
    const __nv_bfloat16* xr = x + (size_t)min(i * 8 + g, m - 1) * K + warp * 64 + q * 16;
    xv[i][0] = __ldg((const uint4*)xr);
    xv[i][1] = __ldg((const uint4*)xr + 1);
  }
  // Each lane loads the 16-byte pieces that it decodes, as a GEMV kernel does.
  const uint8_t* rgn = wq + ((size_t)blk * WK + warp) * REG;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint4 wv[TR][3];
#pragma unroll
  for (int t = 0; t < TR; ++t)
#pragma unroll
    for (int h = 0; h < 3; ++h) wv[t][h] = ocm_ldw(rgn + t * 1536 + h * 512 + lane * 16, pol);
  const int4 hd = __ldg((const int4*)(rgn + TR * 1536));
  const int2 rl = lane < ECAP ? __ldg((const int2*)(rgn + TR * 1536 + 16) + lane) : make_int2(0, 0);
  float acc[TR][T][4];
#pragma unroll
  for (int t = 0; t < TR; ++t)
#pragma unroll
    for (int i = 0; i < T; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[t][i][j] = 0.f;
#pragma unroll
  for (int t = 0; t < TR; ++t) {
    const uint4 l01 = wv[t][0], l23 = wv[t][1], nb = wv[t][2];
    const uint4 a[4] = {cmg_dec8(l01.x, l01.y, nb.x, eb), cmg_dec8(l01.z, l01.w, nb.y, eb), cmg_dec8(l23.x, l23.y, nb.z, eb),
                        cmg_dec8(l23.z, l23.w, nb.w, eb)};
#pragma unroll
    for (int i = 0; i < T; ++i) {
      const uint32_t* xw = (const uint32_t*)xv[i];
      // Lane q holds columns 16q..16q+15 of the chunk for both operands, so step k pairs A words with x words.
#pragma unroll
      for (int k = 0; k < 4; ++k) mma(acc[t][i], a[k], xw[4 * (k >> 1) + (k & 1) * 2], xw[4 * (k >> 1) + (k & 1) * 2 + 1]);
    }
  }
  // Each exception adds -d*x and then v*x after the products, so a lone product cancels exactly.
  for (int e = 0; e < hd.x; ++e) {
    int2 rec;
    // Only a region with more than ECAP exceptions reads records from global memory.
    if (e < ECAP) rec = make_int2(__shfl_sync(0xFFFFFFFFu, rl.x, e), __shfl_sync(0xFFFFFFFFu, rl.y, e));
    else rec = __ldg(exc + hd.y + e);
    const int r64 = rec.x >> 16, cl = rec.x & 63, re = r64 & 15;
    const float tv = __uint_as_float((uint32_t)rec.y << 16), dv = __uint_as_float((uint32_t)rec.y & 0xFFFF0000u);
#pragma unroll
    for (int i = 0; i < T; ++i)
#pragma unroll
      for (int jl = 0; jl < 2; ++jl) {
        // Lane (g, q) owns tokens 8i+2q+jl, whose x values sit in lane (2q+jl)*4 + col/16.
        const uint4 xh = (cl & 8) ? xv[i][1] : xv[i][0];
        const uint32_t xp = __shfl_sync(0xFFFFFFFFu, ocm_pick(xh, (cl >> 1) & 3), (2 * q + jl) * 4 + (cl >> 4));
        const float xe = __uint_as_float((cl & 1 ? xp >> 16 : xp) << 16);
        // A predicated product for every slot keeps the slot index static, so acc stays in registers.
#pragma unroll
        for (int t = 0; t < TR; ++t)
#pragma unroll
          for (int jh = 0; jh < 2; ++jh) {
            const bool hit = g == (re & 7) && (r64 >> 4) == t && (re >> 3) == jh;
            acc[t][i][jh * 2 + jl] = fmaf(hit ? -dv : 0.f, xe, acc[t][i][jh * 2 + jl]);
            acc[t][i][jh * 2 + jl] = fmaf(hit ? tv : 0.f, xe, acc[t][i][jh * 2 + jl]);
          }
      }
  }
  pdl_launch();
#pragma unroll
  for (int t = 0; t < TR; ++t)
#pragma unroll
    for (int i = 0; i < T; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) red[(warp * FR + ((t * T + i) * 4 + j) * 32) + lane] = acc[t][i][j];
  __syncthreads();
  // Thread e sums fragment slot e over all warps, and even-row lanes store a BF16 pair with the next row.
  for (int e = threadIdx.x; e < FR; e += WK * 32) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < WK; ++w) s += red[w * FR + e];
    const int ln = e & 31, j = (e >> 5) & 3, ti = e >> 7, t = ti / T, i = ti % T;
    const int r = (ln >> 2) + 8 * (j >> 1), tok = 8 * i + 2 * (ln & 3) + (j & 1);
    const float s1 = __shfl_down_sync(0xFFFFFFFFu, s, 4);
    if (!(ln & 4) && tok < m) *(__nv_bfloat162*)(out + (size_t)tok * n + blk * 16 * TR + t * 16 + r) = __floats2bfloat162_rn(s, s1);
  }
}

template <int T, int TR, int MINB, int ECAP>
void launch_ocm(torch::Tensor wq, torch::Tensor exc, torch::Tensor x, torch::Tensor out, int64_t eb) {
  const int m = x.size(0), K = x.size(1), n = out.size(1);
  TORCH_CHECK(m <= 8 * T && K == 1024 && n % (16 * TR) == 0, "shape does not fit the ocm plan");
  const int smem = 16 * TR * T * 128 * 4;
  auto kern = ocm_kernel<T, TR, MINB, ECAP>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / (16 * TR));
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[1] = {pdl_attr()};
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wq.data_ptr(), (const int2*)exc.data_ptr(),
                                             (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, n, (uint32_t)eb);
  TORCH_CHECK(err == cudaSuccess, "ocm_kernel launch failed: ", cudaGetErrorString(err));
}

// Replace one BF16 half of A fragment word w with the exact bits of a weight.
DEV void xr_patch(uint4 (&a)[4], int w, int half, uint32_t bits) {
  const uint32_t keep = half ? 0x0000FFFFu : 0xFFFF0000u, v = half ? bits << 16 : bits;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (w == 4 * k) a[k].x = (a[k].x & keep) | v;
    if (w == 4 * k + 1) a[k].y = (a[k].y & keep) | v;
    if (w == 4 * k + 2) a[k].z = (a[k].z & keep) | v;
    if (w == 4 * k + 3) a[k].w = (a[k].w & keep) | v;
  }
}

// Each stage holds chunk j of every tile and of x, so one bulk copy and one TMA fill it.
template <int T, int NW, int C, int KW>
__global__ void __launch_bounds__(NW * KW * 32 + 32, 1)
xr_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wq, const int2* __restrict__ exc,
          int sc, __nv_bfloat16* __restrict__ out, int m, int n, int K, uint32_t eb, int depth) {
  constexpr int R = 16 * NW, RS = R / C, RSP = RS + 4, WB = NW * 1536, SB = WB + T * 1024, TP = 8 * T;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)smem;
  uint64_t* empty = full + 64;
  uint8_t* ring = smem + 1024;
  float* recv = (float*)(ring + depth * SB);
  const int rg = blockIdx.x / C, rank = blockIdx.x % C;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int nc = K / 64 / C, ks0 = rank * nc;
  if (threadIdx.x == 0) {
    for (int s = 0; s < depth; ++s) { mbar_init(sa(&full[s]), 1); mbar_init(sa(&empty[s]), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_launch();
  // Remote DSMEM accesses need every cluster CTA running, so all threads arrive here and wait before the first one.
  if constexpr (C > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  if (warp == NW * KW) {
    if (lane == 0) {
      // Weights stream through L2 once, but every row group rereads the x chunks, so x stays resident.
      uint64_t pol, xpol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(xpol));
      const uint8_t* src = wq + (size_t)(rg * C + rank) * nc * WB;
      const int pre = min(depth, nc);
      pdl_wait();
      // Each early stage requests its x chunk and then its weights, so the first stages complete before later ones.
      for (int j = 0; j < pre; ++j) {
        mbar_expect(sa(&full[j]), SB);
        tma_x(sa(ring + j * SB + WB), &xmap, (ks0 + j) * 64, 0, sa(&full[j]), xpol);
        bulk_g2s(sa(ring + j * SB), src + (size_t)j * WB, WB, sa(&full[j]), pol);
      }
      for (int j = pre, s = 0, ph = 0; j < nc; ++j) {
        mbar_wait(sa(&empty[s]), ph);
        mbar_expect(sa(&full[s]), SB);
        tma_x(sa(ring + s * SB + WB), &xmap, (ks0 + j) * 64, 0, sa(&full[s]), xpol);
        bulk_g2s(sa(ring + s * SB), src + (size_t)j * WB, WB, sa(&full[s]), pol);
        if (++s == depth) { s = 0; ph ^= 1; }
      }
    }
    return;
  }

  // Warp kw of a tile consumes the stages j with j % KW == kw.
  const int tile = warp % NW, kw = warp / NW;
  // Lane l holds exception record ep + l, and each warp's records are sorted by chunk.
  const int2* erec = exc + (size_t)(((rg * NW + tile) * C + rank) * KW + kw) * sc;
  int2 rec = __ldg(erec + lane);
  int ep = 0, nxt = __shfl_sync(0xFFFFFFFFu, rec.x, 0) >> 16;
  pdl_wait();
  float acc[T][4];
#pragma unroll
  for (int i = 0; i < T; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  // Lane (g, q) reads x columns 16q..16q+15 of token g, whose two 16-byte units the 128-byte swizzle moves by g.
  const uint32_t wofs = sa(ring) + tile * 1536 + lane * 16, xofs = sa(ring) + WB + g * 128;
  const uint32_t o0 = ((2 * q) ^ g) << 4, o1 = ((2 * q + 1) ^ g) << 4;
  for (int c = kw, s = kw, ph = 0; c < nc; c += KW) {
    mbar_wait(sa(&full[s]), ph);
    const uint32_t st = s * SB;
    const uint4 l01 = lds128(wofs + st), l23 = lds128(wofs + st + 512), nb = lds128(wofs + st + 1024);
    uint4 xv[T][2];
#pragma unroll
    for (int i = 0; i < T; ++i) {
      xv[i][0] = lds128(xofs + st + i * 1024 + o0);
      xv[i][1] = lds128(xofs + st + i * 1024 + o1);
    }
    uint4 a[4] = {cmg_dec8(l01.x, l01.y, nb.x, eb), cmg_dec8(l01.z, l01.w, nb.y, eb), cmg_dec8(l23.x, l23.y, nb.z, eb),
                  cmg_dec8(l23.z, l23.w, nb.w, eb)};
    // An out-of-window weight gets its exact bits in the fragment, so the products need no correction.
    while (nxt == c) {
      const int rx = __shfl_sync(0xFFFFFFFFu, rec.x, ep & 31), ry = __shfl_sync(0xFFFFFFFFu, rec.y, ep & 31);
      if (((rx >> 8) & 31) == lane) xr_patch(a, (rx >> 1) & 15, rx & 1, (uint32_t)ry & 0xFFFFu);
      if ((++ep & 31) == 0 && ep < sc) rec = __ldg(erec + ep + lane);
      nxt = ep < sc ? __shfl_sync(0xFFFFFFFFu, rec.x, ep & 31) >> 16 : 1 << 30;
    }
#pragma unroll
    for (int i = 0; i < T; ++i) {
      const uint32_t* xw = (const uint32_t*)xv[i];
#pragma unroll
      for (int k = 0; k < 4; ++k) mma(acc[i], a[k], xw[4 * (k >> 1) + (k & 1) * 2], xw[4 * (k >> 1) + (k & 1) * 2 + 1]);
    }
    // The mma inputs hold every value read from the stage, so the reads are complete before the release.
    __syncwarp();
    if (lane == 0) mbar_arrive(sa(&empty[s]));
    s += KW;
    if (s >= depth) { s -= depth; ph ^= 1; }
  }

  // Each warp sends its 16 rows to the rank that owns them, in token-major order with padded rows.
  if constexpr (C > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  {
    uint32_t base = sa(recv + (rank * KW + kw) * (TP * RSP) + (tile * 16) % RS + g);
    if constexpr (C > 1) asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(base) : "r"((tile * 16) / RS));
#pragma unroll
    for (int i = 0; i < T; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int tok = i * 8 + 2 * q + e;
        if (tok < m) {
          const uint32_t a0 = base + tok * RSP * 4;
          if constexpr (C > 1) {
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a0), "f"(acc[i][e]) : "memory");
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a0 + 32), "f"(acc[i][2 + e]) : "memory");
          } else {
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(a0), "f"(acc[i][e]) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(a0 + 32), "f"(acc[i][2 + e]) : "memory");
          }
        }
      }
  }
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    bar_cons(NW * KW * 32);
  }
  for (int idx = threadIdx.x; idx < m * (RS / 4); idx += NW * KW * 32) {
    const int tok = idx / (RS / 4), row = (idx % (RS / 4)) * 4;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < C * KW; ++r) {
      const float4 b = *(const float4*)(recv + r * (TP * RSP) + tok * RSP + row);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    store4<false>(out, (size_t)tok * n + rg * R + rank * RS + row, a);
  }
}

template <int T, int NW, int C, int KW>
void launch_xr(torch::Tensor wq, torch::Tensor exc, torch::Tensor x, torch::Tensor out, int64_t eb, int64_t budget) {
  constexpr int R = 16 * NW, RS = R / C, TP = 8 * T, SB = NW * 1536 + T * 1024;
  const int m = x.size(0), K = x.size(1), n = out.size(1), nc = K / 64 / C;
  TORCH_CHECK(m <= TP && K % (64 * C) == 0 && n % R == 0 && RS % 16 == 0, "shape does not fit the xr plan");
  // Each slot serves one warp group when depth is a multiple of KW, so no wait sees an old phase.
  const int recv = C * KW * TP * (RS + 4) * 4, depth = std::min({nc, 64, (int)(budget - 2048 - recv) / SB}) / KW * KW;
  TORCH_CHECK(depth >= 2 * KW, "shared memory budget too small for two xr stages per warp");
  const int smem = 2048 + depth * SB + recv;
  CUtensorMap map;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)TP};
  const cuuint32_t estr[2] = {1, 1};
  TORCH_CHECK(encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "tensor map encoding failed");
  auto kern = xr_kernel<T, NW, C, KW>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / R * C);
  cfg.blockDim = dim3(NW * KW * 32 + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = C;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cudaLaunchAttribute attrs[2] = {pdl_attr(), attr};
  cfg.attrs = attrs;
  cfg.numAttrs = C > 1 ? 2 : 1;
  const int sc = (int)(exc.size(0) * (K / 64) * 1536 / (wq.numel() * C * KW));
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, map, (const uint8_t*)wq.data_ptr(), (const int2*)exc.data_ptr(), sc,
                                             (__nv_bfloat16*)out.data_ptr(), m, n, K, (uint32_t)eb, depth);
  TORCH_CHECK(err == cudaSuccess, "xr_kernel launch failed: ", cudaGetErrorString(err));
}
"""


# mma.sync variants (RT, NT, KBX, XREP, C, F32OUT) set rows, tokens, stage columns, weight copies and cluster size.
MMA_VARIANTS = [
    (1, 1, 2, 2, 4, True),
    (1, 2, 1, 2, 4, True),
]

# wgmma variants (WGR, N, KB, XREP, C, F32OUT) set rows, tokens, stage columns, weight copies and cluster size.
WG_VARIANTS = [
    (1, 16, 2, 1, 1, False),
    (1, 32, 2, 1, 1, False),
    (1, 32, 4, 1, 2, False),
    (1, 64, 1, 2, 8, True),
    (1, 128, 2, 1, 2, False),
    (1, 32, 1, 2, 16, True),
    (1, 16, 4, 1, 2, False),
    (1, 128, 2, 1, 1, False),
]

# GEMV variants (weight dtype, RPC, TPR, CPT) set rows per thread group, threads per row and chunks per thread.
GEMV_VARIANTS = [
    ('bf16', 4, 256, 4),
    ('bf16', 1, 64, 2),
    ('bf16', 1, 256, 2),
    ('f32', 2, 256, 8),
]

# Register-fed mma GEMV variants (RT, NT, U, C, NW) set rows, tokens, batch blocks, cluster size and warps.
RG_VARIANTS = [
    (1, 2, 8, 4, 8),
    (1, 1, 4, 4, 8),
    (1, 1, 4, 1, 8),
]

# Compressed register-fed mma GEMV variants (RT, NT, U, C, NW) use the rg geometry on 12-bit weight codes.
CRG_VARIANTS = [
    (1, 1, 4, 4, 8),
    (1, 1, 8, 2, 8),
    (1, 2, 4, 2, 8),
]

CL_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
using namespace cute;

// This sm90 TMA GEMM computes column-major D[M, N] = W[M, K] * x[N, K]^T, which is row-major output [N, M].
template <int TM, int TN, int TK, bool COOP, bool PANEL, bool F32>
void run_cl_t(torch::Tensor w, torch::Tensor x, torch::Tensor d, int64_t splits) {
  using ED = std::conditional_t<F32, float, cutlass::bfloat16_t>;
  using LA = std::conditional_t<PANEL, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  using LD = cutlass::layout::ColumnMajor;
  using Tile = Shape<Int<TM>, Int<TN>, Int<TK>>;
  using Cluster = Shape<_1, _1, _1>;
  // One compute group reuses shared memory between matrix math and output stores.
  using KSched = std::conditional_t<COOP, cutlass::gemm::KernelTmaWarpSpecializedCooperative,
      std::conditional_t<(!F32 && TN >= 64), cutlass::gemm::KernelTmaWarpSpecialized,
                                          cutlass::gemm::KernelTmaWarpSpecializedPingpong>>;
  using ESched = std::conditional_t<COOP, cutlass::epilogue::TmaWarpSpecializedCooperative,
                                    cutlass::epilogue::TmaWarpSpecialized>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
      float, float, void, LD, 16 / sizeof(ED), ED, LD, 16 / sizeof(ED), ESched>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, cutlass::bfloat16_t, LA, 8, cutlass::bfloat16_t,
      cutlass::layout::ColumnMajor, 8, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
      KSched>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, cutlass::gemm::PersistentScheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  static int sms = 0;
  if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.get_device());
  typename Kernel::StrideA sa{};
  typename Kernel::StrideB sb{};
  typename Kernel::StrideD sd{};
  int N = x.size(0), M, K, L;
  get<0>(sb) = x.stride(0);
  if constexpr (PANEL) {
    // Panel l holds M-major weight rows [l*TM, (l+1)*TM), reads the shared x, and writes output columns from l*TM.
    L = w.size(0), K = w.size(1), M = TM;
    get<1>(sa) = TM;
    get<2>(sa) = (int64_t)TM * K;
    get<1>(sd) = (int64_t)TM * L;
    get<2>(sd) = TM;
  } else {
    // Batch l multiplies K columns [l*K/L, (l+1)*K/L) and writes its own FP32 partial for the split-K sum.
    L = splits, M = w.size(0), K = w.size(1) / L;
    get<0>(sa) = w.stride(0);
    get<2>(sa) = K;
    get<2>(sb) = K;
    get<1>(sd) = M;
    get<2>(sd) = (int64_t)M * N;
  }
  cutlass::KernelHardwareInfo hw;
  hw.device_id = x.get_device();
  hw.sm_count = sms;
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, L},
      {(cutlass::bfloat16_t const*)w.data_ptr(), sa, (cutlass::bfloat16_t const*)x.data_ptr(), sb},
      {{1.f, 0.f}, nullptr, sd, (ED*)d.data_ptr(), sd}, hw};
  Gemm gemm;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(Gemm::get_workspace_size(args) == 0, "CUTLASS GEMM needs a workspace");
  TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "CUTLASS GEMM cannot run this shape");
  TORCH_CHECK(gemm.initialize(args, nullptr, stream) == cutlass::Status::kSuccess, "CUTLASS GEMM init failed");
  TORCH_CHECK(gemm.run(stream, nullptr, true) == cutlass::Status::kSuccess, "CUTLASS GEMM launch failed");
}
"""

CL_SUM_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

// Sums S FP32 partials [S, m, H*n] and the H halves (router hi and lo) into out [m, n].
template <typename OT, int S, int H>
__global__ void splitk_sum_k(const float* __restrict__ p, OT* __restrict__ out, int m, int n) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= (int64_t)m * n) return;
  int t = i / n, j = i % n, w = n * H;
  // All partial loads issue before the first add, so their latencies overlap.
  float4 v[S * H];
#pragma unroll
  for (int r = 0; r < S * H; ++r) v[r] = __ldcg((const float4*)(p + ((int64_t)(r / H) * m + t) * w + (r % H) * n + j));
  float4 acc = v[0];
#pragma unroll
  for (int r = 1; r < S * H; ++r) { acc.x += v[r].x; acc.y += v[r].y; acc.z += v[r].z; acc.w += v[r].w; }
  if constexpr (sizeof(OT) == 4) {
    *(float4*)(out + i) = acc;
  } else {
    __nv_bfloat162 a = __floats2bfloat162_rn(acc.x, acc.y), b = __floats2bfloat162_rn(acc.z, acc.w);
    *(uint2*)(out + i) = make_uint2(*(uint32_t*)&a, *(uint32_t*)&b);
  }
}

void splitk_sum(torch::Tensor part, torch::Tensor out, int64_t halves) {
  int64_t threads = out.numel() / 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((threads + 127) / 128);
  cfg.blockDim = dim3(128);
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  TORCH_CHECK(part.size(0) == 4 && halves == 2 && out.scalar_type() == at::kFloat, "only the router split-K sum is built");
  cudaLaunchKernelEx(&cfg, splitk_sum_k<float, 4, 2>, (const float*)part.data_ptr(), (float*)out.data_ptr(),
                     (int)out.size(0), (int)out.size(1));
}
"""

# CUTLASS variants (TM, TN, TK, COOP, PANEL, SPLITS) read M-major TM-row weight panels or write FP32 split-K partials.
CL_VARIANTS = [
    (64, 64, 128, False, True, 1),
    (128, 64, 64, True, True, 1),
    (64, 64, 128, False, False, 4),
]

# cmg variants (T, WK, NS, MINB) set token groups of 8, warps per 16-row group, ring stages, blocks per SM.
CMG_VARIANTS = [
    (1, 16, 2, 2),
    (2, 16, 2, 2),
    (2, 8, 2, 4),
]

# ocm variants (T, TR, MINB, ECAP) set token groups, 16-row tiles per CTA, blocks per SM and inline records.
OCM_VARIANTS = [
    (1, 2, 2, 8),
    (2, 2, 2, 8),
]

# xr variants (T, NW, C, KW) set token groups, 16-row tiles per CTA, the K split and warps per tile.
XR_VARIANTS = [
    (2, 4, 2, 4),
    (4, 4, 2, 4),
    (4, 4, 1, 4),
]

LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <memory>

#define CK(x) do { cublasStatus_t s_ = (x); TORCH_CHECK(s_ == CUBLAS_STATUS_SUCCESS, #x " failed: ", (int)s_); } while (0)

static cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) CK(cublasLtCreate(&h));
  return h;
}

// Column-major D[n, m] = W[n, k] * X[m, k]^T, which is the row-major out[m, n] = x @ W^T.
struct Prob {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  Prob(int64_t m, int64_t n, int64_t k) {
    CK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CK(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k));
    CK(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k));
    CK(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n));
  }
  ~Prob() {
    cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(c);
    cublasLtMatmulDescDestroy(op);
  }
};

// Rebuilds an algo from (id, tile, stages, split-K, reduction, swizzle, custom, inner, cluster); empty when it does not apply.
torch::Tensor lt_build(int64_t m, int64_t n, int64_t k, torch::Tensor row_t, int64_t ws_max) {
  Prob p(m, n, k);
  const int64_t* row = row_t.contiguous().data_ptr<int64_t>();
  cublasLtMatmulAlgo_t algo;
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             (int)row[0], &algo) != CUBLAS_STATUS_SUCCESS)
    return torch::Tensor();
  uint32_t tile = row[1], stages = row[2], splitk = row[3], red = row[4], swz = row[5], custom = row[6];
  uint16_t cluster = row[8];
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom, sizeof(custom));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster));
  cublasLtMatmulHeuristicResult_t r;
  if (cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.a, p.b, p.c, p.c, &algo, &r) != CUBLAS_STATUS_SUCCESS ||
      r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > (size_t)ws_max)
    return torch::Tensor();
  auto raw = torch::empty({(int64_t)sizeof(algo)}, torch::kUInt8);
  std::memcpy(raw.data_ptr<uint8_t>(), &algo, sizeof(algo));
  return raw;
}

void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor raw, torch::Tensor ws) {
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  // Descriptors only depend on the shape, so the last one is reused across calls of the same shape.
  static std::unique_ptr<Prob> prob;
  static int64_t key[3] = {-1, -1, -1};
  if (!prob || key[0] != m || key[1] != n || key[2] != k) {
    prob.reset(new Prob(m, n, k));
    key[0] = m, key[1] = n, key[2] = k;
  }
  cublasLtMatmulAlgo_t algo;
  std::memcpy(&algo, raw.data_ptr<uint8_t>(), sizeof(algo));
  const float alpha = 1.f, beta = 0.f;
  CK(cublasLtMatmul(lt_handle(), prob->op, &alpha, w.data_ptr(), prob->a, x.data_ptr(), prob->b, &beta, out.data_ptr(),
                    prob->c, out.data_ptr(), prob->c, &algo, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()));
}
"""

# cuBLASLt configs (id, tile, stages, split-K, reduction, swizzle, custom, inner, cluster) found faster for exact (layer, m).
LT_CONFIGS = {
    ("qkv_gate", 128): (66, 92, 35, 1, 0, 0, 0, 0, 2),
    ("qkv_gate", 256): (66, 124, 35, 1, 0, 0, 0, 0, 2),
}
LT_WORKSPACE = 4 << 20

KB200, KB160, KB110 = 204800, 163840, 112640
# Each plan entry is (largest m, kernel, variant, smem budget, x ring depth), and larger m uses the "blas" kind.
try:
    # SGLang's BF16 dispatch picks its split-K GEMM, Hopper GEMV or CuTe GEMM where they beat cuBLAS.
    from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
except ImportError:
    _bf16_gemm_dispatch_impl = None

PLANS = {
    "qkv_gate": [(8, "crg", 0, 0, 0), (16, "crg", 2, 0, 0), (32, "wg", 2, KB200, 16)],
    "o": [(1, "gemv", 1, 0, 0), (8, "ocm", 0, 0, 0), (16, "ocm", 1, 0, 0)],
    "pooler": [(8, "cmg", 0, 0, 0), (16, "xr", 0, KB160, 0), (32, "xr", 1, KB200, 0), (112, "blas", 0, 0, 0), (128, "cl", 0, 0, 0),
               (160, "blas", 0, 0, 0), (256, "cl", 1, 0, 0)],
    "unpooler": [(1, "gemv", 2, 0, 0), (8, "rg", 1, 0, 0), (16, "cmg", 2, 0, 0), (32, "xr", 2, KB200, 0),
                 (112, "blas", 0, 0, 0), (128, "cl", 1, 0, 0)],
    "router": [(1, "gemv", 3, 0, 0), (8, "mma", 0, KB110, 0), (16, "mma", 1, KB110, 0), (32, "wg", 5, KB110, 16),
               (112, "wg", 3, KB110, 4), (256, "cl", 2, 0, 0), (448, "wg", 3, KB110, 4), (1 << 30, "hilo", 0, 0, 0)],
}

# Separate final ranges prevent conflicts with plans for smaller token counts.
CL_POOLER_VID = len(CL_VARIANTS)
CL_VARIANTS.append((128, 64, 64, False, True, 1))
PLANS["pooler"][-2:] = [(240, "blas", 0, 0, 0), (256, "cl", CL_POOLER_VID, 0, 0)]

# The rk kernel runs the router from 2 to this many tokens, where it beats the planned kernels.
RK_MAX_TOKENS = 64

# The decode layer sets this flag, because PDL overlap there lets these plans beat cuBLAS.
LAYER_MODE = False
# The fused pooler kernel adds ROUTER_RR router rows to each 64-row pooler group, for these wgmma variants.
ROUTER_RR, FUSED_VIDS = 4, (2, 4, 6)
# The fused crg pooler prepends 32 router tiles of 8 rows each, for these one-row-tile crg variants.
FUSED_CRG = (1,)
if LAYER_MODE:
    PLANS["o"] = [(1, "gemv", 1, 0, 0), (8, "rg", 2, 0, 0), (16, "wg", 0, KB200, 16), (32, "wg", 1, KB200, 16), (128, "wg", 7, KB200, 6)]
    PLANS["unpooler"][-2:] = [(128, "wg", 7, KB200, 6)]
    # The fused router needs the wgmma and crg pooler plans up to 128 tokens.
    PLANS["pooler"] = [(8, "crg", 1, 0, 0), (16, "wg", 6, KB200, 16), (32, "wg", 2, KB200, 16), (112, "blas", 0, 0, 0),
                       (128, "wg", 4, KB200, 6), (160, "blas", 0, 0, 0), (256, "cl", 1, 0, 0)]

RUN_MMA = ("void run_mma(int64_t vid, torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t ld_rg,"
           " int64_t budget)")
RUN_GEMV = "void run_gemv(int64_t vid, torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t N)"
RUN_RG = "void run_rg(int64_t vid, torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t N)"
RUN_CRG = ("void run_crg(int64_t vid, torch::Tensor blocks, torch::Tensor eoff, torch::Tensor eidx, torch::Tensor eval,"
           " int64_t base, torch::Tensor x, torch::Tensor out, int64_t N)")
RUN_WG = ("void run_wg(int64_t vid, torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t ld_rg,"
          " int64_t budget, int64_t xdepth)")
RUN_CRGR = ("void run_crgr(int64_t vid, torch::Tensor blocks, torch::Tensor eoff, torch::Tensor eidx, torch::Tensor eval,"
            " int64_t base, torch::Tensor rwp, torch::Tensor x, torch::Tensor out, torch::Tensor rout, int64_t N)")
RUN_CMG = ("void run_cmg(int64_t vid, torch::Tensor wq, torch::Tensor wrec, int64_t ecap, torch::Tensor x, torch::Tensor out,"
           " int64_t eb)")
RUN_OCM = "void run_ocm(int64_t vid, torch::Tensor wq, torch::Tensor exc, torch::Tensor x, torch::Tensor out, int64_t eb)"
RUN_RK = "void run_rk(torch::Tensor wp, torch::Tensor x, torch::Tensor out)"
RUN_XR = ("void run_xr(int64_t vid, torch::Tensor wq, torch::Tensor exc, torch::Tensor x, torch::Tensor out, int64_t eb,"
          " int64_t budget)")
RUN_WGR = ("void run_wgr(int64_t vid, torch::Tensor wp, torch::Tensor rwp, torch::Tensor x, torch::Tensor out,"
           " torch::Tensor rout, int64_t N, int64_t ld_rg, int64_t budget, int64_t xdepth)")

_ext = None


def _build():
    global _ext
    if _ext is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        targs = lambda var: ", ".join(str(v).lower() for v in var)
        mma_cases = "\n".join(f"  if (vid == {i}) return launch_mma<{targs(v)}>(wp, x, out, N, ld_rg, budget);"
                              for i, v in enumerate(MMA_VARIANTS))
        crgr_cases = "\n".join(f"  if (vid == {i}) return launch_crg<{targs(v)}>(blocks, eoff, eidx, eval, base, x, out, N,"
                               " (const uint4*)rwp.data_ptr(), rout.data_ptr<float>(), (int)(rout.size(1) / 8));"
                               for i, v in enumerate(CRG_VARIANTS) if i in FUSED_CRG)
        wg_cases = "\n".join(f"  if (vid == {i}) return launch_wg<{targs(v)}, 0>(wp, x, out, N, ld_rg, budget, xdepth,"
                             " nullptr, nullptr);" for i, v in enumerate(WG_VARIANTS))
        ocm_cases = "\n".join(f"  if (vid == {i}) return launch_ocm<{targs(v)}>(wq, exc, x, out, eb);"
                              for i, v in enumerate(OCM_VARIANTS))
        cmg_cases = "\n".join(f"  if (vid == {i}) return launch_cmg<{targs(v)}>(wq, wrec, ecap, x, out, eb);"
                              for i, v in enumerate(CMG_VARIANTS))
        xr_cases = "\n".join(f"  if (vid == {i}) return launch_xr<{targs(v)}>(wq, exc, x, out, eb, budget);"
                             for i, v in enumerate(XR_VARIANTS))
        wgr_cases = "\n".join(f"  if (vid == {i}) return launch_wg<{targs(v)}, {ROUTER_RR}>(wp, x, out, N, ld_rg, budget, xdepth,"
                              " (const __nv_bfloat16*)rwp.data_ptr(), rout.data_ptr<float>());" for i, v in enumerate(WG_VARIANTS)
                              if i in FUSED_VIDS)
        gemv_cases = "\n".join(f"  if (vid == {i}) return launch_gemv<{'float' if v[0] == 'f32' else '__nv_bfloat16'}, "
                               f"{v[1]}, {v[2]}, {v[3]}>(w, x, out, N);" for i, v in enumerate(GEMV_VARIANTS))
        rg_cases = "\n".join(f"  if (vid == {i}) return launch_rg<{targs(v)}>(wp, x, out, N);" for i, v in enumerate(RG_VARIANTS))
        crg_cases = "\n".join(f"  if (vid == {i}) return launch_crg<{targs(v)}>(blocks, eoff, eidx, eval, base, x, out, N);"
                              for i, v in enumerate(CRG_VARIANTS))
        defs = _wgmma_defs([v[1] for v in WG_VARIANTS]) + "\n" + _load_defs([v[0] * v[2] for v in CRG_VARIANTS])
        src = (CUDA_SRC.replace("WGMMA_DEFS", defs)
               + RUN_CRG + " {\n" + crg_cases + "\n  TORCH_CHECK(false, \"unknown crg variant\");\n}\n"
               + RUN_RG + " {\n" + rg_cases + "\n  TORCH_CHECK(false, \"unknown rg variant\");\n}\n"
               + RUN_GEMV + " {\n" + gemv_cases + "\n  TORCH_CHECK(false, \"unknown GEMV variant\");\n}\n"
               + RUN_MMA + " {\n" + mma_cases + "\n  TORCH_CHECK(false, \"unknown mma variant\");\n}\n"
               + RUN_WG + " {\n" + wg_cases + "\n  TORCH_CHECK(false, \"unknown wgmma variant\");\n}\n"
               + RUN_CRGR + " {\n" + crgr_cases + "\n  TORCH_CHECK(false, \"unknown fused router crg variant\");\n}\n"
               + RUN_WGR + " {\n" + wgr_cases + "\n  TORCH_CHECK(false, \"unknown fused router variant\");\n}\n"
               + RUN_CMG + " {\n" + cmg_cases + "\n  TORCH_CHECK(false, \"unknown cmg variant\");\n}\n"
               + RUN_OCM + " {\n" + ocm_cases + "\n  TORCH_CHECK(false, \"unknown ocm variant\");\n}\n"
               + RUN_XR + " {\n" + xr_cases + "\n  TORCH_CHECK(false, \"unknown xr variant\");\n}\n")
        _ext = load_inline("muse_bf16_proj_v6", cpp_sources=";\n".join([RUN_GEMV, RUN_RG, RUN_CRG, RUN_MMA, RUN_WG, RUN_WGR, RUN_CRGR, RUN_CMG, RUN_OCM,
                                                                         RUN_RK, RUN_XR, "int64_t rk_clusters()", ""]),
                           cuda_sources=src, functions=["run_gemv", "run_rg", "run_crg", "run_mma", "run_wg", "run_wgr", "run_crgr", "run_cmg", "run_ocm",
                                                        "run_rk", "run_xr", "rk_clusters"],
                           extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false", "-std=c++20",
                                              f"-DPROJ_PDL={int(LAYER_MODE)}"], verbose=False)
    return _ext


_rg_rul_ext = None


def _build_rg_rul():
    global _rg_rul_ext
    if _rg_rul_ext is None:
        start = CUDA_SRC.index("// A cluster splits K over 16*RT rows")
        end = CUDA_SRC.index("// Cluster c of Q owns router units", start)
        signature = RUN_RG.replace("run_rg(", "run_rg_rul(")
        params = ", ".join(str(value).lower() for value in RG_VARIANTS[1])
        src = CUDA_SRC.split("WGMMA_DEFS", 1)[0] + CUDA_SRC[start:end]
        src += signature + f" {{ launch_rg<{params}>(wp, x, out, N); }}\n"
        _rg_rul_ext = load_inline("muse_bf16_proj_rg_rul", cpp_sources=signature + ";", cuda_sources=src,
                                  functions=["run_rg_rul"], extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false",
                                  "-std=c++20", "-Xptxas=--register-usage-level=10"], verbose=False)
    return _rg_rul_ext


_cl_ext = None
_lt_ext = None


def _build_lt():
    """Compile the cuBLASLt wrapper, which needs no CUDA source and links libcublasLt."""
    global _lt_ext
    if _lt_ext is None:
        _lt_ext = load_inline("muse_bf16_proj_lt", cpp_sources=LT_SRC, functions=["lt_build", "lt_run"], with_cuda=True,
                              extra_ldflags=["-lcublasLt"], verbose=False)
    return _lt_ext


def _build_cl():
    """Compile one CUTLASS translation unit per variant so that ninja builds them in parallel."""
    global _cl_ext
    if _cl_ext is None:
        # Local imports keep this section self-contained when tools/build_layer.py splices it into the decode layer.
        import importlib.util
        import tempfile
        from torch.utils.cpp_extension import load
        # The judge image ships CUTLASS headers inside the flashinfer package.
        root = importlib.util.find_spec("flashinfer").submodule_search_locations[0]
        inc = os.path.join(root, "data", "cutlass", "include")
        tmp = tempfile.mkdtemp(prefix="muse_bf16_proj_cl")
        sig = "void run_cl_{i}(torch::Tensor w, torch::Tensor x, torch::Tensor d, int64_t splits)"
        srcs = []
        for i, (tm, tn, tk, coop, panel, splits) in enumerate(CL_VARIANTS):
            targs = ", ".join(str(v).lower() for v in (tm, tn, tk, coop, panel, splits > 1))
            srcs.append(os.path.join(tmp, f"cl{i}.cu"))
            with open(srcs[-1], "w") as f:
                f.write(CL_SRC + f"{sig.format(i=i)} {{ run_cl_t<{targs}>(w, x, d, splits); }}\n")
        cases = "\n".join(f"  if (vid == {i}) return run_cl_{i}(w, x, d, splits);" for i in range(len(CL_VARIANTS)))
        srcs.append(os.path.join(tmp, "cl_sum.cu"))
        with open(srcs[-1], "w") as f:
            f.write(CL_SUM_SRC + "".join(sig.format(i=i) + ";\n" for i in range(len(CL_VARIANTS)))
                    + "void run_cl(int64_t vid, torch::Tensor w, torch::Tensor x, torch::Tensor d, int64_t splits) {\n"
                    + cases + '\n  TORCH_CHECK(false, "unknown CUTLASS variant");\n}\n')
        srcs.append(os.path.join(tmp, "cl_bind.cpp"))
        with open(srcs[-1], "w") as f:
            f.write("#include <torch/extension.h>\nvoid splitk_sum(torch::Tensor part, torch::Tensor out, int64_t halves);\n"
                    "void run_cl(int64_t vid, torch::Tensor w, torch::Tensor x, torch::Tensor d, int64_t splits);\n"
                    'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n  m.def("run_cl", &run_cl);\n  m.def("splitk_sum", &splitk_sum);\n}\n')
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _cl_ext = load("muse_bf16_proj_cl", srcs, extra_include_paths=[inc], verbose=False,
                       extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false", "-std=c++20", "--expt-relaxed-constexpr", "-DNDEBUG",
                                          "-DCUTLASS_ENABLE_GDC_FOR_SM90", "-diag-suppress=2908"])
    return _cl_ext


def _geom(kind, vid):
    """Returns rows per CTA, x columns per stage and weight columns per stage of a variant."""
    if kind == "rg":
        return 16 * RG_VARIANTS[vid][0], 0, 0
    if kind == "mma":
        rt, _, kbx, xrep = MMA_VARIANTS[vid][:4]
        return 16 * rt, 256 * kbx, 256 * kbx * xrep
    wgr, _, kb, xrep = WG_VARIANTS[vid][:4]
    return 64 * wgr, 64 * kb, 64 * kb * xrep


def _wgmma_defs(ns):
    """Emit one warpgroup mma wrapper per token width N, accumulating into N/2 floats per thread."""
    out = ["template <int N> DEV void wgmma_n(float* d, uint64_t da, uint64_t db);"]
    for n in sorted(set(ns)):
        regs = ", ".join(f"%{i}" for i in range(n // 2))
        ops = ", ".join(f'"+f"(d[{i}])' for i in range(n // 2))
        out.append(
            f"template <> DEV void wgmma_n<{n}>(float* d, uint64_t da, uint64_t db) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n // 2 + 2}, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f'               : {ops} : "l"(da), "l"(db), "r"(1));\n}}')
    return "\n".join(out)


def _load_defs(counts):
    """Emit one inline-asm block per batch size so every weight load of a batch issues before any math uses it."""
    out = []
    for n in sorted(set(counts)):
        body = []
        for j in range(n):
            body.append(f"ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {{%{4*j},%{4*j+1},%{4*j+2},%{4*j+3}}}, [%{6*n}+{768*j}], %{6*n+2};")
            body.append(f"ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {{%{4*n+2*j},%{4*n+2*j+1}}}, [%{6*n+1}+{768*j}], %{6*n+2};")
        outs = ", ".join([f'"=r"(lo[{j}].{c})' for j in range(n) for c in "xyzw"] + [f'"=r"(nw[{j}].{c})' for j in range(n) for c in "xy"])
        out.append(f"template <> DEV void ldcomp<{n}>(const uint4* lp, const uint2* np, uint64_t pol, uint4* lo, uint2* nw) {{\n"
                   f'  asm volatile("' + "\\n".join(body) + f'" : {outs} : "l"(lp), "l"(np), "l"(pol));\n}}')
    return "template <int N> DEV void ldcomp(const uint4* lp, const uint2* np, uint64_t pol, uint4* lo, uint2* nw);\n" + "\n".join(out)


def _pack_mma(w, rows, kcw):
    """Reorder W [N, Kw] as [K stage][row group][32-column block][16-row tile][lane][32 bytes of mma A fragments]."""
    n, kw = w.shape
    v = w.view(n // rows, rows // 16, 2, 8, kw // kcw, kcw // 32, 4, 2, 2, 2)
    return v.permute(4, 0, 5, 1, 3, 6, 7, 8, 2, 9).contiguous().view(-1)


def _pack_wg(w, rows, kcw):
    """Reorder W [N, Kw] as [K stage][row group][64-column block][64-row tile][128-byte swizzled 64 x 64 tile]."""
    n, kw = w.shape
    v = w.view(n // rows, rows // 64, 64, kw // kcw, kcw // 64, 8, 8)
    v = v.permute(3, 0, 4, 1, 2, 5, 6)
    r = torch.arange(64, device=w.device).view(64, 1)
    src_chunk = torch.arange(8, device=w.device).view(1, 8) ^ (r % 8)
    v = torch.gather(v, 5, src_chunk.view(1, 1, 1, 1, 64, 8, 1).expand(v.shape))
    return v.contiguous().view(-1)


def _pack_rg(w, rows, _):
    """Reorder W [N, K] as [16*RT-row group][k32 block][16-row tile][fragment half][lane][8 elements] for rg_kernel."""
    n, k = w.shape
    v = w.view(n // rows, rows // 16, 2, 8, k // 32, 4, 2, 2, 2)
    return v.permute(0, 4, 1, 6, 3, 5, 7, 2, 8).contiguous().view(-1)


def _pack_crg(w, rows):
    """Exception records keep the compressed BF16 format lossless."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    expo = (bits >> 7) & 0xFF
    cs = torch.cumsum(torch.bincount(expo.flatten(), minlength=256), 0)
    cover = cs[15:] - torch.cat([cs.new_zeros(1), cs[:-16]])
    lo_e = int(torch.argmax(cover))
    code = expo - lo_e
    exc = (code < 0) | (code > 15)
    code = torch.where(exc, torch.zeros_like(code), code)
    # An offset bit in each low byte lets the decoder keep windows with odd bases.
    lo = (bits & 0x7F) | ((code & 1) << 7)
    field = ((bits >> 8) & 0x80) | (code >> 1)
    order = (0, 4, 1, 3, 5, 6, 7, 2, 8)
    lo_p = lo.view(n // rows, rows // 16, 2, 8, k // 32, 4, 2, 2, 2).permute(*order).reshape(-1, 16)
    c_p = field.view(n // rows, rows // 16, 2, 8, k // 32, 4, 2, 2, 2).permute(*order).reshape(-1, 2, 4, 2).long()
    shifts = (torch.arange(4, device=w.device) * 4).view(1, 1, 4)
    fw = (c_p[..., 0] << 8) | (c_p[..., 1] << 24)
    words = (((fw >> shifts) | (fw << (32 - shifts))) & 0xFFFFFFFF).sum(-1)
    nib = (words - (words >= 2**31).long() * 2**32).to(torch.int32)
    r, c = exc.nonzero(as_tuple=True)
    d = (bits[r, c] & 0x807F) | (lo_e << 7)
    val = (bits[r, c].long() | (d.long() << 16))
    val = (val - (val >= 2**31).long() * 2**32).to(torch.int32)
    off = torch.zeros(n // rows + 1, dtype=torch.int32, device=w.device)
    off[1:] = torch.cumsum(torch.bincount(r // rows, minlength=n // rows), 0)
    blocks = torch.cat([lo_p.to(torch.uint8).view(-1, 512), nib.contiguous().view(torch.uint8).view(-1, 256)], dim=1)
    return {"blocks": blocks.contiguous(), "eoff": off,
            "eidx": (((r % rows) << 16) | c).to(torch.int32).contiguous(), "eval": val.contiguous(),
            "base": (lo_e << 7) | (lo_e << 23)}


def _pack_cmg(w):
    """Compress BF16 W losslessly into per-lane 12-bit mma A fragments plus the exact bits of out-of-window weights."""
    n, k = w.shape
    c = k // 64
    # Lane (g, q) holds rows g and g + 8 over columns 16q..16q+15 of each chunk, in A fragment order.
    v = w.view(n // 16, 2, 8, c, 4, 2, 2, 2, 2).permute(0, 3, 2, 4, 5, 6, 7, 1, 8).contiguous()
    bits = v.view(torch.int16).long() & 0xFFFF
    hexp = (bits >> 8) & 0x7F
    # The high byte's 7 exponent bits store a 3-bit offset from the base of the densest 8-value window.
    cnt = torch.cumsum(torch.bincount(hexp.flatten(), minlength=128), 0)
    base = int(torch.argmax(cnt[7:] - torch.cat([cnt.new_zeros(1), cnt[:-8]])))
    code = hexp - base
    exc = (code < 0) | (code > 7)
    c3 = code & 7
    field = ((bits >> 15) << 7) | c3
    dbits = ((((bits >> 15) << 7) | (base + c3)) << 8) | (bits & 0xFF)
    # Pair p of each 8-value fragment stores its two fields at bits 8 and 24, rotated right by 4p.
    f = field.view(-1, 4, 2)
    fw = (f[..., 0] << 8) | (f[..., 1] << 24)
    r = (torch.arange(4, device=w.device) * 4).view(1, 4)
    words = (((fw >> r) | (fw << (32 - r))) & 0xFFFFFFFF).sum(1)
    nib = (words - (words >= 2**31).long() * 2**32).to(torch.int32).view(n // 16, c, 32, 4)
    lo = (bits & 0xFF).to(torch.uint8).view(n // 16, c, 32, 2, 16)
    blocks = torch.stack([lo[:, :, :, 0], lo[:, :, :, 1], nib.view(torch.uint8).view(n // 16, c, 32, 16)], dim=2)
    idx = exc.view(-1).nonzero().flatten()
    rgi, ci, g, q, h, pp, jb, ja, e = torch.unravel_index(idx, exc.shape)
    col = ci * 64 + q * 16 + h * 8 + pp * 4 + jb * 2 + e
    # Each record keeps the exact BF16 bits of the true weight (low half) and of its decoded placeholder (high half).
    tv = bits.view(-1)[idx] | (dbits.view(-1)[idx] << 16)
    tv = (tv - (tv >= 2**31).long() * 2**32).to(torch.int32)
    key = rgi * c + ci
    order = torch.argsort(key, stable=True)
    rec = torch.stack([(((ja * 8 + g) << 16) | col)[order].to(torch.int32), tv[order]], 1)
    off = torch.zeros(n // 16 * c + 1, dtype=torch.int32, device=w.device)
    off[1:] = torch.cumsum(torch.bincount(key, minlength=n // 16 * c), 0)
    return {"wq": blocks.contiguous().view(-1), "exc": rec.contiguous(), "eoff": off, "eb": (base << 8) | (base << 24)}


def _warp_table(rec, wid, nw):
    """Place records [E, 2] in fixed per-warp slots [nw, ecap, 2], keeping their order, after a sentinel fill."""
    cnt = torch.bincount(wid, minlength=nw)
    ecap = max(int(cnt.max()) if wid.numel() else 0, 1)
    order = torch.argsort(wid, stable=True)
    ws = wid[order]
    slot = torch.arange(ws.numel(), device=wid.device) - (torch.cumsum(cnt, 0) - cnt)[ws]
    tab = torch.tensor([-1, 0], dtype=torch.int32, device=wid.device).repeat(nw, ecap, 1)
    tab[ws, slot] = rec[order]
    return tab.contiguous(), ecap


def _cmg_table(p, n, k, wk):
    """Group cmg exception records by the warp that owns their 64-column chunk."""
    c, dev = k // 64, p["exc"].device
    key = torch.searchsorted(p["eoff"].long(), torch.arange(p["exc"].shape[0], device=dev), right=True) - 1
    starts = torch.arange(wk, device=dev) * c // wk
    wid = (key // c) * wk + torch.searchsorted(starts, key % c, right=True) - 1
    return _warp_table(p["exc"], wid, n // 16 * wk)


def _pack_ocm(w, tr, ecap):
    """Lay out cmg blocks as one region per (CTA, chunk): tr tiles, a header and ecap exception records."""
    p = _pack_cmg(w)
    n, k = w.shape
    c = k // 64
    tiles = p["wq"].view(n // 16 // tr, tr, c, 1536).transpose(1, 2).reshape(-1, tr * 1536)
    e, dev = p["exc"].shape[0], w.device
    key = torch.searchsorted(p["eoff"].long(), torch.arange(e, device=dev), right=True) - 1
    rg, ch = key // c, key % c
    rec = p["exc"].clone()
    # Each record keeps its row within the CTA's 16*tr rows in the high half of its first word.
    rec[:, 0] = ((((rg % tr) * 16 + (rec[:, 0].long() >> 16)) << 16) | (rec[:, 0].long() & 0xFFFF)).int()
    rec = rec[torch.argsort((rg // tr) * c * tr + ch * tr + rg % tr, stable=True)].contiguous()
    groups = n // 16 // tr * c
    cnt = torch.bincount((rg // tr) * c + ch, minlength=groups)
    off = torch.cumsum(cnt, 0) - cnt
    hdr = torch.stack([cnt, off, torch.zeros_like(cnt), torch.zeros_like(cnt)], 1).int()
    j = torch.arange(ecap, device=dev)
    recs = rec[(off[:, None] + j).clamp(max=max(e - 1, 0))] if e else torch.zeros(groups, ecap, 2, dtype=torch.int32, device=dev)
    recs = torch.where((j < cnt[:, None])[..., None], recs, torch.zeros_like(recs))
    region = torch.cat([tiles, hdr.view(torch.uint8), recs.reshape(groups, -1).view(torch.uint8)], 1)
    return {"wq": region.contiguous().view(-1), "exc": rec, "eb": p["eb"]}


def _pack_xr(w, split, nw, kw):
    """Reorder the cmg tiles into xr stages and turn each out-of-window weight into an exact fragment patch."""
    p = _pack_cmg(w)
    n, k = w.shape
    ch = k // 64
    nc = ch // split
    e, dev = p["exc"].shape[0], w.device
    tile = (torch.searchsorted(p["eoff"].long(), torch.arange(e, device=dev), right=True) - 1) // ch
    r, col = p["exc"][:, 0].long() >> 16, p["exc"][:, 0].long() & 0xFFFF
    cc = col % 64
    # The cmg layout gives lane (g, q) its 32 chunk values in the order (h, pp, jb, ja, e).
    v = ((cc >> 3) & 1) * 16 + ((cc >> 2) & 1) * 8 + ((cc >> 1) & 1) * 4 + (r >> 3) * 2 + (cc & 1)
    lane = (r & 7) * 4 + (cc >> 4)
    lc = (col // 64) % nc
    stream = (tile * split + (col // 64) // nc) * kw + lc % kw
    recx = (lc << 16) | (lane << 8) | ((v >> 1) << 1) | (v & 1)
    order = torch.argsort(stream * ch + lc, stable=True)
    stream = stream[order]
    cnt = torch.bincount(stream, minlength=n // 16 * split * kw)
    # Unused slots of each stream hold chunk 0x7FFF, which no real chunk index reaches.
    sc = max(32, (int(cnt.max()) + 31) // 32 * 32) if e else 32
    slot = torch.arange(e, device=dev) - (torch.cumsum(cnt, 0) - cnt)[stream]
    rec = torch.zeros(n // 16 * split * kw * sc, 2, dtype=torch.int64, device=dev)
    rec[:, 0] = 0x7FFF << 16
    rec[stream * sc + slot, 0] = recx[order]
    rec[stream * sc + slot, 1] = p["exc"][:, 1].long()[order] & 0xFFFF
    # Stage j of rank r holds chunk r * nc + j of all nw tiles of the row group.
    wq = p["wq"].view(n // 16 // nw, nw, split, nc, 1536).permute(0, 2, 3, 1, 4).contiguous().view(-1)
    return {"wq": wq, "exc": rec.to(torch.int32).contiguous(), "eb": p["eb"]}


def _router_cat(w, kcx):
    """Split FP32 W into BF16 hi + lo and interleave them per kcx-column chunk so one x tile serves both."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    n, k = w.shape
    return torch.stack([hi.view(n, k // kcx, kcx), lo.view(n, k // kcx, kcx)], dim=2).reshape(n, 2 * k)


def _plan(layer, m):
    for plan in PLANS[layer]:
        if m <= plan[0]:
            return plan[1:]
    return ("blas", 0, 0, 0)


def prepare(weights: Weights):
    import threading
    cl = threading.Thread(target=_build_cl)
    lt = threading.Thread(target=_build_lt)
    cl.start()
    lt.start()
    ext = _build()
    cl.join()
    lt.join()
    state = {"ext": ext, "rg_rul": _build_rg_rul(), "cl": _build_cl(), "lt_ext": _build_lt(), "packed": {},
             "dense": {k: v.contiguous() for k, v in weights.items() if k != "router"}}
    state["dense"]["router"] = weights["router"].contiguous()
    # Each cuBLASLt config is rebuilt and checked here; a shape whose config does not apply keeps the blas path.
    state["lt"], state["lt_ws"] = {}, torch.empty(LT_WORKSPACE, dtype=torch.uint8, device="cuda")
    for (layer, m), row in LT_CONFIGS.items():
        n, k = weights[layer].shape
        raw = _build_lt().lt_build(m, n, k, torch.tensor(row, dtype=torch.int64), LT_WORKSPACE)
        if raw is not None and raw.numel():
            state["lt"][(layer, m)] = raw
    for layer, plans in PLANS.items():
        for _, kind, vid, _, _ in plans:
            if kind in ("blas", "gemv", "hilo"):
                continue
            if kind == "cmg":
                if ("cmg", layer) not in state["packed"]:
                    state["packed"][("cmg", layer)] = _pack_cmg(weights[layer])
                p, wk = state["packed"][("cmg", layer)], CMG_VARIANTS[vid][1]
                if ("wrec", wk) not in p:
                    p[("wrec", wk)] = _cmg_table(p, *weights[layer].shape, wk)
                continue
            if kind == "xr":
                key = ("xr", layer, *XR_VARIANTS[vid][1:])
                if key not in state["packed"]:
                    state["packed"][key] = _pack_xr(weights[layer], key[3], key[2], key[4])
                continue
            if kind == "ocm":
                key = ("ocm", layer, OCM_VARIANTS[vid][1], OCM_VARIANTS[vid][3])
                if key not in state["packed"]:
                    state["packed"][key] = _pack_ocm(weights[layer], key[2], key[3])
                continue
            if kind == "cl":
                tm, _, _, _, panel, _ = CL_VARIANTS[vid]
                key = ("cl", layer, tm if panel else 0)
                if key not in state["packed"]:
                    w = weights[layer]
                    if layer == "router":
                        hi = w.to(torch.bfloat16)
                        w = torch.cat([hi, (w - hi.float()).to(torch.bfloat16)])
                    state["packed"][key] = (w.view(w.shape[0] // tm, tm, -1).transpose(1, 2) if panel else w).contiguous()
                continue
            if kind == "crg":
                key = ("crg", layer, 16 * CRG_VARIANTS[vid][0])
                if key not in state["packed"]:
                    state["packed"][key] = _pack_crg(weights[layer], key[2])
                continue
            rows, kcx, kcw = _geom(kind, vid)
            key = (kind, layer, rows, kcx, kcw)
            if key not in state["packed"]:
                w = _router_cat(weights[layer], kcx) if layer == "router" else weights[layer]
                state["packed"][key] = {"mma": _pack_mma, "wg": _pack_wg, "rg": _pack_rg}[kind](w.contiguous(), rows, kcw)
    if LAYER_MODE:
        # This packs router hi/lo rows as [K stage][pooler row group][RR hi + RR lo rows][stage columns + 8 pad].
        for _, kind, vid, _, _ in PLANS["pooler"]:
            if kind == "wg" and vid in FUSED_VIDS:
                rows, kcx, _ = _geom(kind, vid)
                groups = weights["pooler"].shape[0] // rows
                w = weights["router"].float()
                hi = w.to(torch.bfloat16)
                lo = (w - hi.float()).to(torch.bfloat16)
                r = torch.stack([hi.view(groups, ROUTER_RR, -1, kcx), lo.view(groups, ROUTER_RR, -1, kcx)], dim=1)
                r = F.pad(r.view(groups, 2 * ROUTER_RR, -1, kcx).permute(2, 0, 1, 3), (0, 8))
                state["packed"][("router_fused", kcx)] = r.contiguous().view(-1)
    # Each router tile has 8 hi rows and then their 8 lo rows, packed in the rg fragment order.
    w = weights["router"].float()
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    tiles = torch.stack([hi.view(-1, 8, w.shape[1]), lo.view(-1, 8, w.shape[1])], dim=1).reshape(-1, w.shape[1])
    state["packed"]["router_crg"] = _pack_rg(tiles.contiguous(), 16, None)
    # GPUs with fewer than six 16-SM GPCs keep the older router plans, which need no large clusters.
    state["rk"] = ext.rk_clusters() >= 6
    torch.cuda.synchronize()
    return state


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x, cfg = data["x"].contiguous(), data["config"]
    layer, n, m = cfg["layer"], cfg["n"], x.shape[0]
    if layer == "router" and 1 < m <= RK_MAX_TOKENS and state["rk"]:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        state["ext"].run_rk(state["packed"]["router_crg"], x, out)
        return out
    kind, vid, budget, xdepth = _plan(layer, m)
    if kind == "blas":
        if (layer, m) in state["lt"]:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            state["lt_ext"].lt_run(x, state["dense"][layer][:n], out, state["lt"][(layer, m)], state["lt_ws"])
            return out
        if _bf16_gemm_dispatch_impl is not None and layer != "router":
            return _bf16_gemm_dispatch_impl(x, state["dense"][layer][:n], None)
        return F.linear(x, state["dense"][layer][:n])
    if kind == "hilo":
        # One BF16 GEMM over the cl plan's stacked hi and lo router rows gives both FP32 partial products.
        acc = torch.mm(x, state["packed"][("cl", "router", 0)].t(), out_dtype=torch.float32)
        return acc[:, :n] + acc[:, n:]
    if kind == "cmg":
        p = state["packed"][("cmg", layer)]
        wrec, ecap = p[("wrec", CMG_VARIANTS[vid][1])]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].run_cmg(vid, p["wq"], wrec, ecap, x, out, p["eb"])
        return out
    if kind == "xr":
        p = state["packed"][("xr", layer, *XR_VARIANTS[vid][1:])]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].run_xr(vid, p["wq"], p["exc"], x, out, p["eb"], budget)
        return out
    if kind == "ocm":
        p = state["packed"][("ocm", layer, OCM_VARIANTS[vid][1], OCM_VARIANTS[vid][3])]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].run_ocm(vid, p["wq"], p["exc"], x, out, p["eb"])
        return out
    if kind == "cl":
        tm, _, _, _, panel, splits = CL_VARIANTS[vid]
        w = state["packed"][("cl", layer, tm if panel else 0)]
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        if splits == 1:
            state["cl"].run_cl(vid, w, x, out, 1)
            return out
        part = torch.empty((splits, m, w.shape[0]), dtype=torch.float32, device=x.device)
        state["cl"].run_cl(vid, w, x, part, splits)
        state["cl"].splitk_sum(part, out, w.shape[0] // n)
        return out
    if kind == "crg":
        p = state["packed"][("crg", layer, 16 * CRG_VARIANTS[vid][0])]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].run_crg(vid, p["blocks"], p["eoff"], p["eidx"], p["eval"], p["base"], x, out, n)
        return out
    if kind == "gemv":
        out = torch.empty((m, n), dtype=state["dense"][layer].dtype, device=x.device)
        state["ext"].run_gemv(vid, state["dense"][layer], x, out, n)
        return out
    rows, kcx, kcw = _geom(kind, vid)
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    wp = state["packed"][(kind, layer, rows, kcx, kcw)]
    full_rows = 256 if layer == "router" else state["dense"][layer].shape[0]
    if kind == "rg":
        if layer == "unpooler" and vid == 1:
            state["rg_rul"].run_rg_rul(vid, wp, x, out, n)
        else:
            state["ext"].run_rg(vid, wp, x, out, n)
    elif kind == "mma":
        state["ext"].run_mma(vid, wp, x, out, n, full_rows // rows, budget)
    else:
        state["ext"].run_wg(vid, wp, x, out, n, full_rows // rows, budget, xdepth)
    return out


def pooler_router_fn(x, state):
    """Return pooler output and FP32 router logits from one fused launch, or None without a fused plan."""
    x = x.contiguous()
    m = x.shape[0]
    kind, vid, budget, xdepth = _plan("pooler", m)
    # At one token the separate FP32 GEMV router already overlaps the pooler, so fusion starts at two tokens.
    if LAYER_MODE and kind == "crg" and vid in FUSED_CRG and m > 1:
        p = state["packed"][("crg", "pooler", 16 * CRG_VARIANTS[vid][0])]
        out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
        logits = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        state["ext"].run_crgr(vid, p["blocks"], p["eoff"], p["eidx"], p["eval"], p["base"], state["packed"]["router_crg"], x,
                              out, logits, 4096)
        return out, logits
    if not (LAYER_MODE and kind == "wg" and vid in FUSED_VIDS):
        return None
    rows, kcx, kcw = _geom(kind, vid)
    out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
    logits = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    state["ext"].run_wgr(vid, state["packed"][(kind, "pooler", rows, kcx, kcw)], state["packed"][("router_fused", kcx)], x,
                         out, logits, 4096, 4096 // rows, budget, xdepth)
    return out, logits
