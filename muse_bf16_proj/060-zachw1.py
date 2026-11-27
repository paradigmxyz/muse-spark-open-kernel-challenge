# okc: problem=muse_bf16_proj
"""Per-shape dispatch over kernels already in the image (approach 5).

  N <= 1024, m <= 8      tiny_gemm (sglang JIT) at m == 1, flashinfer tinygemm_bf16 (TRT-LLM tinygemm2) above
  m <= 16, or m <= 32 with K >= 8192 and N >= 4096
                         our streaming split-K mma.sync kernel (dense_kernel below) on weights prepacked
                         losslessly into mma fragment order
  17..32 and 65..128 tokens, qkv_gate / pooler / unpooler
                         our TMA + wgmma swap-AB kernel (SK_SRC: sk_kernel) with split K over a thread-block
                         cluster and a DSMEM reduce, on weights prepacked into 128B-swizzled 256-row tiles
                         (a5-s35's kernel)
  o at 33..128, qkv_gate / pooler / unpooler at 129..256
                         cuBLASLt with a pinned algorithm configuration (LT_PINS, found offline)
  otherwise              cuBLAS, as SGLang
  router                 one launch of our own at every m up to 4096 (CUDA_SRC): m <= 2 an FP32 GEMV on the
                         weights as given; 3 <= m <= 32 split-K mma.sync and 33 <= m TMA + wgmma, both on the
                         FP32 weight as a BF16 hi + lo pair with FP32 accumulation (as SGLang above 8 tokens).
                         Above 4096: [hi; lo] stacked along N (N = 512), one cuBLAS GEMM, the halves added

Baseline notes follow.

SGLang's dense projections for Muse Spark Open on H200, at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f:

  qkv_gate, o, pooler    bf16_gemm_dispatch (cuBLAS on H200)
  unpooler               bf16_gemm_dispatch: up to 8 tokens on this GPU's 1/8 slice of the
                         weight, above that on the whole weight
  router                 FP32 weight: F.linear in FP32 up to 8 tokens, above that two BF16
                         GEMMs on a hi/lo split of the weight with FP32 accumulation
                         (MuseSpark1xRouter.forward_split2)

Differs from SGLang: the sliced unpooler's all-gather is not run.
"""

from typing import TypedDict

import os

import torch
from torch.utils.cpp_extension import load_inline
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm, tiny_gemm_bf16
from flashinfer.gemm import tinygemm_bf16

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

// The router: out[m, 256] (fp32) = x[m, 8192] (bf16) @ W[256, 8192]^T, W FP32.
//   m <= 2         rgemv_kernel: the FP32 weights straight from memory, one row per CTA, FP32 FMA.
//   3 <= m <= 32   router_kernel: W as a BF16 hi + lo pair, mma.sync with FP32 accumulation, split K.
//   33 <= m        rwg_kernel: hi + lo on TMA + wgmma, split K.
// The split-K kernels add their partials straight into out (FP32 red), which they zero first: every CTA zeroes a
// slice of out at the start and counts itself in on a monotonic arrival counter (one per grid size, so a launch's
// target is the next multiple of its grid size); a CTA adds its partial only once the count shows every slice is
// zero. That is long done by the time its mainloop ends, so nobody waits. Both are cooperative launches, so every
// CTA is resident and the wait can't deadlock.
constexpr int K = 8192, N = 256, KB = K / 32, WARPS = 8;

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ float4 ldg_f4(const float4* p) {
  float4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// Zero CTA b's slice of out[total] (one of nblk), then count it in. Returns the count at which every slice is zero.
__device__ __forceinline__ unsigned zero_slice(float* out, int total, int nblk, int b, unsigned* c, int tid, int nthr,
                                               int bar_threads) {
  const int z = ((total + nblk - 1) / nblk + 3) & ~3, e0 = b * z, e1 = min(total, e0 + z);
  for (int e = e0 + 4 * tid; e < e1; e += 4 * nthr) *reinterpret_cast<float4*>(out + e) = make_float4(0.f, 0.f, 0.f, 0.f);
  asm volatile("bar.sync 1, %0;" :: "r"(bar_threads) : "memory");
  unsigned v = 0;
  if (tid == 0) asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;" : "=r"(v) : "l"(c) : "memory");
  return (v / nblk + 1) * nblk;
}
__device__ __forceinline__ void wait_count(const unsigned* c, unsigned target) {
  unsigned v;
  do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory"); } while ((int)(v - target) < 0);
}

// m <= MT: CTA = one row of W over all of K, 1024 threads; thread i owns k = 8 i .. 8 i + 7 (j = 0) and 8192 more
// (j = 1). Every load is issued before the first FMA. Warp shuffles, then a fixed-order cross-warp sum.
template <int MT>
__global__ void __launch_bounds__(1024) rgemv_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                     float* __restrict__ out, int m) {
  constexpr int NT = 1024, J = K / (8 * NT), NW = NT / 32;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, row = blockIdx.x;
  float4 w[J][2];
#pragma unroll
  for (int j = 0; j < J; ++j) {
    const float4* p = reinterpret_cast<const float4*>(W + (size_t)row * K + j * 8 * NT + tid * 8);
    w[j][0] = ldg_f4(p);
    w[j][1] = ldg_f4(p + 1);
  }
  uint4 xv[MT][J];
#pragma unroll
  for (int q = 0; q < MT; ++q)
#pragma unroll
    for (int j = 0; j < J; ++j)
      xv[q][j] = q < m ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)q * K + j * 8 * NT + tid * 8)) : make_uint4(0, 0, 0, 0);
  __shared__ float red[MT][NW];
#pragma unroll
  for (int q = 0; q < MT; ++q) {
    float v = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[q][j]);
      const float2 x0 = __bfloat1622float2(h[0]), x1 = __bfloat1622float2(h[1]);
      const float2 x2 = __bfloat1622float2(h[2]), x3 = __bfloat1622float2(h[3]);
      const float4 a = w[j][0], b = w[j][1];
      v = fmaf(a.x, x0.x, v); v = fmaf(a.y, x0.y, v); v = fmaf(a.z, x1.x, v); v = fmaf(a.w, x1.y, v);
      v = fmaf(b.x, x2.x, v); v = fmaf(b.y, x2.y, v); v = fmaf(b.z, x3.x, v); v = fmaf(b.w, x3.y, v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[q][warp] = v;
  }
  __syncthreads();
  if (tid < MT && tid < m) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NW; ++q) v += red[tid][q];
    out[(size_t)tid * N + row] = v;
  }
}

// 3 <= m <= 32: hi + lo prepacked as mma.m16n8k16 A fragments, [16 n-tiles][256 k-blocks of 32][4 regs q][32 lanes]
// (uint4 each; q = hi j0, hi j1, lo j0, lo j1), with k permuted inside a k-block so that lane (g, t) needs
// x[token g][kb * 32 + 8t .. 8t + 7]: one 16 B load serves both k16 halves (j) and both weight halves. Grid (16
// k-chunks, 8 n-groups): CTA = 8 warps, each 2 n-tiles x 2 k-blocks (x fragments reused over both n-tiles). The
// warps reduce through smem, then float4 red into out.
template <int TB>
__global__ void __launch_bounds__(256)
router_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int m,
              unsigned* __restrict__ cnt) {
  constexpr int TG = TB / 8, NTPC = 2, KPW = 2, NL = NTPC * 16, LD = NL + 4, E = TB * NL;
  __shared__ __align__(16) float red[WARPS][TB * LD];
  const int kc = blockIdx.x, ng = blockIdx.y, nblk = gridDim.x * gridDim.y;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int kb0 = kc * (WARPS * KPW) + warp * KPW;
  unsigned* c = cnt + (nblk & 1023);

  uint4 w[KPW][NTPC][4];
#pragma unroll
  for (int i = 0; i < KPW; ++i)
#pragma unroll
    for (int u = 0; u < NTPC; ++u) {
      const uint4* p = wp + (size_t)((ng * NTPC + u) * KB + kb0 + i) * 128 + lane;
#pragma unroll
      for (int q = 0; q < 4; ++q) w[i][u][q] = ldg_stream(p + q * 32);
    }
  uint4 xr[KPW][TG];
#pragma unroll
  for (int i = 0; i < KPW; ++i)
#pragma unroll
    for (int j = 0; j < TG; ++j) {
      const int tok = j * 8 + g;
      xr[i][j] = tok < m ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)tok * K + (kb0 + i) * 32 + 8 * t))
                         : make_uint4(0, 0, 0, 0);
    }
  const unsigned target = zero_slice(out, m * N, nblk, ng * gridDim.x + kc, c, threadIdx.x, 256, 256);
  float acc[NTPC][TG][4] = {};
#pragma unroll
  for (int i = 0; i < KPW; ++i)
#pragma unroll
    for (int u = 0; u < NTPC; ++u)
#pragma unroll
      for (int j = 0; j < TG; ++j) {
        mma(acc[u][j], w[i][u][0], xr[i][j].x, xr[i][j].y);
        mma(acc[u][j], w[i][u][1], xr[i][j].z, xr[i][j].w);
        mma(acc[u][j], w[i][u][2], xr[i][j].x, xr[i][j].y);
        mma(acc[u][j], w[i][u][3], xr[i][j].z, xr[i][j].w);
      }
  // C fragment: c0, c1 = (n row g, tokens 2t, 2t + 1), c2, c3 = (n row g + 8, same tokens); red[tok][n]
#pragma unroll
  for (int u = 0; u < NTPC; ++u)
#pragma unroll
    for (int j = 0; j < TG; ++j) {
      float* r = red[warp] + (j * 8 + 2 * t) * LD + u * 16 + g;
      r[0] = acc[u][j][0];
      r[LD] = acc[u][j][1];
      r[8] = acc[u][j][2];
      r[LD + 8] = acc[u][j][3];
    }
  if (threadIdx.x == 0) wait_count(c, target);
  __syncthreads();
  for (int e = threadIdx.x; e < E / 4; e += blockDim.x) {
    const int tok = e / (NL / 4), q4 = e % (NL / 4);
    if (tok >= m) break;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < WARPS; ++q) {
      const float4 v = *reinterpret_cast<const float4*>(red[q] + tok * LD + 4 * q4);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    atomicAdd(reinterpret_cast<float4*>(out + (size_t)tok * N + ng * NL + 4 * q4), s);
  }
}

// 33 <= m: A = x tile (64 tokens x 64 k, TMA, 128B swizzle), B = W tile (64 experts x 64 k, hi then lo, prepacked
// in the 128B-swizzled order TMA would write, one bulk copy per stage); both wgmmas accumulate into one FP32
// accumulator. Grid (S k-splits, 4 expert groups, m / 64 token tiles); CTA = 1 consumer warpgroup + 1 producer warp,
// a 4-stage ring. Partials go into out with red.global.add.v2.f32.
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.b32 %0, 1, 0, p;\n}"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void tma_load(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"((uint64_t)map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {  // K-major, 128B swizzle, 8-row groups 1024 B apart
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void fence_acc(float* a) {
#pragma unroll
  for (int j = 0; j < 32; ++j) asm volatile("" : "+f"(a[j]) :: "memory");
}
__device__ __forceinline__ void wgmma64(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
               "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
               "%32, %33, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(da), "l"(db));
}

constexpr int RWG_ST = 4, RWG_WB = 64 * 64 * 2 * 2, RWG_SB = RWG_WB + 64 * 64 * 2;
constexpr int RWG_SMEM = RWG_ST * RWG_SB + 1024 + 2 * RWG_ST * 8;

__global__ void __launch_bounds__(160, 1)
rwg_kernel(const uint8_t* __restrict__ wp, const __grid_constant__ CUtensorMap tx, float* __restrict__ out, int m,
           int kpc, unsigned* __restrict__ cnt) {
  constexpr int ST = RWG_ST, WB = RWG_WB, SB = RWG_SB;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + ST * SB);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, sk = blockIdx.x, eg = blockIdx.y, tt = blockIdx.z;
  const int nblk = gridDim.x * gridDim.y * gridDim.z, b = (tt * gridDim.y + eg) * gridDim.x + sk;
  unsigned* c = cnt + (nblk & 1023);
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(smem_u32(full + s), 1); mbar_init(smem_u32(empty + s), 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid >= 128) {  // producer warp
    if (tid == 128) {
      const uint8_t* src = wp + ((size_t)eg * 128 + sk * kpc) * WB;
      for (int i = 0; i < kpc; ++i) {
        const int s = i % ST;
        if (i >= ST) mbar_wait(smem_u32(empty + s), ((i / ST) - 1) & 1);
        const uint32_t fb = smem_u32(full + s), dst = smem_u32(smem + s * SB);
        mbar_expect_tx(fb, SB);
        bulk_load(dst, src + (size_t)i * WB, WB, fb);
        tma_load(dst + WB, &tx, fb, (sk * kpc + i) * 64, tt * 64);
      }
    }
    return;
  }
  const unsigned target = zero_slice(out, m * N, nblk, b, c, tid, 128, 128);
  const int warp = tid / 32, lane = tid % 32;
  float acc[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) acc[j] = 0.f;
  for (int i = 0; i < kpc; ++i) {
    const int s = i % ST;
    mbar_wait(smem_u32(full + s), (i / ST) & 1);
    const uint32_t wb = smem_u32(smem + s * SB), xb = wb + WB;
    fence_acc(acc);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t da = desc_sw128(xb + kk * 32);
      wgmma64(acc, da, desc_sw128(wb + kk * 32));
      wgmma64(acc, da, desc_sw128(wb + WB / 2 + kk * 32));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    fence_acc(acc);
    if (i > 0 && lane == 0) mbar_arrive(smem_u32(empty + (i - 1) % ST));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  fence_acc(acc);
  if (tid == 0) wait_count(c, target);
  asm volatile("bar.sync 1, 128;" ::: "memory");
  // D fragment: token row = warp * 16 + lane / 4 (+ 8), expert col = 8 j + 2 (lane % 4) (+ 1)
  const int r0 = tt * 64 + warp * 16 + lane / 4, c0 = eg * 64 + 2 * (lane % 4);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (r0 < m)
      asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                   :: "l"(out + (size_t)r0 * N + c0 + 8 * j), "f"(acc[4 * j]), "f"(acc[4 * j + 1]) : "memory");
    if (r0 + 8 < m)
      asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                   :: "l"(out + (size_t)(r0 + 8) * N + c0 + 8 * j), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
  }
}

// out[m, N] (bf16) = x[m, K] @ W[N, K]^T with FP32 accumulation, m <= 32, for the BF16 projections.
// W prepacked like the router's: [N/16 n-tiles][K/32 k-blocks][32 lanes][j0, j1] (uint4 each).
// CTA: 8 warps on one n-tile, each streaming kpw consecutive k-blocks with a two-deep register pipeline (the
// next U k-blocks are loaded before the current U are multiplied). Grid (nkc k-chunks, N/16, token blocks).
// nkc > 1: as the router, atomics into a zeroed FP32 workspace and the tile's last CTA writes out and re-zeroes.
template <int TB, int U>
__global__ void __launch_bounds__(256)
dense_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
             int m, int N, int K, int kpw, float* __restrict__ ws, unsigned* __restrict__ cnt) {
  constexpr int TG = TB / 8, E = 16 * TB;
  __shared__ float red[WARPS][E];
  __shared__ unsigned prev;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int nt = blockIdx.y, tb = blockIdx.z, kblocks = K / 32;
  const int kb0 = (blockIdx.x * WARPS + warp) * kpw;
  const uint4* wbase = wp + ((size_t)nt * kblocks + kb0) * 64 + lane * 2;
  const __nv_bfloat16* xbase = x + (size_t)(tb * TB + g) * K + kb0 * 32 + 8 * t;
  bool tv[TG];
#pragma unroll
  for (int j = 0; j < TG; ++j) tv[j] = tb * TB + j * 8 + g < m;
  uint4 w[2][U][2], xr[2][U][TG];
  auto load = [&](int buf, int i) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      w[buf][u][0] = ldg_stream(wbase + (size_t)(i + u) * 64);
      w[buf][u][1] = ldg_stream(wbase + (size_t)(i + u) * 64 + 1);
    }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int j = 0; j < TG; ++j)
        xr[buf][u][j] = tv[j] ? __ldg(reinterpret_cast<const uint4*>(xbase + (size_t)j * 8 * K + (i + u) * 32))
                              : make_uint4(0, 0, 0, 0);
  };
  float acc[TG][4] = {};
  auto compute = [&](int buf) {
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int j = 0; j < TG; ++j) {
        mma(acc[j], w[buf][u][0], xr[buf][u][j].x, xr[buf][u][j].y);
        mma(acc[j], w[buf][u][1], xr[buf][u][j].z, xr[buf][u][j].w);
      }
  };
  load(0, 0);
  int i = 0;
  for (; i + 2 * U <= kpw; i += 2 * U) {
    load(1, i + U);
    compute(0);
    if (i + 2 * U < kpw) load(0, i + 2 * U);
    compute(1);
  }
  if (i < kpw) compute(0);
#pragma unroll
  for (int j = 0; j < TG; ++j) {
    red[warp][g * TB + j * 8 + 2 * t] = acc[j][0];
    red[warp][g * TB + j * 8 + 2 * t + 1] = acc[j][1];
    red[warp][(g + 8) * TB + j * 8 + 2 * t] = acc[j][2];
    red[warp][(g + 8) * TB + j * 8 + 2 * t + 1] = acc[j][3];
  }
  __syncthreads();
  if (gridDim.x == 1) {
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
      float s = 0.f;
#pragma unroll
      for (int q = 0; q < WARPS; ++q) s += red[q][e];
      const int tok = tb * TB + e % TB;
      if (tok < m) out[(size_t)tok * N + nt * 16 + e / TB] = __float2bfloat16(s);
    }
    return;
  }
  float* tile = ws + (size_t)(tb * gridDim.y + nt) * E;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < WARPS; ++q) s += red[q][e];
    atomicAdd(tile + e, s);
  }
  __syncthreads();
  unsigned* c = cnt + tb * gridDim.y + nt;
  if (threadIdx.x == 0) asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(prev) : "l"(c) : "memory");
  __syncthreads();
  if (prev != gridDim.x - 1) return;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    const float s = __ldcg(tile + e);
    __stcg(tile + e, 0.f);
    const int tok = tb * TB + e % TB;
    if (tok < m) out[(size_t)tok * N + nt * 16 + e / TB] = __float2bfloat16(s);
  }
  if (threadIdx.x == 0) *c = 0;
}

template <int TB, int U>
void dense_launch(const uint4* w, const __nv_bfloat16* x, __nv_bfloat16* o, int m, int n, int k, int nkc,
                  float* ws, unsigned* cnt, cudaStream_t s) {
  const int kpw = k / 32 / (nkc * WARPS);
  TORCH_CHECK(kpw % U == 0);
  dense_kernel<TB, U><<<dim3(nkc, n / 16, (m + TB - 1) / TB), 256, 0, s>>>(w, x, o, m, n, k, kpw, ws, cnt);
}

torch::Tensor dense_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nkc, torch::Tensor ws, torch::Tensor cnt) {
  const int m = x.size(0), k = x.size(1);
  TORCH_CHECK(x.is_contiguous() && m <= 32 && n % 16 == 0 && k % 256 == 0);
  TORCH_CHECK(nkc == 1 || ((m + 7) / 8 * 8) * n <= ws.numel());
  auto out = torch::empty({m, n}, x.options());
  auto s = at::cuda::getCurrentCUDAStream();
  const auto* w = reinterpret_cast<const uint4*>(wp.data_ptr());
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  float* wsp = ws.data_ptr<float>();
  auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  const int kpw = k / 32 / (nkc * WARPS);
  if (m <= 4 && kpw >= 32 && kpw % 4 == 0) dense_launch<8, 4>(w, xp, o, m, n, k, nkc, wsp, c, s);
  else if (m <= 8 && kpw % 2 == 0) dense_launch<8, 2>(w, xp, o, m, n, k, nkc, wsp, c, s);
  else if (m <= 8) dense_launch<8, 1>(w, xp, o, m, n, k, nkc, wsp, c, s);
  else if (m <= 16) dense_launch<16, 1>(w, xp, o, m, n, k, nkc, wsp, c, s);
  else dense_launch<32, 1>(w, xp, o, m, n, k, nkc, wsp, c, s);
  return out;
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn = nullptr;
// x [rows, cols] bf16 row-major -> a 2D tensor map with 64 x box_rows boxes, 128B swizzle, zero fill past the end.
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  if (!encode_fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p);
    encode_fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = encode_fn(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return mp;
}

template <typename F, typename... A>
static void coop_launch(F kernel, dim3 grid, int threads, int smem, cudaStream_t s, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = smem; cfg.stream = s;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative; attr[0].val.cooperative = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args...);
  TORCH_CHECK(e == cudaSuccess, "router launch: ", cudaGetErrorString(e));
}

// The router at m <= ROUTER_MAX_M (see above); w32 = the FP32 weights, wf = the mma fragment pack, wg = the wgmma pack.
torch::Tensor router_mm(torch::Tensor x, torch::Tensor w32, torch::Tensor wf, torch::Tensor wg, torch::Tensor cnt) {
  const int m = x.size(0);
  TORCH_CHECK(x.is_contiguous() && x.size(1) == K && m >= 1 && m <= 4096);
  auto out = torch::empty({m, N}, x.options().dtype(torch::kFloat32));
  auto s = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  float* o = out.data_ptr<float>();
  if (m <= 2) {
    const float* w = w32.data_ptr<float>();
    if (m == 1) rgemv_kernel<1><<<N, 1024, 0, s>>>(w, xp, o, m);
    else rgemv_kernel<2><<<N, 1024, 0, s>>>(w, xp, o, m);
    return out;
  }
  if (m <= 32) {
    const auto* w = reinterpret_cast<const uint4*>(wf.data_ptr());
    const dim3 grid(KB / (WARPS * 2), 8);
    if (m <= 8) coop_launch(router_kernel<8>, grid, 256, 0, s, w, xp, o, m, c);
    else if (m <= 16) coop_launch(router_kernel<16>, grid, 256, 0, s, w, xp, o, m, c);
    else coop_launch(router_kernel<32>, grid, 256, 0, s, w, xp, o, m, c);
    return out;
  }
  // about 128 CTAs: split K by the largest power of two that keeps 4 expert groups x token tiles x S <= 128
  const int tiles = (m + 63) / 64;
  int S = 1;
  while (S < 32 && 4 * tiles * S * 2 <= 128) S *= 2;
  static bool init = false;
  if (!init) {
    TORCH_CHECK(cudaFuncSetAttribute(rwg_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, RWG_SMEM) == cudaSuccess);
    init = true;
  }
  const CUtensorMap tx = make_map(x.data_ptr(), m, K, 64);
  coop_launch(rwg_kernel, dim3(S, 4, tiles), 160, RWG_SMEM, s, reinterpret_cast<const uint8_t*>(wg.data_ptr()), tx, o, m,
              128 / S, c);
  return out;
}
"""

_ext = load_inline(
    "okc_bf16_proj_v4",
    "torch::Tensor router_mm(torch::Tensor x, torch::Tensor w32, torch::Tensor wf, torch::Tensor wg, torch::Tensor cnt);\n"
    "torch::Tensor dense_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nkc, torch::Tensor ws, torch::Tensor cnt);",
    cuda_sources=CUDA_SRC, functions=["router_mm", "dense_mm"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
ROUTER_MAX_M = 4096
DENSE_MAX_M = 32

# out[m, N] (bf16) = x[m, K] @ W[N, K]^T for 16 < m <= 256 tokens: TMA + wgmma (weights as the A operand, tokens as N).
SK_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.b32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }
__device__ __forceinline__ void tma_load(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void cluster_sync_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t ra;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(rank));
  return ra;
}
__device__ __forceinline__ float4 ld_dsmem(uint32_t ra) {
  float4 v;
  asm("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(ra));
  return v;
}
template <int BN> __device__ __forceinline__ void wgmma_bn(float* d, uint64_t da, uint64_t db);


template <> __device__ __forceinline__ void wgmma_bn<32>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db));
}

template <> __device__ __forceinline__ void wgmma_bn<128>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}

// CTA kc of the S-CTA cluster sums its 1/S of the tile ([mv tokens][BM rows], stride PS) over the cluster's smem.
template <int BM, int PS, int S>
__device__ __forceinline__ void sk_reduce(const float* part, __nv_bfloat16* __restrict__ out, int mv, int N, int t, int kc) {
  constexpr int R4 = BM / 4;
  const int E = mv * R4, e0 = E * kc / S, e1 = E * (kc + 1) / S;
  const uint32_t pbase = smem_u32(part);
  uint32_t rb[S];
#pragma unroll
  for (int q = 0; q < S; ++q) rb[q] = S == 1 ? pbase : mapa(pbase, q);
  constexpr int U = S <= 2 ? 4 : 2;
  for (int eb = e0 + (int)threadIdx.x - 128; eb < e1; eb += 256 * U) {
    float4 v[U][S];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int e = min(eb + u * 256, e1 - 1), tok = e / R4, n4 = e % R4;
      const uint32_t off = (uint32_t)(tok * PS + n4 * 4) * 4;
#pragma unroll
      for (int q = 0; q < S; ++q) v[u][q] = S == 1 ? *reinterpret_cast<const float4*>(part + tok * PS + n4 * 4) : ld_dsmem(rb[q] + off);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int e = eb + u * 256, tok = e / R4, n4 = e % R4;
      float4 a = v[u][0];
#pragma unroll
      for (int q = 1; q < S; ++q) { a.x += v[u][q].x; a.y += v[u][q].y; a.z += v[u][q].z; a.w += v[u][q].w; }
      __nv_bfloat162 lo2 = __floats2bfloat162_rn(a.x, a.y), hi2 = __floats2bfloat162_rn(a.z, a.w);
      if (e < e1)
        *reinterpret_cast<uint2*>(out + (size_t)tok * N + t * BM + n4 * 4) =
            make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
    }
  }
}
template <int BM, int PS>
__device__ __forceinline__ void sk_reduce_dispatch(const float* part, __nv_bfloat16* __restrict__ out, int mv, int N, int t, int kc, int S) {
  switch (S) {
    case 1: sk_reduce<BM, PS, 1>(part, out, mv, N, t, kc); break;
    case 2: sk_reduce<BM, PS, 2>(part, out, mv, N, t, kc); break;
    case 3: sk_reduce<BM, PS, 3>(part, out, mv, N, t, kc); break;
    case 4: sk_reduce<BM, PS, 4>(part, out, mv, N, t, kc); break;
    case 5: sk_reduce<BM, PS, 5>(part, out, mv, N, t, kc); break;
    case 6: sk_reduce<BM, PS, 6>(part, out, mv, N, t, kc); break;
    case 7: sk_reduce<BM, PS, 7>(part, out, mv, N, t, kc); break;
    default: sk_reduce<BM, PS, 8>(part, out, mv, N, t, kc); break;
  }
}

template <int BN, int MB> struct SkCfg {
  static constexpr int BM = 128 * MB, WB = BM * 128, XB = BN * 128, SB = WB + XB;
  static constexpr int ST = (200 * 1024 / SB) < 12 ? (200 * 1024 / SB) : 12;
  static constexpr int PS = BM + 4;  // partial row stride (floats)
  static_assert(BN * PS * 4 <= ST * SB, "partial tile must fit in the ring");
  static constexpr int SMEM = ST * SB + 1024 + 2 * ST * 8;
};

template <int BN, int MB>
__global__ void __launch_bounds__(384, 1)
sk_kernel(const uint8_t* __restrict__ wp, const __grid_constant__ CUtensorMap tx, __nv_bfloat16* __restrict__ out,
          int m, int N, int KB) {
  using C = SkCfg<BN, MB>;
  constexpr int BM = C::BM, ST = C::ST, SB = C::SB, WB = C::WB, PS = C::PS;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + ST * SB);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, wg = tid / 128;
  const int S = gridDim.x, kc = blockIdx.x, t = blockIdx.y;
  const int kb0 = KB * kc / S, kb1 = KB * (kc + 1) / S;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(smem_u32(full + s), 1); mbar_init(smem_u32(empty + s), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (tid == 0) {
      uint64_t pol_w, pol_x;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      // packed tile of 256 rows: this CTA's BM rows start at row (t * BM) % 256 of packed tile (t * BM) / 256
      const uint8_t* wt = wp + (size_t)(t * BM / 256) * KB * (256 * 128) + (size_t)((t * BM) % 256) * 128;
      int s = 0; uint32_t ph = 0;
      for (int kb = kb0; kb < kb1; ++kb) {
        mbar_wait(smem_u32(empty + s), ph ^ 1);
        const uint32_t fb = smem_u32(full + s), dst = smem_u32(smem + s * SB);
        mbar_expect_tx(fb, SB);
        bulk_load(dst, wt + (size_t)kb * (256 * 128), WB, fb, pol_w);
        tma_load(dst + WB, &tx, fb, kb * 64, 0, pol_x);
        if (++s == ST) { s = 0; ph ^= 1; }
      }
    }
    if (S > 1) { cluster_sync(); cluster_sync_relaxed(); }  // the consumers' two cluster barriers
    return;
  }
  {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const int cw = wg - 1, lane = tid % 32;
    float acc[MB][BN / 2];
#pragma unroll
    for (int i = 0; i < MB; ++i)
#pragma unroll
      for (int j = 0; j < BN / 2; ++j) acc[i][j] = 0.f;
    int s = 0, prev = -1; uint32_t ph = 0;
    for (int kb = kb0; kb < kb1; ++kb) {
      mbar_wait(smem_u32(full + s), ph);
      const uint32_t a0 = smem_u32(smem + s * SB) + cw * (MB * 64 * 128), b0 = smem_u32(smem + s * SB) + WB;
#pragma unroll
      for (int i = 0; i < MB; ++i)
#pragma unroll
        for (int j = 0; j < BN / 2; ++j) fence_reg(acc[i][j]);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t db = desc_sw128(b0 + kk * 32);
#pragma unroll
        for (int i = 0; i < MB; ++i) wgmma_bn<BN>(acc[i], desc_sw128(a0 + i * 64 * 128 + kk * 32), db);
      }
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int i = 0; i < MB; ++i)
#pragma unroll
        for (int j = 0; j < BN / 2; ++j) fence_reg(acc[i][j]);
      if (prev >= 0 && lane == 0) mbar_arrive(smem_u32(empty + prev));
      prev = s;
      if (++s == ST) { s = 0; ph ^= 1; }
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < MB; ++i)
#pragma unroll
      for (int j = 0; j < BN / 2; ++j) fence_reg(acc[i][j]);
    asm volatile("bar.sync 1, 256;" ::: "memory");  // both consumer warpgroups done: the ring is free
    // fragment (m64nBN, fp32): reg 4c + 2h + e -> row 16 warp + lane / 4 + 8 h, token 8 c + 2 (lane % 4) + e
    float* part = reinterpret_cast<float*>(smem);
    const int warp = (tid % 128) / 32;
#pragma unroll
    for (int i = 0; i < MB; ++i)
#pragma unroll
      for (int c = 0; c < BN / 8; ++c)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int n = cw * MB * 64 + i * 64 + warp * 16 + lane / 4 + 8 * h, tok = 8 * c + 2 * (lane % 4);
          part[tok * PS + n] = acc[i][4 * c + 2 * h];
          part[(tok + 1) * PS + n] = acc[i][4 * c + 2 * h + 1];
        }
    if (S > 1) cluster_sync(); else asm volatile("bar.sync 1, 256;" ::: "memory");
    sk_reduce_dispatch<BM, PS>(part, out, m < BN ? m : BN, N, t, kc, S);
    if (S > 1) cluster_sync_relaxed();  // keep this CTA's smem alive until the cluster has read it
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  if (!encode_fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p);
    encode_fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = encode_fn(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return mp;
}

template <int BN, int MB>
void sk_launch(const uint8_t* wp, const CUtensorMap& tx, __nv_bfloat16* out, int m, int N, int KB, int S, cudaStream_t st) {
  using C = SkCfg<BN, MB>;
  static bool init = false;
  if (!init) {
    TORCH_CHECK(cudaFuncSetAttribute(sk_kernel<BN, MB>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S, N / C::BM); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = C::SMEM; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = S; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, sk_kernel<BN, MB>, wp, tx, out, m, N, KB);
  TORCH_CHECK(e == cudaSuccess, "sk launch: ", cudaGetErrorString(e));
}

// x [m, K] bf16 contiguous; wp: W packed (pack() below) for N >= n rows; S = K splits (cluster size, <= 8).
torch::Tensor sk_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t S, int64_t bn, int64_t mb) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK(x.is_contiguous() && K % 64 == 0 && m <= bn && n % (128 * mb) == 0 && S >= 1 && S <= 8 && K / 64 >= S);
  auto out = torch::empty({m, n}, x.options());
  const CUtensorMap tx = make_map(x.data_ptr(), m, K, bn);
  auto st = at::cuda::getCurrentCUDAStream();
  const auto* w = reinterpret_cast<const uint8_t*>(wp.data_ptr());
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
#define L(BN_, MB_) if (bn == BN_ && mb == MB_) { sk_launch<BN_, MB_>(w, tx, o, m, n, K / 64, S, st); return out; }
  L(32, 1)
  L(32, 2)
  L(128, 1)
  TORCH_CHECK(false, "no such config");
  return out;
}
"""

_sk = load_inline(
    "okc_bf16_proj_sk_v1",
    "torch::Tensor sk_mm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t S, int64_t bn, int64_t mb);",
    cuda_sources=SK_SRC, functions=["sk_mm"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>

// out[m, n] (row-major) = x[m, k] @ W^T with FP32 accumulation, on cuBLASLt with a pinned algorithm configuration.
// orient bit 0: x is cuBLASLt's A (row-major layouts), else W is (column-major, as torch.mm); bit 1: W is stored
// transposed, [k, n]. f: the 9 algorithm config fields, cublasLtMatmulAlgoConfigAttributes_t 0-8. Returns false,
// having launched nothing, if this cuBLASLt rejects the configuration (the caller then falls back).
static cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) TORCH_CHECK(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS);
  return h;
}
static void lt_layout(cublasLtMatrixLayout_t* l, uint64_t r, uint64_t c, int64_t ld, bool row) {
  cublasLtMatrixLayoutCreate(l, CUDA_R_16BF, r, c, ld);
  if (row) {
    const cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    cublasLtMatrixLayoutSetAttribute(*l, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o));
  }
}

bool lt_mm(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t orient, torch::Tensor ft, torch::Tensor ws) {
  const int64_t m = x.size(0), k = x.size(1), n = out.size(1);
  const int64_t* f = ft.data_ptr<int64_t>();
  const bool xa = orient & 1, wt = orient & 2;
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t la, lb, lc;
  cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta, tb;
  if (!xa) {  // column-major: out^T [n, m] = op(W) x^T
    ta = wt ? CUBLAS_OP_N : CUBLAS_OP_T;
    tb = CUBLAS_OP_N;
    if (wt) lt_layout(&la, n, k, n, false); else lt_layout(&la, k, n, k, false);
    lt_layout(&lb, k, m, k, false);
    lt_layout(&lc, n, m, n, false);
  } else {    // row-major: out [m, n] = x op(W^T)
    ta = CUBLAS_OP_N;
    tb = wt ? CUBLAS_OP_N : CUBLAS_OP_T;
    lt_layout(&la, m, k, k, true);
    if (wt) lt_layout(&lb, k, n, n, true); else lt_layout(&lb, n, k, k, true);
    lt_layout(&lc, m, n, n, true);
  }
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatmulAlgo_t a;
  const int32_t sk = f[2];
  const uint32_t tile = f[1], red = f[3], sw = f[4], cu = f[5], st = f[6];
  const uint16_t in = f[7], cl = f[8];
  cublasLtMatmulHeuristicResult_t r;
  bool ok = cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                   CUDA_R_16BF, (int)f[0], &a) == CUBLAS_STATUS_SUCCESS
     && !cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile))
     && !cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk))
     && !cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red))
     && !cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw))
     && !cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu))
     && !cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st))
     && !cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &in, sizeof(in))
     && !cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl))
     && cublasLtMatmulAlgoCheck(lt_handle(), op, la, lb, lc, lc, &a, &r) == CUBLAS_STATUS_SUCCESS
     && r.workspaceSize <= (size_t)ws.numel();
  if (ok) {
    const float alpha = 1.f, beta = 0.f;
    const void* A = xa ? x.data_ptr() : w.data_ptr();
    const void* B = xa ? w.data_ptr() : x.data_ptr();
    ok = cublasLtMatmul(lt_handle(), op, &alpha, A, la, B, lb, &beta, out.data_ptr(), lc, out.data_ptr(), lc, &a,
                        ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS;
  }
  cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
  cublasLtMatmulDescDestroy(op);
  return ok;
}
int64_t lt_version() { return (int64_t)cublasLtGetVersion(); }
"""

_lt = load_inline("okc_bf16_proj_lt", "bool lt_mm(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t orient, "
                  "torch::Tensor ft, torch::Tensor ws);\nint64_t lt_version();", cuda_sources=LT_SRC,
                  functions=["lt_mm", "lt_version"], extra_cuda_cflags=["-O3"], extra_ldflags=["-lcublasLt"])
# Pinned cuBLASLt configurations (a5-s69's offline search: every heuristic candidate of 4 operand orientations, then
# split-K / cluster / custom-option / swizzle variants of the best, as cold-L2 graph replays), kept where neither cuBLAS's
# default nor sk_kernel is faster. Key (layer, bucket): bucket 128 serves m 33-128, 256 m 129-256.
# Value (orient, the 9 config fields); see LT_SRC. Built for cuBLASLt 13.1.1 (LT_VERSION); another version, or a
# config it rejects, falls back to cuBLAS's own choice.
LT_VERSION = 130101
LT_PINS = {  # local judge's timing, cuBLAS default -> pinned (us)
    ("o", 128): (2, [66, 18, 1, 0, 0, 4, 35, 0, 5]),           # 7.46 -> 6.83
    ("qkv_gate", 256): (0, [66, 184, 4, 2, 0, 4, 35, 0, 5]),   # 24.24 -> 21.82
    ("pooler", 256): (3, [66, 18, 1, 0, 0, 0, 35, 0, 2]),      # 33.15 -> 31.01
    ("unpooler", 256): (0, [66, 20, 1, 0, 0, 0, 35, 0, 2]),    # 27.74 -> 27.25
}


def _lt_bucket(m):
    return 128 if 32 < m <= 128 else 256 if 128 < m <= 256 else 0


SK_ROWS = 256  # rows per packed tile


def _sk_pack(w):
    """[N, K] bf16 -> [N/256, K/64, 256 rows, 64] with the 128B swizzle applied (16 B chunk c of row r stored at
    chunk c ^ (r % 8)), so a stage's rows are one contiguous bulk copy that wgmma reads in place. A permutation."""
    n, k = w.shape
    t = w.reshape(n // SK_ROWS, SK_ROWS, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(SK_ROWS, device=w.device)
    idx = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    idx = idx[None, None, :, :, None].expand(n // SK_ROWS, k // 64, SK_ROWS, 8, 8)
    return torch.gather(t, 3, idx).contiguous()


# (tokens per tile BN, m64 blocks per consumer warpgroup MB, K splits = cluster size S) by token range and (N, K).
# Measured (graph replay, cold L2) at m = 32 and 128; S keeps the clusters co-resident in one wave.
SK_CFG = {
    32: {(2304, 8192): (32, 1, 3), (4096, 8192): (32, 2, 4), (8192, 4096): (32, 1, 2)},
    128: {(2304, 8192): (128, 1, 5), (4096, 8192): (128, 1, 3), (8192, 4096): (128, 1, 2)},
}


def _sk_cfg(m, n, k):
    if 16 < m <= 32:
        return SK_CFG[32].get((n, k))
    if 64 < m <= 128:
        return SK_CFG[128].get((n, k))
    return None


def _frag(a):
    """[N, K] -> mma.m16n8k16 A-fragment order (see CUDA_SRC), a permutation of the same values:
    [nt, row half, g, kb, t, j, k pair, h] -> [nt, kb, g, t, j, k pair, row half, h]."""
    n, k = a.shape
    return a.view(n // 16, 2, 8, k // 32, 4, 2, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)


def _pack_router(hi, lo):
    """hi, lo -> router_kernel's A fragments: [nt, kb, hi|lo, j, g, t, k pair, row half, h] (register q, then lane)."""
    return torch.stack([_frag(hi), _frag(lo)], 4).permute(0, 1, 4, 5, 2, 3, 6, 7, 8).contiguous()


def _swizzle128(t):
    """[R, 64] bf16 rows -> 128B-swizzled order: 16 B chunk c of row r goes to chunk c ^ (r % 8), as TMA writes."""
    r = t.shape[0]
    perm = torch.arange(8, device=t.device)[None, :] ^ (torch.arange(r, device=t.device)[:, None] % 8)
    return torch.gather(t.reshape(r, 8, 8), 1, perm[:, :, None].expand(r, 8, 8)).reshape(r, 64)


def _pack_router_wg(hi, lo):
    """hi, lo [256, 8192] -> rwg_kernel's B tiles: [4 expert groups][128 k64 blocks][hi | lo][64 rows][64 k], swizzled."""
    out = torch.empty(4, 128, 2, 64, 64, dtype=torch.bfloat16, device=hi.device)
    for i, w in enumerate((hi, lo)):
        out[:, :, i] = _swizzle128(w.view(4, 64, 128, 64).permute(0, 2, 1, 3).reshape(-1, 64)).view(4, 128, 64, 64)
    return out



class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]; up to 8 tokens, only rows 0-1023 (this GPU's slice)
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [M, K]
    config: Config


def prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hilo"] = torch.cat([hi, lo], 0).contiguous()  # [2 * 256, 8192]
    state["router_frag"] = _pack_router(hi, lo)
    state["router_wg"] = _pack_router_wg(hi, lo)
    # Monotonic arrival counters of the split-K router kernels, one per grid size.
    state["router_cnt"] = torch.zeros(1024, dtype=torch.int32, device=router.device)
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        state[name + "_frag"] = _frag(state[name]).contiguous()
        state[name + "_sk"] = _sk_pack(state[name])
    state["dense_ws"] = torch.zeros(8192 * DENSE_MAX_M, dtype=torch.float32, device=router.device)
    state["dense_cnt"] = torch.zeros(8192 // 16 * DENSE_MAX_M // 8, dtype=torch.int32, device=router.device)
    state["lt_pins"] = {}
    if _lt.lt_version() == LT_VERSION:
        for (layer, bucket), (orient, f) in LT_PINS.items():
            state["lt_pins"][layer, bucket] = (orient, torch.tensor(f, dtype=torch.int64))
            if orient & 2 and layer + "_t" not in state:  # W^T, [k, n]: the same values, transposed
                state[layer + "_t"] = state[layer].t().contiguous()
    state["lt_ws"] = torch.empty(64 << 20, dtype=torch.uint8, device=router.device)
    return state


def _dense(x, w, wf, wsk, layer, state):
    m, k = x.shape
    n = w.shape[0]
    cfg = _sk_cfg(m, n, k)
    if cfg is not None:
        bn, mb, splits = cfg
        return _sk.sk_mm(x.contiguous(), wsk, n, splits, bn, mb)
    if n <= 1024 and m <= 8:
        if m == 1 and can_use_tiny_gemm(n, k, 16):
            return tiny_gemm_bf16(x, w, max_m=16)
        if k % 64 == 0 and n % 16 == 0:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            tinygemm_bf16(x, w, out)
            return out
    if (m <= 16 or (m <= DENSE_MAX_M and k >= 8192 and n >= 4096)) and n % 16 == 0 and k % 256 == 0:
        nkc = 1  # split K until there are >= 256 CTAs
        while n // 16 * nkc < 256 and k // 256 % (2 * nkc) == 0:
            nkc *= 2
        return _ext.dense_mm(x.contiguous(), wf, n, nkc, state["dense_ws"], state["dense_cnt"])
    pin = state["lt_pins"].get((layer, _lt_bucket(m)))
    if pin is not None and n == state[layer].shape[0]:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        if _lt.lt_mm(x.contiguous(), state[layer + "_t"] if pin[0] & 2 else w, out, pin[0], pin[1], state["lt_ws"]):
            return out
    return _bf16_gemm_dispatch_impl(x, w, None)


def kernel_fn(data, state):
    x, layer = data["x"], data["config"]["layer"]
    if layer != "router":
        # The unpooler's slice is its first N rows (all of them above 8 tokens).
        n = data["config"]["n"]
        return _dense(x, state[layer][:n], state[layer + "_frag"][: n // 16], state[layer + "_sk"], layer, state)
    if x.shape[0] <= ROUTER_MAX_M:
        return _ext.router_mm(x.contiguous(), state["router"], state["router_frag"], state["router_wg"],
                              state["router_cnt"])
    w = state["router_hilo"]
    acc = torch.mm(x, w.t(), out_dtype=torch.float32)
    n = w.shape[0] // 2
    return acc[:, :n] + acc[:, n:]
