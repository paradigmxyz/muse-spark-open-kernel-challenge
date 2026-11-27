# okc: problem=muse_bf16_proj
"""Dense projections, m <= 32 (and the router at any m <= 32): one persistent kernel per call.

The weights are re-tiled in prepare() into mma.sync fragment order, in groups of NG rows streamed
k-unit by k-unit, so each CTA's share is one contiguous byte range. The 132 CTAs split the
(group, k-unit) sequence evenly (stream-K style, cut along K), stream it with TMA bulk copies
through a shared-memory ring, and accumulate x @ W^T with BF16 mma.sync (FP32 accumulators, W as
the A operand, tokens as N). A group split across CTAs is merged by its last-arriving CTA from
per-CTA FP32 slots, in a fixed order, inside the same call. The router's FP32 weights run as a
BF16 hi + lo pair with FP32 accumulation (TASK.md: "The router's FP32 weights may run as a BF16
hi + lo pair with FP32 accumulation, as SGLang does above 8 tokens"), with hi and lo of the same
16 k next to each other so x is read once. m > 32 falls back to cuBLAS (as SGLang)."""

from typing import TypedDict

import torch

DEBUG = False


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
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cooperative_groups.h>

namespace pa {
namespace cg = cooperative_groups;

constexpr int NW = 8;                // consumer warps
constexpr int NXW = 2;                // x-loader warps
constexpr int NTHR = (NW + 1 + NXW) * 32;  // + one weight-copy warp + the x loaders
constexpr int MAXST = 16;
constexpr int EQ = 2;  // Kernel C: exception slots per lane (the rest of a CTA's: atomically in the epilogue)
constexpr int SMEM_MAX = 232448 - 1024;
constexpr int SMEM_C = 232448 - 3072;  // Kernel C (more static shared memory: the exception slots)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nMB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MB_WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// A 3-D tile of a tensor map (x as [unit][token][32 k]) into shared memory, counted on bar.
__device__ __forceinline__ void tma_load3(uint32_t dst, const void* map, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void bulk_prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t addr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void bulk_s2cluster(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
// Two floats into another cluster CTA's shared memory, counted (8 bytes) on its mbarrier.
__device__ __forceinline__ void st_async_f2(uint32_t addr, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               ::"r"(addr), "f"(x), "f"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); }
// Arrives once this thread's earlier cp.async copies have landed.
__device__ __forceinline__ void mb_arrive_cp(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

struct Args {
  const uint8_t* w;   // packed weights: [group][unit][tile][j][lane][16 B]
  const uint8_t* x;   // [m, K] bf16
  void* out;          // [m, N] bf16 (fp32 for the router)
  float* ws;          // per-(CTA, group) FP32 slots: (c + g) * 32 * NG floats
  int* cnt;           // per-group arrival counters, zero between calls
  int m, N, K;        // K: x's row length
  int S2, U, SU;      // units per group, total units, max units per stage
  int nstage, xstride, stage_bytes, xoff, red_off;
  int xbulk, flags;  // x rows by bulk copies (else 16-byte cp.async); 1: skip the math (streaming probe)
  unsigned long long* prof;  // optional per-CTA timeline (globaltimer ns), 8 per CTA
};
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

// Which CTA owns unit u, when CTA c owns units [c*U/C, (c+1)*U/C).
__device__ __forceinline__ int cta_of(int u, int U, int C) {
  return (int)((((long long)(u + 1)) * C + U - 1) / U) - 1;
}

template <int MT, int NT, int NTW, bool ROUTER>
__global__ void __launch_bounds__(NTHR, 1) proj_kernel(const Args a) {
  constexpr int NG = 16 * NT;           // rows per group
  constexpr int WR = NT / NTW;          // warps across a group's tiles
  constexpr int WK = NW / WR;           // warps across a stage's units
  constexpr int XU = ROUTER ? 16 : 32;  // x elements per unit
  constexpr int UB = NG * 64;           // weight bytes per unit
  constexpr int RS = NG + 4;            // reduction row stride (floats)
  constexpr int MP = MT * 8;
  constexpr int Q = NG / 4;             // float4s per output row of a group
  constexpr int SLOT = 32 * NG;         // floats per workspace slot

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t full[MAXST], empty[MAXST];
  __shared__ int s_last;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int C = gridDim.x, c = blockIdx.x;
  const int b0 = (int)((long long)c * a.U / C), b1 = (int)((long long)(c + 1) * a.U / C);
  const uint32_t sbase = smem_u32(smem);
  if (((unsigned long long*)0) && tid == 0) {
    ((unsigned long long*)0)[c * 8 + 0] = gtime();
    unsigned smid;
    asm volatile("mov.u32 %0, %smid;" : "=r"(smid));
    ((unsigned long long*)0)[c * 8 + 5] = smid;
  }

  if (tid == 0) {
    for (int i = 0; i < a.nstage; ++i) {
      mb_init(smem_u32(&full[i]), 1 + 32 * NXW);  // the expect_tx arrive + the x loaders' cp.async arrives
      mb_init(smem_u32(&empty[i]), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (warp >= NW) {  // producers: warp NW the weights (one bulk copy per stage), the rest x
    const int xl = (warp - NW - 1) * 32 + lane;
    int slot = 0, round = 0;
    for (int u = b0; u < b1;) {
      const int g = u / a.S2, s = u - g * a.S2;
      const int n = min(min(a.SU, a.S2 - s), b1 - u);
      if (round > 0) mb_wait(smem_u32(&empty[slot]), (round - 1) & 1);
      const uint32_t st = sbase + slot * a.stage_bytes, fb = smem_u32(&full[slot]);
      const int xrow = n * XU * 2;
      if (warp == NW) {
        if (lane == 0) {
          mb_expect_tx(fb, n * UB + (a.xbulk ? a.m * xrow : 0));
          bulk_g2s(st, a.w + ((size_t)g * a.S2 + s) * UB, n * UB, fb);
        }
      } else {
        const uint8_t* xs = a.x + (size_t)s * XU * 2;
        if (a.xbulk) {
          for (int r = xl; r < a.m; r += NXW * 32) bulk_g2s(st + a.xoff + r * a.xstride, xs + (size_t)r * a.K * 2, xrow, fb);
        } else {
          const int cpr = xrow / 16;
          for (int ch = xl; ch < a.m * cpr; ch += NXW * 32) {
            const int r = ch / cpr, cc = ch - r * cpr;
            cp_async16(st + a.xoff + r * a.xstride + cc * 16, xs + (size_t)r * a.K * 2 + cc * 16);
          }
        }
        mb_arrive_cp(fb);
      }
      u += n;
      if (++slot == a.nstage) { slot = 0; ++round; }
    }
    return;
  }

  // consumers
  const int wr = warp % WR, wk = warp / WR;
  const int g8 = lane >> 2, t4 = lane & 3;
  float* red = reinterpret_cast<float*>(smem + a.red_off);
  float acc[NTW][MT][4];
#pragma unroll
  for (int i = 0; i < NTW; ++i)
#pragma unroll
    for (int b = 0; b < MT; ++b)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][b][e] = 0.f;

  int slot = 0, round = 0;
  for (int u = b0; u < b1;) {
    const int g = u / a.S2, s = u - g * a.S2;
    const int n = min(min(a.SU, a.S2 - s), b1 - u);
    mb_wait(smem_u32(&full[slot]), round & 1);
    if (((unsigned long long*)0) && tid == 0) {
      if (u == b0) ((unsigned long long*)0)[c * 8 + 1] = gtime();
      if (u + n == b1) ((unsigned long long*)0)[c * 8 + 2] = gtime();
    }
    const uint8_t* st = smem + slot * a.stage_bytes;
    for (int uu = (a.flags & 1) ? n : wk; uu < n; uu += WK) {
      uint32_t bx[MT][4];
#pragma unroll
      for (int b = 0; b < MT; ++b) {
        const uint8_t* xp = st + a.xoff + (b * 8 + g8) * a.xstride;
        if (ROUTER) {
          const uint2 v = *reinterpret_cast<const uint2*>(xp + uu * 32 + t4 * 8);
          bx[b][0] = v.x; bx[b][1] = v.y; bx[b][2] = v.x; bx[b][3] = v.y;
        } else {
          const uint4 v = *reinterpret_cast<const uint4*>(xp + uu * 64 + t4 * 16);
          bx[b][0] = v.x; bx[b][1] = v.y; bx[b][2] = v.z; bx[b][3] = v.w;
        }
      }
#pragma unroll
      for (int i = 0; i < NTW; ++i) {
        const uint8_t* ap = st + (uu * NT + wr * NTW + i) * 1024 + lane * 16;
        const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
        const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 512);
#pragma unroll
        for (int b = 0; b < MT; ++b) {
          mma16816(acc[i][b], a0, bx[b][0], bx[b][1]);
          mma16816(acc[i][b], a1, bx[b][2], bx[b][3]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(smem_u32(&empty[slot]));
    if (++slot == a.nstage) { slot = 0; ++round; }
    u += n;
    if (s + n != a.S2 && u != b1) continue;

    // segment epilogue: this CTA's sum over its k-range of group g
    float* rb = red + wk * MP * RS;
#pragma unroll
    for (int i = 0; i < NTW; ++i)
#pragma unroll
      for (int b = 0; b < MT; ++b) {
        const int row = (wr * NTW + i) * 16 + g8, tok = b * 8 + 2 * t4;
        rb[tok * RS + row] = acc[i][b][0];
        rb[(tok + 1) * RS + row] = acc[i][b][1];
        rb[tok * RS + row + 8] = acc[i][b][2];
        rb[(tok + 1) * RS + row + 8] = acc[i][b][3];
        acc[i][b][0] = acc[i][b][1] = acc[i][b][2] = acc[i][b][3] = 0.f;
      }
    bar_sync(1, NW * 32);
    const int cf = cta_of(g * a.S2, a.U, C), cl = cta_of(g * a.S2 + a.S2 - 1, a.U, C);
    const int items = a.m * Q;
    if (cf == cl) {
      for (int idx = tid; idx < items; idx += NW * 32) {
        const int tok = idx / Q, r4 = idx - tok * Q;
        float4 v = *reinterpret_cast<const float4*>(red + tok * RS + r4 * 4);
#pragma unroll
        for (int k = 1; k < WK; ++k) {
          const float4 w = *reinterpret_cast<const float4*>(red + k * MP * RS + tok * RS + r4 * 4);
          v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        const size_t o = (size_t)tok * a.N + g * NG + r4 * 4;
        if (ROUTER) *reinterpret_cast<float4*>(reinterpret_cast<float*>(a.out) + o) = v;
        else *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(a.out) + o) = make_uint2(pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
      }
    } else {
      float* sp = a.ws + (size_t)(c + g) * SLOT;
      for (int idx = tid; idx < items; idx += NW * 32) {
        const int tok = idx / Q, r4 = idx - tok * Q;
        float4 v = *reinterpret_cast<const float4*>(red + tok * RS + r4 * 4);
#pragma unroll
        for (int k = 1; k < WK; ++k) {
          const float4 w = *reinterpret_cast<const float4*>(red + k * MP * RS + tok * RS + r4 * 4);
          v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        __stcg(reinterpret_cast<float4*>(sp + tok * NG + r4 * 4), v);
      }
      bar_sync(1, NW * 32);
      if (tid == 0) {
        __threadfence();
        const int old = atomicAdd(a.cnt + g, 1);
        s_last = old == cl - cf;
        if (old == cl - cf) __threadfence();
      }
      bar_sync(1, NW * 32);
      if (s_last) {
        for (int idx = tid; idx < items; idx += NW * 32) {
          const int tok = idx / Q, r4 = idx - tok * Q;
          float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
          for (int cc = cf; cc <= cl; ++cc) {
            const float4 w = __ldcg(reinterpret_cast<const float4*>(a.ws + (size_t)(cc + g) * SLOT + tok * NG + r4 * 4));
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
          }
          const size_t o = (size_t)tok * a.N + g * NG + r4 * 4;
          if (ROUTER) *reinterpret_cast<float4*>(reinterpret_cast<float*>(a.out) + o) = v;
          else *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(a.out) + o) = make_uint2(pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
        }
        if (tid == 0) a.cnt[g] = 0;
      }
    }
    bar_sync(1, NW * 32);  // the reduction buffer and s_last are free again
    if (((unsigned long long*)0) && tid == 0 && u == b1) { ((unsigned long long*)0)[c * 8 + 3] = gtime(); ((unsigned long long*)0)[c * 8 + 4] = s_last; }
  }
}

// ---- Kernel R: each CTA owns RW whole rows (all of K): no cross-CTA merge. Rows are stored
// row-major per stage with 16-byte chunks XOR-swizzled by (row & 7), so a linear bulk copy lands
// conflict-free for ldmatrix; rows past RW and tokens past m read a zero chunk.
struct RArgs {
  const uint8_t* w;
  const uint8_t* x;
  void* out;
  int m, N, K, RW, ROUT, SK, NQ, layout, xbulk;
  int nstage, xstride, stage_bytes, xoff, red_off, zoff, pfw;
  unsigned long long* prof;
};

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <int MT, int TILES, bool ROUTER>
__global__ void __launch_bounds__(NTHR, 1) rows_kernel(const RArgs a) {
  constexpr int MP = MT * 8, RT = TILES * 16, RS = RT + 4;
  constexpr int MB2 = (MT + 1) / 2;  // ldmatrix.x4 loads two token blocks
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t full[MAXST], empty[MAXST];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int C = gridDim.x, c = blockIdx.x;
  const uint32_t sbase = smem_u32(smem);
  if (((unsigned long long*)0) && tid == 0) ((unsigned long long*)0)[c * 8 + 0] = gtime();
  if (tid == 0) {  // (as in Kernel C: the first stages toward L2 before the setup's cold code)
    const uint32_t wb = a.RW * a.SK * 2;
    const size_t step = a.layout ? (size_t)C * wb : wb;
    const uint8_t* p = a.w + (a.layout ? (size_t)c : (size_t)c * a.NQ) * wb;
#pragma unroll 1
    for (int q = 0; q < min(a.pfw, a.NQ); ++q, p += step) bulk_prefetch_l2(p, wb);
  }
  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < a.nstage; ++i) {
      mb_init(smem_u32(&full[i]), 1 + 32 * NXW);
      mb_init(smem_u32(&empty[i]), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 4) reinterpret_cast<uint32_t*>(smem + a.zoff)[tid] = 0u;
  __syncthreads();
  const uint32_t wbytes = a.RW * a.SK * 2;

  if (warp >= NW) {
    int slot = 0, round = 0;
    const int xrow = a.SK * 2, cpr = xrow / 16, xl = (warp - NW - 1) * 32 + lane;
    for (int q = 0; q < a.NQ; ++q) {
      if (round > 0) mb_wait(smem_u32(&empty[slot]), (round - 1) & 1);
      const uint32_t st = sbase + slot * a.stage_bytes, fb = smem_u32(&full[slot]);
      if (warp == NW) {
        if (lane == 0) {
          mb_expect_tx(fb, wbytes + (a.xbulk ? a.m * xrow : 0));
          const size_t blk = a.layout ? (size_t)q * C + c : (size_t)c * a.NQ + q;
          bulk_g2s(st, a.w + blk * wbytes, wbytes, fb);
        }
      } else {
        const uint8_t* xs = a.x + (size_t)q * a.SK * 2;
        if (a.xbulk) {
          for (int r = xl; r < a.m; r += NXW * 32) bulk_g2s(st + a.xoff + r * a.xstride, xs + (size_t)r * a.K * 2, xrow, fb);
        } else {
          for (int ch = xl; ch < a.m * cpr; ch += NXW * 32) {
            const int r = ch / cpr, cc = ch - r * cpr;
            cp_async16(st + a.xoff + r * a.xstride + cc * 16, xs + (size_t)r * a.K * 2 + cc * 16);
          }
        }
        mb_arrive_cp(fb);
      }
      if (++slot == a.nstage) { slot = 0; ++round; }
    }
    return;
  }

  // per-lane ldmatrix rows: A (weights) rows 16t + (lane&7) + 8*((lane>>3)&1), chunk +lane>>4;
  // B (x) tokens 16p + (lane&7) + 8*(lane>>4), chunk +((lane>>3)&1)
  const uint32_t zaddr = sbase + a.zoff;
  int arow[TILES];
#pragma unroll
  for (int t = 0; t < TILES; ++t) arow[t] = 16 * t + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int ahi = lane >> 4, bhi = (lane >> 3) & 1;
  int btok[MB2];
#pragma unroll
  for (int p = 0; p < MB2; ++p) btok[p] = 16 * p + (lane & 7) + 8 * (lane >> 4);

  float acc[TILES][MT][4];
#pragma unroll
  for (int t = 0; t < TILES; ++t)
#pragma unroll
    for (int b = 0; b < MT; ++b)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[t][b][e] = 0.f;

  int slot = 0, round = 0;
  const int nk = a.SK / 16;
  for (int q = 0; q < a.NQ; ++q) {
    mb_wait(smem_u32(&full[slot]), round & 1);
    if (((unsigned long long*)0) && tid == 0) {
      if (q == 0) ((unsigned long long*)0)[c * 8 + 1] = gtime();
      if (q == a.NQ - 1) ((unsigned long long*)0)[c * 8 + 2] = gtime();
    }
    const uint32_t st = sbase + slot * a.stage_bytes;
    for (int kk = warp; kk < nk; kk += NW) {
      uint32_t bfr[MB2][4];
#pragma unroll
      for (int p = 0; p < MB2; ++p) {
        const uint32_t ad = btok[p] < a.m ? st + a.xoff + btok[p] * a.xstride + (kk * 2 + bhi) * 16 : zaddr;
        ldsm4(ad, bfr[p][0], bfr[p][1], bfr[p][2], bfr[p][3]);
      }
#pragma unroll
      for (int t = 0; t < TILES; ++t) {
        const int r = arow[t], ch = kk * 2 + ahi;
        const uint32_t ad = r < a.RW ? st + r * a.SK * 2 + (((ch & ~7) | ((ch ^ r) & 7)) * 16) : zaddr;
        uint4 af;
        ldsm4(ad, af.x, af.y, af.z, af.w);
#pragma unroll
        for (int b = 0; b < MT; ++b) mma16816(acc[t][b], af, bfr[b >> 1][(b & 1) * 2], bfr[b >> 1][(b & 1) * 2 + 1]);
      }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(smem_u32(&empty[slot]));
    if (++slot == a.nstage) { slot = 0; ++round; }
  }

  // reduce the 8 warps' partials, write this CTA's ROUT output rows
  float* red = reinterpret_cast<float*>(smem + a.red_off);
  float* rb = red + warp * MP * RS;
  const int g8 = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int t = 0; t < TILES; ++t)
#pragma unroll
    for (int b = 0; b < MT; ++b) {
      const int row = 16 * t + g8, tok = 8 * b + 2 * t4;
      rb[tok * RS + row] = acc[t][b][0];
      rb[(tok + 1) * RS + row] = acc[t][b][1];
      rb[tok * RS + row + 8] = acc[t][b][2];
      rb[(tok + 1) * RS + row + 8] = acc[t][b][3];
    }
  bar_sync(1, NW * 32);
  const int items = a.m * a.ROUT;
  for (int idx = tid; idx < items; idx += NW * 32) {
    const int tok = idx / a.ROUT, row = idx - tok * a.ROUT;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      v += red[w * MP * RS + tok * RS + row];
      if (ROUTER) v += red[w * MP * RS + tok * RS + row + a.ROUT];
    }
    const size_t o = (size_t)tok * a.N + (size_t)c * a.ROUT + row;
    if (ROUTER) reinterpret_cast<float*>(a.out)[o] = v;
    else reinterpret_cast<__nv_bfloat16*>(a.out)[o] = __float2bfloat16_rn(v);
  }
  if (((unsigned long long*)0) && tid == 0) ((unsigned long long*)0)[c * 8 + 3] = gtime();
}

template <int MT, int TILES, bool R>
int rlaunch_t(RArgs a, int ctas, cudaStream_t stream) {
  constexpr int MP = MT * 8, RS = TILES * 16 + 4;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(rows_kernel<MT, TILES, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX);
    attr = true;
  }
  a.xstride = a.SK * 2 + 16;
  a.xoff = (a.RW * a.SK * 2 + 127) / 128 * 128;
  a.stage_bytes = (a.xoff + MP * a.xstride + 127) / 128 * 128;
  const int red_bytes = NW * MP * RS * 4;
  a.nstage = (SMEM_MAX - red_bytes - 128) / a.stage_bytes;
  if (a.nstage > MAXST) a.nstage = MAXST;
  if (a.nstage < 2) return -1;
  a.red_off = a.nstage * a.stage_bytes;
  a.zoff = a.red_off + red_bytes;
  rows_kernel<MT, TILES, R><<<ctas, NTHR, a.zoff + 128, stream>>>(a);
  return (int)cudaGetLastError();
}

template <int TILES, bool R>
int rlaunch_m(RArgs a, int ctas, cudaStream_t s) {
  switch ((a.m + 7) / 8) {
    case 1: return rlaunch_t<1, TILES, R>(a, ctas, s);
    case 2: return rlaunch_t<2, TILES, R>(a, ctas, s);
    case 3: return rlaunch_t<3, TILES, R>(a, ctas, s);
    case 4: return rlaunch_t<4, TILES, R>(a, ctas, s);
  }
  return -2;
}

// ---- Kernel C: Kernel R's whole-rows split with the weights stored losslessly in 12 bits: per
// value, rescaled to W * 2^(112 - base) for a per-row base so its exponent field is 112 + e with e in
// 0..15, the low byte of its BF16 bits and the 4 variable bits of the high byte (sign, e >> 1), as
// 8+4 planes in mma fragment order. The epilogue multiplies each row by 2^(base - 112) (exact). Values whose
// exponent is outside the row's 16-wide window (and zeros, subnormals, inf/nan) are stored as code
// 0 (decoding to 2^-15) plus an exception entry: the consumers add x * (a - 2^-15) for them,
// where a = W * 2^(112 - base) exactly.
// With CS > 1, a cluster of CS CTAs shares RO rows, each CTA a 1/CS part of K (so each reads only
// that part of x, which at m = 16..32 is as much traffic as the weights), and the CTAs add their
// rescaled partial sums through distributed shared memory.
struct CArgs {
  const uint8_t* w;
  const uint8_t* x;
  void* out;
  const float* rowscale;  // [C * RO] 2^(base - 112) per CTA row (a row per K part with a cluster split)
  const int2* exq;        // [C][consumer warp][g8][EQ] the exceptions each lane adds into its accumulators
  const int* exc_off;     // [C + 1] per-CTA ranges of the rest (beyond a lane's EQ slots; rare)
  const int* exc_rk;      // row_local << 16 | k within the CTA's K part
  const float* exc_a;
  int m, N, K, KC, SK, NQ, layout, xbulk;  // KC: the K part of a CTA (K / cluster size)
  int nstage, xstride, stage_bytes, xoff, recv_off, flags, maxst, late, pfw, pfx, dbg;
  unsigned long long* prof;
};
// XT kernels (m > 16): x by one tensor-map copy per stage, as [unit][MP tokens][32 k] (64-byte rows, so
// a quarter warp's two tokens cover the banks once; tokens past m read as zeros). Their own argument
// type, so the other kernels' parameters stay as they were.
struct CArgsX : CArgs {
  CUtensorMap xmap;
};
template <bool XT> struct CAT { using type = CArgs; };
template <> struct CAT<true> { using type = CArgsX; };

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(d) : "r"(a), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t prmt2(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// (a & b) | c in one LOP3 (the compiler splits the C++ form into two)
__device__ __forceinline__ uint32_t and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
// Eight BF16 (scaled) values, as four mma registers of two, from their low bytes (s0: values 0..3,
// s1: 4..7) and their high bytes' four variable bits (sign, exponent bits 3..1) packed in nb: values
// 0..3 at bits 8j + {0,1,2,7}, values 4..7 at the same places of nb rotated right by 4. The high
// byte's bits 6..3 are 0111 (exponent field 112 + offset), so each high byte is (bits & 0x87) | 0x38.
__device__ __forceinline__ void dec8(uint32_t s0, uint32_t s1, uint32_t nb, uint32_t& r0, uint32_t& r1,
                                     uint32_t& r2, uint32_t& r3) {
  const uint32_t h0 = and_or(nb, 0x87878787u, 0x38383838u);
  const uint32_t h1 = and_or(__funnelshift_r(nb, nb, 4), 0x87878787u, 0x38383838u);
  r0 = prmt2(s0, h0, 0x5140);
  r1 = prmt2(s0, h0, 0x7362);
  r2 = prmt2(s1, h1, 0x5140);
  r3 = prmt2(s1, h1, 0x7362);
}
__device__ __forceinline__ void decode16(const uint4& sm, const uint2& nb, uint4& a0, uint4& a1) {
  dec8(sm.x, sm.y, nb.x, a0.x, a0.y, a0.z, a0.w);
  dec8(sm.z, sm.w, nb.y, a1.x, a1.y, a1.z, a1.w);
}

// byte of x[r][kk] (kk < 64) in a SWIZZLE_128B box of 128-byte rows (16-byte chunk index ^ row & 7)
__device__ __forceinline__ int sw128(int r, int kk) { return r * 128 + ((((kk >> 3) & 7) ^ (r & 7)) << 4) + (kk & 7) * 2; }

// Kernel C threads for NC consumer warps (+ a weight-copy warp and the x loaders)
constexpr int nthr_c(int nc) { return (nc + 1 + NXW) * 32; }

// EX extra rows (0, 2, 4 or 8) per CTA beyond its T full tiles ride in a partial tile: lanes g < EX
// only, 8 values each (rows g, k as the full tiles), 12 bytes per lane per unit after the full tiles.
__device__ __forceinline__ void decode8(const uint2& sm, uint32_t nb, uint4& a0, uint4& a1) {
  a0.y = a0.w = a1.y = a1.w = 0u;
  dec8(sm.x, sm.y, nb, a0.x, a0.z, a1.x, a1.z);
}

// RTR: the router, its rows per cluster RO/2 hi rows then their RO/2 lo rows, summed into FP32 outputs.
// the largest divisor of mp that is at most n
__host__ __device__ constexpr int div_le(int mp, int n) {
  int t = n < mp ? n : mp;
  while (mp % t) --t;
  return t;
}

template <int MT, int T, int WT, int EX, int SK, int CS, int NWC, bool RTR, bool XT, bool X128 = false, bool FE = false>
__global__ void __launch_bounds__(nthr_c(NWC), 1) comp_kernel(const __grid_constant__ typename CAT<XT>::type a) {
  constexpr int TT = T + (EX ? 1 : 0), RO = T * 16 + EX, NL = 4 * EX;
  constexpr int OR = RTR ? RO / 2 : RO;  // output rows per CTA (per cluster with a K split)
  constexpr int WK = NWC / WT, TPW = TT / WT, MP = MT * 8, RT = TT * 16, RS = RT + 4;
  constexpr int UPW = SK / 32 / WK;  // units per warp per stage
  static_assert(UPW * WK * 32 == SK, "stage units must split evenly over the k-warps");
  constexpr int TB = 768;               // compressed bytes per (32-k unit, 16-row tile)
  constexpr int US = T * TB + 12 * NL;  // per unit
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t full[MAXST], empty[MAXST], rbar;
  __shared__ float s_rs[RO];  // the rows' scales (fetched during the stream, stored before the epilogue)
  // this CTA's exception slots [warp][g8][EQ] and then (o0, o1) of the rest, by bulk copy with stage 0
  // (a cold load of its own would wait at the DRAM behind the weight stream)
  constexpr int SQ = NWC * 8 * EQ + 2;
  __shared__ __align__(16) int2 s_exq[SQ];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int C = gridDim.x, c = (a.flags & 64) ? C - 1 - blockIdx.x : blockIdx.x;  // (profiling: reversed work order)
  const int kp = CS > 1 ? c % CS : 0, xk0 = kp * a.KC;  // this CTA's K part
  const uint32_t sbase = smem_u32(smem);
  if (((unsigned long long*)0) && tid == 0) ((unsigned long long*)0)[c * 8 + 0] = gtime();
  // early (XT, dbg bit 5): tid 0 issues the ring's first stages, weights and x box, right after the
  // mbarrier init (the producer's own first copies wait out the block's setup and cold code fetches,
  // and the x prefetches ahead of them cost ~0.13 us of copy-engine time each)
  const bool early = XT && (a.dbg & 32);
  // x128 (the X128 kernels): the x box in 128-byte rows, a 64-k unit pair each
  constexpr bool x128 = XT && X128 && UPW % 2 == 0;
  constexpr int xcol = x128 ? 64 : 32;  // (the box's k per row)
  const int nr = min(a.nstage, a.NQ);
  if (tid == 0 && !early) {  // the first stages' weights toward L2 from the kernel's first instructions (the
    // ring's own first loads issue only after the cold instruction fetches of the setup below; all
    // of it kept short, as each new instruction line here is a DRAM round trip)
    constexpr uint32_t wb = SK / 32 * US;
    const size_t step = a.layout ? (size_t)C * wb : wb;
    const uint8_t* p = a.w + (a.layout ? (size_t)c : (size_t)c * a.NQ) * wb;
#pragma unroll 1
    for (int q = 0; q < min(a.pfw, a.NQ); ++q, p += step) bulk_prefetch_l2(p, wb);
    if (a.pfx) {  // and x (each (row, stage) chunk of this K part by one of the CTAs sharing it)
      const int G = C / CS;
#pragma unroll 1
      for (int u = c / CS; u < a.m * a.NQ; u += G) {
        const int r = u / a.NQ, qq = u - r * a.NQ;
        bulk_prefetch_l2(a.x + ((size_t)r * a.K + xk0 + (size_t)qq * SK) * 2, SK * 2);
      }
    }
    if constexpr (XT) asm volatile("prefetch.tensormap [%0];\n" ::"l"(&a.xmap) : "memory");
  }
  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < a.nstage; ++i) {
      mb_init(smem_u32(&full[i]), XT ? 1 : 1 + 32 * NXW);
      mb_init(smem_u32(&empty[i]), NWC);
    }
    if (CS > 1) {  // the other ranks' partial sums for this CTA's outputs (8 bytes per output pair)
      mb_init(smem_u32(&rbar), 1);
      if constexpr (FE)  // (FE: every k-warp of the partner pushes (token pair, row) values for this rank's rows)
        mb_expect_tx(smem_u32(&rbar), (CS - 1) * (NWC / WT) * (OR / CS) * a.m * 4);
      else
        mb_expect_tx(smem_u32(&rbar), (CS - 1) * (a.m * OR / 2 / CS) * 8);  // (exactly the pairs pushed)
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (XT)
      if (early) {
        constexpr uint32_t XB = SK / 32 * MP * 64, wb = SK / 32 * US;
        const size_t step = a.layout ? (size_t)C * wb : wb;
        const uint8_t* p = a.w + (a.layout ? (size_t)c : (size_t)c * a.NQ) * wb;
#pragma unroll 1
        for (int q = 0; q < nr; ++q, p += step) {
          const uint32_t st = sbase + q * a.stage_bytes, fb = smem_u32(&full[q]);
          mb_expect_tx(fb, wb + (a.flags & 4 ? 0 : XB) + (q == 0 ? SQ * 8 : 0));
          if (q == 0) bulk_g2s(smem_u32(s_exq), a.exq + (size_t)c * SQ, SQ * 8, fb);
          bulk_g2s(st, p, wb, fb);
          if (!(a.flags & 4)) tma_load3(st + a.xoff, &a.xmap, 0, 0, (xk0 + q * SK) / xcol, fb);
        }
        // then the weights of the next stages and the later stages' x toward L2
#pragma unroll 1
        for (int q = nr; q < min(nr + a.pfw, a.NQ); ++q, p += step) bulk_prefetch_l2(p, wb);
        if (a.pfx) {  // (each (row, stage) chunk of this K part by one of the CTAs sharing it)
          const int G = C / CS;
#pragma unroll 1
          for (int u = c / CS; u < a.m * a.NQ; u += G) {
            const int r = u / a.NQ, qq = u - r * a.NQ;
            if (qq >= nr) bulk_prefetch_l2(a.x + ((size_t)r * a.K + xk0 + (size_t)qq * SK) * 2, SK * 2);
          }
        }
      }
  }
  __syncthreads();
  if (CS > 1) cluster_arrive();  // (waited for before the first push to another rank)
  const int UPS = a.SK / 32;
  const uint32_t wbytes = UPS * US;

  if (warp >= NWC) {
    if (a.flags & 16) return;  // (timing experiments: consumers alone, on whatever the ring holds)
    if constexpr (XT)
      if (warp > NWC) return;  // (x by the weight copier's tensor-map copies)
    const int q0 = early ? nr : 0;  // (early: tid 0 issued stages < q0)
    int slot = q0 % a.nstage, round = q0 / a.nstage;
    const int xrow = a.SK * 2, cpr = xrow / 16, xl = (warp - NWC - 1) * 32 + lane;
    if (warp == NWC && lane == 0 && !(a.flags & 4) && !a.pfx && !early) {
      // x into L2 ahead of the weight stream (else the first stages' x waits behind every CTA's first
      // weight stages at the DRAM), each (row, stage) chunk of this K part by one of the CTAs sharing it
      const int G = C / CS;
      for (int u = c / CS; u < a.m * a.NQ; u += G) {
        const int r = u / a.NQ, qq = u - r * a.NQ;
        bulk_prefetch_l2(a.x + ((size_t)r * a.K + xk0 + (size_t)qq * a.SK) * 2, xrow);
      }
    }
    for (int q = q0; q < a.NQ; ++q) {
      if (round > 0) mb_wait(smem_u32(&empty[slot]), (round - 1) & 1);
      const uint32_t st = sbase + slot * a.stage_bytes, fb = smem_u32(&full[slot]);
      if (warp == NWC) {
        if (lane == 0) {
          constexpr uint32_t XB = SK / 32 * MP * 64;  // (XT: the stage's x box)
          if constexpr (XT) mb_expect_tx(fb, wbytes + (a.flags & 4 ? 0 : XB) + (q == 0 ? SQ * 8 : 0));
          else mb_expect_tx(fb, wbytes + (a.xbulk && !(a.flags & 4) ? a.m * xrow : 0) + (q == 0 ? SQ * 8 : 0));
          size_t blk = a.layout ? (size_t)q * C + c : (size_t)c * a.NQ + q;
          if (a.flags & 8) blk = (size_t)(q & 1) * C + c;  // (timing experiments: weights from L2)
          if (q == 0) bulk_g2s(smem_u32(s_exq), a.exq + (size_t)c * SQ, SQ * 8, fb);
          bulk_g2s(st, a.w + blk * wbytes, wbytes, fb);
          if constexpr (XT)
            if (!(a.flags & 4)) tma_load3(st + a.xoff, &a.xmap, 0, 0, (xk0 + q * SK) / xcol, fb);
        }
      } else {
        const uint8_t* xs = a.x + ((size_t)xk0 + (size_t)q * a.SK) * 2;
        if (a.flags & 4) {  // (timing experiments: no x)
        } else if (a.xbulk) {
          for (int r = xl; r < a.m; r += NXW * 32) bulk_g2s(st + a.xoff + r * a.xstride, xs + (size_t)r * a.K * 2, xrow, fb);
        } else {
          for (int ch = xl; ch < a.m * cpr; ch += NXW * 32) {
            const int r = ch / cpr, cc = ch - r * cpr;
            cp_async16(st + a.xoff + r * a.xstride + cc * 16, xs + (size_t)r * a.K * 2 + cc * 16);
          }
        }
        mb_arrive_cp(fb);
      }
      if (++slot == a.nstage) { slot = 0; ++round; }
    }
    return;
  }

  const int wt = warp % WT, wk = warp / WT;
  const int g8 = lane >> 2, t4 = lane & 3;
  // x128: this lane's ldmatrix row in a unit pair's 8-token block (SWIZZLE_128B: chunk ^ row; the odd unit ^ 64)
  const uint32_t xlo = (lane & 7) * 128 + (((lane >> 3) ^ (lane & 7)) << 4);
  constexpr int XU = XT ? MP * 64 : 64;  // x bytes per 32-k unit (a token's, or XT: all MP tokens')
  int xro[MT];  // this lane's x row offsets (rows past m read row m - 1: those outputs are dropped)
#pragma unroll
  for (int b = 0; b < MT; ++b) xro[b] = min(b * 8 + g8, a.m - 1) * a.xstride + t4 * 16;
  // the exceptions' corrections x * (a - 2^-15), added straight into the accumulators that hold their
  // rows: up to EQ per lane (rows g8, g8 + 8 of this warp's tiles; packed per lane), their entries
  // loaded now, x after the first stage, added before the last stage's wait (off the epilogue)
  const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(a.x);
  int2 sq[EQ];  // (k within the K part, tile * 2 + half << 20; a) of this lane's exceptions
  int o0 = 0, o1 = 0;  // the CTA's exceptions beyond the lanes' slots
  const int q1 = min(1, a.NQ - 1);
  float rs_own = 0.f;
  // the slotted exceptions' corrections, by slot (each lands in one stage), into the accumulators after the
  // loop; the stages holding any of the warp's (bit q; q >= 32 always checked), their a - 2^-15
  float xc[EQ][MT][2], avm[EQ];
  uint32_t wqm = 0;
#pragma unroll
  for (int j = 0; j < EQ; ++j)
#pragma unroll
    for (int b = 0; b < MT; ++b) xc[j][b][0] = xc[j][b][1] = 0.f;
  float rsr[FE ? TPW : 1][2];  // (FE: the scales of this lane's rows g8, g8 + 8 of its tiles)
  // (m <= 8: NA independent accumulator sets, one per (unit, k16 half) of a stage, so its mma chain is short)
  // (A/B at 1230/1755: unpooler slice -0.3, v1 o -0.1; qkv (3 tiles per warp) +0.05-0.13, so TPW <= 2 only)
  constexpr int NA = MT == 1 && TPW <= 2 ? (2 * UPW < 8 ? 2 * UPW : 8) : 1;
  float accs[NA][TPW][MT][4];
  float (&acc)[TPW][MT][4] = accs[0];
#pragma unroll
  for (int sa = 0; sa < NA; ++sa)
#pragma unroll
    for (int i = 0; i < TPW; ++i)
#pragma unroll
      for (int b = 0; b < MT; ++b)
#pragma unroll
        for (int e = 0; e < 4; ++e) accs[sa][i][b][e] = 0.f;

  int slot = 0, round = 0;
  for (int q = 0; q < a.NQ; ++q) {
    if (!(a.flags & 16)) mb_wait(smem_u32(&full[slot]), round & 1);
    if (((unsigned long long*)0) && tid == 0) {
      if (q == 0) ((unsigned long long*)0)[c * 8 + 1] = gtime();
      if (q == a.NQ - 1) ((unsigned long long*)0)[c * 8 + 2] = gtime();
    }
    const uint8_t* st = smem + slot * a.stage_bytes;
    const uint8_t* stx = st + a.xoff;
    if (q == 0) {
#pragma unroll
      for (int j = 0; j < EQ; ++j) sq[j] = s_exq[(warp * 8 + g8) * EQ + j];
      o0 = s_exq[SQ - 1].x;
      o1 = s_exq[SQ - 1].y;
      uint32_t lm = 0;
#pragma unroll
      for (int j = 0; j < EQ; ++j) {
        const int k = sq[j].x & 0xFFFF;
        if (k < a.KC) lm |= 1u << min(k / SK, 31);
        avm[j] = __int_as_float(sq[j].y) - 3.0517578125e-05f;
      }
      wqm = __reduce_or_sync(0xFFFFFFFFu, lm);
    }
    if (q == q1) {
      if constexpr (FE) {
#pragma unroll
        for (int i = 0; i < TPW; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = (wt * TPW + i) * 16 + g8 + 8 * h;
            rsr[i][h] = r < RO ? a.rowscale[c * RO + r] : 0.f;
          }
      } else {
        if (tid < RO) rs_own = a.rowscale[c * RO + tid];  // (into smem after the loop: no stall here)
      }
    }
    // the corrections x * (a - 2^-15) of this lane's exceptions in this stage (stages in the warp's mask
    // only), each slot's into its own registers, with x from the stage (before the stage is handed back)
    if (q >= 32 || ((wqm >> q) & 1)) {  // (warp-uniform)
#pragma unroll
      for (int j = 0; j < EQ; ++j) {
        const int kk = (sq[j].x & 0xFFFF) - q * SK;
        if ((unsigned)kk < (unsigned)SK) {
#pragma unroll
          for (int b = 0; b < MT; ++b)
#pragma unroll
            for (int e = 0; e < 2; ++e)  // (the stage holds m rows of x; tokens past m read row m - 1, dropped)
              xc[j][b][e] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                x128 ? stx + (kk >> 6) * (MP * 128) + sw128(min(8 * b + 2 * t4 + e, a.m - 1), kk & 63)
                     : stx + min(8 * b + 2 * t4 + e, a.m - 1) * a.xstride + (XT ? (kk >> 5) * XU + (kk & 31) * 2 : kk * 2))) * avm[j];
        }
      }
    }
    {
      // all of this warp's loads for the stage first, then decode and mma
      uint4 xv[UPW][MT], smv[UPW][TPW];
      uint2 nbv[UPW][TPW];
#pragma unroll
      for (int uu = 0; uu < UPW; ++uu) {
        const int u = x128 ? 2 * (wk + (uu >> 1) * WK) + (uu & 1) : wk + uu * WK;
        if constexpr (!x128) {
#pragma unroll
          for (int b = 0; b < MT; ++b)
            xv[uu][b] = *reinterpret_cast<const uint4*>(stx + xro[b] + u * XU);
        } else {  // (one ldmatrix.x4 per 8 tokens: the unit's four 8-k chunks, the weights in that k order)
          const uint32_t xa = smem_u32(stx) + (u >> 1) * (MP * 128) + (xlo ^ ((uu & 1) << 6));
#pragma unroll
          for (int b = 0; b < MT; ++b) ldsm4(xa + b * 1024, xv[uu][b].x, xv[uu][b].y, xv[uu][b].z, xv[uu][b].w);
        }
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
          const int ti = wt * TPW + i;
          const uint8_t* bp = st + u * US + ti * TB;
          if (!EX || ti < T) {
            smv[uu][i] = *reinterpret_cast<const uint4*>(bp + lane * 16);
            nbv[uu][i] = *reinterpret_cast<const uint2*>(bp + 512 + lane * 8);
          } else if (lane < NL) {
            const uint2 v = *reinterpret_cast<const uint2*>(bp + lane * 8);
            smv[uu][i] = make_uint4(v.x, v.y, 0u, 0u);
            nbv[uu][i] = make_uint2(*reinterpret_cast<const uint32_t*>(bp + 8 * NL + lane * 4), 0u);
          } else {
            smv[uu][i] = make_uint4(0u, 0u, 0u, 0u);
            nbv[uu][i] = make_uint2(0u, 0u);
          }
        }
      }
      // the stage is in registers: hand it back before the math
      __syncwarp();
      if (lane == 0) mb_arrive(smem_u32(&empty[slot]));
#pragma unroll
      for (int uu = 0; uu < UPW; ++uu)
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
          const int ti = wt * TPW + i;
          uint4 a0, a1;
          if (!EX || ti < T) {
            decode16(smv[uu][i], nbv[uu][i], a0, a1);
          } else if (lane < NL) {
            decode8(make_uint2(smv[uu][i].x, smv[uu][i].y), nbv[uu][i].x, a0, a1);
          } else {
            a0 = make_uint4(0u, 0u, 0u, 0u); a1 = a0;
          }
#pragma unroll
          for (int b = 0; b < MT; ++b) {
            mma16816(accs[(2 * uu) % NA][i][b], a0, xv[uu][b].x, xv[uu][b].y);
            mma16816(accs[(2 * uu + 1) % NA][i][b], a1, xv[uu][b].z, xv[uu][b].w);
          }
        }
    }
    if (++slot == a.nstage) { slot = 0; ++round; }
  }
  // the slotted exceptions' corrections into the accumulators of their rows
#pragma unroll
  for (int j = 0; j < EQ; ++j) {
    if ((sq[j].x & 0xFFFF) < a.KC) {
      const int sel = (sq[j].x >> 20) & 31;
#pragma unroll
      for (int i = 0; i < TPW; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          if (sel == i * 2 + h) {
#pragma unroll
            for (int b = 0; b < MT; ++b)
#pragma unroll
              for (int e = 0; e < 2; ++e) acc[i][b][2 * h + e] += xc[j][b][e];
          }
    }
  }

#pragma unroll
  for (int sa = 1; sa < NA; ++sa)
#pragma unroll
    for (int i = 0; i < TPW; ++i)
#pragma unroll
      for (int b = 0; b < MT; ++b)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][b][e] += accs[sa][i][b][e];

  if constexpr (FE) {
    // one pass: each lane's scaled partial sums straight into the owning rank's slot [kp * WK + wk] of fin
    // ([slice][token][owned row], rows ORS apart: conflict-free stores and float2 reads; beyond the ring),
    // then the owner adds its slices
    static_assert(!RTR && CS <= 2, "FE: non-router, clusters of at most 2");
    constexpr int ORC = OR / CS, S = CS * WK, ORS = ORC + ((4 - ORC) % 16 + 16) % 16;
    static_assert(ORC % 2 == 0, "FE: row pairs per rank");
    float* fin = reinterpret_cast<float*>(smem + a.recv_off);
    const uint32_t fin_s = sbase + a.recv_off;
    uint32_t fin_p = 0, bar_p = 0;
    if constexpr (CS > 1) {
      cluster_wait();  // (the partner's buffer and mbarrier are live)
      fin_p = mapa_u32(fin_s, kp ^ 1);
      bar_p = mapa_u32(smem_u32(&rbar), kp ^ 1);
    }
    const int sl = kp * WK + wk;
#pragma unroll
    for (int i = 0; i < TPW; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = (wt * TPW + i) * 16 + g8 + 8 * h;
        if (r < RO) {
          const int o = CS > 1 ? r / ORC : 0, rl = r - o * ORC;
#pragma unroll
          for (int b = 0; b < MT; ++b)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int tok = 8 * b + 2 * t4 + e;
              if (tok < a.m) {
                const float v = acc[i][b][2 * h + e] * rsr[i][h];
                const uint32_t off = (uint32_t)(((sl * MP + tok) * ORS + rl) * 4);
                if (CS == 1 || o == kp) *reinterpret_cast<float*>(smem + a.recv_off + off) = v;
                else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n"
                                  ::"r"(fin_p + off), "f"(v), "r"(bar_p) : "memory");
              }
            }
        }
      }
    bar_sync(1, NWC * 32);
    if constexpr (CS > 1) mb_wait(smem_u32(&rbar), 0);
    const int items = a.m * (ORC / 2);
    for (int idx = tid; idx < items; idx += NWC * 32) {
      const int tok = idx / (ORC / 2), rp = idx - tok * (ORC / 2);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int sx = 0; sx < S; ++sx) {
        const float2 u = *reinterpret_cast<const float2*>(fin + (sx * MP + tok) * ORS + 2 * rp);
        v0 += u.x;
        v1 += u.y;
      }
      *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)tok * a.N + (c / CS) * OR + kp * ORC + 2 * rp) =
          pack_bf16(v0, v1);
    }
    if (((unsigned long long*)0) && tid == 0) ((unsigned long long*)0)[c * 8 + 3] = gtime();
    return;
  } else {

  const long long t_le = 0;  // (profiling, flag 128: epilogue stamps in cycles from here)
  auto stamp = [&](int sl) {
    if (((unsigned long long*)0) && tid == 0) ((unsigned long long*)0)[c * 8 + sl] = (a.flags & 128) ? (unsigned long long)(clock64() - t_le) : gtime();
  };
  bar_sync(1, NWC * 32);  // (red overlays the rings, which every consumer has now read)
  float* red = reinterpret_cast<float*>(smem);
  float* rb = red + wk * MP * RS;
#pragma unroll
  for (int i = 0; i < TPW; ++i)
#pragma unroll
    for (int b = 0; b < MT; ++b) {
      const int row = (wt * TPW + i) * 16 + g8, tok = 8 * b + 2 * t4;
      rb[tok * RS + row] = acc[i][b][0];
      rb[(tok + 1) * RS + row] = acc[i][b][1];
      rb[tok * RS + row + 8] = acc[i][b][2];
      rb[(tok + 1) * RS + row + 8] = acc[i][b][3];
    }
  if (tid < RO) s_rs[tid] = rs_own;
  bar_sync(1, NWC * 32);
  stamp(4);
  if (o1 > o0) {  // (CTA-uniform) exceptions beyond the lanes' slots: atomically into the slice sums
    for (int p = tid; p < (o1 - o0) * a.m; p += NWC * 32) {
      const int e = o0 + p / a.m, t = p - (p / a.m) * a.m, rk = a.exc_rk[e];
      const float xv = __bfloat162float(xb[(size_t)t * a.K + xk0 + (rk & 0xFFFF)]);
      atomicAdd(red + t * RS + ((rk >> 16) & 0xFF), fmaf(xv, a.exc_a[e], -xv * 3.0517578125e-05f));
    }
    bar_sync(1, NWC * 32);
  }
  stamp(5);
  const int items = a.m * OR / 2;  // output pairs (tok, row, row + 1)
  // this CTA's sum of the k-warp slices for one output pair, rescaled (FP32; hi + lo for the router)
  auto row_sum = [&](int tok, int row) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WK; ++w) v += red[w * MP * RS + tok * RS + row];
    return v * s_rs[row];
  };
  auto pair_sum = [&](int tok, int row) {
    float2 v = make_float2(row_sum(tok, row), row_sum(tok, row + 1));
    if constexpr (RTR) { v.x += row_sum(tok, row + OR); v.y += row_sum(tok, row + OR + 1); }
    return v;
  };
  auto store = [&](int tok, int n, float2 v) {
    if constexpr (RTR) *reinterpret_cast<float2*>(reinterpret_cast<float*>(a.out) + (size_t)tok * a.N + n) = v;
    else *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)tok * a.N + n) = pack_bf16(v.x, v.y);
  };
  constexpr int NT_ = NWC * 32, IT1 = (MP * (OR / 2) + NT_ - 1) / NT_;  // (each thread's items, at most)
  if constexpr (CS == 1) {
#pragma unroll
    for (int it = 0; it < IT1; ++it) {
      const int idx = tid + it * NT_;
      if (idx < items) {
        const int tok = idx / (OR / 2), row = (idx - tok * (OR / 2)) * 2;
        store(tok, c * OR + row, pair_sum(tok, row));
      }
    }
  } else {
    // rank o of the cluster owns row pairs [o * PPC, (o + 1) * PPC) of every token: every rank pushes
    // its partial sums for them into slot (its rank) of o's buffer, which o adds up once its mbarrier
    // has them all (an owner by row pair, so all the index arithmetic is by constants)
    constexpr int PP = OR / 2, PPC = PP / CS;  // row pairs per token, per rank
    static_assert(PPC * CS == PP, "the row pairs must split evenly over the cluster");
    const int ipc = a.m * PPC, ips = (ipc + 1) & ~1;
    const uint32_t rbuf = sbase + a.recv_off, rb_bar = smem_u32(&rbar);
    float2* rvw = reinterpret_cast<float2*>(smem + a.recv_off);
    cluster_wait();
    stamp(6);
    const uint32_t rbuf_p = mapa_u32(rbuf, kp ^ 1), rb_bar_p = mapa_u32(rb_bar, kp ^ 1);  // (CS = 2: the partner's)
#pragma unroll
    for (int it = 0; it < IT1; ++it) {
      const int idx = tid + it * NT_;
      if (idx < items) {
        const int tok = idx / PP, rp = idx - tok * PP;
        const float2 v = pair_sum(tok, 2 * rp);
        const int o = rp / PPC, j = tok * PPC + (rp - o * PPC);
        if (o == kp || (a.dbg & 2)) rvw[kp * ips + j] = v;
        else if (CS == 2) st_async_f2(rbuf_p + (kp * ips + j) * 8, v.x, v.y, rb_bar_p);
        else st_async_f2(mapa_u32(rbuf + (kp * ips + j) * 8, o), v.x, v.y, mapa_u32(rb_bar, o));
      }
    }
    stamp(7);
    if (!(a.dbg & 2)) mb_wait(rb_bar, 0);
    bar_sync(1, NWC * 32);  // (own slot)
    const float2* rv = rvw;
    constexpr int IT2 = (MP * PPC + NT_ - 1) / NT_;
#pragma unroll
    for (int it = 0; it < IT2; ++it) {
      const int j = tid + it * NT_;
      if (j < ipc) {
        float2 v = rv[kp * ips + j];
#pragma unroll
        for (int r = 0; r < CS; ++r)
          if (r != kp) { v.x += rv[r * ips + j].x; v.y += rv[r * ips + j].y; }
        const int tok = j / PPC, rp = kp * PPC + (j - tok * PPC);
        store(tok, (c / CS) * OR + 2 * rp, v);
      }
    }
  }
  if (((unsigned long long*)0) && tid == 0) ((unsigned long long*)0)[c * 8 + 3] = gtime();
  if (((unsigned long long*)0) && tid == 0 && (a.flags & 32)) {  // (profiling: this CTA's SM in slot 7)
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    ((unsigned long long*)0)[c * 8 + 7] = smid;
  }
  }  // (!FE)
}

// Kernel C with the token-pair cluster epilogue (CS = 2, non-router; else as comp_kernel)
template <int MT, int T, int WT, int EX, int SK, int CS, int NWC, bool RTR, bool XT, bool X128, bool FE>
__global__ void __launch_bounds__(nthr_c(NWC), 1) comp_tp(const __grid_constant__ typename CAT<XT>::type a) {
  constexpr int TT = T + (EX ? 1 : 0), RO = T * 16 + EX, NL = 4 * EX;
  constexpr int OR = RTR ? RO / 2 : RO;  // output rows per CTA (per cluster with a K split)
  constexpr int WK = NWC / WT, TPW = TT / WT, MP = MT * 8, RT = TT * 16, RS = RT + 4;
  constexpr int UPW = SK / 32 / WK;  // units per warp per stage
  static_assert(UPW * WK * 32 == SK, "stage units must split evenly over the k-warps");
  constexpr int TB = 768;               // compressed bytes per (32-k unit, 16-row tile)
  constexpr int US = T * TB + 12 * NL;  // per unit
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t full[MAXST], empty[MAXST], rbar;
  __shared__ __align__(8) float s_rs[RO];  // the rows' scales (fetched during the stream, stored before the epilogue)
  // this CTA's exception slots [warp][g8][EQ] and then (o0, o1) of the rest, by bulk copy with stage 0
  // (a cold load of its own would wait at the DRAM behind the weight stream)
  constexpr int SQ = NWC * 8 * EQ + 2;
  __shared__ __align__(16) int2 s_exq[SQ];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int C = gridDim.x, c = (a.flags & 64) ? C - 1 - blockIdx.x : blockIdx.x;  // (profiling: reversed work order)
  const int kp = CS > 1 ? c % CS : 0, xk0 = kp * a.KC;  // this CTA's K part
  const uint32_t sbase = smem_u32(smem);
  if (((unsigned long long*)0) && tid == 0) ((unsigned long long*)0)[c * 8 + 0] = gtime();
  // early (XT, dbg bit 5): tid 0 issues the ring's first stages, weights and x box, right after the
  // mbarrier init (the producer's own first copies wait out the block's setup and cold code fetches,
  // and the x prefetches ahead of them cost ~0.13 us of copy-engine time each)
  const bool early = XT && (a.dbg & 32);
  // x128 (the X128 kernels): the x box in 128-byte rows, a 64-k unit pair each
  constexpr bool x128 = XT && X128 && UPW % 2 == 0;
  constexpr int xcol = x128 ? 64 : 32;  // (the box's k per row)
  const int nr = min(a.nstage, a.NQ);
  if (tid == 0 && !early) {  // the first stages' weights toward L2 from the kernel's first instructions (the
    // ring's own first loads issue only after the cold instruction fetches of the setup below; all
    // of it kept short, as each new instruction line here is a DRAM round trip)
    constexpr uint32_t wb = SK / 32 * US;
    const size_t step = a.layout ? (size_t)C * wb : wb;
    const uint8_t* p = a.w + (a.layout ? (size_t)c : (size_t)c * a.NQ) * wb;
#pragma unroll 1
    for (int q = 0; q < min(a.pfw, a.NQ); ++q, p += step) bulk_prefetch_l2(p, wb);
    if (a.pfx) {  // and x (each (row, stage) chunk of this K part by one of the CTAs sharing it)
      const int G = C / CS;
#pragma unroll 1
      for (int u = c / CS; u < a.m * a.NQ; u += G) {
        const int r = u / a.NQ, qq = u - r * a.NQ;
        bulk_prefetch_l2(a.x + ((size_t)r * a.K + xk0 + (size_t)qq * SK) * 2, SK * 2);
      }
    }
    if constexpr (XT) asm volatile("prefetch.tensormap [%0];\n" ::"l"(&a.xmap) : "memory");
  }
  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < a.nstage; ++i) {
      mb_init(smem_u32(&full[i]), XT ? 1 : 1 + 32 * NXW);
      mb_init(smem_u32(&empty[i]), NWC);
    }
    if (CS > 1) {  // the other ranks' partial sums for this CTA's outputs (8 bytes per output pair)
      mb_init(smem_u32(&rbar), 1);
      if constexpr (FE)  // (FE: every k-warp of the partner pushes (token pair, row) values for this rank's rows)
        mb_expect_tx(smem_u32(&rbar), (CS - 1) * (NWC / WT) * (OR / CS) * a.m * 4);
      else if constexpr (CS == 2 && !RTR)  // (TP: a float4 per (token pair, row pair))
        mb_expect_tx(smem_u32(&rbar), ((a.m + 1) / 2) * (OR / 2 / CS) * 16);
      else
        mb_expect_tx(smem_u32(&rbar), (CS - 1) * (a.m * OR / 2 / CS) * 8);  // (exactly the pairs pushed)
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (XT)
      if (early) {
        constexpr uint32_t XB = SK / 32 * MP * 64, wb = SK / 32 * US;
        const size_t step = a.layout ? (size_t)C * wb : wb;
        const uint8_t* p = a.w + (a.layout ? (size_t)c : (size_t)c * a.NQ) * wb;
#pragma unroll 1
        for (int q = 0; q < nr; ++q, p += step) {
          const uint32_t st = sbase + q * a.stage_bytes, fb = smem_u32(&full[q]);
          mb_expect_tx(fb, wb + (a.flags & 4 ? 0 : XB) + (q == 0 ? SQ * 8 : 0));
          if (q == 0) bulk_g2s(smem_u32(s_exq), a.exq + (size_t)c * SQ, SQ * 8, fb);
          bulk_g2s(st, p, wb, fb);
          if (!(a.flags & 4)) tma_load3(st + a.xoff, &a.xmap, 0, 0, (xk0 + q * SK) / xcol, fb);
        }
        // then the weights of the next stages and the later stages' x toward L2
#pragma unroll 1
        for (int q = nr; q < min(nr + a.pfw, a.NQ); ++q, p += step) bulk_prefetch_l2(p, wb);
        if (a.pfx) {  // (each (row, stage) chunk of this K part by one of the CTAs sharing it)
          const int G = C / CS;
#pragma unroll 1
          for (int u = c / CS; u < a.m * a.NQ; u += G) {
            const int r = u / a.NQ, qq = u - r * a.NQ;
            if (qq >= nr) bulk_prefetch_l2(a.x + ((size_t)r * a.K + xk0 + (size_t)qq * SK) * 2, SK * 2);
          }
        }
      }
  }
  __syncthreads();
  if (CS > 1) cluster_arrive();  // (waited for before the first push to another rank)
  const int UPS = a.SK / 32;
  const uint32_t wbytes = UPS * US;

  if (warp >= NWC) {
    if (a.flags & 16) return;  // (timing experiments: consumers alone, on whatever the ring holds)
    if constexpr (XT)
      if (warp > NWC) return;  // (x by the weight copier's tensor-map copies)
    const int q0 = early ? nr : 0;  // (early: tid 0 issued stages < q0)
    int slot = q0 % a.nstage, round = q0 / a.nstage;
    const int xrow = a.SK * 2, cpr = xrow / 16, xl = (warp - NWC - 1) * 32 + lane;
    if (warp == NWC && lane == 0 && !(a.flags & 4) && !a.pfx && !early) {
      // x into L2 ahead of the weight stream (else the first stages' x waits behind every CTA's first
      // weight stages at the DRAM), each (row, stage) chunk of this K part by one of the CTAs sharing it
      const int G = C / CS;
      for (int u = c / CS; u < a.m * a.NQ; u += G) {
        const int r = u / a.NQ, qq = u - r * a.NQ;
        bulk_prefetch_l2(a.x + ((size_t)r * a.K + xk0 + (size_t)qq * a.SK) * 2, xrow);
      }
    }
    for (int q = q0; q < a.NQ; ++q) {
      if (round > 0) mb_wait(smem_u32(&empty[slot]), (round - 1) & 1);
      const uint32_t st = sbase + slot * a.stage_bytes, fb = smem_u32(&full[slot]);
      if (warp == NWC) {
        if (lane == 0) {
          constexpr uint32_t XB = SK / 32 * MP * 64;  // (XT: the stage's x box)
          if constexpr (XT) mb_expect_tx(fb, wbytes + (a.flags & 4 ? 0 : XB) + (q == 0 ? SQ * 8 : 0));
          else mb_expect_tx(fb, wbytes + (a.xbulk && !(a.flags & 4) ? a.m * xrow : 0) + (q == 0 ? SQ * 8 : 0));
          size_t blk = a.layout ? (size_t)q * C + c : (size_t)c * a.NQ + q;
          if (a.flags & 8) blk = (size_t)(q & 1) * C + c;  // (timing experiments: weights from L2)
          if (q == 0) bulk_g2s(smem_u32(s_exq), a.exq + (size_t)c * SQ, SQ * 8, fb);
          bulk_g2s(st, a.w + blk * wbytes, wbytes, fb);
          if constexpr (XT)
            if (!(a.flags & 4)) tma_load3(st + a.xoff, &a.xmap, 0, 0, (xk0 + q * SK) / xcol, fb);
        }
      } else {
        const uint8_t* xs = a.x + ((size_t)xk0 + (size_t)q * a.SK) * 2;
        if (a.flags & 4) {  // (timing experiments: no x)
        } else if (a.xbulk) {
          for (int r = xl; r < a.m; r += NXW * 32) bulk_g2s(st + a.xoff + r * a.xstride, xs + (size_t)r * a.K * 2, xrow, fb);
        } else {
          for (int ch = xl; ch < a.m * cpr; ch += NXW * 32) {
            const int r = ch / cpr, cc = ch - r * cpr;
            cp_async16(st + a.xoff + r * a.xstride + cc * 16, xs + (size_t)r * a.K * 2 + cc * 16);
          }
        }
        mb_arrive_cp(fb);
      }
      if (++slot == a.nstage) { slot = 0; ++round; }
    }
    return;
  }

  const int wt = warp % WT, wk = warp / WT;
  const int g8 = lane >> 2, t4 = lane & 3;
  // x128: this lane's ldmatrix row in a unit pair's 8-token block (SWIZZLE_128B: chunk ^ row; the odd unit ^ 64)
  const uint32_t xlo = (lane & 7) * 128 + (((lane >> 3) ^ (lane & 7)) << 4);
  constexpr int XU = XT ? MP * 64 : 64;  // x bytes per 32-k unit (a token's, or XT: all MP tokens')
  int xro[MT];  // this lane's x row offsets (rows past m read row m - 1: those outputs are dropped)
#pragma unroll
  for (int b = 0; b < MT; ++b) xro[b] = min(b * 8 + g8, a.m - 1) * a.xstride + t4 * 16;
  // the exceptions' corrections x * (a - 2^-15), added straight into the accumulators that hold their
  // rows: up to EQ per lane (rows g8, g8 + 8 of this warp's tiles; packed per lane), their entries
  // loaded now, x after the first stage, added before the last stage's wait (off the epilogue)
  const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(a.x);
  int2 sq[EQ];  // (k within the K part, tile * 2 + half << 20; a) of this lane's exceptions
  int o0 = 0, o1 = 0;  // the CTA's exceptions beyond the lanes' slots
  const int q1 = min(1, a.NQ - 1);
  float rs_own = 0.f;
  // the slotted exceptions' corrections, by slot (each lands in one stage), into the accumulators after the
  // loop; the stages holding any of the warp's (bit q; q >= 32 always checked), their a - 2^-15
  float xc[EQ][MT][2], avm[EQ];
  uint32_t wqm = 0;
#pragma unroll
  for (int j = 0; j < EQ; ++j)
#pragma unroll
    for (int b = 0; b < MT; ++b) xc[j][b][0] = xc[j][b][1] = 0.f;
  float rsr[FE ? TPW : 1][2];  // (FE: the scales of this lane's rows g8, g8 + 8 of its tiles)
  // (m <= 8: NA independent accumulator sets, one per (unit, k16 half) of a stage, so its mma chain is short)
  // (A/B at 1230/1755: unpooler slice -0.3, v1 o -0.1; qkv (3 tiles per warp) +0.05-0.13, so TPW <= 2 only)
  constexpr int NA = MT == 1 && TPW <= 2 ? (2 * UPW < 8 ? 2 * UPW : 8) : 1;
  float accs[NA][TPW][MT][4];
  float (&acc)[TPW][MT][4] = accs[0];
#pragma unroll
  for (int sa = 0; sa < NA; ++sa)
#pragma unroll
    for (int i = 0; i < TPW; ++i)
#pragma unroll
      for (int b = 0; b < MT; ++b)
#pragma unroll
        for (int e = 0; e < 4; ++e) accs[sa][i][b][e] = 0.f;

  int slot = 0, round = 0;
  for (int q = 0; q < a.NQ; ++q) {
    if (!(a.flags & 16)) mb_wait(smem_u32(&full[slot]), round & 1);
    if (((unsigned long long*)0) && tid == 0) {
      if (q == 0) ((unsigned long long*)0)[c * 8 + 1] = gtime();
      if (q == a.NQ - 1) ((unsigned long long*)0)[c * 8 + 2] = gtime();
    }
    const uint8_t* st = smem + slot * a.stage_bytes;
    const uint8_t* stx = st + a.xoff;
    if (q == 0) {
#pragma unroll
      for (int j = 0; j < EQ; ++j) sq[j] = s_exq[(warp * 8 + g8) * EQ + j];
      o0 = s_exq[SQ - 1].x;
      o1 = s_exq[SQ - 1].y;
      uint32_t lm = 0;
#pragma unroll
      for (int j = 0; j < EQ; ++j) {
        const int k = sq[j].x & 0xFFFF;
        if (k < a.KC) lm |= 1u << min(k / SK, 31);
        avm[j] = __int_as_float(sq[j].y) - 3.0517578125e-05f;
      }
      wqm = __reduce_or_sync(0xFFFFFFFFu, lm);
    }
    if (q == q1) {
      if constexpr (FE) {
#pragma unroll
        for (int i = 0; i < TPW; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = (wt * TPW + i) * 16 + g8 + 8 * h;
            rsr[i][h] = r < RO ? a.rowscale[c * RO + r] : 0.f;
          }
      } else {
        if (tid < RO) rs_own = a.rowscale[c * RO + tid];  // (into smem after the loop: no stall here)
      }
    }
    // the corrections x * (a - 2^-15) of this lane's exceptions in this stage (stages in the warp's mask
    // only), each slot's into its own registers, with x from the stage (before the stage is handed back)
    if (q >= 32 || ((wqm >> q) & 1)) {  // (warp-uniform)
#pragma unroll
      for (int j = 0; j < EQ; ++j) {
        const int kk = (sq[j].x & 0xFFFF) - q * SK;
        if ((unsigned)kk < (unsigned)SK) {
#pragma unroll
          for (int b = 0; b < MT; ++b)
#pragma unroll
            for (int e = 0; e < 2; ++e)  // (the stage holds m rows of x; tokens past m read row m - 1, dropped)
              xc[j][b][e] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                x128 ? stx + (kk >> 6) * (MP * 128) + sw128(min(8 * b + 2 * t4 + e, a.m - 1), kk & 63)
                     : stx + min(8 * b + 2 * t4 + e, a.m - 1) * a.xstride + (XT ? (kk >> 5) * XU + (kk & 31) * 2 : kk * 2))) * avm[j];
        }
      }
    }
    {
      // all of this warp's loads for the stage first, then decode and mma
      uint4 xv[UPW][MT], smv[UPW][TPW];
      uint2 nbv[UPW][TPW];
#pragma unroll
      for (int uu = 0; uu < UPW; ++uu) {
        const int u = x128 ? 2 * (wk + (uu >> 1) * WK) + (uu & 1) : wk + uu * WK;
        if constexpr (!x128) {
#pragma unroll
          for (int b = 0; b < MT; ++b)
            xv[uu][b] = *reinterpret_cast<const uint4*>(stx + xro[b] + u * XU);
        } else {  // (one ldmatrix.x4 per 8 tokens: the unit's four 8-k chunks, the weights in that k order)
          const uint32_t xa = smem_u32(stx) + (u >> 1) * (MP * 128) + (xlo ^ ((uu & 1) << 6));
#pragma unroll
          for (int b = 0; b < MT; ++b) ldsm4(xa + b * 1024, xv[uu][b].x, xv[uu][b].y, xv[uu][b].z, xv[uu][b].w);
        }
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
          const int ti = wt * TPW + i;
          const uint8_t* bp = st + u * US + ti * TB;
          if (!EX || ti < T) {
            smv[uu][i] = *reinterpret_cast<const uint4*>(bp + lane * 16);
            nbv[uu][i] = *reinterpret_cast<const uint2*>(bp + 512 + lane * 8);
          } else if (lane < NL) {
            const uint2 v = *reinterpret_cast<const uint2*>(bp + lane * 8);
            smv[uu][i] = make_uint4(v.x, v.y, 0u, 0u);
            nbv[uu][i] = make_uint2(*reinterpret_cast<const uint32_t*>(bp + 8 * NL + lane * 4), 0u);
          } else {
            smv[uu][i] = make_uint4(0u, 0u, 0u, 0u);
            nbv[uu][i] = make_uint2(0u, 0u);
          }
        }
      }
      // the stage is in registers: hand it back before the math
      __syncwarp();
      if (lane == 0) mb_arrive(smem_u32(&empty[slot]));
#pragma unroll
      for (int uu = 0; uu < UPW; ++uu)
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
          const int ti = wt * TPW + i;
          uint4 a0, a1;
          if (!EX || ti < T) {
            decode16(smv[uu][i], nbv[uu][i], a0, a1);
          } else if (lane < NL) {
            decode8(make_uint2(smv[uu][i].x, smv[uu][i].y), nbv[uu][i].x, a0, a1);
          } else {
            a0 = make_uint4(0u, 0u, 0u, 0u); a1 = a0;
          }
#pragma unroll
          for (int b = 0; b < MT; ++b) {
            mma16816(accs[(2 * uu) % NA][i][b], a0, xv[uu][b].x, xv[uu][b].y);
            mma16816(accs[(2 * uu + 1) % NA][i][b], a1, xv[uu][b].z, xv[uu][b].w);
          }
        }
    }
    if (++slot == a.nstage) { slot = 0; ++round; }
  }
  // the slotted exceptions' corrections into the accumulators of their rows
#pragma unroll
  for (int j = 0; j < EQ; ++j) {
    if ((sq[j].x & 0xFFFF) < a.KC) {
      const int sel = (sq[j].x >> 20) & 31;
#pragma unroll
      for (int i = 0; i < TPW; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          if (sel == i * 2 + h) {
#pragma unroll
            for (int b = 0; b < MT; ++b)
#pragma unroll
              for (int e = 0; e < 2; ++e) acc[i][b][2 * h + e] += xc[j][b][e];
          }
    }
  }

#pragma unroll
  for (int sa = 1; sa < NA; ++sa)
#pragma unroll
    for (int i = 0; i < TPW; ++i)
#pragma unroll
      for (int b = 0; b < MT; ++b)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][b][e] += accs[sa][i][b][e];

  if constexpr (FE) {
    // one pass: each lane's scaled partial sums straight into the owning rank's slot [kp * WK + wk] of fin
    // ([slice][token][owned row], rows ORS apart: conflict-free stores and float2 reads; beyond the ring),
    // then the owner adds its slices
    static_assert(!RTR && CS <= 2, "FE: non-router, clusters of at most 2");
    constexpr int ORC = OR / CS, S = CS * WK, ORS = ORC + ((4 - ORC) % 16 + 16) % 16;
    static_assert(ORC % 2 == 0, "FE: row pairs per rank");
    float* fin = reinterpret_cast<float*>(smem + a.recv_off);
    const uint32_t fin_s = sbase + a.recv_off;
    uint32_t fin_p = 0, bar_p = 0;
    if constexpr (CS > 1) {
      cluster_wait();  // (the partner's buffer and mbarrier are live)
      fin_p = mapa_u32(fin_s, kp ^ 1);
      bar_p = mapa_u32(smem_u32(&rbar), kp ^ 1);
    }
    const int sl = kp * WK + wk;
#pragma unroll
    for (int i = 0; i < TPW; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = (wt * TPW + i) * 16 + g8 + 8 * h;
        if (r < RO) {
          const int o = CS > 1 ? r / ORC : 0, rl = r - o * ORC;
#pragma unroll
          for (int b = 0; b < MT; ++b)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int tok = 8 * b + 2 * t4 + e;
              if (tok < a.m) {
                const float v = acc[i][b][2 * h + e] * rsr[i][h];
                const uint32_t off = (uint32_t)(((sl * MP + tok) * ORS + rl) * 4);
                if (CS == 1 || o == kp) *reinterpret_cast<float*>(smem + a.recv_off + off) = v;
                else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n"
                                  ::"r"(fin_p + off), "f"(v), "r"(bar_p) : "memory");
              }
            }
        }
      }
    bar_sync(1, NWC * 32);
    if constexpr (CS > 1) mb_wait(smem_u32(&rbar), 0);
    const int items = a.m * (ORC / 2);
    for (int idx = tid; idx < items; idx += NWC * 32) {
      const int tok = idx / (ORC / 2), rp = idx - tok * (ORC / 2);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int sx = 0; sx < S; ++sx) {
        const float2 u = *reinterpret_cast<const float2*>(fin + (sx * MP + tok) * ORS + 2 * rp);
        v0 += u.x;
        v1 += u.y;
      }
      *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)tok * a.N + (c / CS) * OR + kp * ORC + 2 * rp) =
          pack_bf16(v0, v1);
    }
    if (((unsigned long long*)0) && tid == 0) ((unsigned long long*)0)[c * 8 + 3] = gtime();
    return;
  } else {

  const long long t_le = 0;  // (profiling, flag 128: epilogue stamps in cycles from here)
  auto stamp = [&](int sl) {
    if (((unsigned long long*)0) && tid == 0) ((unsigned long long*)0)[c * 8 + sl] = (a.flags & 128) ? (unsigned long long)(clock64() - t_le) : gtime();
  };
  if constexpr (CS == 2 && !RTR) {
  // (TP) the slices by token pair: red [WK][MP / 2][RS][2] floats, (token, row) and (token + 1, row) side by side
  // (lanes' float2 stores 8-byte units t4 * RS + g8, RS = 4 mod 16; float4 loads 16-byte units tp * RS / 2 + rp,
  // RS / 2 = 2 mod 8, = PP mod 8 where a quarter warp crosses token pairs)
  static_assert(RS % 16 == 4, "TP: conflict-free float2 stores");
  bar_sync(1, NWC * 32);  // (red overlays the rings, which every consumer has now read)
  float* red = reinterpret_cast<float*>(smem);
  float* rb = red + wk * MP * RS;
#pragma unroll
  for (int i = 0; i < TPW; ++i)
#pragma unroll
    for (int b = 0; b < MT; ++b) {
      const int row = (wt * TPW + i) * 16 + g8, tp = 4 * b + t4;
      *reinterpret_cast<float2*>(rb + tp * 2 * RS + 2 * row) = make_float2(acc[i][b][0], acc[i][b][1]);
      *reinterpret_cast<float2*>(rb + tp * 2 * RS + 2 * (row + 8)) = make_float2(acc[i][b][2], acc[i][b][3]);
    }
  if (tid < RO) s_rs[tid] = rs_own;
  bar_sync(1, NWC * 32);
  stamp(4);
  if (o1 > o0) {  // (CTA-uniform) exceptions beyond the lanes' slots: atomically into the slice sums
    for (int p = tid; p < (o1 - o0) * a.m; p += NWC * 32) {
      const int e = o0 + p / a.m, t = p - (p / a.m) * a.m, rk = a.exc_rk[e];
      const float xv = __bfloat162float(xb[(size_t)t * a.K + xk0 + (rk & 0xFFFF)]);
      atomicAdd(red + (t >> 1) * 2 * RS + 2 * ((rk >> 16) & 0xFF) + (t & 1), fmaf(xv, a.exc_a[e], -xv * 3.0517578125e-05f));
    }
    bar_sync(1, NWC * 32);
  }
  stamp(5);
  // rank o of the cluster owns row pairs [o * PPC, (o + 1) * PPC) of every token pair: each (token pair, row pair)
  // sum not its own goes to slot kp of o's buffer [CS][MP / 2][PPC] float4 (.x .y: tokens 2 tp, 2 tp + 1 of row
  // 2 rp; .z .w: of row 2 rp + 1)
  constexpr int NT_ = NWC * 32, PP = OR / 2, PPC = PP / CS, HP = MP / 2, SL = HP * PPC;  // (SL: float4 per slot)
  static_assert(PPC * CS == PP, "the row pairs must split evenly over the cluster");
  static_assert(NT_ / PP >= 1, "a row pair per thread");
  const int ntp = (a.m + 1) / 2;
  const uint32_t rbuf = sbase + a.recv_off, rb_bar = smem_u32(&rbar);
  float4* rvw = reinterpret_cast<float4*>(smem + a.recv_off);
  cluster_wait();
  stamp(6);
  {
    // each thread one row pair rp, for token pairs t0 + TR * it (the threads past TR * PP idle)
    constexpr int TR = div_le(HP, NT_ / PP), ITR = HP / TR;
    const int rp = tid % PP, t0 = tid / PP;
    if (t0 < TR) {
      const float2 sc = *reinterpret_cast<const float2*>(s_rs + 2 * rp);
      float4 pv[ITR];  // (all the sums first: the pushes' asm would keep later loads behind them)
#pragma unroll
      for (int it = 0; it < ITR; ++it) {
        const float* r0 = red + (t0 + TR * it) * 2 * RS + 4 * rp;
        float4 v = *reinterpret_cast<const float4*>(r0);
#pragma unroll
        for (int w = 1; w < WK; ++w) {
          const float4 u = *reinterpret_cast<const float4*>(r0 + w * MP * RS);
          v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
        }
        pv[it] = make_float4(v.x * sc.x, v.y * sc.x, v.z * sc.y, v.w * sc.y);
      }
      const int o = rp / PPC, jr = rp - o * PPC;
      const bool own = o == kp || (a.dbg & 2);
      const uint32_t dst = mapa_u32(rbuf + (kp * SL + jr) * 16, kp ^ 1), dbar = mapa_u32(rb_bar, kp ^ 1);
#pragma unroll
      for (int it = 0; it < ITR; ++it) {
        const int tp = t0 + TR * it;
        if (tp < ntp) {
          if (own) rvw[kp * SL + tp * PPC + jr] = pv[it];
          else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                            ::"r"(dst + tp * (PPC * 16)), "f"(pv[it].x), "f"(pv[it].y), "f"(pv[it].z), "f"(pv[it].w), "r"(dbar)
                            : "memory");
        }
      }
    }
  }
  stamp(7);
  if (!(a.dbg & 2)) mb_wait(rb_bar, 0);
  bar_sync(1, NWC * 32);  // (own slot)
  {
    // each thread one owned row pair rq, for token pairs u0 + TR2 * it
    constexpr int TR2 = div_le(HP, NT_ / PPC), IT2 = HP / TR2;
    const int rq = tid % PPC, u0 = tid / PPC;
    if (u0 < TR2) {
      const float4* rv = rvw;
      float4 fv[IT2];
#pragma unroll
      for (int it = 0; it < IT2; ++it) {
        const int j = (u0 + TR2 * it) * PPC + rq;
        const float4 v = rv[kp * SL + j], u = rv[(kp ^ 1) * SL + j];
        fv[it] = make_float4(v.x + u.x, v.y + u.y, v.z + u.z, v.w + u.w);
      }
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(a.out) + (c / CS) * OR + 2 * (kp * PPC + rq);
#pragma unroll
      for (int it = 0; it < IT2; ++it) {
        const int tok = 2 * (u0 + TR2 * it);
        if (tok < a.m) *reinterpret_cast<uint32_t*>(ob + (size_t)tok * a.N) = pack_bf16(fv[it].x, fv[it].z);
        if (tok + 1 < a.m) *reinterpret_cast<uint32_t*>(ob + (size_t)(tok + 1) * a.N) = pack_bf16(fv[it].y, fv[it].w);
      }
    }
  }
  } else {
  bar_sync(1, NWC * 32);  // (red overlays the rings, which every consumer has now read)
  float* red = reinterpret_cast<float*>(smem);
  float* rb = red + wk * MP * RS;
#pragma unroll
  for (int i = 0; i < TPW; ++i)
#pragma unroll
    for (int b = 0; b < MT; ++b) {
      const int row = (wt * TPW + i) * 16 + g8, tok = 8 * b + 2 * t4;
      rb[tok * RS + row] = acc[i][b][0];
      rb[(tok + 1) * RS + row] = acc[i][b][1];
      rb[tok * RS + row + 8] = acc[i][b][2];
      rb[(tok + 1) * RS + row + 8] = acc[i][b][3];
    }
  if (tid < RO) s_rs[tid] = rs_own;
  bar_sync(1, NWC * 32);
  stamp(4);
  if (o1 > o0) {  // (CTA-uniform) exceptions beyond the lanes' slots: atomically into the slice sums
    for (int p = tid; p < (o1 - o0) * a.m; p += NWC * 32) {
      const int e = o0 + p / a.m, t = p - (p / a.m) * a.m, rk = a.exc_rk[e];
      const float xv = __bfloat162float(xb[(size_t)t * a.K + xk0 + (rk & 0xFFFF)]);
      atomicAdd(red + t * RS + ((rk >> 16) & 0xFF), fmaf(xv, a.exc_a[e], -xv * 3.0517578125e-05f));
    }
    bar_sync(1, NWC * 32);
  }
  stamp(5);
  const int items = a.m * OR / 2;  // output pairs (tok, row, row + 1)
  // this CTA's sum of the k-warp slices for one output pair, rescaled (FP32; hi + lo for the router)
  auto row_sum = [&](int tok, int row) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WK; ++w) v += red[w * MP * RS + tok * RS + row];
    return v * s_rs[row];
  };
  auto pair_sum = [&](int tok, int row) {
    float2 v = make_float2(row_sum(tok, row), row_sum(tok, row + 1));
    if constexpr (RTR) { v.x += row_sum(tok, row + OR); v.y += row_sum(tok, row + OR + 1); }
    return v;
  };
  auto store = [&](int tok, int n, float2 v) {
    if constexpr (RTR) *reinterpret_cast<float2*>(reinterpret_cast<float*>(a.out) + (size_t)tok * a.N + n) = v;
    else *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)tok * a.N + n) = pack_bf16(v.x, v.y);
  };
  constexpr int NT_ = NWC * 32, IT1 = (MP * (OR / 2) + NT_ - 1) / NT_;  // (each thread's items, at most)
  if constexpr (CS == 1) {
#pragma unroll
    for (int it = 0; it < IT1; ++it) {
      const int idx = tid + it * NT_;
      if (idx < items) {
        const int tok = idx / (OR / 2), row = (idx - tok * (OR / 2)) * 2;
        store(tok, c * OR + row, pair_sum(tok, row));
      }
    }
  } else {
    // rank o of the cluster owns row pairs [o * PPC, (o + 1) * PPC) of every token: every rank pushes
    // its partial sums for them into slot (its rank) of o's buffer, which o adds up once its mbarrier
    // has them all (an owner by row pair, so all the index arithmetic is by constants)
    constexpr int PP = OR / 2, PPC = PP / CS;  // row pairs per token, per rank
    static_assert(PPC * CS == PP, "the row pairs must split evenly over the cluster");
    const int ipc = a.m * PPC, ips = (ipc + 1) & ~1;
    const uint32_t rbuf = sbase + a.recv_off, rb_bar = smem_u32(&rbar);
    float2* rvw = reinterpret_cast<float2*>(smem + a.recv_off);
    cluster_wait();
    stamp(6);
    const uint32_t rbuf_p = mapa_u32(rbuf, kp ^ 1), rb_bar_p = mapa_u32(rb_bar, kp ^ 1);  // (CS = 2: the partner's)
#pragma unroll
    for (int it = 0; it < IT1; ++it) {
      const int idx = tid + it * NT_;
      if (idx < items) {
        const int tok = idx / PP, rp = idx - tok * PP;
        const float2 v = pair_sum(tok, 2 * rp);
        const int o = rp / PPC, j = tok * PPC + (rp - o * PPC);
        if (o == kp || (a.dbg & 2)) rvw[kp * ips + j] = v;
        else if (CS == 2) st_async_f2(rbuf_p + (kp * ips + j) * 8, v.x, v.y, rb_bar_p);
        else st_async_f2(mapa_u32(rbuf + (kp * ips + j) * 8, o), v.x, v.y, mapa_u32(rb_bar, o));
      }
    }
    stamp(7);
    if (!(a.dbg & 2)) mb_wait(rb_bar, 0);
    bar_sync(1, NWC * 32);  // (own slot)
    const float2* rv = rvw;
    constexpr int IT2 = (MP * PPC + NT_ - 1) / NT_;
#pragma unroll
    for (int it = 0; it < IT2; ++it) {
      const int j = tid + it * NT_;
      if (j < ipc) {
        float2 v = rv[kp * ips + j];
#pragma unroll
        for (int r = 0; r < CS; ++r)
          if (r != kp) { v.x += rv[r * ips + j].x; v.y += rv[r * ips + j].y; }
        const int tok = j / PPC, rp = kp * PPC + (j - tok * PPC);
        store(tok, (c / CS) * OR + 2 * rp, v);
      }
    }
  }
  }  // (TP)
  if (((unsigned long long*)0) && tid == 0) ((unsigned long long*)0)[c * 8 + 3] = gtime();
  if (((unsigned long long*)0) && tid == 0 && (a.flags & 32)) {  // (profiling: this CTA's SM in slot 7)
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    ((unsigned long long*)0)[c * 8 + 7] = smid;
  }
  }  // (!FE)
}

// x [m, K] BF16 as a 3-D tensor map [K / 32 units][m tokens][32 k], box [SK / 32][MP][32] (XT kernels);
// w = 2: rows of 64 k (unit pairs), box [SK / 64][MP][64], SWIZZLE_128B (for ldmatrix)
typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline int encode_x3(CUtensorMap* map, const void* x, int m, int K, int MP, int SK, int w = 1) {
  static EncodeTiled enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q);
#else
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
#endif
    if (!enc) return 1;
  }
  const cuuint64_t dims[3] = {(cuuint64_t)(32 * w), (cuuint64_t)m, (cuuint64_t)(K / 32 / w)};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, (cuuint64_t)(64 * w)};
  const cuuint32_t box[3] = {(cuuint32_t)(32 * w), (cuuint32_t)MP, (cuuint32_t)(SK / 32 / w)}, es[3] = {1, 1, 1};
  return enc(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es,
             CU_TENSOR_MAP_INTERLEAVE_NONE, w == 2 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS;
}

template <int MT, int T, int WT, int EX, int SK, int CS, int NWC, bool RTR, bool XT = false, bool X128 = false, bool FE = false, bool LN = false>
int claunch_t(CArgs a, int ctas, cudaStream_t stream) {
  constexpr int MP = MT * 8, RS = (T + (EX ? 1 : 0)) * 16 + 4, WK = NWC / WT;
  void (*kfn)(typename CAT<XT>::type);  // (LN: the token-pair epilogue kernel)
  if constexpr (LN) kfn = comp_tp<MT, T, WT, EX, SK, CS, NWC, RTR, XT, X128, FE>;
  else kfn = comp_kernel<MT, T, WT, EX, SK, CS, NWC, RTR, XT, X128, FE>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_C);
    attr = true;
  }
  const int base = a.SK * 2;
  a.xstride = base + (((64 - base) % 128) + 128) % 128;
  a.xoff = (a.SK / 32) * (T * 768 + 48 * EX);
  a.stage_bytes = (a.xoff + a.m * a.xstride + 127) / 128 * 128;  // (x: m rows)
  if constexpr (XT) {
    a.xstride = 64;
    a.xoff = (a.xoff + 127) / 128 * 128;
    a.stage_bytes = (a.xoff + (a.SK / 32) * MP * 64 + 127) / 128 * 128;
  }
  if constexpr (XT && X128 && (SK / 32 / WK) % 2 == 0) {  // (x128: the SWIZZLE_128B box 1024-byte aligned)
    a.xoff = (a.xoff + 1023) / 1024 * 1024;
    a.stage_bytes = (a.xoff + (a.SK / 32) * MP * 64 + 1023) / 1024 * 1024;
  }
  const int red_bytes = FE ? 0 : WK * MP * RS * 4;  // (overlays the ring after the main loop; FE: none)
  constexpr int OR = RTR ? (T * 16 + EX) / 2 : T * 16 + EX;
  const int ips = ((MP * OR / 2 / CS) + 1) & ~1;  // (the kernel's slot size, at most)
  constexpr int ORS = OR / CS + ((4 - OR / CS) % 16 + 16) % 16;  // (FE: the kernel's row stride)
  const int recv_bytes = FE ? CS * WK * MP * ORS * 4  // (FE: [CS * WK][MP][ORS] floats)
                            : CS > 1 ? CS * ips * 8 : 0;  // [CS][pairs / CS] float2
  if ((a.m * OR / 2) % CS) return -6;
  a.nstage = (SMEM_C - recv_bytes) / a.stage_bytes;
  if (a.nstage > MAXST) a.nstage = MAXST;
  if (a.maxst && a.nstage > a.maxst) a.nstage = a.maxst;
  if (a.nstage < 2) return -1;
  a.recv_off = (max(a.nstage * a.stage_bytes, red_bytes) + 127) / 128 * 128;
  const int smem_bytes = a.recv_off + recv_bytes;
  if (smem_bytes > SMEM_C) return -5;
  if (a.SK != SK || ctas % CS) return -4;
  constexpr bool x128 = XT && X128 && (SK / 32 / WK) % 2 == 0;  // (as the kernel's)
  typename CAT<XT>::type p{};
  static_cast<CArgs&>(p) = a;
  if constexpr (XT)
    if (encode_x3(&p.xmap, a.x, a.m, a.K, MP, a.SK, x128 ? 2 : 1)) return -7;
  if (CS == 1) {
    kfn<<<ctas, nthr_c(NWC), smem_bytes, stream>>>(p);
  } else {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(nthr_c(NWC));
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kfn, p);
  }
  return (int)cudaGetLastError();
}

// MT1: the lowest token-block count instantiated (cluster configs are only for m > 8); XC: also the
// XT kernels for m > 8, used when xt is set
// FC: also the FE kernels (one-pass epilogue), used when fe is set (not with X128)
template <int T, int WT, int EX, int SK, int CS, int NWC, int MT1, bool RTR = false, int XC = 0, bool FC = false, bool LN = false>
int claunch_m(CArgs a, int ctas, cudaStream_t s, bool xt, bool fe) {
  switch ((a.m + 7) / 8) {
    case 1:
      if constexpr (MT1 <= 1) {
        if constexpr (FC) if (fe) return claunch_t<1, T, WT, EX, SK, CS, NWC, RTR, false, false, true, LN>(a, ctas, s);
        return claunch_t<1, T, WT, EX, SK, CS, NWC, RTR, false, false, false, LN>(a, ctas, s);
      } else return -2;
    case 2:
      if constexpr (XC == 2) if (xt && (a.dbg & 1024)) return claunch_t<2, T, WT, EX, SK, CS, NWC, RTR, true, true, false, LN>(a, ctas, s);
      if constexpr (XC) if (xt) {
        if constexpr (FC) if (fe) return claunch_t<2, T, WT, EX, SK, CS, NWC, RTR, true, false, true, LN>(a, ctas, s);
        return claunch_t<2, T, WT, EX, SK, CS, NWC, RTR, true, false, false, LN>(a, ctas, s);
      }
      if constexpr (FC) if (fe) return claunch_t<2, T, WT, EX, SK, CS, NWC, RTR, false, false, true, LN>(a, ctas, s);
      if constexpr (MT1 <= 2) return claunch_t<2, T, WT, EX, SK, CS, NWC, RTR, false, false, false, LN>(a, ctas, s); else return -2;
    case 3:
      if constexpr (XC == 2) if (xt && (a.dbg & 1024)) return claunch_t<3, T, WT, EX, SK, CS, NWC, RTR, true, true, false, LN>(a, ctas, s);
      if constexpr (XC) if (xt) {
        if constexpr (FC) if (fe) return claunch_t<3, T, WT, EX, SK, CS, NWC, RTR, true, false, true, LN>(a, ctas, s);
        return claunch_t<3, T, WT, EX, SK, CS, NWC, RTR, true, false, false, LN>(a, ctas, s);
      }
      if constexpr (FC) if (fe) return claunch_t<3, T, WT, EX, SK, CS, NWC, RTR, false, false, true, LN>(a, ctas, s);
      if constexpr (MT1 <= 3) return claunch_t<3, T, WT, EX, SK, CS, NWC, RTR, false, false, false, LN>(a, ctas, s); else return -2;
    case 4:
      if constexpr (XC == 2) if (xt && (a.dbg & 1024)) return claunch_t<4, T, WT, EX, SK, CS, NWC, RTR, true, true, false, LN>(a, ctas, s);
      if constexpr (XC) if (xt) {
        if constexpr (FC) if (fe) return claunch_t<4, T, WT, EX, SK, CS, NWC, RTR, true, false, true, LN>(a, ctas, s);
        return claunch_t<4, T, WT, EX, SK, CS, NWC, RTR, true, false, false, LN>(a, ctas, s);
      }
      if constexpr (FC) if (fe) return claunch_t<4, T, WT, EX, SK, CS, NWC, RTR, false, false, true, LN>(a, ctas, s);
      return claunch_t<4, T, WT, EX, SK, CS, NWC, RTR, false, false, false, LN>(a, ctas, s);
  }
  return -2;
}

// XC bit 2: also the token-pair epilogue kernels, used when ln is set
template <int T, int WT, int EX, int SK, int CS, int NWC, int MT1, bool RTR, int XC, bool FC>
int cdisp(CArgs a, int ctas, cudaStream_t s, bool xt, bool fe, bool ln) {
  if constexpr ((XC & 4) != 0)
    if (ln) return claunch_m<T, WT, EX, SK, CS, NWC, MT1, RTR, (XC & 3), FC, true>(a, ctas, s, xt, fe);
  return claunch_m<T, WT, EX, SK, CS, NWC, MT1, RTR, (XC & 3), FC, false>(a, ctas, s, xt, fe);
}

int g_sms = 0;

template <int MT, int NT, int NTW, bool R>
int launch_t(Args a, cudaStream_t stream) {
  constexpr int NG = 16 * NT, WR = NT / NTW, WK = NW / WR, XU = R ? 16 : 32, MP = MT * 8;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(proj_kernel<MT, NT, NTW, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX);
    attr = true;
  }
  const int base = a.SU * XU * 2, target = R ? 32 : 64;
  a.xstride = base + (((target - base) % 128) + 128) % 128;
  a.xoff = a.SU * NG * 64;
  a.stage_bytes = (a.xoff + MP * a.xstride + 127) / 128 * 128;
  const int red_bytes = WK * MP * (NG + 4) * 4;
  a.nstage = (SMEM_MAX - red_bytes) / a.stage_bytes;
  if (a.nstage > MAXST) a.nstage = MAXST;
  if (a.nstage < 2) return -1;
  a.red_off = a.nstage * a.stage_bytes;
  a.S2 = a.K / XU;
  a.U = (a.N / NG) * a.S2;
  proj_kernel<MT, NT, NTW, R><<<g_sms, NTHR, a.red_off + red_bytes, stream>>>(a);
  return (int)cudaGetLastError();
}

template <int NT, int NTW, bool R>
int launch_m(Args a, cudaStream_t s) {
  switch ((a.m + 7) / 8) {
    case 1: return launch_t<1, NT, NTW, R>(a, s);
    case 2: return launch_t<2, NT, NTW, R>(a, s);
    case 3: return launch_t<3, NT, NTW, R>(a, s);
    case 4: return launch_t<4, NT, NTW, R>(a, s);
  }
  return -2;
}

}  // namespace pa

int muse_proj_launch(int64_t w, int64_t x, int64_t out, int64_t ws, int64_t cnt, int64_t m, int64_t N, int64_t K,
                     int64_t nt, int64_t router, int64_t su, int64_t wsplit, int64_t flags, int64_t prof,
                     int64_t stream) {
  if (pa::g_sms == 0) cudaDeviceGetAttribute(&pa::g_sms, cudaDevAttrMultiProcessorCount, 0);
  pa::Args a{};
  a.w = reinterpret_cast<const uint8_t*>(w);
  a.x = reinterpret_cast<const uint8_t*>(x);
  a.out = reinterpret_cast<void*>(out);
  a.ws = reinterpret_cast<float*>(ws);
  a.cnt = reinterpret_cast<int*>(cnt);
  a.m = (int)m; a.N = (int)N; a.K = (int)K; a.SU = (int)su; a.xbulk = (int)wsplit; a.flags = (int)flags;
  a.prof = reinterpret_cast<unsigned long long*>(prof);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (router) return pa::launch_m<1, 1, true>(a, s);
  if (nt == 1) return pa::launch_m<1, 1, false>(a, s);
  if (nt == 4) return pa::launch_m<4, 2, false>(a, s);
  return -3;
}

// Kernel R: x @ W^T with CTA c owning output rows [c*ROUT, (c+1)*ROUT) (RW packed rows: the router's
// hi rows then lo rows).
int muse_rows_launch(int64_t w, int64_t x, int64_t out, int64_t m, int64_t N, int64_t K, int64_t rw, int64_t rout,
                     int64_t sk, int64_t layout, int64_t router, int64_t ctas, int64_t prof, int64_t stream) {
  pa::RArgs a{};
  a.w = reinterpret_cast<const uint8_t*>(w);
  a.x = reinterpret_cast<const uint8_t*>(x);
  a.out = reinterpret_cast<void*>(out);
  a.m = (int)m; a.N = (int)N; a.K = (int)K; a.RW = (int)rw; a.ROUT = (int)rout; a.SK = (int)sk;
  a.NQ = (int)(K / sk); a.layout = (int)layout; a.xbulk = sk * 2 >= 1024;
  a.prof = reinterpret_cast<unsigned long long*>(prof);
  a.pfw = (int)(router >> 1) & 7;
  router &= 1;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int tiles = (int)((rw + 15) / 16);
  if (router) return pa::rlaunch_m<1, true>(a, (int)ctas, s);
  switch (tiles) {
    case 1: return pa::rlaunch_m<1, false>(a, (int)ctas, s);
    case 2: return pa::rlaunch_m<2, false>(a, (int)ctas, s);
    case 4: return pa::rlaunch_m<4, false>(a, (int)ctas, s);
  }
  return -3;
}

int muse_comp_launch(int64_t w, int64_t x, int64_t out, int64_t rowscale, int64_t exq, int64_t exc_off, int64_t exc_rk,
                     int64_t exc_a, int64_t m, int64_t N, int64_t K, int64_t t, int64_t ex, int64_t sk, int64_t cs,
                     int64_t nc, int64_t nsx, int64_t rtr, int64_t layout, int64_t ctas, int64_t prof,
                     int64_t stream) {
  pa::CArgs a{};
  a.maxst = (int)(nsx & 255);
  a.late = (int)(nsx >> 8) & 1;
  a.pfw = (int)(nsx >> 9) & 7;
  a.pfx = (int)(nsx >> 12) & 1;
  a.dbg = (int)(nsx >> 13);
  a.w = reinterpret_cast<const uint8_t*>(w);
  a.x = reinterpret_cast<const uint8_t*>(x);
  a.out = reinterpret_cast<void*>(out);
  a.rowscale = reinterpret_cast<const float*>(rowscale);
  a.exq = reinterpret_cast<const int2*>(exq);
  a.exc_off = reinterpret_cast<const int*>(exc_off);
  a.exc_rk = reinterpret_cast<const int*>(exc_rk);
  a.exc_a = reinterpret_cast<const float*>(exc_a);
  a.m = (int)m; a.N = (int)N; a.K = (int)K; a.KC = (int)(K / cs); a.SK = (int)sk; a.NQ = (int)(K / cs / sk);
  a.layout = (int)layout;
  a.xbulk = sk * 2 >= 1024;
  a.flags = (int)(prof & 511);
  a.prof = reinterpret_cast<unsigned long long*>(prof & ~511ll);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  // (tiles, extra rows, stage k, cluster size, consumer warps) -> instantiation (WT warps across the
  // tiles, from MT1 token blocks)
  const int64_t key = ((((t * 16 + ex) * 4096 + sk) * 16 + cs) * 32 + nc) * 2 + rtr;
  const bool xt = (a.dbg >> 3) & 1;  // (dbg bit 3: the XT kernel, where instantiated)
  const bool fe = (a.dbg >> 6) & 1;  // (dbg bit 6: the FE kernel, where instantiated)
  const bool ln = (a.dbg >> 4) & 1;  // (dbg bit 4: the token-pair epilogue kernel, where instantiated)
#define CCASE(T_, EX_, SK_, CS_, NC_, WT_, MT1_, R_, XC_, FC_) \
  case ((((T_ * 16 + EX_) * 4096 + SK_) * 16 + CS_) * 32 + NC_) * 2 + R_: \
    return pa::cdisp<T_, WT_, EX_, SK_, CS_, NC_, MT1_, R_, XC_, FC_>(a, (int)ctas, s, xt, fe, ln);
  switch (key) {
    // @CCASES@ (from _CCASES)
  }
#undef CCASE
  return -3;
}
"""

# Kernel C instantiations: (tiles, extra rows, stage k, cluster size, consumer warps, WT, MT1, router,
# XT kernels too: x by tensor-map copies at m > 16, FE kernels too: the one-pass epilogue)
_CCASES = [
    (1, 2, 512, 1, 16, 2, 1, 0, 0, 0),  # qkv_gate: 16 + 2 rows per CTA
    (2, 0, 512, 1, 16, 2, 1, 0, 0, 0),  # pooler
    (4, 0, 256, 1, 16, 4, 1, 0, 0, 1),  # o
    (4, 0, 512, 1, 16, 4, 1, 0, 0, 0),  # unpooler
    (2, 4, 512, 2, 8, 1, 1, 0, 6, 0),   # qkv_gate: 32 + 4 rows per cluster of 2
    (4, 0, 256, 2, 8, 2, 1, 0, 6, 0),   # pooler
    (8, 0, 128, 2, 8, 4, 2, 0, 5, 1),   # unpooler, m > 8
    (4, 0, 256, 2, 16, 2, 2, 0, 0, 0),  # (m > 8, 16 consumer warps)
    (8, 0, 128, 2, 16, 4, 2, 0, 0, 0),
    (1, 0, 512, 2, 16, 1, 1, 0, 0, 0),  # sliced unpooler (m <= 8): 16 rows per cluster of 2
    (4, 0, 256, 4, 16, 4, 1, 0, 0, 0),  #   64 rows per cluster of 4 (64 CTAs)
    (8, 0, 128, 8, 16, 8, 1, 0, 0, 0),  #   128 rows per cluster of 8 (64 CTAs)
    (0, 8, 1024, 1, 8, 1, 1, 0, 0, 1),  #   8 rows per CTA (a half tile), 128 CTAs, full K
    (1, 2, 1024, 1, 8, 1, 1, 0, 0, 1),  # qkv_gate at m = 1: 18 rows per CTA, full K (no cluster exchange)
    (2, 0, 512, 4, 16, 2, 1, 1, 1, 0),  # router at 8 < m <= 32: 32 rows (hi + lo) per cluster of 4 (64 CTAs)
    (4, 0, 256, 8, 16, 4, 1, 1, 1, 0),  # router: 32 rows (hi + lo) per cluster of 8
    (4, 0, 256, 8, 8, 1, 1, 1, 0, 0),
]
CUDA_SRC = CUDA_SRC.replace("    // @CCASES@ (from _CCASES)\n", "".join(f"    CCASE{c}\n" for c in _CCASES))
_WT = {(t, ex, sk, cs, nc, r): wt for t, ex, sk, cs, nc, wt, _, r, _, _ in _CCASES}  # -> warps across the tiles
_FC = {(t, ex, sk, cs, nc) for t, ex, sk, cs, nc, _, _, r, _, fc in _CCASES if fc and not r}  # (FE instantiated)
# (m bucket, layer) whose Kernel C runs the FE kernel (where instantiated, and the config has no exceptions
# beyond the lanes' slots: those take the old epilogue's atomics). FE loses where many k-warps share an output
# (qkv: WK 8) and at m = 32 (many scalar pushes); it wins on the unpooler slice, o and the m = 16 unpooler.
_FE = {(1, "qkv_gate"), (1, "unpooler_s"), (8, "unpooler_s"), (8, "o"), (16, "o")}  # ((16, unpooler): FE +0.4-0.5 us on v17e)
EQ = 2  # (as in CUDA_SRC) exception slots per lane

CPP_SRC = r"""
#include <torch/extension.h>
int muse_proj_launch(int64_t w, int64_t x, int64_t out, int64_t ws, int64_t cnt, int64_t m, int64_t N, int64_t K,
                     int64_t nt, int64_t router, int64_t su, int64_t wsplit, int64_t flags, int64_t prof,
                     int64_t stream);
void run(int64_t w, int64_t x, int64_t out, int64_t ws, int64_t cnt, int64_t m, int64_t N, int64_t K, int64_t nt,
         int64_t router, int64_t su, int64_t wsplit, int64_t flags, int64_t prof, int64_t stream) {
  const int err = muse_proj_launch(w, x, out, ws, cnt, m, N, K, nt, router, su, wsplit, flags, prof, stream);
  TORCH_CHECK(err == 0, "muse proj launch failed with error ", err);
}
int muse_rows_launch(int64_t w, int64_t x, int64_t out, int64_t m, int64_t N, int64_t K, int64_t rw, int64_t rout,
                     int64_t sk, int64_t layout, int64_t router, int64_t ctas, int64_t prof, int64_t stream);
int muse_comp_launch(int64_t w, int64_t x, int64_t out, int64_t rowscale, int64_t exq, int64_t exc_off, int64_t exc_rk,
                     int64_t exc_a, int64_t m, int64_t N, int64_t K, int64_t t, int64_t ex, int64_t sk, int64_t cs,
                     int64_t nc, int64_t nsx, int64_t rtr, int64_t layout, int64_t ctas, int64_t prof,
                     int64_t stream);
void comp(int64_t w, int64_t x, int64_t out, int64_t rowscale, int64_t exq, int64_t exc_off, int64_t exc_rk, int64_t exc_a,
          int64_t m, int64_t N, int64_t K, int64_t t, int64_t ex, int64_t sk, int64_t cs, int64_t nc, int64_t nsx,
          int64_t rtr, int64_t layout, int64_t ctas, int64_t prof, int64_t stream) {
  const int err = muse_comp_launch(w, x, out, rowscale, exq, exc_off, exc_rk, exc_a, m, N, K, t, ex, sk, cs, nc, nsx, rtr,
                                   layout, ctas, prof, stream);
  TORCH_CHECK(err == 0, "muse comp launch failed with error ", err);
}
void rows(int64_t w, int64_t x, int64_t out, int64_t m, int64_t N, int64_t K, int64_t rw, int64_t rout, int64_t sk,
          int64_t layout, int64_t router, int64_t ctas, int64_t prof, int64_t stream) {
  const int err = muse_rows_launch(w, x, out, m, N, K, rw, rout, sk, layout, router, ctas, prof, stream);
  TORCH_CHECK(err == 0, "muse rows launch failed with error ", err);
}
"""

_EXT = None
MAX_M = 32
# (layer key) -> tiles of 16 rows per group, units per stage
_NT = {"qkv_gate": 4, "o": 4, "pooler": 4, "unpooler": 4, "unpooler_s": 1, "router": 1}
_SU = {"qkv_gate": 4, "o": 4, "pooler": 4, "unpooler": 4, "unpooler_s": 16, "router": 16}
_XBULK = 1024  # Kernel A: x rows by bulk copy when a stage's row chunk has at least this many bytes
_FLAGS = 0
_DBG = 0  # (timing experiments: Kernel C dbg bits)
# Kernels R and C: weight stages per CTA prefetched toward L2 at kernel entry, + 8: Kernel C's x
# prefetch there too (else by the producer after the setup; not for the router's many x chunks per CTA)
# (issuing the ring's first stages themselves from here instead is slower: x then queues behind them)
_PF = 9
_PFK = {(1, "o"): 10, (1, "router"): 10, (8, "router"): 2, (16, "router"): 2, (32, "router"): 2, (16, "unpooler"): 1, (16, "o"): 1,
        (1, "unpooler_s"): 9, (8, "unpooler_s"): 1, (1, "pooler"): 9, (8, "pooler"): 1,  # (bf16-lab H200: d16 unpooler 10 -> 1, d1 pooler 1 -> 9)
        # (fz: the XT layers at m = 16/32 prefetch nothing ahead (their early issue covers the ring))
        (16, "qkv_gate"): 0, (16, "pooler"): 0, (32, "qkv_gate"): 0, (32, "pooler"): 0, (32, "unpooler"): 0}
_PROF = None  # a CUDA int64 tensor of 8 per CTA, for tune.py --prof
UNPOOL_SLICE = 1024
WS_FLOATS = 1 << 20


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        _EXT = load_inline(name="muse_proj_v17jt", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["run", "rows", "comp"],
                           extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                           verbose=False)
    return _EXT


def _pack_bf16(w, nt):
    """[N, K] -> [group][unit of 32 k][tile][k-step j][lane g*4+t][reg q*2+h][e] (mma.sync A fragments)."""
    n, k = w.shape
    v = w.reshape(n // (16 * nt), nt, 2, 8, k // 32, 4, 2, 2, 2)  # G, tile, h, g, unit, t, j, q, e
    return v.permute(0, 4, 1, 6, 3, 5, 7, 2, 8).contiguous().view(-1)


def _pack_router(w, nt):
    """FP32 [N, K] -> BF16 hi + lo, [group][unit of 16 k][tile][hi/lo][lane][reg][e]."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    n, k = w.shape
    v = torch.stack([hi, lo]).reshape(2, n // (16 * nt), nt, 2, 8, k // 16, 4, 2, 2)  # j, G, tile, h, g, unit, t, q, e
    return v.permute(1, 5, 2, 0, 4, 6, 7, 3, 8).contiguous().view(-1)


RCTAS = 128  # every layer's N is a multiple of 128: CTA c owns N/128 whole rows
# mode per layer key: 0 cuBLAS, 1 Kernel A (split-K), 2 Kernel R (whole rows); router_big = router at m > 8
# per-layer kernel by m: 0 cuBLAS, 1 Kernel A (split-K), 2 Kernel R (whole rows), 3 Kernel C (compressed),
# 4 Kernel C split over K in clusters of 2 (m > 8)
_MODE1 = {"qkv_gate": 3, "o": 3, "pooler": 3, "unpooler": 0, "unpooler_s": 4, "router": 4}  # m = 1
_MODE = {"qkv_gate": 4, "o": 3, "pooler": 4, "unpooler": 0, "unpooler_s": 4, "router": 4}  # 1 < m <= 8
_MODE16 = {"qkv_gate": 4, "o": 3, "pooler": 4, "unpooler": 4, "unpooler_s": 2, "router": 3}  # 8 < m <= 16
_MODE32 = {"qkv_gate": 4, "o": 0, "pooler": 4, "unpooler": 4, "unpooler_s": 2, "router": 3}  # 16 < m <= 32
# Kernel C layers whose x comes by one tensor-map copy per stage (the XT kernels), by m bucket
_XT = {32: ("qkv_gate", "pooler", "unpooler", "router"), 16: ("qkv_gate", "pooler", "router")}
# XT layers whose ring's first stages tid 0 issues at the mbarrier init (Kernel C dbg bit 5)
_TPE = {16: ('qkv_gate', 'pooler', 'unpooler'), 32: ('qkv_gate', 'pooler', 'unpooler')}  # (bucket -> layers on the token-pair epilogue Kernel C; their config's CCASE XC has bit 2)
_TPON = 1  # (0: _TPE off, for same-process A/Bs via tune.apply)
_EARLY = ("qkv_gate", "pooler", "unpooler", "router")
# XT layers whose x box comes in 128-byte rows (the X128 kernels, CCASE XC 2; dbg bit 10): d32 qkv_gate -1.2 us,
# pooler -0.7 at 1230 MHz (half the copy engine's row operations)
_X128 = ("qkv_gate", "pooler")
# Kernel C ring stages by m bucket. The judge's H200 wants more weight bytes in flight per SM than
# the H100 (~3 us loaded latency): the H100's best depth leaves its stream in-flight bound.
_ST = {1: {"qkv_gate": 3, "o": 4, "pooler": 3, "router": 3, "unpooler_s": 3}, 8: {"qkv_gate": 4, "o": 3, "pooler": 3, "router": 4, "unpooler_s": 3},
       16: {"qkv_gate": 3, "o": 3, "pooler": 3, "unpooler": 4, "router": 4}, 32: {"qkv_gate": 4, "pooler": 3, "unpooler": 3, "router": 4}}
# (bf16-lab, Oct 24: H200 in-process A/Bs, 2 judge runs: pooler 4 -> 3 at m = 16 / 32 -0.45 us each, qkv 4 -> 3 at m = 16 -0.2)
_SKR = {"qkv_gate": 512, "o": 128, "pooler": 256, "unpooler": 128, "unpooler_s": 1024, "router": 2048}
_SK_VARIANTS = {}  # extra stage widths to pack (tuning)
_LAYOUT = 1  # 1: stages interleaved across CTAs in memory; 0: each CTA's rows contiguous


def _pack_rows(w, rw, sk, layout):
    """[128*rw, K] -> per (stage q, CTA c) blocks of rw rows x sk k, 16-byte chunks XOR-swizzled by row."""
    n, k = w.shape
    c = n // rw
    v = w.reshape(c, rw, k // sk, sk // 64, 8, 8)
    idx = torch.arange(8, device=w.device)[None, :] ^ (torch.arange(rw, device=w.device)[:, None] & 7)
    v = torch.gather(v, 4, idx.view(1, rw, 1, 1, 8, 1).expand(v.shape))
    return v.permute((2, 0, 1, 3, 4, 5) if layout else (0, 2, 1, 3, 4, 5)).contiguous().view(-1)


def _rows_src(st, key):
    """The row-major source for Kernel R and its packed rows per CTA."""
    if key == "router":
        w = st["w"]["router"]
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        k = w.shape[1]
        return torch.stack([hi.view(RCTAS, -1, k), lo.view(RCTAS, -1, k)], 1).reshape(-1, k), 2 * w.shape[0] // RCTAS
    w = st["w"]["unpooler"][:UNPOOL_SLICE] if key == "unpooler_s" else st["w"][key]
    return w.contiguous(), w.shape[0] // RCTAS


# Kernel C (mode 3): 12-bit lossless weights, (tiles of 16 rows per CTA, k per stage)
# Kernel C configs (tiles of 16 rows, extra rows, stage k, cluster size): mode 3 uses _CT, mode 4 _CT16
_CT = {"qkv_gate": (1, 2, 1024, 1), "o": (4, 0, 256, 1), "pooler": (2, 0, 512, 1), "unpooler": (4, 0, 512, 1),
       "router": (2, 0, 512, 4)}  # (the router's mode 3: m > 8)
_CT16 = {"qkv_gate": (2, 4, 512, 2), "pooler": (4, 0, 256, 2), "unpooler": (8, 0, 128, 2), "router": (4, 0, 256, 8),
         "unpooler_s": (0, 8, 1024, 1)}
_NC = {("qkv_gate", _CT16["qkv_gate"]): 8, ("pooler", _CT16["pooler"]): 8, ("unpooler", _CT16["unpooler"]): 8,
       ("unpooler_s", _CT16["unpooler_s"]): 8, ("qkv_gate", _CT["qkv_gate"]): 8}

# (key, config) -> Kernel C consumer warps, if not 16
_NSX = 0  # (tuning) Kernel C ring stages for every shape, overriding _ST
B0 = 112  # decoded exponent field = B0 + offset; each row is rescaled by 2^(base - B0)


def _hiword(hv):
    """[..., 8] high-byte variable bits (sign << 7 | exponent bits 3..1) -> [..., 4] bytes of their word:
    values 0..3 at bits 8j + {0,1,2,7}, values 4..7 at bits 8j + {4,5,6} with their sign at 8(j+1) + 3
    (mod 32), so that the word rotated right by 4 has them where values 0..3 were."""
    hv = hv.long()
    j = torch.arange(4, device=hv.device)
    w = ((hv[..., :4] << (8 * j)).sum(-1) + ((hv[..., 4:] & 7) << (8 * j + 4)).sum(-1)
         + ((hv[..., 4:] >> 7) << (8 * ((j + 1) % 4) + 3)).sum(-1))
    return torch.stack([(w >> (8 * b)) & 0xFF for b in range(4)], -1).to(torch.uint8)


def _unhiword(wb):
    """The kernel's decode of _hiword: [..., 4] bytes -> [..., 8] high bytes, (bits & 0x87) | 0x38."""
    j = torch.arange(4, device=wb.device)
    w = (wb.long() << (8 * j)).sum(-1)
    rot = ((w >> 4) | (w << 28)) & 0xFFFFFFFF
    return torch.cat([((w[..., None] >> (8 * j)) & 0x87) | 0x38, ((rot[..., None] >> (8 * j)) & 0x87) | 0x38], -1)


def _router_rows(w, cfg):
    """The FP32 router as BF16 hi and lo rows for Kernel C: per cluster, its RO/2 rows' hi then their lo."""
    t, ex, _, _ = cfg
    h = (16 * t + ex) // 2
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    n, k = w.shape
    return torch.stack([hi.view(n // h, h, k), lo.view(n // h, h, k)], 1).reshape(2 * n, k).contiguous()


def _pack_comp(w, t, ex, sk, cs, layout, kstd=False):
    """Lossless 12-bit planes of BF16 w [N, K] for Kernel C, or None if they don't reproduce w exactly.
    Each CTA owns ro = 16t + ex whole rows. With a cluster split (cs > 1) the cs CTAs of a cluster share
    ro rows, each a K / cs part: packed as if CTA c owned rows c*ro.. of the [N * cs, K / cs] matrix of
    the parts (so each part has its own exponent window)."""
    ro, nl = 16 * t + ex, 4 * ex
    if cs > 1:
        n0, k0 = w.shape
        w = w.view(n0 // ro, ro, cs, k0 // cs).permute(0, 2, 1, 3).reshape(n0 * cs, k0 // cs)
    n, k = w.shape
    nu = k // 32
    c, nq, ups = n // ro, k // sk, sk // 32
    dev = w.device
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    s, e, man = bits >> 15, (bits >> 7) & 0xFF, bits & 0x7F
    ok = (e > 0) & (e < 255)
    hist = torch.zeros(n, 256, dtype=torch.int32, device=dev).scatter_add_(1, e.long(), ok.int())
    cs = torch.cat([torch.zeros(n, 1, dtype=torch.int64, device=dev), hist.cumsum(1)], 1)
    # the 16-wide exponent window holding most of the row, its base at most 127 so that the rescaled
    # products x * W * 2^(112 - base) are never more than 2^15 below the true ones (no FP32 underflow
    # where the true products are normal); rescaling up is harmless, as |W * 2^(112 - base)| < 2
    base = (cs[:, 16:144] - cs[:, 0:128]).argmax(1).int()
    off = e - base[:, None]
    valid = ok & (off >= 0) & (off <= 15)
    # the rescaled BF16 bits (exponent field B0 + offset); exceptions get 2^-15 (low byte 0, high bits 0)
    sb = torch.where(valid, (s << 15) | ((B0 + off) << 7) | man, 0x3800)
    lo = (sb & 0xFF).to(torch.uint8).view(c, ro, k)
    hv = ((sb >> 8) & 0x87).to(torch.uint8).view(c, ro, k)  # the high byte's variable bits
    del sb
    rows_, cols = (~valid).nonzero(as_tuple=True)
    av = w[rows_, cols].double() * torch.pow(2.0, (B0 - base[rows_]).double())
    a32 = av.float()
    if not bool(((a32.double() == av) | av.isnan()).all()) or len(rows_) > n * k // 100:
        return None
    rowscale = torch.pow(2.0, (base - B0).double()).float()
    if not bool(torch.isfinite(rowscale).all()) or bool((rowscale == 0).any()):
        return None
    # full tiles, fragment order: [CTA, unit, tile, lane g*4+t, value j*8 + (q*2+h)*2 + e]; one high-bits
    # word per (lane, j)
    # (kstd: k = 16 j + 8 q + 2 t + e within the unit, the mma's own order, for the ldmatrix x of the X128
    # kernels; else k = 8 t + 4 j + 2 q + e, a lane's 16 bytes of x per unit)
    kd, perm = ((2, 2, 4, 2), (0, 4, 1, 3, 7, 5, 6, 2, 8)) if kstd else ((4, 2, 2, 2), (0, 4, 1, 3, 5, 6, 7, 2, 8))
    lop = lo[:, :16 * t].reshape(c, t, 2, 8, nu, *kd).permute(*perm).reshape(c, nu, t, 512)
    hvp = hv[:, :16 * t].reshape(c, t, 2, 8, nu, *kd).permute(*perm).reshape(c, nu, t, 32, 2, 8)
    parts = [torch.cat([lop, _hiword(hvp).reshape(c, nu, t, 256)], 3).reshape(c, nu, t * 768)]
    if ex:  # the partial tile: lanes g < ex, values j*4 + q*2 + e, one word per lane
        pe = (0, 2, 1, 5, 3, 4, 6) if kstd else (0, 2, 1, 3, 4, 5, 6)
        parts += [lo[:, 16 * t:].reshape(c, ex, nu, *kd).permute(*pe).reshape(c, nu, 8 * nl),
                  _hiword(hv[:, 16 * t:].reshape(c, ex, nu, *kd).permute(*pe).reshape(c, nu, nl, 8)).reshape(c, nu, 4 * nl)]
    del lo, hv
    us = t * 768 + 12 * nl
    blk = torch.cat(parts, 2).view(c, nq, ups, us)
    del parts
    pk = blk.permute((1, 0, 2, 3) if layout else (0, 1, 2, 3)).contiguous().view(-1)
    # check: decode the packed planes back (the kernel's format) and compare bit for bit
    chk = pk.view(nq, c, ups, us).permute(1, 0, 2, 3) if layout else pk.view(c, nq, ups, us)
    chk = chk.reshape(c, nu, us)
    full = chk[..., :t * 768].reshape(c, nu, t, 768)
    hi = _unhiword(full[..., 512:].reshape(c, nu, t, 32, 2, 4)).reshape(c, nu, t, 32, 16)
    half = (hi << 8) | full[..., :512].reshape(c, nu, t, 32, 16).long()
    half = [half.view(c, nu, t, 8, 4, 2, 2, 2, 2).permute(*((0, 2, 7, 3, 1, 5, 6, 4, 8) if kstd else (0, 2, 7, 3, 1, 4, 5, 6, 8))).reshape(c, 16 * t, k)]
    if ex:
        eh = (_unhiword(chk[..., t * 768 + 8 * nl:].reshape(c, nu, nl, 4)) << 8) | chk[..., t * 768:t * 768 + 8 * nl].reshape(c, nu, nl, 8).long()
        half.append(eh.view(c, nu, ex, 4, 2, 2, 2).permute(*((0, 2, 1, 4, 5, 3, 6) if kstd else (0, 2, 1, 3, 4, 5, 6))).reshape(c, ex, k))
    half = torch.cat(half, 1).reshape(n, k)
    dec = (half - ((half & 0x8000) << 1)).to(torch.int16).view(torch.bfloat16).double() * rowscale.double()[:, None]
    del half
    dec[rows_, cols] = a32.double() * rowscale.double()[rows_]
    if not bool((dec.to(torch.bfloat16).view(torch.int16) == w.view(torch.int16)).all()):
        return None
    exc_off = torch.zeros(n + 1, dtype=torch.int32, device=dev)  # by (CTA, row) = row of the packed matrix
    exc_off[1:] = torch.bincount(rows_, minlength=n).cumsum(0)
    rank = (torch.arange(len(rows_), device=dev) - exc_off[rows_].long()).clamp(max=127)  # within its row
    exc_rk = ((rank << 24) | ((rows_ % ro) << 16) | cols).int()
    return dict(pk=pk, rowscale=rowscale, exc_off=exc_off, exc_rk=exc_rk.contiguous(),
                exc_a=a32.contiguous(), n_exc=len(rows_))


def _exq(ck, t, ex, nc, wt):
    """Kernel C's per-lane exception slots for one instantiation (nc consumer warps, wt across the tiles):
    the lane holding rows g8, g8 + 8 of a warp's tiles in its accumulators adds their exceptions (a row
    group's spread over the k-warps that share its tiles, EQ per lane); the rest (rare) by CTA."""
    ro = 16 * t + ex
    off = ck["exc_off"].long()
    dev = off.device
    n = off.numel() - 1
    nc_ = n // ro  # CTAs
    cnt = off[1:] - off[:-1]
    c = torch.repeat_interleave(torch.arange(n, device=dev), cnt) // ro
    rk = ck["exc_rk"].long() & 0xFFFFFFFF
    r, k = (rk >> 16) & 0xFF, rk & 0xFFFF
    tpw, wkn = (t + (1 if ex else 0)) // wt, nc // wt
    ti, r16 = r // 16, r % 16
    g8, h, wti, i = r16 % 8, r16 // 8, ti // tpw, ti % tpw
    grp = (c * wt + wti) * 8 + g8
    order = torch.argsort(grp, stable=True)
    gs = grp[order]
    rank = torch.arange(len(gs), device=dev) - torch.searchsorted(gs, gs)  # within its row group
    j, warp = rank // wkn, wti[order] + (rank % wkn) * wt
    keep = j < EQ
    sq = nc * 8 * EQ + 2  # per CTA: the slots [warp][g8][EQ], then (o0, o1) of the rest
    slot = c[order] * sq + (warp * 8 + g8[order]) * EQ + j
    q = torch.zeros(nc_, sq, 2, dtype=torch.int32, device=dev)
    q[:, :-1, 0] = (31 << 20) | 0xFFFF  # (an empty slot: never in a stage)
    q = q.view(-1, 2)
    info = (((i * 2 + h) << 20) | k).int()[order]
    q[slot[keep], 0] = info[keep]
    q[slot[keep], 1] = ck["exc_a"][order][keep].view(torch.int32)
    rest = order[~keep]
    rest = rest[torch.argsort(c[rest], stable=True)]
    ro_off = torch.zeros(nc_ + 1, dtype=torch.int32, device=dev)
    ro_off[1:] = torch.bincount(c[rest], minlength=nc_).cumsum(0)
    q.view(nc_, sq, 2)[:, -1, 0] = ro_off[:-1]
    q.view(nc_, sq, 2)[:, -1, 1] = ro_off[1:]
    rr = ((r << 16) | k).int()[rest]
    ra = ck["exc_a"][rest]
    if len(rest) == 0:  # (non-empty buffers)
        rr, ra = torch.zeros(1, dtype=torch.int32, device=dev), torch.zeros(1, dtype=torch.float32, device=dev)
    return dict(exq=q.contiguous(), off=ro_off, rk=rr.contiguous(), a=ra.contiguous(), n_rest=int((~keep).sum()))


# ==== large-m projections (lm): 64 < m <= 256 on Hopper wgmma, 12-bit lossless weights ==========
# Drop-in: call _lm_prepare(st) at the end of prepare() (st["w"] holds the contiguous weights) and
# `out = _lm_try(x, layer, n, st)` in kernel_fn before the cuBLAS fallback (None: not handled).
# Each CTA owns 128 weight rows and a K range (LM_CFG: S splits): W is the wgmma A operand, decoded
# from the 12-bit form in registers; x the B operand, TMA-loaded with 128B swizzle; the S CTAs of a
# row tile store FP32 partials and then reduce one row slice each. Values outside a row's 16-binade
# window are corrected exactly from the shared-memory x tiles during the K loop.

LM_CUDA_SRC = r"""
#define LM_LEAN
#define LM_CG 6
#define LM_EPOCH 1
#define LM_REDS 1
#define LM_REDS_MIN 6
// Large-m dense projections (m in (64, 256]): x [m, K] @ W[N, K]^T on Hopper wgmma.
// W is the A operand from registers (RS mode): consumer warps load W fragments from shared memory,
// in BF16 or a lossless 12-bit form (decoded in registers), or as the router's BF16 hi + lo pair.
// x is the B operand (tokens = wgmma N), TMA-loaded with 128B swizzle and multicast across a cluster
// of CL CTAs that own neighbouring row tiles of W and the same K range. K is split S ways; each
// CTA stores an FP32 partial and the S CTAs of a tile then reduce one row slice each.
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef LM_NE
#define LM_NE 4  // stages issued at entry (EARLY)
#endif

namespace lm {

constexpr int NTHR = 384;  // producer warpgroup + 2 consumer warpgroups
constexpr int MAXST = 16;
constexpr int SMEM_MAX = 232448;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" ::"r"(bar_cluster_addr) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nMB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MB_WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
// The producer and correction warps wait far ahead of their barriers: poll with test_wait and back off
// (LM_PWAIT, experiment), so their suspended try_waits do not occupy the barrier unit the consumers use
__device__ __forceinline__ void mb_wait_lazy(uint32_t bar, uint32_t parity) {
#ifdef LM_PWAIT
  uint32_t ok;
  for (;;) {
    asm volatile(
        "{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok)
        : "r"(bar), "r"(parity)
        : "memory");
    if (ok) break;
    __nanosleep(LM_PWAIT);
  }
#else
  mb_wait(bar, parity);
#endif
}
// LM_CG 4: a stage's release also waits for the correction warps when its k block has exceptions: the
// producer adds 2 pending transactions to that phase of the empty barrier, each correction warp completes one
__device__ __forceinline__ void mb_expect_only(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
__device__ __forceinline__ void mb_complete_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.complete_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
// A try_wait whose result is only read later: the SYNCS round trip (~100 cycles even on a completed phase)
// overlaps the independent work between the probe and its use
__device__ __forceinline__ uint32_t mb_probe(uint32_t bar, uint32_t parity) {
  uint32_t r;
  asm volatile(
      "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(r)
      : "r"(bar), "r"(parity)
      : "memory");
  return r;
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ int cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return (int)r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;\n"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
      ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                          uint16_t mask) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
      " [%0], [%1, {%2, %3}], [%4], %5;\n"
      ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t ld_acquire(const int* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
// Keeps a buffer of A fragments live (unchanged) up to this point: the compiler does not know that
// in-flight RS wgmma still read them, and could otherwise reuse their registers before the wait.
template <int NB, int NH, int NJ>
__device__ __forceinline__ void keep_regs(const uint32_t (&a)[NB][NH][NJ][4]) {
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
      for (int j = 0; j < NJ; ++j) asm volatile("" ::"r"(a[b][h][j][0]), "r"(a[b][h][j][1]), "r"(a[b][h][j][2]), "r"(a[b][h][j][3]));
}
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
// wgmma descriptor of a K-major operand with 128-byte swizzle: 8-row atoms 1024 bytes apart.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (1ull << 62);
}

// D[64 x 64] += A[64 x 16] (registers) B[16 x 64] (smem, K-major, 128B swizzle); BF16 in, FP32 acc.
__device__ __forceinline__ void wgmma_n64(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bdesc));
}

// D[64 x 128] += A[64 x 16] (registers) B[16 x 128] (smem, K-major, 128B swizzle); BF16 in, FP32 acc.
__device__ __forceinline__ void wgmma_n128(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
      "{%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bdesc));
}

// D[64 x 256] += A[64 x 16] (registers) B[16 x 256] (smem, K-major, 128B swizzle); BF16 in, FP32 acc.
__device__ __forceinline__ void wgmma_n256(float (&d)[128], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
      "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
      "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, "
      "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, "
      "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, "
      "{%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
        "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
        "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
        "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
        "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
        "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
        "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
        "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
        "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bdesc));
}

template <int N> struct Wg;
template <> struct Wg<64> {
  static constexpr int NACC = 32;
  static __device__ __forceinline__ void mma(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
    wgmma_n64(d, a[0], a[1], a[2], a[3], b);
  }
};
template <> struct Wg<128> {
  static constexpr int NACC = 64;
  static __device__ __forceinline__ void mma(float (&d)[64], const uint32_t (&a)[4], uint64_t b) {
    wgmma_n128(d, a[0], a[1], a[2], a[3], b);
  }
};
template <> struct Wg<256> {
  static constexpr int NACC = 128;
  static __device__ __forceinline__ void mma(float (&d)[128], const uint32_t (&a)[4], uint64_t b) {
    wgmma_n256(d, a[0], a[1], a[2], a[3], b);
  }
};

// Weight formats, per 16-row tile and 64-k block (TB bytes); NH A fragments per row block and k16 step.
//  0 BF16:   [k16 step][lane][a0..a3]                                       2048 B
//  1 12-bit: lo0, lo1 [lane][16 B: low bytes of steps 2h, 2h+1], hi0, hi1 [lane][2 words: sign and
//            exponent bits of those steps' 8 values each, nibble-packed]    1536 B
//  2 router: format 0 of the BF16 hi part, then of the lo part              4096 B
template <int FMT> struct Fmt;
template <> struct Fmt<0> { static constexpr int TB = 2048, NH = 1; };
template <> struct Fmt<1> { static constexpr int TB = 1536, NH = 1; };
template <> struct Fmt<2> { static constexpr int TB = 4096, NH = 2; };

// Eight 12-bit values -> their BF16 A fragment: low bytes la (values 0-3), lb (4-7); h holds the
// high bytes' variable bits (sign, exponent bits 3..1): values 0-3 at bits 8j + {0,1,2,7}, values
// 4-7 at 8j + {4,5,6} and sign 8(j+1) + 3 (mod 32). The fixed high bits are 0x38 (exponent 112 + 0..15).
__device__ __forceinline__ void dec12(uint32_t la, uint32_t lb, uint32_t h, uint32_t (&a)[4]) {
  const uint32_t ha = (h & 0x87878787u) | 0x38383838u;
  const uint32_t hb = (__funnelshift_r(h, h, 4) & 0x87878787u) | 0x38383838u;
  a[0] = prmt(la, ha, 0x5140);
  a[1] = prmt(la, ha, 0x7362);
  a[2] = prmt(lb, hb, 0x5140);
  a[3] = prmt(lb, hb, 0x7362);
}

// One thread's A fragments for the four k16 steps of the 16-row tile at shared address p.
template <int FMT>
__device__ __forceinline__ void load_frag(uint32_t p, int lane, uint32_t (&A)[Fmt<FMT>::NH][4][4]) {
  if constexpr (FMT == 1) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint4 lo = lds128(p + hh * 512 + lane * 16);
      const uint2 hi = lds64(p + 1024 + hh * 256 + lane * 8);
      dec12(lo.x, lo.y, hi.x, A[0][2 * hh]);
      dec12(lo.z, lo.w, hi.y, A[0][2 * hh + 1]);
    }
  } else {
#pragma unroll
    for (int hl = 0; hl < Fmt<FMT>::NH; ++hl)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 v = lds128(p + hl * 2048 + j * 512 + lane * 16);
        A[hl][j][0] = v.x;
        A[hl][j][1] = v.y;
        A[hl][j][2] = v.z;
        A[hl][j][3] = v.w;
      }
  }
}

// One thread's raw fragment data for the KS k blocks of a stage (loaded early, k block k at p + k WB),
// then decoded into A fragments [NBW][NH][4 KS k16 steps][4].
template <int FMT, int NBW, int KS, int WB> struct Raw {
  static constexpr int TB = Fmt<FMT>::TB, NH = Fmt<FMT>::NH;
  uint4 v[NBW][NH][4 * KS];
  __device__ __forceinline__ void load(uint32_t p, int lane) {
#pragma unroll
    for (int k = 0; k < KS; ++k)
#pragma unroll
      for (int b = 0; b < NBW; ++b)
#pragma unroll
        for (int hl = 0; hl < NH; ++hl)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            v[b][hl][4 * k + j] = lds128(p + k * WB + b * 4 * TB + hl * 2048 + j * 512 + lane * 16);
  }
  __device__ __forceinline__ void decode(uint32_t (&A)[NBW][NH][4 * KS][4]) const {
#pragma unroll
    for (int b = 0; b < NBW; ++b)
#pragma unroll
      for (int hl = 0; hl < NH; ++hl)
#pragma unroll
        for (int j = 0; j < 4 * KS; ++j) {
          A[b][hl][j][0] = v[b][hl][j].x;
          A[b][hl][j][1] = v[b][hl][j].y;
          A[b][hl][j][2] = v[b][hl][j].z;
          A[b][hl][j][3] = v[b][hl][j].w;
        }
  }
};
template <int NBW, int KS, int WB> struct Raw<1, NBW, KS, WB> {
  static constexpr int TB = Fmt<1>::TB;
  uint4 lo[NBW][2 * KS];
  uint2 hi[NBW][2 * KS];
  __device__ __forceinline__ void load(uint32_t p, int lane) {
#pragma unroll
    for (int k = 0; k < KS; ++k)
#pragma unroll
      for (int b = 0; b < NBW; ++b)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          lo[b][2 * k + hh] = lds128(p + k * WB + b * 4 * TB + hh * 512 + lane * 16);
          hi[b][2 * k + hh] = lds64(p + k * WB + b * 4 * TB + 1024 + hh * 256 + lane * 8);
        }
  }
  __device__ __forceinline__ void decode(uint32_t (&A)[NBW][1][4 * KS][4]) const {
#pragma unroll
    for (int b = 0; b < NBW; ++b)
#pragma unroll
      for (int h = 0; h < 2 * KS; ++h) {
        dec12(lo[b][h].x, lo[b][h].y, hi[b][h].x, A[b][0][2 * h]);
        dec12(lo[b][h].z, lo[b][h].w, hi[b][h].y, A[b][0][2 * h + 1]);
      }
  }
};

struct Args {
  const uint8_t* w;          // packed weights: [row tile][k block][16-row tile][TB]
  void* out;                 // [m, N] bf16 (fp32 for the router)
  float* ws;                 // FP32 partials: [row tile][split][unit][lane][4], unit = 16 rows x 8 tokens
  int* cnt;                  // 2 * NT counters, zero between calls
  const float* rowscale;     // [N] (12-bit format) per-row power of two
  const int* eoff;           // [NT * KB + 1] (12-bit format) exceptions by row tile and k block
  const uint8_t* x;          // [m, K] bf16 (prefetched into L2 at the start)
  const int2* ent;           // {k & 63 | row in tile << 6 | slot << 16, d / row scale}: slot = the
                             // row's index among the exception rows of its CTA (tile, split)
  int m, N, K, S, KB, nst, NT, emax, nslot, flags;  // emax / nslot: most exceptions / rows per CTA
  unsigned long long* prof;  // optional per-CTA timeline (globaltimer ns), 32 per CTA
};
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// LM_LEAN (submissions): no timeline stamps and no experiment flags, so less code to fetch cold
#ifdef LM_LEAN
#define PROF(i)
#define PROFC(i)
#define FLAGS 0
#else
#define PROF(i) \
  if (a.prof) a.prof[blockIdx.x * 32 + (i)] = gtime();
#ifdef LM_TIMING  // slots 16-31 hold the loop's stall counters
#define PROFC(i) \
  if (a.prof && (i) < 16) a.prof[blockIdx.x * 32 + (i)] = clock64();
#else
#define PROFC(i) \
  if (a.prof) a.prof[blockIdx.x * 32 + (i)] = clock64();
#endif
#define FLAGS a.flags
#endif
#ifdef LM_CTRACE  // experiment: clock64 of a few events of CTA 5 (rows of 64 after the 132 x 32 timeline)
#define CTR(r, i) \
  if (a.prof && blockIdx.x == 5 && (i) < 64) a.prof[132 * 32 + (r) * 64 + (i)] = clock64();
#else
#define CTR(r, i)
#endif
#ifdef LM_TIMING  // per k block clock64 trace of CTA TRC: rows of 64 after the 132 x 32 timeline
#define TRC 5
#define TRACE(r, i) \
  if (a.prof && blockIdx.x == TRC && (i) < 64) a.prof[132 * 32 + (r) * 64 + (i)] = clock64();
#else
#define TRACE(r, i)
#endif

__device__ __forceinline__ float bf2f(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

// Shared memory: a ring of nst stages, each KS k blocks' W chunks and x tiles; behind it (12-bit
// format) the row scales of this CTA's rows (NTILE floats), each row's correction slot or -1
// (NTILE shorts), the exception offsets of its k blocks (KB + 1 ints), its exceptions (emax) and the
// corrections x[:, k] * d / scale summed per slot (nslot x MT floats). After the main loop the ring
// holds the reduction slots.
template <int MT, int NBW, int FMT, int KW, int KS>
struct Lay {
  static constexpr int NTILE = 64 * NBW * (KW == 1 ? 2 : 1);  // KW = 2: both warpgroups on the same rows
  static constexpr int WB = NTILE / 16 * Fmt<FMT>::TB;
  static constexpr int XB = MT * 128;
  static constexpr int NWT = NTILE / 16;  // 16-row warp tiles
  static constexpr int NJ = MT / 8;       // 8-token units per warp tile
  static constexpr int NU = NWT * NJ;     // units per row tile: 32 lanes x 4 floats each
  static constexpr int SB = KS * (WB + XB);  // stage: KS k blocks' W chunks, then their x tiles (1024-aligned)
  static __host__ __device__ int ring(int nst) { return nst * SB; }
  // output pass: units per consumer warp at a time (S compile-time with many units per CTA: one pass)
  static constexpr __host__ __device__ int upw(int ss) { return ss > 0 && NU / ss > 32 ? 8 : 4; }
  static __host__ __device__ int rs_off(int nst) { return ring(nst); }
  static __host__ __device__ int slot_off(int nst) { return rs_off(nst) + NTILE * 4; }
  static __host__ __device__ int eo_off(int nst) { return slot_off(nst) + NTILE * 2; }
  static __host__ __device__ int ent_off(int nst, int kb) { return eo_off(nst) + (kb + 4) / 4 * 16; }
  static __host__ __device__ int corr_off(int nst, int kb, int emax) { return ent_off(nst, kb) + emax * 8; }
  static __host__ __device__ int total(int nst, int kb, int emax, int nslot) {
    return corr_off(nst, kb, emax) + nslot * MT * 4;
  }
};

// CM = 0: the CL cluster CTAs own neighbouring row tiles and share (multicast) the x tiles;
// CM = 1: they own the same rows and split the tokens (MT each), sharing the W chunks.
// SS, KBS > 0: S and KB at compile time, so the first x load issues before any kernel parameter (a
// cold constant-bank fetch) is read.
template <int MT, int NBW, int FMT, int CL, int KW, int CM, int KS, int SS, int KBS>
__global__ void __launch_bounds__(NTHR, 1) lm_kernel(const __grid_constant__ CUtensorMap tmx, const Args a) {
  using L = Lay<MT, NBW, FMT, KW, KS>;
  constexpr int NTILE = L::NTILE, NH = Fmt<FMT>::NH, TB = Fmt<FMT>::TB;
  constexpr int WB = L::WB, XB = L::XB, SB = L::SB, NJ = L::NJ, NU = L::NU;
  constexpr int XR = MT / CL;          // CM = 0: x rows each cluster CTA loads and multicasts
  constexpr int CW = KW == 1 ? 8 : 4;  // consumer warps per k block
  constexpr uint16_t MASK = (uint16_t)((1 << CL) - 1);

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t full[MAXST], empty[MAXST], peer[MAXST], redbar;
  // LM_CG (12-bit): k blocks whose full barrier each consumer warpgroup has passed, and 1 + k blocks the
  // correction warps are done with (0: their exception tables are not loaded yet)
#if defined(LM_CG) || defined(LM_ARRONLY)
  __shared__ int cprog[2], cdone[2], pprog[2];
#ifdef LM_LAST
  __shared__ int s_ep, s_last;
#endif  // pprog (LM_CG 3): 1 + last k block each producer warp issued
  __shared__ uint32_t xmask[8];  // LM_CG: bit b: k block b (of this CTA) has exceptions
#endif

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int S_ = SS ? SS : a.S, KB_ = KBS ? KBS : a.KB;
  const int rank = CL > 1 ? cluster_rank() : 0;
  const int q = blockIdx.x / CL;
  const int tile = CM ? q / S_ : (q / S_) * CL + rank, s = q % S_;
  const int grp = CM == 1 ? tile * CL + rank : tile, m0 = CM == 1 ? rank * MT : 0;  // reduction group, first token
  constexpr int R = KW == 1 ? KS : 2 * KW * KS;  // k blocks per CTA: a multiple of R (KW = 2: of 2 stages each)
  const int kb0 = (int)((long long)s * (KB_ / R) / S_) * R, kb1 = (int)((long long)(s + 1) * (KB_ / R) / S_) * R;
  const int nkb = (kb1 - kb0) / KS, nst = a.nst, n0 = tile * NTILE;  // nkb: stages (of KS k blocks) per CTA
  // the units (16 rows x 8 tokens) of the row tile this CTA reduces
  const int u0 = (int)((long long)s * NU / S_), u1 = (int)((long long)(s + 1) * NU / S_), nu = u1 - u0;
  const uint32_t sbase = smem_u32(smem);
  float* rs_s = reinterpret_cast<float*>(smem + L::rs_off(nst));
  short* rslot_s = reinterpret_cast<short*>(smem + L::slot_off(nst));
  int* eo_s = reinterpret_cast<int*>(smem + L::eo_off(nst));
  int2* ent_s = reinterpret_cast<int2*>(smem + L::ent_off(nst, KB_));
  float* corr_s = reinterpret_cast<float*>(smem + L::corr_off(nst, KB_, a.emax));
  if (tid == 128) { PROF(0) }
#if defined(LM_CG) && LM_CG >= 6
  // the correction warps' tables, requested at entry: once the first stages' copies are queued, a load
  // from these warps waits behind them (~3 us a round)
  int pre_eo[3] = {0, 0, 0};
  int2 pre_ent[2] = {make_int2(0, 0), make_int2(0, 0)};
  float pre_rs[2] = {0.f, 0.f};
  if (FMT == 1 && (warp == 2 || warp == 3)) {
    const int pt = tid - 64;
    const int* eg = a.eoff + tile * KB_ + kb0;
    const int2* entc = a.ent + (size_t)(tile * S_ + s) * a.emax;
#pragma unroll
    for (int j = 0; j < 3; ++j)
      if (pt + 64 * j <= nkb * KS) pre_eo[j] = eg[pt + 64 * j];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (pt + 64 * j < a.emax) pre_ent[j] = entc[pt + 64 * j];
      if (pt + 64 * j < NTILE) pre_rs[j] = a.rowscale[n0 + pt + 64 * j];
    }
  }
#ifdef LM_LAST
  const unsigned pre_cnt = (SS > 1 && warp == 2) ? *reinterpret_cast<const volatile unsigned*>(a.cnt + grp) : 0u;
#endif
#endif
  if (tid == 32) asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&tmx)) : "memory");

  // EARLY: the first NE stages are issued at entry, before the other barrier inits and the producer warps'
  // setup, so the first data (cold, from DRAM) is requested ~1 us sooner; NE needs no kernel parameter (a
  // cold constant-bank fetch; the host guarantees nst >= LM_NE). Alone, thread 0 issues them (x, W); in a
  // cluster it issues their W between its cluster arrive and wait, and thread 32 their x multicasts (which
  // signal the other CTAs' barriers) after the wait.
  constexpr bool EARLY = SS > 0 && KBS > 0 && CM == 0 && KS == 1;
  const int NE = EARLY && !(FLAGS & 92) ? min(LM_NE, nkb) : 0;
  // flags 2 (experiment, an H200 proxy on H100): the upper half of the row tiles reads the lower half's W, so
  // half of W comes from DRAM (H100 3.35 TB/s ~ H200 4.8 TB/s with all of it) and all of it from L2
  const int wtile = (FLAGS & 2) ? tile % max(1, a.NT / 2) : tile;
  const uint8_t* w0 = a.w + ((size_t)wtile * KB_ + kb0) * WB;
  if (tid == 0) {
    if constexpr (EARLY) {
      for (int i = 0; i < NE; ++i) mb_init(smem_u32(&full[i]), 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      PROF(15)
      for (int i = 0; i < NE; ++i) {
        const uint32_t fb = smem_u32(&full[i]), dst = sbase + i * SB;
        mb_expect_tx(fb, WB + XB);
        if constexpr (CL == 1) {
#ifdef LM_WFIRST
          bulk_g2s(dst, w0 + (size_t)i * WB, WB, fb);
#else
          tma_2d(dst + WB, &tmx, (kb0 + i) * 64, m0, fb);
          bulk_g2s(dst, w0 + (size_t)i * WB, WB, fb);
#endif
        }
        if (i == 0) { PROF(17) }
      }
#ifdef LM_WFIRST
      if constexpr (CL == 1)
        for (int i = 0; i < NE; ++i) tma_2d(sbase + i * SB + WB, &tmx, (kb0 + i) * 64, m0, smem_u32(&full[i]));
#endif
      PROF(10)
    }
    for (int i = NE; i < nst; ++i) mb_init(smem_u32(&full[i]), 1);
    for (int i = 0; i < nst; ++i) {
      // empty: our consumer (and 12-bit: correction) warps released the stage; peer (clusters): so did the
      // other CTAs' (their producers relay it), so the multicast into their copies of it may go
#if defined(LM_NOCORRARR) || defined(LM_XG) || defined(LM_CG) || defined(LM_WAITONLY)  // LM_XG / LM_CG: the correction warps are off the ring
      mb_init(smem_u32(&empty[i]), CW / 4);
#else
      mb_init(smem_u32(&empty[i]), CW / 4 + (FMT == 1 ? 2 : 0));
#endif
      if constexpr (CL > 1) mb_init(smem_u32(&peer[i]), CL - 1);
    }
    mb_init(smem_u32(&redbar), 1);
#if defined(LM_CG) || defined(LM_ARRONLY)
    cprog[0] = cprog[1] = cdone[0] = cdone[1] = pprog[0] = pprog[1] = 0;
#ifdef LM_LAST
    s_ep = -1;
#endif
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (CL > 1) {
    // relaxed: a release arrive would wait for thread 0's TMA loads; the inits are ordered by their fence
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    if (EARLY && tid == 0)
      for (int i = 0; i < NE; ++i) bulk_g2s(sbase + i * SB, w0 + (size_t)i * WB, WB, smem_u32(&full[i]));
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (EARLY && tid == 32)
      for (int i = 0; i < NE; ++i)
        tma_2d_mc(sbase + i * SB + WB + rank * XR * 128, &tmx, (kb0 + i) * 64, rank * XR, smem_u32(&full[i]), MASK);
  } else {
    __syncthreads();
  }
  if (tid == 0) { PROF(9) }

  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
#if defined(LM_CG) && LM_CG >= 2 && LM_CG < 5
    // bit b of xmr: stage b has exceptions (the correction warps read it, so its reload waits for cdone);
    // loaded here by the whole warp, used from the first reload on (NE stages later)
    uint32_t xmr[4] = {0u, 0u, 0u, 0u};
    if (FMT == 1 && warp < 2) {
      const int* eg = a.eoff + tile * KB_ + kb0;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int b = q * 32 + lane;
        xmr[q] = __ballot_sync(0xffffffffu, b < nkb && eg[(b + 1) * KS] > eg[b * KS]);
      }
    }
#endif
    if (warp < 2 && lane == 0) {
      // stage i: W chunk and x tile of k block kb0 + i, nst ahead. Each mbarrier wait and TMA issue costs
      // the issuing thread a few hundred cycles, so warps 0 and 1 issue alternate stages.
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&tmx)) : "memory");
      if (warp == 1 && !(FLAGS & 32)) {  // x into L2 in contiguous pieces: its tiles are 128 B per row
        const size_t xbytes = (size_t)a.m * a.K * 2, per = (xbytes / gridDim.x + 4095) & ~(size_t)4095;
        const size_t o0 = per * blockIdx.x;
        for (size_t o = o0; o < o0 + per && o < xbytes; o += 32768) {
          const uint32_t n = (uint32_t)min((size_t)32768, min(o0 + per, xbytes) - o);
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(a.x + o), "r"(n) : "memory");
        }
      }
      const uint8_t* wsrc = a.w + ((FLAGS & 16) ? (size_t)0 : ((size_t)wtile * KB_ + kb0) * WB) +
                            (CM == 1 && CL > 1 ? rank * (KS * WB / CL) : 0);  // flags 16 (experiment): W of tile 0 only
#ifdef LM_TIMING
      long long pt0 = clock64(), pe = 0, pw = 0, px = 0, pq;
#endif
      int st0 = NE + warp, ph0 = 0;  // stages 0 .. NE - 1 were issued at entry
#ifdef LM_CG
      uint32_t xm[4] = {0u, 0u, 0u, 0u};
#endif
#ifdef LM_GATEPROF
      long long gw = 0;
      int gn = 0;
#endif
      if (st0 >= nst) { st0 -= nst; ph0 = 1; }
#ifdef LM_NORING
      for (int i = NE + warp, st = st0, ph = ph0; i < min(nkb, nst); i += 2) {
#else
      for (int i = NE + warp, st = st0, ph = ph0; i < nkb; i += 2) {
#endif  // st = i % nst, ph = (i / nst) & 1
#ifdef LM_TIMING
        pq = clock64();
#endif
        if (i >= nst) {
          mb_wait_lazy(smem_u32(&empty[st]), ph ^ 1);
#if defined(LM_CG) && !defined(LM_CGNOGATE)
          if constexpr (FMT == 1) {  // the stage's last k block had exceptions: the correction warps read it
            const volatile int* cd = cdone;
            const int jj = i - nst;
#if LM_CG >= 2 && LM_CG < 5
            const uint32_t* xm = xmr;
#else
            if (i - 2 < nst) {  // this warp's first reload: the mask is posted with cdone 1
              while (min(cd[0], cd[1]) < 1) {
              }
#pragma unroll
              for (int q = 0; q < 4; ++q) xm[q] = reinterpret_cast<const volatile uint32_t*>(xmask)[q];
            }
#endif
#if LM_CG == 4
            if (jj < nst && ((xm[jj >> 5] >> (jj & 31)) & 1)) {  // later blocks: in the empty phase itself
#else
            const int jq = jj >> 5;  // (a select chain, not xm[jq]: a dynamic index puts xm on the stack)
            if (((jq == 0 ? xm[0] : jq == 1 ? xm[1] : jq == 2 ? xm[2] : xm[3]) >> (jj & 31)) & 1) {
#endif
              CTR(0, jj)
#ifdef LM_GATEPROF
              const long long g0 = clock64();
#endif
              while (min(cd[0], cd[1]) < jj + 2) {
#ifdef LM_SPINSLEEP
                __nanosleep(LM_SPINSLEEP);
#endif
              }
#ifdef LM_GATEPROF
              gw += clock64() - g0;
              ++gn;
#endif
              CTR(1, jj)
            }
          }
#endif
          if constexpr (CL > 1) {  // tell the other CTAs our copy is free, then wait until theirs are
            const uint32_t pb = smem_u32(&peer[st]);
#pragma unroll
            for (int r = 0; r < CL; ++r)
              if (r != rank) mb_arrive_cluster(mapa(pb, r));
            mb_wait(pb, ph ^ 1);
          }
        }
        TRACE(0, i)
#ifdef LM_TIMING
        pe += clock64() - pq;
        pq = clock64();
#endif
        const uint32_t fb = smem_u32(&full[st]), dst = sbase + st * SB;
        const bool skipx = (FLAGS & 4) && i >= nst, skipw = (FLAGS & 8) && i >= nst;  // experiments
#if defined(LM_CG) && LM_CG == 4
        if (FMT == 1 && i >= nst && i < nkb - nst && ((xmr[i >> 5] >> (i & 31)) & 1))
          mb_expect_only(smem_u32(&empty[st]), 2);  // before the stage can be seen full by anyone
#endif
        mb_expect_tx(fb, (skipw ? 0 : KS * WB) + (skipx ? 0 : KS * XB));
        if (skipw) {
        } else if (CM == 1 && CL > 1)  // W shared by the cluster: each CTA loads 1 / CL of it
          bulk_g2s_mc(dst + rank * (KS * WB / CL), wsrc + (size_t)i * KS * WB, KS * WB / CL, fb, MASK);
        else
          bulk_g2s(dst,
                   (FLAGS & 64)  // experiment: W chunks of tiles 0 / 1 only, k rotated per tile (L2-resident)
                       ? a.w + ((size_t)(tile & 1) * KB_ + (kb0 + i * KS + 13 * (tile >> 1)) % (KB_ - KS + 1)) * WB
                       : wsrc + (size_t)i * KS * WB,
                   KS * WB, fb);
#ifdef LM_TIMING
        pw += clock64() - pq;
        pq = clock64();
#endif
#pragma unroll
        for (int k = 0; k < KS; ++k) {
          const uint32_t xd = dst + KS * WB + k * XB;
          const int kc = (kb0 + i * KS + k) * 64;
          if (skipx) {
          } else if constexpr (CM || CL == 1)
            tma_2d(xd, &tmx, kc, m0, fb);
          else  // x shared by the cluster: each CTA loads XR of the MT rows
            tma_2d_mc(xd + rank * XR * 128, &tmx, kc, rank * XR, fb, MASK);
        }
        if (i == 0) { PROF(10) }
#if defined(LM_CG) && LM_CG == 3
        if (FMT == 1) *reinterpret_cast<volatile int*>(&pprog[warp]) = i + 1;
#endif
        TRACE(1, i)
#ifdef LM_TIMING
        px += clock64() - pq;
#endif
        st += 2;
        if (st >= nst) { st -= nst; ph ^= 1; }
      }
#ifdef LM_LAST
      if (SS > 1 && warp == 0) {  // this call's slice of the tile sum toward L2 before the others' red.adds
        int ep;
        while ((ep = *reinterpret_cast<volatile int*>(&s_ep)) < 0) __nanosleep(64);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(a.ws + ((size_t)((ep & 1) * 64 + grp) * NU + u0) * 128),
                     "r"((uint32_t)nu * 512) : "memory");
      }
#endif
#ifdef LM_GATEPROF
      if (a.prof) {
        a.prof[blockIdx.x * 32 + 28 + warp] = gw;
        a.prof[blockIdx.x * 32 + 22 + warp] = gn;
      }
#endif
#ifdef LM_TIMING
      if (a.prof) {
        a.prof[blockIdx.x * 32 + 28 + warp] = clock64() - pt0;
        a.prof[blockIdx.x * 32 + 30 + warp] = (pe << 40) | (pw << 20) | px;
      }
#endif
    } else if (warp >= 2) {  // warps 2-3 (12-bit format): row scales; exception corrections per k block
      if constexpr (FMT == 1) {
        if (tid == 64) { CTR(9, 0) }
#if defined(LM_CG) && LM_CG >= 6
        const int pt = tid - 64;
#ifdef LM_LAST
        if (SS > 1 && warp == 2) {  // this call's epoch; zero our slice of the next call's tile sum
          const int ep = (int)(pre_cnt / (unsigned)S_);
          if (lane == 0) *reinterpret_cast<volatile int*>(&s_ep) = ep;
          float4* nx = reinterpret_cast<float4*>(a.ws + (size_t)(((ep + 1) & 1) * 64 + grp) * NU * 128);
          for (int i = u0 * 32 + lane; i < u1 * 32; i += 32) __stcg(nx + i, make_float4(0.f, 0.f, 0.f, 0.f));
        }
#endif
        if (pt == 0) eo_s[nkb * KS + 1] = pre_eo[0];  // ebase, for every thread after the barrier
        bar_sync(3, 64);
        const int ebase = eo_s[nkb * KS + 1];
#pragma unroll
        for (int j = 0; j < 2; ++j)
          if (pt + 64 * j < NTILE) {
            rs_s[pt + 64 * j] = pre_rs[j];
            rslot_s[pt + 64 * j] = -1;
          }
#pragma unroll
        for (int j = 0; j < 3; ++j)
          if (pt + 64 * j <= nkb * KS) eo_s[pt + 64 * j] = pre_eo[j] - ebase;
#else
        const int pt = tid - 64, ebase = a.eoff[tile * KB_ + kb0];
#endif
#if defined(LM_CG) && LM_CG == 1
        {  // first (the producer's first reload waits for it): bit b of xmask: stage b has exceptions
          const int* eg = a.eoff + tile * KB_ + kb0;
          const int nec = min(eg[nkb * KS] - ebase, a.emax);
          for (int b0 = 0; b0 < 128; b0 += 64) {
            const int b = b0 + pt;
            bool h = false;
            if (b < nkb) h = min(eg[(b + 1) * KS] - ebase, nec) > eg[b * KS] - ebase;
            const uint32_t bal = __ballot_sync(0xffffffffu, h);
            if (lane == 0) xmask[b >> 5] = bal;
          }
          __threadfence_block();
          __syncwarp();
          if (lane == 0) *reinterpret_cast<volatile int*>(&cdone[warp - 2]) = 1;
        }
#endif
#if !(defined(LM_CG) && LM_CG >= 6)
        for (int i = pt; i < NTILE; i += 64) {
          rs_s[i] = a.rowscale[n0 + i];
          rslot_s[i] = -1;
        }
        for (int i = pt; i <= nkb * KS; i += 64) eo_s[i] = a.eoff[tile * KB_ + kb0 + i] - ebase;
#endif
#if defined(LM_CG) && LM_CG >= 5
        // the CTA's entries sit at a fixed place (padded to emax), so they load with the first round
        const int2* entc = a.ent + (size_t)(tile * S_ + s) * a.emax;
#if LM_CG >= 6
        const int2 ev0 = pre_ent[0], ev1 = pre_ent[1];
#else
        const int2 ev0 = pt < a.emax ? entc[pt] : make_int2(0, 0);
#endif
#endif
        for (int i = pt; i < a.nslot * MT; i += 64) corr_s[i] = 0.f;
        bar_sync(3, 64);
        if (pt == 0) { CTR(8, 0) }
        const int ne = min(eo_s[nkb * KS], a.emax);
#if defined(LM_CG) && LM_CG >= 5
        {  // bit b of xmask: stage b has exceptions; posted with cdone 1 (the producer's first reload waits)
          for (int b0 = 0; b0 < 128; b0 += 64) {
            const int b = b0 + pt;
            const bool h = b < nkb && min(eo_s[(b + 1) * KS], ne) > eo_s[b * KS];
            const uint32_t bal = __ballot_sync(0xffffffffu, h);
            if (lane == 0) xmask[b >> 5] = bal;
          }
          __threadfence_block();
          __syncwarp();
          if (lane == 0) *reinterpret_cast<volatile int*>(&cdone[warp - 2]) = 1;
        }
        if (pt < ne) {
          ent_s[pt] = ev0;
          rslot_s[(ev0.x >> 6) & 511] = (short)(ev0.x >> 16);
        }
#if LM_CG >= 6
        if (pt + 64 < ne) {
          ent_s[pt + 64] = ev1;
          rslot_s[(ev1.x >> 6) & 511] = (short)(ev1.x >> 16);
        }
        for (int i = pt + 128; i < ne; i += 64) {
#else
        for (int i = pt + 64; i < ne; i += 64) {
#endif
          const int2 v = entc[i];
#else
        for (int i = pt; i < ne; i += 64) {
          const int2 v = a.ent[ebase + i];
#endif
          ent_s[i] = v;
          rslot_s[(v.x >> 6) & 511] = (short)(v.x >> 16);
        }
        bar_sync(3, 64);
        if (pt == 0) { CTR(8, 1) }
#ifdef LM_XG
        // corr[slot][tok] += x[tok, k] * d with x from global memory (L2; prefetched there at entry), so these
        // warps stay off the ring: its stages are released by the consumers alone. Entries in order (the same
        // FP32 sums as from the stages), 8 at a time with their loads in flight together; each thread owns
        // tokens pt, pt + 64
        {
          const uint16_t* xg = reinterpret_cast<const uint16_t*>(a.x);
          int b = 0;  // k block (from kb0) of entry e: eo_s[b] <= e < eo_s[b + 1]
#pragma unroll 1
          for (int e0 = 0; e0 < ne; e0 += 8) {
            uint16_t xv[8][MT / 64];
            int sl[8];
            float d[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int e = e0 + j;
              sl[j] = -1;
              d[j] = 0.f;
#pragma unroll
              for (int h = 0; h < MT / 64; ++h) xv[j][h] = 0;
              if (e < ne) {
                while (e >= eo_s[b + 1]) ++b;
                const int2 v = ent_s[e];
                const int kg = (kb0 + b) * 64 + (v.x & 63);
                sl[j] = v.x >> 16;
                d[j] = __int_as_float(v.y);
#pragma unroll
                for (int h = 0; h < MT / 64; ++h) {
                  const int tok = m0 + pt + h * 64;
                  if (tok < a.m) xv[j][h] = __ldg(xg + (size_t)tok * a.K + kg);
                }
              }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
              if (sl[j] >= 0)
#pragma unroll
                for (int h = 0; h < MT / 64; ++h) {
                  const int tok = pt + h * 64;
                  corr_s[sl[j] * MT + tok] = fmaf(bf2f(xv[j][h]), d[j], corr_s[sl[j] * MT + tok]);
                }
          }
        }
#else
        // corr[slot][tok] += x[tok, k] * d, x from the stage's swizzled tile (row tok: 128 B, its 16-byte
        // chunks permuted by tok & 7); each thread owns tokens pt, pt + 64
#ifdef LM_CG
        // off the ring: a block with exceptions is read once its consumer warpgroup is past its full barrier,
        // and the producer reloads its stage only after cdone says these warps are done with it
#pragma unroll 1
        for (int i = 0, st = 0, ph = 0; i < nkb; ++i) {
          const int e0 = eo_s[i * KS], e1 = min(eo_s[(i + 1) * KS], ne);
#if LM_CG == 4
          if (eo_s[(i + 1) * KS] > e0) {  // the producer's test (unclipped), so every expected completion comes
#else
          if (e1 > e0) {
#endif
#if LM_CG == 3
            // the stage is armed for block i once its producer warp issued it (the first pass: at entry or in
            // order), so the parity wait cannot see an older phase; it is not rearmed before cdone > i
            if (i >= nst) {
              const volatile int* pp = &pprog[(i - NE) & 1];
              while (*pp < i + 1) {
#ifdef LM_SPINSLEEP
                __nanosleep(LM_SPINSLEEP);
#endif
              }
            }
            mb_wait(smem_u32(&full[st]), ph);
#else
            const volatile int* cp = &cprog[KW == 2 ? (i & 1) : 0];
#ifndef LM_CGNOSTORE
            while (*cp < i + 1) {
#ifdef LM_SPINSLEEP
                __nanosleep(LM_SPINSLEEP);
#endif
            }
#endif
#endif
            if (pt == 0) { TRACE(6, i) CTR(6, i) }
#pragma unroll 1
            for (int eb = e0; eb < e1; eb += 4) {  // 4 entries at a time: their loads in flight together
              int2 v[4];
              uint16_t xv[4][MT / 64];
#pragma unroll
              for (int j = 0; j < 4; ++j)
                if (eb + j < e1) v[j] = ent_s[eb + j];
#pragma unroll
              for (int j = 0; j < 4; ++j)
                if (eb + j < e1) {
                  int kx = 0;  // the entry's k block within the stage
#pragma unroll
                  for (int k = 1; k < KS; ++k) kx += eb + j >= eo_s[i * KS + k];
                  const uint8_t* xt = smem + st * SB + KS * WB + kx * XB;
                  const int kl = v[j].x & 63;
#pragma unroll
                  for (int h = 0; h < MT / 64; ++h) {
                    const int tok = pt + h * 64;
                    xv[j][h] = *reinterpret_cast<const volatile uint16_t*>(
                        xt + tok * 128 + (((kl >> 3) ^ (tok & 7)) << 4) + (kl & 7) * 2);
                  }
                }
#pragma unroll
              for (int j = 0; j < 4; ++j)  // in entry order: the same FP32 sums as one at a time
                if (eb + j < e1) {
                  const int sl = v[j].x >> 16;
                  const float d = __int_as_float(v[j].y);
#pragma unroll
                  for (int h = 0; h < MT / 64; ++h) {
                    const int tok = pt + h * 64;
                    corr_s[sl * MT + tok] = fmaf(bf2f(xv[j][h]), d, corr_s[sl * MT + tok]);
                  }
                }
            }
            __syncwarp();
            __threadfence_block();  // this warp's reads of the stage are done before the producer may reload it
#if LM_CG == 4
            if (lane == 0) {
              if (i >= nst && i < nkb - nst)
                mb_complete_tx(smem_u32(&empty[st]), 1);
              else
                *reinterpret_cast<volatile int*>(&cdone[warp - 2]) = i + 2;
            }
#else
            if (lane == 0) *reinterpret_cast<volatile int*>(&cdone[warp - 2]) = i + 2;
#endif
            if (pt == 0) { TRACE(7, i) CTR(7, i) }
          }
          if (++st == nst) { st = 0; ph ^= 1; }
        }
#else
#pragma unroll 1
        for (int i = 0, st = 0, ph = 0; i < nkb; ++i) {  // st = i % nst, ph = (i / nst) & 1
          const int e0 = eo_s[i * KS], e1 = min(eo_s[(i + 1) * KS], ne);
#ifdef LM_NORING
          const bool rel = false;
          if (i < nst && e1 > e0) mb_wait_lazy(smem_u32(&full[st]), ph);
#elif defined(LM_NOCORRARR)
          const bool rel = false;
#elif defined(LM_WAITONLY)  // experiment (timing only): the correction warps wait but do not gate the ring
          const bool rel = false;
          mb_wait(smem_u32(&full[st]), ph);
#elif defined(LM_ARRONLY)  // experiment (timing only): they gate the ring but poll the consumers' progress
          const bool rel = i < nkb - nst;
          {
            const volatile int* cp = &cprog[0];
            while (*cp < i + 1) {
            }
          }
#else
          const bool rel = i < nkb - nst;
#if defined(LM_VA)  // experiment (timing only): arrive without waiting
          if (false) {}
#elif defined(LM_PWAITC)  // experiment: only the correction warps poll lazily
          if (e1 > e0 || rel)
            for (;;) {
              uint32_t ok;
              asm volatile(
                  "{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                  : "=r"(ok)
                  : "r"(smem_u32(&full[st])), "r"(ph)
                  : "memory");
              if (ok) break;
              __nanosleep(LM_PWAITC);
            }
#else
          if (e1 > e0 || rel) mb_wait_lazy(smem_u32(&full[st]), ph);
#endif
#endif
          if (pt == 0) { TRACE(6, i) }
#pragma unroll 1
          for (int e = e0; e < e1; ++e) {
            const int2 v = ent_s[e];
            int kx = 0;  // the entry's k block within the stage
#pragma unroll
            for (int k = 1; k < KS; ++k) kx += e >= eo_s[i * KS + k];
            const uint8_t* xt = smem + st * SB + KS * WB + kx * XB;
            const int kl = v.x & 63, sl = v.x >> 16;
            const float d = __int_as_float(v.y);
#pragma unroll
            for (int h = 0; h < MT / 64; ++h) {
              const int tok = pt + h * 64;
              const uint16_t xv =
                  *reinterpret_cast<const uint16_t*>(xt + tok * 128 + (((kl >> 3) ^ (tok & 7)) << 4) + (kl & 7) * 2);
              corr_s[sl * MT + tok] = fmaf(bf2f(xv), d, corr_s[sl * MT + tok]);
            }
          }
#ifdef LM_NOCORRARR
          if (false) {
#else
          if (rel) {
#endif
            __syncwarp();
            if (lane == 0) {
              mb_arrive(smem_u32(&empty[st]));
            }
          }
          if (pt == 0) { TRACE(7, i) }
          if (++st == nst) { st = 0; ph ^= 1; }
        }
#endif
#endif
#ifndef LM_LEAN
        if (pt == 0) { PROF(8) if (a.prof) a.prof[blockIdx.x * 32 + 12] = ne; }
#endif
        bar_arrive(2, 320);
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
    const int c = (warp >> 2) - 1, w = warp & 3, ct = tid - 128;
    constexpr int NACC = Wg<MT>::NACC;
    float acc[NBW][NACC];
#pragma unroll
    for (int b = 0; b < NBW; ++b)
#pragma unroll
      for (int i = 0; i < NACC; ++i) acc[b][i] = 0.f;
    uint32_t A0[NBW][NH][4 * KS][4], A1[NBW][NH][4 * KS][4];
    Raw<FMT, NBW, KS, WB> raw;
    const uint32_t toff = (uint32_t)(((KW == 1 ? c * NBW * 4 : 0) + w) * TB);
#ifdef LM_TIMING
    long long tm[6] = {0, 0, 0, 0, 0, 0}, tq;
#define TQ0 tq = clock64();
#define TQ1(k) tm[k] += clock64() - tq;
#else
#define TQ0
#define TQ1(k)
#endif
    // k block i sits in stage s = i % nst with phase parity (i / nst) & 1: Pos {s, parity}, advanced
    // incrementally (nst is a runtime value; divisions cost the loop's critical path)
    struct Pos { int s, ph; };
    auto adv = [&](Pos p) {
      p.s += KW;
      if (p.s >= nst) { p.s -= nst; p.ph ^= 1; }
      return p;
    };
    auto ready = [&](int i, Pos p) {  // wait for stage i, then load its W fragments
#ifdef LM_ELECT
      // experiment: one warp of the warpgroup waits on the full barrier, the others on a named barrier
      TQ0 if (w == 0) mb_wait(smem_u32(&full[p.s]), p.ph);
      bar_sync(4 + c, 128); TQ1(0)
#elif defined(LM_NORING)
      if (i < nst) mb_wait(smem_u32(&full[p.s]), p.ph);  // experiment: no ring protocol after the first pass
#else
      TQ0 mb_wait(smem_u32(&full[p.s]), p.ph); TQ1(0)
#endif
      if ((ct & 127) == 0) { CTR(2 + c, i) }
#if (defined(LM_CG) && (LM_CG < 3 || LM_CG >= 5) && !defined(LM_CGNOSTORE)) || defined(LM_ARRONLY)
      if (FMT == 1 && (ct & 127) == 0) *reinterpret_cast<volatile int*>(&cprog[c]) = i + 1;
#endif
      if ((ct & 127) == 0) { TRACE(2 + c, i) }
      raw.load(sbase + p.s * SB + toff, lane);
    };
    auto mma = [&](int i, Pos p, uint32_t (&A)[NBW][NH][4 * KS][4]) {
      const uint64_t d0 = desc_sw128(sbase + p.s * SB + KS * WB);  // + 16-byte units: no carry out of the field
#ifdef LM_PINGPONG
      // the two warpgroups take turns: an RS wgmma dispatch holds the warps for about its run time, and in
      // lockstep both warpgroups would then decode at the same time with the tensor pipe idle
      if (c == 1 || i > (KW == 2 ? c : 0)) bar_sync(6 + c, 256);
#endif
      TQ0
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4 * KS; ++j) {
        const uint64_t d = d0 + (uint64_t)(((j / 4) * XB + (j % 4) * 32) >> 4);
#pragma unroll
        for (int b = 0; b < NBW; ++b)
#pragma unroll
          for (int hl = 0; hl < NH; ++hl) Wg<MT>::mma(acc[b], A[b][hl][j], d);
      }
      wg_commit();
#ifdef LM_PINGPONG
      if (c == 0 || i + KW < nkb) bar_arrive(7 - c, 256);
#endif
      TQ1(2)
      if ((ct & 127) == 0) { TRACE(8 + c, i) }
    };
    // One arrive per warpgroup: its wgmma on stage i are done, so all four warps' loads from it are too.
    // Stages that are not reloaded get no arrive.
#ifdef LM_HOIST
    // the empty barriers' cluster-window address, once: per call, ptxas rebuilds it from SR_CgaCtaId (an S2R
    // on the releasing warp's path to the next wgmma)
    const uint32_t ecl = mapa(smem_u32(&empty[0]), rank);
    auto release = [&](int i, Pos p) {
      if ((ct & 127) == 0) { TRACE(4 + c, i) }
      if ((ct & 127) == 0 && i < nkb - nst) {
        mb_arrive_cluster(ecl + p.s * 8);
      }
    };
#else
    auto release = [&](int i, Pos p) {
      if ((ct & 127) == 0) { TRACE(4 + c, i) }
#ifdef LM_NORING
      if (false) {
#else
      if ((ct & 127) == 0 && i < nkb - nst) {
        CTR(4 + c, i)
#endif
        mb_arrive(smem_u32(&empty[p.s]));
      }
    };
#endif
    // This warpgroup's stages i = ist, ist + KW, ... (KW = 2: those of parity c), in pairs (KW = 2: nkb is a
    // multiple of 4; KW = 1: an odd last stage goes after the pairs). Stage i + KW is awaited and its
    // fragments loaded while stage i's wgmma run; they are decoded once stage i - KW's wgmma (which read
    // the other A buffer) are done.
#if defined(LM_PIPE) && LM_PIPE == 2
    // A warpgroup's RS wgmma dispatch holds its warps for about the wgmma's run time, so the work between two
    // dispatches is on the critical path. Before each dispatch: the next block's fragment loads (its full
    // barrier was confirmed during the previous block) and a probe of the full barrier one further; both
    // round trips overlap the dispatch. After it: the wgmma wait, release, decode, then the probe's result.
    const int ist = KW == 2 ? c : 0;
    Pos p0 = {ist, 0}, pm;  // p0: block i; pm: block i - KW; p1: block i + KW (its full barrier is confirmed)
    ready(ist, p0);
    if (ct == 0) { PROF(11) }
    raw.decode(A0);
    Pos p1 = adv(p0);
    if (ist + KW < nkb) mb_wait(smem_u32(&full[p1.s]), p1.ph);
    if (ct == 0) { PROF(1) PROFC(13) }
#ifdef LM_TIMING
    const long long tl0 = clock64();
#endif
    const int npair = KW == 1 ? (nkb & ~1) : nkb;
    for (int i = ist; i < npair; i += 2 * KW) {
      const Pos p2 = adv(p1), p3 = adv(p2);
      const bool m2 = i + 2 * KW < nkb, m3 = i + 3 * KW < nkb;
      raw.load(sbase + p1.s * SB + toff, lane);
      uint32_t ok = m2 ? mb_probe(smem_u32(&full[p2.s]), p2.ph) : 1u;
      mma(i, p0, A0);
      wg_wait<1>();  // block i - KW is done: A1 is free
      if (i > ist) {
        keep_regs(A1);
        release(i - KW, pm);
      }
      raw.decode(A1);
      keep_regs(A1);
      if (m2 && !ok) mb_wait(smem_u32(&full[p2.s]), p2.ph);
      if (m2) raw.load(sbase + p2.s * SB + toff, lane);
      ok = m3 ? mb_probe(smem_u32(&full[p3.s]), p3.ph) : 1u;
      mma(i + KW, p1, A1);
      wg_wait<1>();  // block i is done: A0 is free
      keep_regs(A0);
      release(i, p0);
      if (m2) {
        raw.decode(A0);
        keep_regs(A0);
      }
      if (m3 && !ok) mb_wait(smem_u32(&full[p3.s]), p3.ph);
      pm = p1;
      p0 = p2;
      p1 = p3;
    }
#elif defined(LM_PIPE)
    // As below, but a block's fragments are loaded one block earlier (right after the previous block's
    // decode, from the same raw registers), and its full barrier is probed before the wgmma wait and the
    // decode, so the barrier round trip and the shared loads overlap the decode instead of preceding it.
    const int ist = KW == 2 ? c : 0;
    Pos p0 = {ist, 0}, pm;  // p0: block i; pm: block i - KW; p1: block i + KW (its fragments are in raw)
    ready(ist, p0);
    if (ct == 0) { PROF(11) }
    raw.decode(A0);
    Pos p1 = adv(p0);
    if (ist + KW < nkb) ready(ist + KW, p1);
    if (ct == 0) { PROF(1) PROFC(13) }
#ifdef LM_TIMING
    const long long tl0 = clock64();
#endif
    auto finish = [&](Pos p, uint32_t ok) {
      if (!ok) mb_wait(smem_u32(&full[p.s]), p.ph);
      raw.load(sbase + p.s * SB + toff, lane);
    };
    const int npair = KW == 1 ? (nkb & ~1) : nkb;
    for (int i = ist; i < npair; i += 2 * KW) {
      const Pos p2 = adv(p1), p3 = adv(p2);
      mma(i, p0, A0);
      const bool m2 = i + 2 * KW < nkb, m3 = i + 3 * KW < nkb;
      uint32_t ok = m2 ? mb_probe(smem_u32(&full[p2.s]), p2.ph) : 1u;
      wg_wait<1>();  // block i - KW is done: A1 is free
      if (i > ist) {
        keep_regs(A1);
        release(i - KW, pm);
      }
      raw.decode(A1);
      keep_regs(A1);
      if (m2) finish(p2, ok);
      mma(i + KW, p1, A1);
      ok = m3 ? mb_probe(smem_u32(&full[p3.s]), p3.ph) : 1u;
      wg_wait<1>();  // block i is done: A0 is free
      keep_regs(A0);
      release(i, p0);
      if (m2) {
        raw.decode(A0);
        keep_regs(A0);
      }
      if (m3) finish(p3, ok);
      pm = p1;
      p0 = p2;
      p1 = p3;
    }
#else
    const int ist = KW == 2 ? c : 0;
    Pos p0 = {ist, 0}, pm;  // p0: block i; pm: block i - KW
    ready(ist, p0);
    if (ct == 0) { PROF(11) }
    raw.decode(A0);
    if (ct == 0) { PROF(1) PROFC(13) }
#ifdef LM_TIMING
    const long long tl0 = clock64();
#endif
    const int npair = KW == 1 ? (nkb & ~1) : nkb;
    for (int i = ist; i < npair; i += 2 * KW) {
      const Pos p1 = adv(p0), p2 = adv(p1);
      mma(i, p0, A0);
      ready(i + KW, p1);
      TQ0 wg_wait<1>(); TQ1(1)  // block i - KW is done: A1 is free
      if (i > ist) {
        keep_regs(A1);
        TQ0 release(i - KW, pm); TQ1(3)
      }
      TQ0 raw.decode(A1); keep_regs(A1); TQ1(4)
      mma(i + KW, p1, A1);
      const bool more = i + 2 * KW < nkb;
      if (more) ready(i + 2 * KW, p2);
      TQ0 wg_wait<1>(); TQ1(1)  // block i is done: A0 is free
      keep_regs(A0);
      TQ0 release(i, p0); TQ1(3)
      if (more) { TQ0 raw.decode(A0); keep_regs(A0); TQ1(4) }
      pm = p1;
      p0 = p2;
    }
    // the odd last stage (decoded into A0 above); it and the one before it are not reloaded: no releases
#endif
    if (KW == 1 && (nkb & 1)) mma(nkb - 1, p0, A0);
    wg_wait<0>();
    keep_regs(A0);
    keep_regs(A1);
#ifdef LM_TIMING
    if (a.prof && (ct & 127) == 0) {
      a.prof[blockIdx.x * 32 + 16 + c] = clock64() - tl0;
      a.prof[blockIdx.x * 32 + 18 + c] = tm[1];
      a.prof[blockIdx.x * 32 + 20 + c] = tm[0];
      a.prof[blockIdx.x * 32 + 22 + c] = tm[3];
      a.prof[blockIdx.x * 32 + 24 + c] = tm[4];
      a.prof[blockIdx.x * 32 + 26 + c] = tm[2];
    }
#endif
#pragma unroll
    for (int b = 0; b < NBW; ++b) fence_regs(acc[b]);
    if (ct == 0) { PROF(2) PROFC(14) }
    bar_sync(1, 256);  // every warp's last wgmma has read its slots: the rings become reduction slots
    float* slots = reinterpret_cast<float*>(smem);  // S slots x nu units x 128 floats; slot S - 1 is ours
    if constexpr (KW == 2) {  // warpgroup 1 hands its accumulators to warpgroup 0
      float4* x4 = reinterpret_cast<float4*>(smem + (S_ * nu + 1) * 512);
      if (c == 1) {
#pragma unroll
        for (int b = 0; b < NBW; ++b)
#pragma unroll
          for (int jj = 0; jj < NJ; ++jj)
            x4[((b * 4 + w) * NJ + jj) * 32 + lane] =
                make_float4(acc[b][4 * jj], acc[b][4 * jj + 1], acc[b][4 * jj + 2], acc[b][4 * jj + 3]);
      }
      bar_sync(1, 256);
      if (c == 0) {
#pragma unroll
        for (int b = 0; b < NBW; ++b)
#pragma unroll
          for (int jj = 0; jj < NJ; ++jj) {
            const float4 v = x4[((b * 4 + w) * NJ + jj) * 32 + lane];
            acc[b][4 * jj] += v.x;
            acc[b][4 * jj + 1] += v.y;
            acc[b][4 * jj + 2] += v.z;
            acc[b][4 * jj + 3] += v.w;
          }
      }
    }
    // Units this CTA reduces go to slot S - 1, the others to its FP32 partial; 12-bit format: plus the
    // exception corrections of their rows (the correction warps are done with the ring, too).
#ifdef LM_LAST
    if constexpr (SS > 1 && KW == 1 && FMT == 1) {
      bar_sync(2, 320);  // (the correction warps are done: corr_s, and s_ep set)
      if (ct == 0) {
        const unsigned old = atomicAdd(reinterpret_cast<unsigned*>(a.cnt + grp), 1u);
        s_last = old % (unsigned)SS == (unsigned)(SS - 1);
      }
      bar_sync(1, 256);
      const int ep = *reinterpret_cast<volatile int*>(&s_ep);
      float* tsum = a.ws + (size_t)((ep & 1) * 64 + grp) * NU * 128;
      constexpr float UP = 4294967296.f, DN = 1.f / 4294967296.f;
      if (!s_last) {
#pragma unroll
        for (int b = 0; b < NBW; ++b) {
          const int wt = c * NBW * 4 + b * 4 + w;
          const int sl0 = rslot_s[wt * 16 + (lane >> 2)], sl1 = rslot_s[wt * 16 + (lane >> 2) + 8];
#pragma unroll
          for (int jj = 0; jj < NJ; ++jj) {
            const int u = wt * NJ + jj, tok = jj * 8 + (lane & 3) * 2;
            float4 v = make_float4(acc[b][4 * jj], acc[b][4 * jj + 1], acc[b][4 * jj + 2], acc[b][4 * jj + 3]);
            if (sl0 >= 0) {
              const float2 cv = *reinterpret_cast<const float2*>(corr_s + sl0 * MT + tok);
              v.x += cv.x;
              v.y += cv.y;
            }
            if (sl1 >= 0) {
              const float2 cv = *reinterpret_cast<const float2*>(corr_s + sl1 * MT + tok);
              v.z += cv.x;
              v.w += cv.y;
            }
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(tsum + (size_t)u * 128 + lane * 4),
                         "f"(v.x * UP), "f"(v.y * UP), "f"(v.z * UP), "f"(v.w * UP) : "memory");
          }
        }
        bar_sync(1, 256);
        if (ct == 0) {
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
          atomicAdd(a.cnt + 128 + grp, 1);
        }
      } else {
        if (ct == 0) {
          const unsigned tgt = (unsigned)(ep + 1) * (unsigned)(SS - 1);
          while ((int)(ld_acquire(a.cnt + 128 + grp) - tgt) < 0) __nanosleep(20);
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
          const uint32_t rb = smem_u32(&redbar);
          mb_expect_tx(rb, NU * 512);
          for (int i = 0; i < NU * 512 / 8192; ++i) bulk_g2s(sbase + i * 8192, tsum + i * 2048, 8192, rb);
        }
        mb_wait(smem_u32(&redbar), 0);
        const float4* s4 = reinterpret_cast<const float4*>(smem);
        const uint32_t stw = sbase + NU * 512 + (ct >> 5) * 256;  // per-warp staging, 2048 B per unit step
#pragma unroll
        for (int b = 0; b < NBW; ++b) {
          const int wt = c * NBW * 4 + b * 4 + w, g = lane >> 2;
          const int sl0 = rslot_s[wt * 16 + g], sl1 = rslot_s[wt * 16 + g + 8];
          const float sa = rs_s[wt * 16 + g], sb = rs_s[wt * 16 + g + 8];
#pragma unroll
          for (int jj = 0; jj < NJ; ++jj) {
            const int u = wt * NJ + jj, tok = jj * 8 + (lane & 3) * 2;
            float4 v = make_float4(acc[b][4 * jj], acc[b][4 * jj + 1], acc[b][4 * jj + 2], acc[b][4 * jj + 3]);
            if (sl0 >= 0) {
              const float2 cv = *reinterpret_cast<const float2*>(corr_s + sl0 * MT + tok);
              v.x += cv.x;
              v.y += cv.y;
            }
            if (sl1 >= 0) {
              const float2 cv = *reinterpret_cast<const float2*>(corr_s + sl1 * MT + tok);
              v.z += cv.x;
              v.w += cv.y;
            }
            const float4 o = s4[u * 32 + lane];
            const uint32_t p0 = pack_bf16((v.x + o.x * DN) * sa, (v.y + o.y * DN) * sa);
            const uint32_t p1 = pack_bf16((v.z + o.z * DN) * sb, (v.w + o.w * DN) * sb);
            const uint32_t ad = stw + jj * 2048 + (lane & 7) * 32 + ((lane >> 3) & 1) * 16;
            asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" ::"r"(ad), "r"(p0),
                         "r"(p1) : "memory");
          }
          __syncwarp();
          if (lane < 16) {
#pragma unroll
            for (int jj = 0; jj < NJ; ++jj) {
              const int tok = jj * 8 + (lane >> 1);
              uint4 q;
              asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                           : "r"(stw + jj * 2048 + lane * 16));
              if (m0 + tok < a.m)
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)(m0 + tok) * a.N + n0 +
                                          wt * 16 + (lane & 1) * 8) = q;
            }
          }
          __syncwarp();
        }
      }
    } else {
#endif
    if constexpr (FMT == 1) bar_sync(2, 320);
    float* wsb = a.ws + (size_t)(grp * S_ + s) * NU * 128;
#ifndef LM_REDS
#define LM_REDS 0
#endif
#ifndef LM_REDS_MIN
#define LM_REDS_MIN 2
#endif
    // RDS: the slots are the read-back slice of the tile's sum, then our own units
    constexpr bool RDS = LM_REDS && SS >= LM_REDS_MIN;
    const int SR = RDS ? (S_ > 1 ? 2 : 1) : S_;
    float* wsum = a.ws + (size_t)grp * NU * 128;
    if (KW == 1 || c == 0) {
#pragma unroll
      for (int b = 0; b < NBW; ++b) {
        const int wt = (KW == 1 ? c * NBW * 4 : 0) + b * 4 + w;
        int sl0 = -1, sl1 = -1;
        if constexpr (FMT == 1) {
          sl0 = rslot_s[wt * 16 + (lane >> 2)];
          sl1 = rslot_s[wt * 16 + (lane >> 2) + 8];
        }
#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
          const int u = wt * NJ + jj;
          float4 v = make_float4(acc[b][4 * jj], acc[b][4 * jj + 1], acc[b][4 * jj + 2], acc[b][4 * jj + 3]);
          if constexpr (FMT == 1) {
            const int tok = jj * 8 + (lane & 3) * 2;
            if (sl0 >= 0) {
              const float2 cv = *reinterpret_cast<const float2*>(corr_s + sl0 * MT + tok);
              v.x += cv.x;
              v.y += cv.y;
            }
            if (sl1 >= 0) {
              const float2 cv = *reinterpret_cast<const float2*>(corr_s + sl1 * MT + tok);
              v.z += cv.x;
              v.w += cv.y;
            }
          }
          if (u >= u0 && u < u1)
            *reinterpret_cast<float4*>(slots + ((size_t)(SR - 1) * nu + (u - u0)) * 128 + lane * 4) = v;
          else if constexpr (RDS)
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(wsum + (size_t)u * 128 + lane * 4),
                         "f"(v.x * 4294967296.f), "f"(v.y * 4294967296.f), "f"(v.z * 4294967296.f), "f"(v.w * 4294967296.f) : "memory");  // (x 2^32: red.add.f32 flushes subnormals)
          else
            __stcg(reinterpret_cast<float4*>(wsb + (size_t)u * 128) + lane, v);
        }
      }
    }
    bar_sync(1, 256);
    if (ct == 0) {
      PROF(3) PROFC(19)
      if (S_ > 1) {  // release: the CTA barrier orders the other threads' partial stores before this fence
        int* cp = a.cnt + grp;
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#ifdef LM_EPOCH
        unsigned old;  // (acquire: the last arriver reads the others' partials without a poll)
        asm volatile("atom.acquire.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(cp) : "memory");
        const unsigned tgt = old - old % (unsigned)S_ + S_;
        if (old + 1 != tgt)
          while ((int)(ld_acquire(cp) - tgt) < 0) __nanosleep(20);
#else
        atomicAdd(cp, 1);
        while ((int)ld_acquire(cp) < S_) __nanosleep(20);
#endif
      }
      PROF(4) PROFC(20)
      if (nu * 512 >= 4096 && S_ > 1) {  // big slices by TMA
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        const uint32_t rb = smem_u32(&redbar);
        if constexpr (RDS) {
          mb_expect_tx(rb, nu * 512);
          bulk_g2s(sbase, wsum + (size_t)u0 * 128, nu * 512, rb);
        } else {
        mb_expect_tx(rb, (S_ - 1) * nu * 512);
        for (int sp = 0, k = 0; sp < S_; ++sp)
          if (sp != s) {
            bulk_g2s(sbase + k * nu * 512, a.ws + ((size_t)(grp * S_ + sp) * NU + u0) * 128, nu * 512, rb);
            ++k;
          }
        }
      }
    }
    if (nu > 0) {
      if (nu * 512 >= 4096) {
        if (S_ > 1) mb_wait(smem_u32(&redbar), 0);
      } else if (S_ > 1) {  // small slices by plain loads, all in flight
        bar_sync(1, 256);  // after the counter wait
        const int E = nu * 32, P = (SR - 1) * E;
        float4* sl4 = reinterpret_cast<float4*>(slots);
        const float4* ws4 = reinterpret_cast<const float4*>(a.ws);
#pragma unroll 1
        for (int p0 = ct; p0 < P; p0 += 256 * 8) {
          float4 v[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int p = p0 + j * 256;
            if (p < P) {
              const int k = p / E, i = p - k * E, sp = k < s ? k : k + 1;
              if constexpr (RDS)
                v[j] = __ldcg(reinterpret_cast<const float4*>(wsum) + (size_t)u0 * 32 + i);
              else
                v[j] = __ldcg(ws4 + ((size_t)(grp * S_ + sp) * NU + u0) * 32 + i);
            }
          }
#pragma unroll
          for (int j = 0; j < 8; ++j)
            if (p0 + j * 256 < P) sl4[p0 + j * 256] = v[j];
        }
        bar_sync(1, 256);
      }
      if (ct == 0) { PROF(5) PROFC(21) }
      if (RDS && S_ > 1)
        for (int i = ct; i < nu * 32; i += 256)
          __stcg(reinterpret_cast<float4*>(wsum) + (size_t)u0 * 32 + i, make_float4(0.f, 0.f, 0.f, 0.f));
      if constexpr (FMT != 2) {
        // output, UPW units per warp at a time (ul0 + 8 h): lane L sums its float4 (rows L / 4 (+ 8) x tokens
        // 2 (L & 3) (+ 1)) over the S slots and row-scales it; stmatrix.trans turns the two 8 x 8 BF16 halves
        // into [token][16 rows] in a 256-byte staging tile of the warp (one per unit); lanes 0-15 store a
        // token's 8 rows each
        constexpr int UPW = L::upw(SS);
        const int wi = ct >> 5;
        const uint32_t stw = sbase + (S_ * nu + 1) * 512 + wi * 256;
        const float4* s4 = reinterpret_cast<const float4*>(slots);
#pragma unroll 1
        for (int ul0 = wi; ul0 < nu; ul0 += 8 * UPW) {
#ifdef LM_OUTPROF
          if (ct == 0 && ul0 == wi) PROFC(24)
#endif
          float4 v[UPW];
          int uc[UPW];
#pragma unroll
          for (int h = 0; h < UPW; ++h) {
            const int ul = ul0 + 8 * h;
            uc[h] = ul < nu ? ul : ul0;
            v[h] = s4[uc[h] * 32 + lane];
            if (RDS && S_ > 1) {  // the read-back sum, 2^32-scaled
              v[h].x *= 1.f / 4294967296.f;
              v[h].y *= 1.f / 4294967296.f;
              v[h].z *= 1.f / 4294967296.f;
              v[h].w *= 1.f / 4294967296.f;
            }
          }
#pragma unroll 4
          for (int sp = 1; sp < SR; ++sp)
#pragma unroll
            for (int h = 0; h < UPW; ++h) {
              const float4 o = s4[(sp * nu + uc[h]) * 32 + lane];
              v[h].x += o.x;
              v[h].y += o.y;
              v[h].z += o.z;
              v[h].w += o.w;
            }
#ifdef LM_OUTPROF
          if (ct == 0 && ul0 == wi) PROFC(25)
#endif
#pragma unroll
          for (int h = 0; h < UPW; ++h) {
            if constexpr (FMT == 1) {
              const int g = lane >> 2, rr = ((u0 + uc[h]) / NJ) * 16;
              const float sa = rs_s[rr + g], sb = rs_s[rr + g + 8];
              v[h].x *= sa;
              v[h].y *= sa;
              v[h].z *= sb;
              v[h].w *= sb;
            }
            const uint32_t p0 = pack_bf16(v[h].x, v[h].y), p1 = pack_bf16(v[h].z, v[h].w);
            const uint32_t ad = stw + h * 2048 + (lane & 7) * 32 + ((lane >> 3) & 1) * 16;
            asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" ::"r"(ad), "r"(p0),
                         "r"(p1) : "memory");
          }
          __syncwarp();
#ifdef LM_OUTPROF
          if (ct == 0 && ul0 == wi) PROFC(26)
#endif
          if (lane < 16) {
#pragma unroll
            for (int h = 0; h < UPW; ++h) {
              const int u = u0 + uc[h], tok = (u % NJ) * 8 + (lane >> 1);
              uint4 q;
              asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                           : "r"(stw + h * 2048 + lane * 16));
              if (ul0 + 8 * h < nu && m0 + tok < a.m && !(FLAGS & 128))
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)(m0 + tok) * a.N + n0 +
                                          (u / NJ) * 16 + (lane & 1) * 8) = q;
            }
          }
          __syncwarp();
#ifdef LM_OUTPROF
          if (ct == 0 && ul0 == wi) PROFC(27)
#endif
        }
      } else {
      // output: the sum of the S slots for 8 consecutive rows of one token per thread (FP32)
      const float* sl = reinterpret_cast<const float*>(slots);
#pragma unroll 1
      for (int idx = ct; idx < nu * 16; idx += 256) {
        const int ul = idx >> 4, u = u0 + ul, rg = (idx >> 3) & 1, tt = idx & 7;
        const int tok = (u % NJ) * 8 + tt;
        const float* src = sl + ul * 128 + (tt >> 1) * 4 + rg * 2 + (tt & 1);
        float v[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) v[g] = src[g * 16];
#pragma unroll 4
        for (int sp = 1; sp < S_; ++sp)
#pragma unroll
          for (int g = 0; g < 8; ++g) v[g] += src[sp * nu * 128 + g * 16];
        const int r = (u / NJ) * 16 + rg * 8;
        if constexpr (FMT == 1) {
#pragma unroll
          for (int g = 0; g < 8; ++g) v[g] *= rs_s[r + g];
        }
        if (m0 + tok < a.m && !(FLAGS & 128)) {  // flags 128 (experiment): no output stores
          const size_t o = (size_t)(m0 + tok) * a.N + n0 + r;
          if constexpr (FMT == 2) {
            float4* d = reinterpret_cast<float4*>(reinterpret_cast<float*>(a.out) + o);
            d[0] = make_float4(v[0], v[1], v[2], v[3]);
            d[1] = make_float4(v[4], v[5], v[6], v[7]);
          } else {
            *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(a.out) + o) =
                make_uint4(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]), pack_bf16(v[4], v[5]), pack_bf16(v[6], v[7]));
          }
        }
      }
      }
      if (ct == 0) { PROF(6) PROFC(22) }
    }
    if (ct == 0) {
      PROF(7) PROFC(23)
#ifndef LM_EPOCH
      if (S_ > 1 && atomicAdd(a.cnt + 2048 + grp, 1) == S_ - 1) {
        a.cnt[grp] = 0;
        a.cnt[2048 + grp] = 0;
      }
#endif
    }
#ifdef LM_LAST
    }
#endif
  }
  if constexpr (CL > 1) cluster_sync();
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

template <int MT, int NBW, int FMT, int CL, int KW, int CM, int KS, int SS = 0, int KBS = 0>
static int launch_t(const Args& a, const void* x, cudaStream_t stream) {
  using L = Lay<MT, NBW, FMT, KW, KS>;
  const int numax = (L::NU + a.S - 1) / a.S;
  const int smem = L::total(a.nst, a.KB, a.emax, a.nslot);
  // reduction slots, then the KW = 2 handoff or the output staging (upw x 256 bytes per consumer warp)
  const int need = (a.S * numax + 1) * 512 + (KW == 2 ? L::NU * 512 : 2048 * L::upw(SS));
  // nst > 2 KW: a warpgroup awaits stage i + 2 KW before releasing block i
  if ((SS && SS != a.S) || (KBS && KBS != a.KB) || (SS && KBS && !CM && KS == 1 && a.nst < LM_NE)) return 2;
  if (smem > SMEM_MAX - 2048 || need > L::ring(a.nst) || a.nst > MAXST || a.nst <= 2 * KW || (!CM && a.NT % CL) ||
      a.KB % (KW == 1 ? KS : 2 * KW * KS) || a.KB / (KW == 1 ? KS : 2 * KW * KS) < a.S || a.NT * (CM ? CL : 1) > 2048)
    return 2;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(lm_kernel<MT, NBW, FMT, CL, KW, CM, KS, SS, KBS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             SMEM_MAX - 2048) != cudaSuccess)
      return 3;
    attr = true;
  }
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&g_encode), 12000,
                                         cudaEnableDefault, &q) != cudaSuccess || !g_encode)
      return 4;
  }
  CUtensorMap map;
  const cuuint64_t dims[2] = {(cuuint64_t)a.K, (cuuint64_t)a.m};
  const cuuint64_t strides[1] = {(cuuint64_t)a.K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)(CM ? MT : MT / CL)};
  const cuuint32_t es[2] = {1, 1};
  if (g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 5;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(a.NT * a.S * (CM == 1 ? CL : 1));
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = CL > 1 ? 1 : 0;
  if (cudaLaunchKernelEx(&cfg, lm_kernel<MT, NBW, FMT, CL, KW, CM, KS, SS, KBS>, map, a) != cudaSuccess) return 6;
  return 0;
}

}  // namespace lm

int lm_launch(int64_t w, int64_t x, int64_t out, int64_t ws, int64_t cnt, int64_t rowscale, int64_t eoff,
              int64_t ent, int64_t m, int64_t N, int64_t K, int64_t fmt, int64_t nbw, int64_t cl, int64_t kw,
              int64_t cm, int64_t ks, int64_t S, int64_t nst, int64_t emax, int64_t nslot, int64_t prof,
              int64_t stream) {
  lm::Args a;
  a.w = reinterpret_cast<const uint8_t*>(w);
  a.out = reinterpret_cast<void*>(out);
  a.ws = reinterpret_cast<float*>(ws);
  a.cnt = reinterpret_cast<int*>(cnt);
  a.rowscale = reinterpret_cast<const float*>(rowscale);
  a.eoff = reinterpret_cast<const int*>(eoff);
  a.ent = reinterpret_cast<const int2*>(ent);
  a.x = reinterpret_cast<const uint8_t*>(x);
  a.m = (int)m;
  a.N = (int)N;
  a.K = (int)K;
  a.S = (int)S;
  a.KB = (int)(K / 64);
  a.nst = (int)nst;
  a.NT = (int)(N / (64 * nbw * (kw == 1 ? 2 : 1)));
  a.prof = reinterpret_cast<unsigned long long*>(prof);
  a.emax = (int)emax;
  a.nslot = (int)nslot;
  a.flags = (int)(prof & 255);
  a.prof = reinterpret_cast<unsigned long long*>(prof & ~255ll);
  const void* xp = reinterpret_cast<const void*>(x);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  // tokens per CTA: CM = 1 splits m between the cluster CTAs
  const int mc = cm == 1 ? (int)((m + cl - 1) / cl) : (int)m;
  const int mt = mc <= 64 ? 64 : mc <= 128 ? 128 : 256;
  const int key = (mt << 10) | ((ks == 2) << 9) | ((int)cm << 7) | (((int)kw - 1) << 6) | ((int)nbw << 4) |
                  ((int)fmt << 2) | (cl == 2 ? 1 : 0);
  switch (key | ((int)S << 20) | ((int)(K / 1024) << 26)) {  // S and KB at compile time
#define LM_CASEK(MT, NBW, FMT, CL, KW, CM, KS, SS, KBS)                                                         \
  case ((MT << 10) | ((KS == 2) << 9) | (CM << 7) | ((KW - 1) << 6) | (NBW << 4) | (FMT << 2) | (CL == 2 ? 1 : 0) | \
        (SS << 20) | ((KBS / 16) << 26)):                                                                        \
    return lm::launch_t<MT, NBW, FMT, CL, KW, CM, KS, SS, KBS>(a, xp, st);
    LM_CASEK(128, 1, 1, 1, 1, 0, 1, 2, 64)
    LM_CASEK(128, 1, 1, 1, 1, 0, 1, 4, 128)
    LM_CASEK(128, 1, 1, 1, 1, 0, 1, 7, 128)
#undef LM_CASEK
    default:
      break;
  }
  switch (key) {
#define LM_CASE(MT, NBW, FMT, CL, KW, CM, KS)                                                                    \
  case ((MT << 10) | ((KS == 2) << 9) | (CM << 7) | ((KW - 1) << 6) | (NBW << 4) | (FMT << 2) | (CL == 2 ? 1 : 0)): \
    return lm::launch_t<MT, NBW, FMT, CL, KW, CM, KS>(a, xp, st);
    LM_CASE(128, 1, 1, 1, 1, 0, 1)
#undef LM_CASE
    default:
      return 1;
  }
}

// Router at 64 < m <= 256: out [m, 256] FP32 = x [m, K] (hi + lo)^T, the FP32 weights as a BF16 hi + lo
// pair with FP32 accumulation. Appended to lm_kernel.cu (uses its helpers). x is the wgmma A operand
// (64 tokens per m64 block), the hi and lo tiles of 64 weight rows the B operand, all TMA-loaded with
// 128B swizzle (SS mode). K is split S ways; each CTA adds its FP32 tile into out with vector reds.
// out is zeroed in the kernel: the S CTAs of a tile each zero a token slice of it before the K loop
// and count themselves in; a CTA adds its tile once all S have (long done by then).
namespace lm {

// D[64 x 64] += A[64 x 16] B[16 x 64], both from shared memory (K-major, 128B swizzle); BF16, FP32 acc.
__device__ __forceinline__ void wgmma_ss_n64(float (&d)[32], uint64_t adesc, uint64_t bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(adesc), "l"(bdesc));
}

constexpr int RT_N = 256, RT_R = 64, RT_NRT = RT_N / RT_R;

struct RtArgs {
  float* out;
  int* cnt;  // [0, 16): tiles zeroed; [16, 32): tiles added (the last one resets both)
  int m, S, kbc, nst, flags;  // flags (experiments): 1 no reds, 2 no zero wait
  unsigned long long* prof;  // (timing) 8 globaltimer stamps per CTA
};
#ifdef LM_LEAN
#define RT_PROF(i)
#define RT_FL 0
#else
#define RT_PROF(i) if (a.prof) a.prof[blockIdx.x * 8 + (i)] = gtimer();
#define RT_FL a.flags
#endif
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// MB m64 token blocks per consumer warpgroup (a CTA tile: 128 MB tokens x 64 rows). Clusters of CX x CT
// CTAs: the CX row tiles of a token tile and K range share its x tile (each loads T / CX of its rows and
// multicasts them), the CT token tiles of a row tile share its W tiles (CT 2: one loads hi, one lo).
// SS > 0: S = SS and K = 8192 at compile time, so the first loads need no kernel parameter (a cold
// constant-bank fetch) before they issue.
template <int MB, int CX, int CT, int SS>
__global__ void __launch_bounds__(384, 1)
    rt_kernel(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mw, const RtArgs a) {
  constexpr int T = 128 * MB, XB = T * 128, WB = RT_R * 128, SB = XB + 2 * WB, CL = CX * CT;
  constexpr int NSTX = (SMEM_MAX - 4096) / SB < MAXST ? (SMEM_MAX - 4096) / SB : MAXST;
  const int S = SS ? SS : a.S, kbc = SS ? 128 / SS : a.kbc;
  const int nst = SS ? (128 / SS < NSTX ? 128 / SS : NSTX) : a.nst;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ __align__(8) uint64_t full[MAXST], empty[MAXST];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r = CL > 1 ? cluster_rank() : 0, cx = r % CX, cy = r / CX;
  const int b0 = blockIdx.x / CL, s = b0 % S, rt = (b0 / S) % (RT_NRT / CX) * CX + cx,
            tt = b0 / S / (RT_NRT / CX) * CT + cy, tile = tt * RT_NRT + rt;
  const int tok0 = tt * T, kb0 = s * kbc;
  const uint32_t sbase = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint16_t mask_x = (uint16_t)(((1 << CX) - 1) << (cy * CX)), mask_w = (uint16_t)((1 << cx) | (1 << (CX + cx)));
  // stage i's loads of this CTA: its x rows (multicast to the row tiles) and its W tiles
  auto load_x = [&](int st, int i) {
    const uint32_t fb = smem_u32(&full[st]), d = sbase + st * SB;
    if constexpr (CX == 1) tma_2d(d, &mx, (kb0 + i) * 64, tok0, fb);
    else tma_2d_mc(d + cx * (XB / CX), &mx, (kb0 + i) * 64, tok0 + cx * (T / CX), fb, mask_x);
  };
  auto load_w = [&](int st, int i) {
    const uint32_t fb = smem_u32(&full[st]), d = sbase + st * SB;
    if constexpr (CT == 1) {
      tma_2d(d + XB, &mw, (kb0 + i) * 64, rt * RT_R, fb);
      tma_2d(d + XB + WB, &mw, (kb0 + i) * 64, RT_N + rt * RT_R, fb);
    } else {
      tma_2d_mc(d + XB + cy * WB, &mw, (kb0 + i) * 64, cy * RT_N + rt * RT_R, fb, mask_w);
    }
  };
  const int n0 = kbc < nst ? kbc : nst;
  if (tid == 0) {
    RT_PROF(0)
    for (int i = 0; i < nst; ++i) {
      mb_init(smem_u32(&full[i]), 1);
      mb_init(smem_u32(&empty[i]), 2 * CL);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll 1
    for (int i = 0; i < n0; ++i) {  // the first stages before anything else (multicasts: once the cluster is up)
      mb_expect_tx(smem_u32(&full[i]), SB);
      if constexpr (CL == 1) {
        load_x(i, i);
        load_w(i, i);
      }
    }
  }
  if (tid == 0) { RT_PROF(6) }
  if constexpr (CL > 1)  // relaxed: a release would wait for thread 0's loads (the barrier inits are fenced)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
  else __syncthreads();
  if (tid == 0) { RT_PROF(7) }
  if (warp < 4) {
    if (warp == 0) {
      if (lane == 0) {
#pragma unroll 1
        for (int i = 0; i < n0 && CL > 1; ++i) {  // (in stage order: the copy engine works in issue order)
          load_x(i, i);
          load_w(i, i);
        }
        RT_PROF(5)
#pragma unroll 1
        for (int i = nst, st = 0, ph = 0; i < kbc; ++i) {
          mb_wait(smem_u32(&empty[st]), ph);
          mb_expect_tx(smem_u32(&full[st]), SB);
          load_x(st, i);
          load_w(st, i);
          if (++st == nst) { st = 0; ph ^= 1; }
        }
      }
    } else {  // warps 1-3 zero this CTA's token slice of the tile, then count it in
      const int zt = (T + S - 1) / S, z0 = tok0 + s * zt;
      int z1 = z0 + zt;
      z1 = z1 < tok0 + T ? z1 : tok0 + T;
      z1 = z1 < a.m ? z1 : a.m;
      const int nz = z1 > z0 ? (z1 - z0) * (RT_R / 4) : 0;
#pragma unroll 1
      for (int e = tid - 32; e < nz; e += 96) {
        const int t = z0 + e / (RT_R / 4), c4 = e % (RT_R / 4);
        __stcg(reinterpret_cast<float4*>(a.out + (size_t)t * RT_N + rt * RT_R) + c4, make_float4(0.f, 0.f, 0.f, 0.f));
      }
      bar_sync(3, 96);
      if (tid == 32) {
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        atomicAdd(a.cnt + tile, 1);
      }
    }
  } else {
    const int c = (warp >> 2) - 1, w = warp & 3, ct = tid - 128, g = lane >> 2, t4 = lane & 3;
    float acc[MB][32];
#pragma unroll
    for (int b = 0; b < MB; ++b)
#pragma unroll
      for (int i = 0; i < 32; ++i) acc[b][i] = 0.f;
    // (opaque zeros: no zeroing moves inside a wgmma stage, which would serialize the wgmma - C7515)
#pragma unroll
    for (int b = 0; b < MB; ++b) fence_regs(acc[b]);
#pragma unroll 1
    for (int i = 0, st = 0, ph = 0, pst = 0; i < kbc; ++i) {
      mb_wait(smem_u32(&full[st]), ph);
      if (i == 0 && ct == 0) { RT_PROF(1) }
      const uint32_t d = sbase + st * SB;
      const uint64_t dh = desc_sw128(d + XB), dl = desc_sw128(d + XB + WB);
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int b = 0; b < MB; ++b) {
          const uint64_t dx = desc_sw128(d + (c * MB + b) * 64 * 128) + (uint64_t)(j * 2);
          wgmma_ss_n64(acc[b], dx, dh + (uint64_t)(j * 2));
          wgmma_ss_n64(acc[b], dx, dl + (uint64_t)(j * 2));
        }
      }
      wg_commit();
      wg_wait<1>();  // block i - 1 is done: its stage is free (in every CTA it was multicast to)
      if (i > 0 && (ct & 127) == 0 && i - 1 + nst < kbc) {
        if constexpr (CL == 1) mb_arrive(smem_u32(&empty[pst]));
        else
#pragma unroll
          for (int q = 0; q < CL; ++q) mb_arrive_cluster(mapa(smem_u32(&empty[pst]), q));
      }
      pst = st;
      if (++st == nst) { st = 0; ph ^= 1; }
    }
    wg_wait<0>();
#pragma unroll
    for (int b = 0; b < MB; ++b) fence_regs(acc[b]);
    if (ct == 0) { RT_PROF(2) }
    if ((ct & 127) == 0 && !(RT_FL & 2)) {
      while ((int)ld_acquire(a.cnt + tile) < S) __nanosleep(32);
    }
    if (ct == 0) { RT_PROF(3) }
    bar_sync(1 + c, 128);
    if (!(RT_FL & 1)) {
#pragma unroll
      for (int b = 0; b < MB; ++b) {
        const int tk = tok0 + (c * MB + b) * 64 + w * 16 + g;
        float* o0 = a.out + (size_t)tk * RT_N + rt * RT_R + 2 * t4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (tk < a.m)
            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" ::"l"(o0 + 8 * i), "f"(acc[b][4 * i]),
                         "f"(acc[b][4 * i + 1]) : "memory");
          if (tk + 8 < a.m)
            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" ::"l"(o0 + 8 * RT_N + 8 * i),
                         "f"(acc[b][4 * i + 2]), "f"(acc[b][4 * i + 3]) : "memory");
        }
      }
    }
    bar_sync(4, 256);
    if (ct == 0) { RT_PROF(4) }
    if (ct == 0 && atomicAdd(a.cnt + 16 + tile, 1) == S - 1) {
      a.cnt[tile] = 0;
      a.cnt[16 + tile] = 0;
    }
  }
  if constexpr (CL > 1) cluster_sync();  // peers may still arrive on this CTA's barriers
}

template <int MB, int CX, int CT, int SS>
static int rt_launch_t(const void* w, const void* x, float* out, int* cnt, int m, int K, int S,
                       unsigned long long* prof, int flags, cudaStream_t stream) {
  constexpr int T = 128 * MB, SB = T * 128 + 2 * RT_R * 128, CL = CX * CT;
  const int ntt = (m + T - 1) / T, kb = K / 64, grid = ntt * RT_NRT * S;
  if (K % 64 || kb % S || ntt * RT_NRT > 16 || ntt % CT || (SS && (S != SS || K != 8192))) return 2;
  RtArgs a;
  a.out = out;
  a.cnt = cnt;
  a.m = m;
  a.S = S;
  a.kbc = kb / S;
  a.nst = (SMEM_MAX - 4096) / SB;
  a.nst = a.nst < MAXST ? a.nst : MAXST;
  a.nst = a.nst < a.kbc ? a.nst : a.kbc;
  a.prof = prof;
  a.flags = flags;
  const int smem = a.nst * SB + 1024;
  static int resident = -1;  // CTAs (in clusters of CL) that fit at once, one per SM
  if (resident < 0) {
    if (cudaFuncSetAttribute(rt_kernel<MB, CX, CT, SS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX - 2048) !=
        cudaSuccess)
      return 3;
    if (CL > 1 && cudaFuncSetAttribute(rt_kernel<MB, CX, CT, SS>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) !=
                      cudaSuccess)
      return 3;
    cudaLaunchConfig_t oc = {};
    cudaLaunchAttribute oa[1];
    oa[0].id = cudaLaunchAttributeClusterDimension;
    oa[0].val.clusterDim.x = CL;
    oa[0].val.clusterDim.y = 1;
    oa[0].val.clusterDim.z = 1;
    oc.gridDim = dim3(grid);
    oc.blockDim = dim3(384);
    oc.dynamicSmemBytes = SMEM_MAX - 2048;
    oc.attrs = oa;
    oc.numAttrs = 1;
    int nc = 0;
    if (cudaOccupancyMaxActiveClusters(&nc, rt_kernel<MB, CX, CT, SS>, &oc) != cudaSuccess) return 3;
    resident = nc * CL;
  }
  // every CTA waits for the others' zeroing: all must be resident at once
  if (grid > resident) return 7;
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&g_encode), 12000,
                                         cudaEnableDefault, &q) != cudaSuccess || !g_encode)
      return 4;
  }
  CUtensorMap mx, mw;
  const cuuint32_t es[2] = {1, 1};
  const cuuint64_t xd[2] = {(cuuint64_t)K, (cuuint64_t)m}, xs[1] = {(cuuint64_t)K * 2};
  const cuuint32_t xb[2] = {64, (cuuint32_t)(T / CX)};
  const cuuint64_t wd[2] = {(cuuint64_t)K, (cuuint64_t)(2 * RT_N)}, ws[1] = {(cuuint64_t)K * 2};
  const cuuint32_t wb[2] = {64, (cuuint32_t)RT_R};
  if (g_encode(&mx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), xd, xs, xb, es,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS ||
      g_encode(&mw, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(w), wd, ws, wb, es,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 5;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = CL > 1 ? 1 : 0;
  if (cudaLaunchKernelEx(&cfg, rt_kernel<MB, CX, CT, SS>, mx, mw, a) != cudaSuccess) return 6;
  return 0;
}

}  // namespace lm

// w: [hi; lo] BF16 [512, K]; x BF16 [m, K]; out FP32 [m, 256]; cnt: 32 zeroed ints. cl: x multicast
// cluster (row tiles) | W multicast (token tiles) << 4
int rt_launch(int64_t w, int64_t x, int64_t out, int64_t cnt, int64_t m, int64_t K, int64_t S, int64_t mb,
              int64_t cl, int64_t prof, int64_t stream) {
  const void* wp = reinterpret_cast<const void*>(w);
  const void* xp = reinterpret_cast<const void*>(x);
  float* op = reinterpret_cast<float*>(out);
  int* cp = reinterpret_cast<int*>(cnt);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  unsigned long long* pp = reinterpret_cast<unsigned long long*>(prof & ~255ll);
  const int fl = (int)(prof & 255);
  // (S << 12: S at compile time, K = 8192)
  switch ((int)(mb * 256 + cl)) {
#define RT_CASE(MB, CX, CT) \
  case MB * 256 + CT * 16 + CX: return lm::rt_launch_t<MB, CX, CT, 0>(wp, xp, op, cp, (int)m, (int)K, (int)S, pp, fl, st);
#define RT_CASES(MB, CX, CT, SS) \
  case (SS << 12) + MB * 256 + CT * 16 + CX:                                                                   \
    return lm::rt_launch_t<MB, CX, CT, SS>(wp, xp, op, cp, (int)m, (int)K, (int)S, pp, fl, st);
    RT_CASES(1, 1, 1, 16)
    RT_CASES(1, 1, 1, 8)
    RT_CASE(1, 1, 1)
#undef RT_CASE
#undef RT_CASES
    default:
      return 1;
  }
}
"""

LM_CPP_SRC = r"""
#include <torch/extension.h>
int lm_launch(int64_t w, int64_t x, int64_t out, int64_t ws, int64_t cnt, int64_t rowscale, int64_t eoff,
              int64_t ent, int64_t m, int64_t N, int64_t K, int64_t fmt, int64_t nbw, int64_t cl, int64_t kw,
              int64_t cm, int64_t ks, int64_t S, int64_t nst, int64_t emax, int64_t nslot, int64_t prof,
              int64_t stream);
int64_t lm(int64_t w, int64_t x, int64_t out, int64_t ws, int64_t cnt, int64_t rowscale, int64_t eoff, int64_t ent,
        int64_t m, int64_t N, int64_t K, int64_t fmt, int64_t nbw, int64_t cl, int64_t kw, int64_t cm, int64_t ks,
        int64_t S, int64_t nst, int64_t emax, int64_t nslot, int64_t prof, int64_t stream) {
  return lm_launch(w, x, out, ws, cnt, rowscale, eoff, ent, m, N, K, fmt, nbw, cl, kw, cm, ks, S, nst, emax,
                            nslot, prof, stream);
}
int rt_launch(int64_t w, int64_t x, int64_t out, int64_t cnt, int64_t m, int64_t K, int64_t S, int64_t mb,
              int64_t cl, int64_t prof, int64_t stream);
int64_t rt(int64_t w, int64_t x, int64_t out, int64_t cnt, int64_t m, int64_t K, int64_t S, int64_t mb, int64_t cl,
           int64_t prof, int64_t stream) {
  return rt_launch(w, x, out, cnt, m, K, S, mb, cl, prof, stream);
}
"""

_LM_EXT = None
_LM_PROF = None  # (profiling) a CUDA int64 tensor of 32 per CTA


def _lm_ext():
    global _LM_EXT
    if _LM_EXT is None:
        from torch.utils.cpp_extension import load_inline

        _LM_EXT = load_inline(name="muse_lm_v16h_e7s", cpp_sources=LM_CPP_SRC, cuda_sources=LM_CUDA_SRC,
                              functions=["lm", "rt"], verbose=False,
                              extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"])
    return _LM_EXT


# (layer, 128 or 256: m up to it) -> (format 1 = 12-bit, NBW 1, cluster size (2: neighbouring row tiles
# share x by multicast), KW 1, CM 0, K splits S, k blocks per stage 1)
LM_CFG = {('pooler', 128): (1, 1, 1, 1, 0, 4, 1), ('qkv_gate', 128): (1, 1, 1, 1, 0, 7, 1), ('unpooler', 128): (1, 1, 1, 1, 0, 2, 1)}  # (unpooler128: cuBLAS/lt, bf16-bigm)
# router (FP32 weights as BF16 hi + lo) at 64 < m <= 256 by the rt kernel: m bucket (128, 256) -> K splits
LM_RT = {128: 16, 256: 8}
_LM_B0 = 112  # decoded exponent field = B0 + offset (0..15); each row is rescaled by 2^(base - B0)
_LM_PLACEHOLDER = 0x3800  # what an exception decodes to (2^-15, before the row scale)
_LM_SMEM_STAGES = 232448 - 2048


def _lm_hiword(hv):
    """[..., 8] high-byte variable bits (sign << 7 | exponent bits 3..1) -> [..., 4] bytes of their word:
    values 0..3 at bits 8j + {0,1,2,7}, values 4..7 at bits 8j + {4,5,6} with their sign at 8(j+1) + 3
    (mod 32), so that the word rotated right by 4 has them where values 0..3 were."""
    hv = hv.long()
    j = torch.arange(4, device=hv.device)
    w = ((hv[..., :4] << (8 * j)).sum(-1) + ((hv[..., 4:] & 7) << (8 * j + 4)).sum(-1)
         + ((hv[..., 4:] >> 7) << (8 * ((j + 1) % 4) + 3)).sum(-1))
    return torch.stack([(w >> (8 * b)) & 0xFF for b in range(4)], -1).to(torch.uint8)


def _lm_unhiword(wb):
    """The kernel's decode of _lm_hiword: [..., 4] bytes -> [..., 8] high bytes, (bits & 0x87) | 0x38."""
    j = torch.arange(4, device=wb.device)
    w = (wb.long() << (8 * j)).sum(-1)
    rot = ((w >> 4) | (w << 28)) & 0xFFFFFFFF
    return torch.cat([((w[..., None] >> (8 * j)) & 0x87) | 0x38, ((rot[..., None] >> (8 * j)) & 0x87) | 0x38], -1)


# Layout [row tile][64-k block][16-row tile][1536 bytes]: a CTA's k range of its row tile is
# contiguous. In a 16-row tile, value (row h*8 + g, k j*16 + q*8 + t*2 + e) is the wgmma A fragment
# element (lane g*4 + t, register q*2 + h, half e) of k16 step j; the low bytes of a block come first
# (1024), then the high-byte words (512).
_LM_SH12 = lambda n, k, nt: (n // nt, nt // 16, 2, 8, k // 64, 2, 2, 2, 4, 2)  # NT T16 h g KB hh jj q t e
_LM_PERM12 = (0, 4, 1, 5, 3, 8, 6, 7, 2, 9)  # NT KB T16 hh g t jj q h e


def _lm_pack12(w, nt):
    """Lossless 12-bit planes of BF16 w [N, K] and the side tables, or None if the round trip isn't
    bit-exact. Per row: base (0..127) = the 16-binade exponent window holding most values; a value in it is
    stored as the BF16 bits with exponent B0 + (e - base), the row scaled back by 2^(base - B0) in FP32
    after the MMA; others (zeros, tiny or huge values) decode to the placeholder and are corrected
    before the scaling: acc[:, n] += x[:, k] * (w / scale - placeholder)."""
    n, k = w.shape
    dev = w.device
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    s, e, man = bits >> 15, (bits >> 7) & 0xFF, bits & 0x7F
    ok = (e > 0) & (e < 255)
    hist = torch.zeros(n, 256, dtype=torch.int32, device=dev).scatter_add_(1, e.long(), ok.int())
    cs = torch.cat([torch.zeros(n, 1, dtype=torch.int64, device=dev), hist.cumsum(1)], 1)
    # base <= 127: the kernel's products x * w / scale are then at most 2^15 below the true ones (an FP32
    # underflow only for tiny x); rows whose values sit higher mostly become exceptions (-> cuBLAS)
    base = (cs[:, 16:144] - cs[:, 0:128]).argmax(1).int()
    off = e - base[:, None]
    valid = ok & (off >= 0) & (off <= 15)
    sb = torch.where(valid, (s << 15) | ((_LM_B0 + off) << 7) | man, _LM_PLACEHOLDER)
    rowscale = torch.pow(2.0, (base - _LM_B0).double()).float()
    if not bool(torch.isfinite(rowscale).all()) or bool((rowscale == 0).any()):
        return None
    lo = (sb & 0xFF).to(torch.uint8)
    hv = ((sb >> 8) & 0x87).to(torch.uint8)
    del sb, bits, s, e, man, off
    NT, KB, T16 = n // nt, k // 64, nt // 16
    lop = lo.reshape(_LM_SH12(n, k, nt)).permute(_LM_PERM12).reshape(NT, KB, T16, 1024)
    hvp = hv.reshape(_LM_SH12(n, k, nt)).permute(_LM_PERM12).reshape(NT, KB, T16, 2, 32, 2, 8)
    hw = _lm_hiword(hvp).reshape(NT, KB, T16, 512)
    pk = torch.cat([lop, hw], 3).contiguous().view(-1)
    del lop, hvp, hw, lo, hv
    rows_, cols = (~valid).nonzero(as_tuple=True)
    if len(rows_) > n * k // 100:  # more than 1% exceptions: plain BF16 (cuBLAS) instead
        return None
    # round trip: decode the packed planes as the kernel does, then rescale and patch exceptions
    blk = pk.view(NT, KB, T16, 1536)
    lo_d = blk[..., :1024].reshape(NT, KB, T16, 2, 32, 2, 8).long()
    hi_d = _lm_unhiword(blk[..., 1024:].reshape(NT, KB, T16, 2, 32, 2, 4))
    half = (hi_d << 8) | lo_d  # NT KB T16 hh lane(g t) jj (q h e)
    half = half.view(NT, KB, T16, 2, 8, 4, 2, 2, 2, 2)  # NT KB T16 hh g t jj q h e
    inv = [0] * 10
    for i, p in enumerate(_LM_PERM12):
        inv[p] = i
    half = half.permute(inv).reshape(n, k)
    dec = (half - ((half & 0x8000) << 1)).to(torch.int16).view(torch.bfloat16).float() * rowscale[:, None]
    del half, lo_d, hi_d
    true = w[rows_, cols].float()
    dec[rows_, cols] = true
    if not bool((dec.to(torch.bfloat16).view(torch.int16) == w.view(torch.int16)).all()):
        return None
    del dec
    exc_dn = (true / rowscale[rows_] - 2.0 ** -15).contiguous()  # the row scale is a power of 2
    if not bool(torch.isfinite(exc_dn).all()):
        return None
    # placeholder + correction must round (FP32) to the value, so probe rows stay bit-exact: not so for a
    # value ~24 binades below its row's window (e.g. a subnormal), whose correction rounds to -placeholder
    if not bool((exc_dn + 2.0 ** -15 == true / rowscale[rows_]).all()):
        return None
    return dict(w=pk, rowscale=rowscale.contiguous(), exc_r=rows_, exc_c=cols, exc_dn=exc_dn, tab={})


def _lm_exc_tables(pk, n, k, nt, kw, s, ks):
    """The kernel's exception tables for row tiles of nt rows split s ways in k (in blocks of ks, or 2 kw ks for kw = 2): a CSR
    over (row tile, k block) of {k & 63 | row in tile << 6 | slot << 16, d / scale}, where slot numbers
    the distinct exception rows of the entry's CTA, and the most entries and slots of any CTA."""
    key = (n, nt, kw, s, ks)
    if key not in pk["tab"]:
        dev = pk["w"].device
        r, c, d = pk["exc_r"].long(), pk["exc_c"].long(), pk["exc_dn"]
        sel = r < n
        r, c, d = r[sel], c[sel], d[sel]
        NT, KB, R = n // nt, k // 64, (ks if kw == 1 else 2 * kw * ks)
        t, rl, kb, kl = r // nt, r % nt, c // 64, c % 64
        bounds = torch.tensor([(sp * (KB // R) // s) * R for sp in range(s + 1)], device=dev)
        cta = t * s + torch.searchsorted(bounds, kb, right=True) - 1
        order = torch.argsort((t * KB + kb) * nt + rl)
        rl, kb, kl, t, cta, d = rl[order], kb[order], kl[order], t[order], cta[order], d[order]
        eoff = torch.zeros(NT * KB + 1, dtype=torch.int64, device=dev)
        eoff[1:] = torch.bincount(t * KB + kb, minlength=NT * KB).cumsum(0)
        uniq, inv = torch.unique(cta * nt + rl, return_inverse=True)
        cu = uniq // nt
        slot = (torch.arange(len(uniq), device=dev) - torch.searchsorted(cu, cu))[inv]
        ent = torch.stack([(kl | (rl << 6) | (slot << 16)).int(), d.float().view(torch.int32)], 1).contiguous()
        emax = int(torch.bincount(cta, minlength=NT * s).max()) if len(cta) else 0
        nslot = int(slot.max()) + 1 if len(cta) else 0
        if len(cta) == 0:
            ent = torch.zeros(1, 2, dtype=torch.int32, device=dev)
            ent2 = ent
        else:  # the same entries padded to emax per CTA (t, split): the kernel loads them without eoff
            cnt = torch.bincount(cta, minlength=NT * s)
            pos = torch.arange(len(cta), device=dev) - (cnt.cumsum(0) - cnt)[cta]
            ent2 = torch.zeros(NT * s * emax, 2, dtype=torch.int32, device=dev)
            ent2[cta * emax + pos] = ent
        pk["tab"][key] = dict(eoff=eoff.int().contiguous(), ent=ent2.contiguous(), emax=emax, nslot=nslot)
    return pk["tab"][key]


def _lm_nst(nt, mt, kb, emax, nslot):
    sb = nt // 16 * 1536 + mt * 128  # a stage: a k block's W chunk and x tile
    side = nt * 6 + (kb + 4) // 4 * 16 + emax * 8 + nslot * mt * 4  # see the kernel's Lay
    return min(16, (_LM_SMEM_STAGES - side) // sb)


def _lm_prepare(st):
    """Packs LM_CFG's layers (12-bit) and builds their exception tables into st["lm"]."""
    lm = st["lm"] = {"pk": {}}
    dev = st["w"]["router"].device
    for (layer, _), (fmt, nbw, cl, kw, cm, s, ks) in LM_CFG.items():
        w = st["w"][layer]
        nt = 64 * nbw * (2 if kw == 1 else 1)
        if layer not in lm["pk"]:
            lm["pk"][layer] = _lm_pack12(w, nt)
        if lm["pk"][layer] is not None:
            _lm_exc_tables(lm["pk"][layer], w.shape[0], w.shape[1], nt, kw, s, ks)
    # FP32 partials: [row tile][split][128 units][128 floats] per launch
    ws = max((st["w"][layer].shape[0] // 128 * c[5] * mb * 4 * 512 for (layer, mb), c in LM_CFG.items()), default=16)
    # (REDS: every (layer, m bucket) its own region, so a red.add tile sum is only ever touched by its own
    # shape, which leaves it zeroed; the sums start at zero)
    lm["wsoff"], tot = {}, 0
    for (layer, mb), c in LM_CFG.items():
        lm["wsoff"][(layer, mb)] = tot
        tot += st["w"][layer].shape[0] // 128 * c[5] * mb * 4 * 512 // 4
    lm["ws"] = torch.zeros(max(tot, 4), dtype=torch.float32, device=dev)
    lm["cnt"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    if LM_RT:
        w = st["w"]["router"]
        hi = w.to(torch.bfloat16)
        lm["rt_w"] = torch.cat([hi, (w - hi.float()).to(torch.bfloat16)], 0).contiguous()  # [hi; lo] [512, K]
        lm["rt_cnt"] = torch.zeros(32, dtype=torch.int32, device=dev)
    _lm_ext()


def _lm_try(x, layer, n, st):
    """x @ W[:n]^T by the lm kernel when LM_CFG covers (layer, m); None otherwise."""
    m, k = x.shape
    mt = 128 if m <= 128 else 256
    if layer == "router":
        s = LM_RT.get(mt) if 64 < m <= 256 else None
        if s is None or n != 256:
            return None
        if not x.is_contiguous() or x.data_ptr() % 16:
            x = x.contiguous().clone()
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        lm = st["lm"]
        err = _lm_ext().rt(lm["rt_w"].data_ptr(), x.data_ptr(), out.data_ptr(), lm["rt_cnt"].data_ptr(), m, k, s, 1,
                           (s << 12 if k == 8192 else 0) | 0x11, 0, torch.cuda.current_stream().cuda_stream)
        return out if err == 0 else None
    c = LM_CFG.get((layer, mt)) if 64 < m <= 256 else None
    pk = st["lm"]["pk"].get(layer) if c is not None else None
    if pk is None or n != st["w"][layer].shape[0]:
        return None
    fmt, nbw, cl, kw, cm, s, ks = c
    nt = 64 * nbw * (2 if kw == 1 else 1)
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous().clone()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    tab = _lm_exc_tables(pk, n, k, nt, kw, s, ks)
    lm = st["lm"]
    coff = 4 * (256 * ("qkv_gate", "pooler", "unpooler", "o").index(layer) + (1024 if mt == 256 else 0))  # (own counters)
    err = _lm_ext().lm(pk["w"].data_ptr(), x.data_ptr(), out.data_ptr(), lm["ws"].data_ptr() + 4 * lm["wsoff"][(layer, mt)], lm["cnt"].data_ptr() + coff,
                 pk["rowscale"].data_ptr(), tab["eoff"].data_ptr(), tab["ent"].data_ptr(), m, n, k, fmt, nbw, cl, kw,
                 cm, ks, s, _lm_nst(nt, mt, k // 64, tab["emax"], tab["nslot"]), tab["emax"], tab["nslot"],
                 0 if _LM_PROF is None else _LM_PROF.data_ptr(), torch.cuda.current_stream().cuda_stream)
    return out if err == 0 else None  # (a host-side check failed, e.g. too many exceptions: nothing launched)
# ==== end of lm =====================================================================================


# ==== lt: cuBLASLt algorithm search for the m=128/256 shapes ==================================
# prepare() asks cuBLASLt for its candidate algorithms (heuristic list plus split-K variants with an FP32
# reduction), times each against the current path with a cold L2 on this GPU, and kernel_fn runs the
# fastest. Inputs, weights and outputs stay BF16 with FP32 accumulation; only the algorithm changes.
LT_CPP_SRC = r"""
#include <torch/extension.h>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <set>
#include <dlfcn.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

namespace {
struct Api {
  decltype(&cublasLtCreate) create = nullptr;
  decltype(&cublasLtMatmulDescCreate) dcreate = nullptr;
  decltype(&cublasLtMatmulDescSetAttribute) dset = nullptr;
  decltype(&cublasLtMatrixLayoutCreate) lcreate = nullptr;
  decltype(&cublasLtMatmulPreferenceCreate) pcreate = nullptr;
  decltype(&cublasLtMatmulPreferenceSetAttribute) pset = nullptr;
  decltype(&cublasLtMatmulPreferenceDestroy) pdestroy = nullptr;
  decltype(&cublasLtMatmulAlgoGetHeuristic) heur = nullptr;
  decltype(&cublasLtMatmulAlgoConfigSetAttribute) cset = nullptr;
  decltype(&cublasLtMatmulAlgoConfigGetAttribute) cget = nullptr;
  decltype(&cublasLtMatmulAlgoCheck) check = nullptr;
  decltype(&cublasLtMatmulAlgoCapGetAttribute) capget = nullptr;
  decltype(&cublasLtMatmul) mm = nullptr;
};
Api g;
cublasLtHandle_t h = nullptr;
struct Plan {
  cublasLtMatmulDesc_t d;
  cublasLtMatrixLayout_t a, b, c;
  std::vector<cublasLtMatmulAlgo_t> algos;
  std::vector<int64_t> ws;
};
std::vector<Plan> plans;
template <class F> bool sym(void* lib, const char* n, F& f) {
  f = reinterpret_cast<F>(dlsym(lib, n));
  return f != nullptr;
}
}  // namespace

int64_t lt_init() {
  if (h) return 0;
  void* lib = dlopen("libcublasLt.so.13", RTLD_NOW | RTLD_NOLOAD);  // (the copy torch already loaded)
  if (!lib) lib = dlopen("libcublasLt.so.13", RTLD_NOW);
  if (!lib) return -1;
  bool ok = sym(lib, "cublasLtCreate", g.create) && sym(lib, "cublasLtMatmulDescCreate", g.dcreate) &&
            sym(lib, "cublasLtMatmulDescSetAttribute", g.dset) && sym(lib, "cublasLtMatrixLayoutCreate", g.lcreate) &&
            sym(lib, "cublasLtMatmulPreferenceCreate", g.pcreate) &&
            sym(lib, "cublasLtMatmulPreferenceSetAttribute", g.pset) &&
            sym(lib, "cublasLtMatmulPreferenceDestroy", g.pdestroy) && sym(lib, "cublasLtMatmulAlgoGetHeuristic", g.heur) &&
            sym(lib, "cublasLtMatmulAlgoConfigSetAttribute", g.cset) &&
            sym(lib, "cublasLtMatmulAlgoConfigGetAttribute", g.cget) && sym(lib, "cublasLtMatmulAlgoCheck", g.check) &&
            sym(lib, "cublasLtMatmulAlgoCapGetAttribute", g.capget) &&
            sym(lib, "cublasLtMatmul", g.mm);
  if (!ok) return -2;
  return g.create(&h) == CUBLAS_STATUS_SUCCESS ? 0 : -3;
}

// out[m, n] = x[m, k] @ W[n, k]^T, all BF16 row-major, FP32 compute. Column-major view: D[n, m] = W^T[k, n]^T x^T[k, m].
// Returns the plan id; its candidates are variants of the heuristic list (below).
int64_t lt_plan(int64_t n, int64_t m, int64_t k, int64_t nreq, int64_t wsmax, int64_t split, int64_t wide) {
  if (lt_init() != 0) return -1;
  Plan p;
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  if (g.dcreate(&p.d, CUBLAS_COMPUTE_32F, CUDA_R_32F) || g.dset(p.d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) ||
      g.dset(p.d, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) || g.lcreate(&p.a, CUDA_R_16BF, k, n, k) ||
      g.lcreate(&p.b, CUDA_R_16BF, k, m, k) || g.lcreate(&p.c, CUDA_R_16BF, n, m, n))
    return -2;
  // heuristic lists for 16- and 256-byte alignment, without and with an explicit default epilogue (it changes the list)
  for (int q = 0; q < 4; q++) {
    if (q == 2) {
      cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_DEFAULT;
      if (g.dset(p.d, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof ep)) break;
    }
    cublasLtMatmulPreference_t pref;
    if (g.pcreate(&pref)) return -3;
    uint64_t ws = wsmax;
    uint32_t red = CUBLASLT_REDUCTION_SCHEME_MASK, al = q & 1 ? 256 : 16;  // (the variants below set NONE or FP32)
    g.pset(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws);
    g.pset(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red, sizeof red);
    g.pset(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &al, sizeof al);
    g.pset(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al, sizeof al);
    g.pset(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al, sizeof al);
    g.pset(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al, sizeof al);
    std::vector<cublasLtMatmulHeuristicResult_t> r(nreq);
    int got = 0;
    g.heur(h, p.d, p.a, p.b, p.c, p.c, pref, (int)nreq, r.data(), &got);
    g.pdestroy(pref);
    for (int i = 0; i < got; i++)
      if (r[i].state == CUBLAS_STATUS_SUCCESS) p.algos.push_back(r[i].algo);
  }
  const size_t nheur = p.algos.size();
  // wide: also every tile the algorithm supports, with each cluster shape seen in the heuristic list
  if (wide) {
    std::vector<cublasLtMatmulAlgo_t> extra;
    std::set<std::pair<int64_t, int64_t>> clus;  // (algo id, cluster shape)
    for (auto& b : p.algos) {
      int32_t id = 0;
      uint16_t cl = 0;
      size_t sz = 0;
      g.cget(&b, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof id, &sz);
      g.cget(&b, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof cl, &sz);
      if (!clus.insert({id, cl}).second) continue;
      size_t nb = 0;
      g.capget(&b, CUBLASLT_ALGO_CAP_TILE_IDS, nullptr, 0, &nb);
      std::vector<uint32_t> tiles(nb / 4);
      if (nb == 0 || g.capget(&b, CUBLASLT_ALGO_CAP_TILE_IDS, tiles.data(), nb, &nb)) continue;
      for (uint32_t t : tiles) {
        cublasLtMatmulAlgo_t a = b;
        uint32_t one = 1, rs = CUBLASLT_REDUCTION_SCHEME_NONE;
        if (g.cset(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof t) ||
            g.cset(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &one, sizeof one) ||
            g.cset(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rs, sizeof rs))
          continue;
        extra.push_back(a);
      }
    }
    p.algos.insert(p.algos.end(), extra.begin(), extra.end());
  }
  // variants of each heuristic result: every custom option, split-K 1-4 (split-K > 1 with an FP32 reduction)
  std::vector<cublasLtMatmulAlgo_t> base = p.algos;
  const size_t nh = nheur;
  p.algos.clear();
  p.ws.clear();
  std::set<std::vector<int64_t>> seen;
  for (size_t bi = 0; bi < base.size(); bi++) {
    auto& b = base[bi];
    int32_t cmax = 0;
    size_t sz = 0;
    if (g.capget(&b, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, &cmax, sizeof cmax, &sz)) cmax = 0;
    for (uint32_t c = 0; c <= (uint32_t)std::min<int32_t>(cmax, 15); c++)
      for (uint32_t sk = 1; sk <= (bi < nh ? (uint32_t)std::max<int64_t>(split, 1) : 1u); sk++) {
        cublasLtMatmulAlgo_t a = b;
        uint32_t rs = sk > 1 ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE : CUBLASLT_REDUCTION_SCHEME_NONE;
        if (g.cset(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c, sizeof c) ||
            g.cset(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof sk) ||
            g.cset(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rs, sizeof rs))
          continue;
        cublasLtMatmulHeuristicResult_t r1;
        if (g.check(h, p.d, p.a, p.b, p.c, p.c, &a, &r1) != CUBLAS_STATUS_SUCCESS || (int64_t)r1.workspaceSize > wsmax)
          continue;
        std::vector<int64_t> key;
        for (auto at : {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                        CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                        CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
                        CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID}) {
          uint64_t x = 0;
          size_t n2 = 0;
          g.cget(&a, at, nullptr, 0, &n2);
          if (n2 > sizeof x || g.cget(&a, at, &x, n2, &n2)) n2 = 0;
          key.push_back((int64_t)x);
        }
        if (!seen.insert(key).second) continue;
        p.algos.push_back(a);
        p.ws.push_back((int64_t)r1.workspaceSize);
      }
  }
  plans.push_back(p);
  return (int64_t)plans.size() - 1;
}

// Appends variants of candidate ai with one config attribute changed (which: 0 stages, 1 cluster shape, 2 swizzle,
// 3 custom option) that cuBLASLt accepts; returns the number appended (they are the last ones).
int64_t lt_vary(int64_t pid, int64_t ai, int64_t which, int64_t wsmax) {
  Plan& p = plans[pid];
  const cublasLtMatmulAlgo_t b = p.algos[ai];
  std::vector<uint32_t> vals;
  cublasLtMatmulAlgoConfigAttributes_t at = CUBLASLT_ALGO_CONFIG_STAGES_ID;
  if (which == 0) {
    size_t nb = 0;
    g.capget(&b, CUBLASLT_ALGO_CAP_STAGES_IDS, nullptr, 0, &nb);
    vals.resize(nb / 4);
    if (nb && g.capget(&b, CUBLASLT_ALGO_CAP_STAGES_IDS, vals.data(), nb, &nb)) vals.clear();
  } else if (which == 1) {
    at = CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID;
    for (uint32_t c = 2; c <= 51; c++) vals.push_back(c);
  } else if (which == 2) {
    at = CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING;
    vals = {0, 1};
  } else {
    at = CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION;
    int32_t cmax = 0;
    size_t sz = 0;
    if (g.capget(&b, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, &cmax, sizeof cmax, &sz)) cmax = 0;
    for (int32_t c = 0; c <= std::min<int32_t>(cmax, 15); c++) vals.push_back((uint32_t)c);
  }
  size_t sz = 0;
  g.cget(&b, at, nullptr, 0, &sz);
  int64_t added = 0;
  for (uint32_t v : vals) {
    cublasLtMatmulAlgo_t a = b;
    uint64_t cur = 0;
    size_t n2 = 0;
    if (sz > sizeof cur || g.cget(&a, at, &cur, sz, &n2) || cur == v) continue;
    uint16_t v16 = (uint16_t)v;
    if (g.cset(&a, at, sz == 2 ? (const void*)&v16 : (const void*)&v, sz)) continue;
    cublasLtMatmulHeuristicResult_t r1;
    if (g.check(h, p.d, p.a, p.b, p.c, p.c, &a, &r1) != CUBLAS_STATUS_SUCCESS || (int64_t)r1.workspaceSize > wsmax) continue;
    p.algos.push_back(a);
    p.ws.push_back((int64_t)r1.workspaceSize);
    added++;
  }
  return added;
}

int64_t lt_count(int64_t pid) { return pid >= 0 && pid < (int64_t)plans.size() ? (int64_t)plans[pid].algos.size() : 0; }

// algo id, tile, stages, split-K, reduction scheme, swizzle, custom option, cluster shape, workspace bytes
std::vector<int64_t> lt_info(int64_t pid, int64_t ai) {
  cublasLtMatmulAlgo_t& a = plans[pid].algos[ai];
  std::vector<int64_t> v;
  for (auto at : {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                  CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
                  CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID}) {
    uint64_t x = 0;
    size_t sz = 0;
    g.cget(&a, at, nullptr, 0, &sz);  // (the size must match exactly)
    if (sz > sizeof x || g.cget(&a, at, &x, sz, &sz)) sz = 0;
    v.push_back(sz == 4 ? (int64_t)(int32_t)x : sz == 2 ? (int64_t)(uint16_t)x : (int64_t)x);
  }
  v.push_back(plans[pid].ws[ai]);
  return v;
}

int64_t lt_run(int64_t pid, int64_t ai, int64_t w, int64_t x, int64_t out, int64_t ws, int64_t wsz, int64_t stream) {
  Plan& p = plans[pid];
  float one = 1.f, zero = 0.f;
  return (int64_t)g.mm(h, p.d, &one, (const void*)w, p.a, (const void*)x, p.b, &zero, (void*)out, p.c, (void*)out, p.c,
                       &p.algos[ai], (void*)ws, (size_t)wsz, (cudaStream_t)stream);
}
"""
LT_SHAPES = ([("pooler", 256), ("qkv_gate", 256), ("o", 128), ("o", 256), ("unpooler", 256)]  # (searched in this order: by value, in case the
             + [(layer, m) for m in (32, 16) for layer in ("qkv_gate", "pooler", "unpooler", "o")]  # budget runs out; lm keeps m = 128 anyway)
             + [("qkv_gate", 128), ("pooler", 128), ("unpooler", 128)])
LT_BUDGET_S = 210  # prepare() stops searching (keeping what it found) this long after it started (builds included: at 150 the judge's cold builds left no time for m=256)
LT_WS = 64 << 20
LT_SPLIT = 4
LT_WIDE = 1
_LT_EXT = None
_LT_LOG = None  # (a list to collect the search results in, for tools)


def _lt_ext():
    global _LT_EXT
    if _LT_EXT is None:
        import os
        from torch.utils.cpp_extension import load_inline
        inc = []
        try:
            import nvidia.cu13
            p = os.path.join(list(nvidia.cu13.__path__)[0], "include")
            if os.path.isdir(p):
                inc.append(p)
        except Exception:
            pass
        _LT_EXT = load_inline(name="muse_lt_v15z", cpp_sources=LT_CPP_SRC, with_cuda=True, extra_include_paths=inc,
                              functions=["lt_init", "lt_plan", "lt_vary", "lt_count", "lt_info", "lt_run"],
                              extra_cflags=["-O2"])
    return _LT_EXT


def _lt_graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def _lt_cold_us(gs, flush, reps):
    """Median time (us) of each graph's replay after a cold L2 (a read of `flush`), interleaved over reps."""
    ev = [[(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
          for _ in gs]
    for r in range(reps):
        for i, g in enumerate(gs):
            flush.sum()
            ev[i][r][0].record()
            g.replay()
            ev[i][r][1].record()
    torch.cuda.synchronize()
    return [sorted(a.elapsed_time(b) for a, b in e)[reps // 2] * 1e3 for e in ev]


def _lt_prepare(st, cur, t_start):
    """Pick, per LT_SHAPES entry, cuBLASLt's fastest algorithm when it beats cur(x, layer, n, st)."""
    st["lt"] = {}
    try:
        ext = _lt_ext()
        if ext.lt_init() != 0:
            return
    except Exception:
        return
    dev = st["w"]["router"].device
    st["lt_ws"] = ws = torch.empty(LT_WS, dtype=torch.uint8, device=dev)
    flush = torch.empty(64 << 20, dtype=torch.int32, device=dev)  # (256 MB > the L2)
    gen = torch.Generator(device=dev).manual_seed(1234)
    import time
    for layer, m in LT_SHAPES:
        if time.time() - t_start > LT_BUDGET_S:
            break
        w = st["w"][layer]
        n, k = w.shape
        pid = ext.lt_plan(n, m, k, 256, LT_WS, LT_SPLIT, LT_WIDE)
        cnt = ext.lt_count(pid)
        if cnt <= 0:
            continue
        x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
        ref = (x.float() @ w.float().T)
        tol = 2e-2 * ref.abs().max().item()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

        def mk(i):
            return lambda: ext.lt_run(pid, i, w.data_ptr(), x.data_ptr(), out.data_ptr(), ws.data_ptr(), LT_WS,
                                      torch.cuda.current_stream().cuda_stream)

        def good(i):
            out.fill_(float("nan"))
            if mk(i)() != 0:
                return False
            return bool(torch.isfinite(out).all()) and (out.float() - ref).abs().max().item() <= tol

        def sweep(cands, reps):
            t = {}
            for c0 in range(0, len(cands), 128):
                gs = [g0] + [_lt_graph(mk(i)) for i in cands[c0:c0 + 128]]
                _lt_cold_us(gs, flush, 1)  # (warm-up: clocks, code)
                for j, v in enumerate(_lt_cold_us(gs, flush, reps)[1:]):
                    t[cands[c0 + j]] = v
                del gs
            return t

        # stage 1: one candidate per (tile, stages, split-K, swizzle, cluster), the lowest custom option;
        # stage 2: every custom option of the 8 fastest groups; then the 6 fastest correct ones, 41 replays each
        info = [list(ext.lt_info(pid, i)) for i in range(cnt)]
        grp = {}
        for i, v in enumerate(info):
            grp.setdefault((v[1], v[2], v[3], v[5], v[7]), []).append(i)
        g0 = _lt_graph(lambda: cur(x, layer, n, st))
        t = sweep([min(c, key=lambda i: info[i][6]) for c in grp.values()], 3)
        best_g = []
        for i in sorted(t, key=t.get):
            kk = (info[i][1], info[i][2], info[i][3], info[i][5], info[i][7])
            if kk not in best_g:
                best_g.append(kk)
            if len(best_g) == 8:
                break
        c2 = [i for kk in best_g for i in grp[kk]]
        t1 = sweep(c2, 9)
        # stage 3: around the 4 fastest, each stage count, then cluster shape, then swizzle, then custom option
        for which in (0, 1, 2, 3):
            if time.time() - t_start > LT_BUDGET_S:
                break
            new = []
            for i in sorted(t1, key=t1.get)[:4]:
                c0 = ext.lt_count(pid)
                new += range(c0, c0 + ext.lt_vary(pid, i, which, LT_WS))
            if new:
                t1.update(sweep(new, 9))
        top = [i for i in sorted(t1, key=t1.get)[:12] if good(i)][:6]
        if not top:
            continue
        gs = [g0] + [_lt_graph(mk(i)) for i in top]
        t2 = _lt_cold_us(gs, flush, 41)
        best = min(range(1, len(t2)), key=lambda j: t2[j])
        ai = top[best - 1]  # (gs[j] runs candidate top[j - 1])
        if _LT_LOG is not None:
            _LT_LOG.append(dict(layer=layer, m=m, cand=cnt, cur_us=t2[0], best_us=t2[best],
                                info=list(ext.lt_info(pid, ai)),
                                all=[(t1[i], list(ext.lt_info(pid, i))) for i in sorted(t1, key=t1.get)[:40]]))
        del gs, g0
        if t2[best] < t2[0] * 0.97:  # (a clear win only: repeat runs of one algorithm differ by ~1-2%)
            st["lt"][(layer, m, n)] = (pid, ai)
    del flush
    torch.cuda.empty_cache()


def _lt_try(x, layer, n, st):
    e = st.get("lt", {}).get((layer, x.shape[0], n))
    if e is None:
        return None
    if not x.is_contiguous() or x.data_ptr() % 256:  # (some candidates may assume 256-byte alignment)
        x = x.contiguous().clone()
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    w = st["w"][layer]
    err = _lt_ext().lt_run(e[0], e[1], w.data_ptr(), x.data_ptr(), out.data_ptr(), st["lt_ws"].data_ptr(), LT_WS,
                           torch.cuda.current_stream().cuda_stream)
    return out if err == 0 else None
# ==== end of lt =====================================================================================


# ==== l8: router and o at m <= 32, one launch, no ring ===============================================
# Each CTA owns whole output rows (o: 64 rows, all of K = 1024) or, for the router, a K part (1024 of
# 8192) of 16 outputs' hi + lo rows in a cluster of 8 (the K parts summed through distributed shared
# memory). Thread 0 issues the CTA's whole share at entry (x rows first, then the weights in NCH bulk
# copies, all of it fitting in shared memory), so nothing waits on a ring; the 8 warps run BF16
# mma.sync (W as A, in fragment order; tokens as N, by ldmatrix) as each copy lands.
L8_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cstdio>

namespace l8 {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b) { asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(b)); }
__device__ __forceinline__ void mbar_expect(uint32_t b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(b), "r"(tx) : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(n), "r"(b) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t b) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b) {
  asm volatile("{\n .reg .pred p;\n L8W%=:\n mbarrier.try_wait.parity.shared.b64 p, [%0], 0;\n @!p bra L8W%=;\n}"
               ::"r"(b) : "memory");
}
__device__ __forceinline__ void ldsm2(uint32_t addr, uint32_t& b0, uint32_t& b1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
__device__ __forceinline__ void mma(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

constexpr int NWARP = 8;

template <int T, int MT, int KC, bool RT, int XM>
constexpr int smem_bytes() { return T * (KC / 16) * 512 + 8 * MT * (KC * 2 + (XM ? 16 : 0)); }

// T row tiles per CTA (the router: tiles 0..T/2-1 the hi rows of 8T outputs, then their lo rows), MT
// token tiles of 8, CS CTAs per cluster splitting K into parts of KC, NCH weight copies. x comes by
// one 3-D tensor copy [KC / 64][8 MT][64] with the 128-byte swizzle (conflict-free ldmatrix rows).
template <int T, int MT, int KC, int CS, int NCH, bool RT, int XM>
__global__ void __launch_bounds__(NWARP * 32, 1) l8_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ w,
                                                          void* __restrict__ out, int m, int N, int dbg, const __nv_bfloat16* __restrict__ xb_g, int xstride) {
  constexpr int NS = KC / 16, WB = T * NS * 512, CB = WB / NCH, SPC = NS / NCH, MP = 8 * MT;
  constexpr int TG = RT ? T / 2 : T, TPW = RT ? 2 : 1, KPH = NWARP / TG, SPW = SPC / KPH;
  constexpr int OR = RT ? 8 * T : 16 * T, RP = OR + 1, OPC = OR / CS;
  static_assert(SPW * KPH == SPC && CB * NCH == WB && KPH * TG == NWARP, "even split");
  static_assert(KPH * MP * RP * 4 <= WB, "the reduction fits in the weight buffer");
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ __align__(8) uint64_t bar[NCH + 1];
  __shared__ float recv[RT ? CS * OPC * MP : 1];
  uint8_t* ws = sm;
  uint8_t* xs = sm + WB;
  float* red = reinterpret_cast<float*>(sm);  // [KPH][MP][RP], over the weights once all are used
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, cl = c / CS, kp = c % CS;
  if (warp == 0) {
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i <= NCH; ++i) mbar_init(su32(&bar[i]));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect(su32(&bar[NCH]), (dbg & 1) ? 0u : XM ? (uint32_t)m * KC * 2 : (uint32_t)MP * KC * 2);
      if (!XM && !(dbg & 1)) tma3(su32(xs), &xmap, 0, 0, kp * (KC / 64), su32(&bar[NCH]));
    }
    if constexpr (XM) {  // x rows by bulk copies into rows padded by 16 bytes
      __syncwarp();
      if (lane < m && !(dbg & 1)) bulk(su32(xs + lane * (KC * 2 + 16)), xb_g + (size_t)lane * xstride + kp * KC, KC * 2, su32(&bar[NCH]));
    }
  }
  if (tid == 0) {
    const uint8_t* src = w + (size_t)c * WB;
#pragma unroll
    for (int i = 0; i < NCH; ++i) {
      mbar_expect(su32(&bar[i]), CB);
      bulk(su32(ws + i * CB), src + i * CB, CB, su32(&bar[i]));
    }
  }
  if constexpr (RT) asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
  __syncthreads();
  const int tg = warp % TG, ph = warp / TG;
  float acc[TPW][MT][4];
#pragma unroll
  for (int i = 0; i < TPW; ++i)
#pragma unroll
    for (int j = 0; j < MT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  const int lr = lane & 7, mi = (lane >> 3) & 1;
  const uint32_t xb = su32(xs) + lr * (XM ? KC * 2 + 16 : 128) + (XM ? mi * 16 : 0), wb = su32(ws) + lane * 16;
  mbar_wait(su32(&bar[NCH]));
#pragma unroll 1
  for (int ch = 0; ch < NCH; ++ch) {
    mbar_wait(su32(&bar[ch]));
#pragma unroll
    for (int i = 0; i < SPW; ++i) {
      const int s = ch * SPC + i * KPH + ph;
      const uint32_t xo = XM ? s * 32 : (s >> 2) * (MP * 128) + (((((s & 3) << 1) | mi) ^ lr) << 4);
      uint32_t b[MT][2];
#pragma unroll
      for (int j = 0; j < MT; ++j) ldsm2(xb + j * 8 * (XM ? KC * 2 + 16 : 128) + xo, b[j][0], b[j][1]);
#pragma unroll
      for (int tt = 0; tt < TPW; ++tt) {
        const uint4 a = lds128(wb + (s * T + tg + tt * (T / 2)) * 512);
        if (!(dbg & 2))
#pragma unroll
          for (int j = 0; j < MT; ++j) mma(acc[tt][j], a, b[j][0], b[j][1]);
      }
    }
  }
  __syncthreads();  // (every warp is done with the weights: red reuses them)
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float v = acc[0][j][i];
      if constexpr (RT) v += acc[TPW - 1][j][i];
      const int row = 16 * tg + g + 8 * (i >> 1), tk = j * 8 + 2 * t4 + (i & 1);
      red[(ph * MP + tk) * RP + row] = v;
    }
  __syncthreads();
  if constexpr (!RT) {
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out);
#pragma unroll 1
    for (int idx = tid; idx < m * (OR / 2); idx += NWARP * 32) {
      const int tk = idx / (OR / 2), r = (idx - tk * (OR / 2)) * 2;
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int p = 0; p < KPH; ++p) { v0 += red[(p * MP + tk) * RP + r]; v1 += red[(p * MP + tk) * RP + r + 1]; }
      o[((size_t)tk * N + cl * OR + r) >> 1] = __floats2bfloat162_rn(v0, v1);
    }
  } else {
    asm volatile("barrier.cluster.wait;" ::: "memory");  // (every CTA of the cluster has started)
#pragma unroll 1
    for (int idx = tid; idx < m * OR; idx += NWARP * 32) {
      const int tk = idx / OR, r = idx - tk * OR;
      float v = 0.f;
#pragma unroll
      for (int p = 0; p < KPH; ++p) v += red[(p * MP + tk) * RP + r];
      const int dst = r / OPC;  // the CTA owning output rows dst * OPC ..
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(su32(&recv[(kp * OPC + r % OPC) * MP + tk])), "r"(dst));
      asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(ra), "f"(v) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release;\n barrier.cluster.wait.acquire;" ::: "memory");
    float* o = reinterpret_cast<float*>(out);
#pragma unroll 1
    for (int idx = tid; idx < m * OPC; idx += NWARP * 32) {
      const int tk = idx / OPC, r = idx - tk * OPC;
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < CS; ++q) v += recv[(q * OPC + r) * MP + tk];
      o[(size_t)tk * N + cl * OR + kp * OPC + r] = v;
    }
  }
}

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// x [m, K] as [K / 64][m][64] (strides K * 2, 128), box [KC / 64][MP][64], 128-byte swizzle
inline int encode_x(CUtensorMap* map, const void* x, int m, int K, int MP, int KC) {
  static EncodeTiled enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q);
#else
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
#endif
    if (!enc) return 1;
  }
  const cuuint64_t dims[3] = {64, (cuuint64_t)m, (cuuint64_t)(K / 64)};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)MP, (cuuint32_t)(KC / 64)}, es[3] = {1, 1, 1};
  return enc(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es,
             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS;
}

template <int T, int MT, int KC, int CS, int NCH, bool RT, int XM = 0>
int launch(const void* w, const void* x, void* out, int m, int N, int K, cudaStream_t s, int dbg, int pad) {
  constexpr int smem0 = smem_bytes<T, MT, KC, RT, XM>(), PADB = 120 * 1024, smax = smem0 > PADB ? smem0 : PADB;
  const int smem = pad ? smax : smem0;
  auto kf = l8_kernel<T, MT, KC, CS, NCH, RT, XM>;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smax) != cudaSuccess) return 2;
    if (CS > 8 && cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) return 4;
    init = true;
  }
  CUtensorMap map = {};
  if (!XM && encode_x(&map, x, m, K, 8 * MT, KC)) return 5;
  const int grid = RT ? (N * 2 / (16 * T)) * CS : N / (16 * T);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(NWARP * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = CS > 1 ? 1 : 0;
  if (dbg & 8) {
    int nc = -1;
    cudaOccupancyMaxActiveClusters(&nc, kf, &cfg);
    printf("l8 T%d MT%d KC%d CS%d smem %d: max active clusters %d (grid %d)\n", T, MT, KC, CS, smem, nc, grid);
  }
  return cudaLaunchKernelEx(&cfg, kf, map, (const uint8_t*)w, out, m, N, dbg, (const __nv_bfloat16*)x, K) == cudaSuccess ? 0 : 3;
}
// The router at m <= 8 without a K split: CTA c owns outputs 2c and 2c + 1 (their hi and lo rows, all of
// K), so there is no reduction across CTAs. Tokens are the mma's M (x rows by ldmatrix), the 4 weight rows
// its N (lanes g < 4 hold them, as [k16 step][lane < 16][4 bf16]; the other half of N is zero).
template <int XM>
__global__ void __launch_bounds__(NWARP * 32, 1) l8_rowk(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ w,
                                                        float* __restrict__ out, int m, int N, int dbg, const __nv_bfloat16* __restrict__ xg) {
  constexpr int K = 8192, NSR = K / 16, NCH = 2, WB = NSR * 128, CB = WB / NCH, SPC = NSR / NCH, SPW = SPC / NWARP;
  constexpr int XS = K * 2 + 16;
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ __align__(8) uint64_t bar[NCH + 1];
  __shared__ float red[NWARP][32][2];
  uint8_t* ws = sm;
  uint8_t* xs = sm + WB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = blockIdx.x;
  if (warp == 0) {
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i <= NCH; ++i) mbar_init(su32(&bar[i]));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect(su32(&bar[NCH]), XM ? (uint32_t)m * K * 2 : 8u * K * 2);
      if (!XM) tma3(su32(xs), &xmap, 0, 0, 0, su32(&bar[NCH]));
    }
    if constexpr (XM) {
      __syncwarp();
      if (lane < m) bulk(su32(xs + lane * XS), xg + (size_t)lane * K, K * 2, su32(&bar[NCH]));
    }
    if (lane == 0) {
      const uint8_t* src = w + (size_t)c * WB;
#pragma unroll
      for (int i = 0; i < NCH; ++i) {
        mbar_expect(su32(&bar[i]), CB);
        bulk(su32(ws + i * CB), src + i * CB, CB, su32(&bar[i]));
      }
    }
  }
  __syncthreads();
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int lr = lane & 7, mi = (lane >> 3) & 1, g = lane >> 2;
  const uint32_t xb = su32(xs) + lr * (XM ? XS : 128) + (XM ? mi * 16 : 0), wb = su32(ws) + (lane & 15) * 8;
  mbar_wait(su32(&bar[NCH]));
#pragma unroll 1
  for (int ch = 0; ch < NCH; ++ch) {
    mbar_wait(su32(&bar[ch]));
#pragma unroll 8
    for (int i = 0; i < SPW; ++i) {
      const int s = ch * SPC + i * NWARP + warp;
      const uint32_t xo = XM ? s * 32 : (s >> 2) * (8 * 128) + (((((s & 3) << 1) | mi) ^ lr) << 4);
      uint32_t a0, a2;
      ldsm2(xb + xo, a0, a2);
      uint32_t b0 = 0u, b1 = 0u;
      if (g < 4) asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(wb + s * 128));
      const uint4 a = make_uint4(a0, 0u, a2, 0u);
      if (!(dbg & 2)) mma(acc, a, b0, b1);
    }
  }
  red[warp][lane][0] = acc[0];
  red[warp][lane][1] = acc[1];
  __syncthreads();
  if (warp == 0) {
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) { v0 += red[q][lane][0]; v1 += red[q][lane][1]; }
    v0 += __shfl_down_sync(0xffffffffu, v0, 1);  // + the lo rows' sums (lane t = 1)
    v1 += __shfl_down_sync(0xffffffffu, v1, 1);
    if ((lane & 3) == 0 && g < m) *reinterpret_cast<float2*>(out + (size_t)g * N + 2 * c) = make_float2(v0, v1);
  }
}

template <int XM>
int launch_row(const void* w, const void* x, float* out, int m, int N, int K, cudaStream_t s, int dbg) {
  constexpr int smem = 8192 / 16 * 128 + (XM ? 8 * (8192 * 2 + 16) : 8 * 8192 * 2);
  auto kf = l8_rowk<XM>;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 2;
    init = true;
  }
  CUtensorMap map = {};
  if (!XM && encode_x(&map, x, m, K, 8, K)) return 5;
  kf<<<N / 2, NWARP * 32, smem, s>>>(map, (const uint8_t*)w, out, m, N, dbg, (const __nv_bfloat16*)x);
  return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
}  // namespace l8

// cfg: the router's K split (8 or 16)
int l8_run(int64_t w, int64_t x, int64_t out, int64_t m, int64_t N, int64_t K, int64_t router, int64_t cfg, int64_t stream, int64_t dbg) {
  cudaStream_t s = (cudaStream_t)stream;
  const int mt = m <= 8 ? 1 : m <= 16 ? 2 : 4, d = (int)dbg, pad = (cfg & 64) != 0;
  const void *wp = (const void*)w, *xp = (const void*)x;
  void* op = (void*)out;
  if (router) {
    if ((cfg & 128) && m <= 8) return m == 1 && (cfg & 32) ? l8::launch_row<1>(wp, xp, (float*)op, m, N, K, s, d) : l8::launch_row<0>(wp, xp, (float*)op, m, N, K, s, d);
    if ((cfg & 31) == 16) {
      if (mt == 1) return l8::launch<4, 1, 512, 16, 2, true>(wp, xp, op, m, N, K, s, d, pad);
      if (mt == 2) return l8::launch<4, 2, 512, 16, 2, true>(wp, xp, op, m, N, K, s, d, pad);
      return l8::launch<4, 4, 512, 16, 2, true>(wp, xp, op, m, N, K, s, d, pad);
    }
    if (mt == 1 && m == 1 && (cfg & 32)) return l8::launch<2, 1, 1024, 8, 2, true, 1>(wp, xp, op, m, N, K, s, d, pad);
    if (mt == 1) return l8::launch<2, 1, 1024, 8, 2, true>(wp, xp, op, m, N, K, s, d, pad);
    if (mt == 2) return l8::launch<2, 2, 1024, 8, 2, true>(wp, xp, op, m, N, K, s, d, pad);
    return 9;
  }
  if (mt == 1 && m == 1 && (cfg & 32)) return l8::launch<4, 1, 1024, 1, 4, false, 1>(wp, xp, op, m, N, K, s, d, pad);
  if (mt == 1) return l8::launch<4, 1, 1024, 1, 4, false>(wp, xp, op, m, N, K, s, d, pad);
  if (mt == 2) return l8::launch<4, 2, 1024, 1, 4, false>(wp, xp, op, m, N, K, s, d, pad);
  return l8::launch<4, 4, 1024, 1, 4, false>(wp, xp, op, m, N, K, s, d, pad);
}
"""
L8_CPP = "int l8_run(int64_t w, int64_t x, int64_t out, int64_t m, int64_t N, int64_t K, int64_t router, int64_t cfg, int64_t stream, int64_t dbg);"
_L8_EXT = None
_L8_DBG = 0  # (timing only: 1 no x, 2 no mma; 8 print the clusters that fit)
_L8_RCS = {1: 8, 8: 8, 16: 16, 32: 16}  # router K split by m bucket
_L8_LAYERS = ("router",)  # (o too: ("router", "o"))
_L8_RMAX = 8  # (the router's l8 kernels win at m <= 8; at 16 and 32 the cluster split is slower than Kernel C)
_L8_ROW = 0  # (the router at m <= 8 by l8_rowk, no K split)
_L8_PAD = 0  # (64: the router's CTAs one per SM, by asking for 120 KB of shared memory)
_L8_XM1 = 32  # (32: x rows by bulk copies at m = 1, else by the tensor map)


def _l8_ext():
    global _L8_EXT
    if _L8_EXT is None:
        from torch.utils.cpp_extension import load_inline

        _L8_EXT = load_inline(name="muse_l8r_1", cpp_sources=L8_CPP, cuda_sources=L8_SRC, functions=["l8_run"], verbose=False,
                              extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"])
    return _L8_EXT


def _l8_pack(w, t, cs):
    """[R, K] bf16 -> per CTA (row group of 16t, K part of K / cs): [k16 step][tile][lane g*4+q][8] mma A fragments."""
    r, k = w.shape
    ns = k // cs // 16
    v = w.reshape(r // (16 * t), t, 2, 8, cs, ns, 2, 4, 2)  # group, tile, rh, g, kp, s, kh, q, c0
    return v.permute(0, 4, 5, 1, 3, 7, 6, 2, 8).contiguous().view(-1)


def _l8_prepare(st):
    w = st["w"]["router"]
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    n, k = w.shape
    rows = torch.stack([hi.view(n // 16, 16, k), lo.view(n // 16, 16, k)], 1).reshape(2 * n, k).contiguous()
    rows4 = torch.stack([hi.view(n // 32, 32, k), lo.view(n // 32, 32, k)], 1).reshape(2 * n, k).contiguous()
    r4 = torch.stack([hi.view(n // 2, 2, k), lo.view(n // 2, 2, k)], 1).reshape(n // 2, 4, k // 16, 2, 4, 2)  # c, row, s, kh, t, e
    st["l8"] = {("router", 0): r4.permute(0, 2, 1, 4, 3, 5).contiguous().view(-1),
                ("router", 8): _l8_pack(rows, 2, 8), ("router", 16): _l8_pack(rows4, 4, 16), ("o", 1): _l8_pack(st["w"]["o"], 4, 1)}
    _l8_ext()


def _l8_try(x, layer, n, st):
    m = x.shape[0]
    if layer not in _L8_LAYERS or not 1 <= m <= (_L8_RMAX if layer == "router" else 32) or "l8" not in st:
        return None
    k = x.shape[1]
    if (layer == "router" and (n != 256 or k != 8192)) or (layer == "o" and (n % 64 or k != 1024)):
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous().clone()
    router = layer == "router"
    out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16, device=x.device)
    cs = _L8_RCS[1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32] if router else 1
    if router and m <= 8 and _L8_ROW:
        cs = 0
    err = _l8_ext().l8_run(st["l8"][(layer, cs)].data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, int(router), cs | _L8_XM1 | _L8_PAD | (128 if cs == 0 else 0),
                           torch.cuda.current_stream().cuda_stream, _L8_DBG)
    return out if err == 0 else None
# ==== end of l8 =====================================================================================


# ==== pv16 o kernel, 12-bit W (m <= 32) ======================================================================
def _po12_wgmma_rs_fn(np_):
    na = np_ // 2
    acc = ", ".join(f"%{i}" for i in range(na))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
    return f'''
__device__ __forceinline__ void wgmma_rs_n{np_}(float (&d)[{na}], const uint32_t (&a)[4], uint64_t b, int acc) {{
  asm volatile(
      "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 5}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{np_}k16.f32.bf16.bf16 {{{acc}}}, {{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n"
      : {outs}
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(acc));
}}
'''


PO12_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>

namespace po12b {
constexpr int KB = 16, WKB = 4 * 1536, WB = KB * WKB, HDR = 1024, OFF_X = WB + HDR, BLOB = HDR + WB;
#ifndef PO_NCH
#define PO_NCH 16
#endif
#define PO_PIPE 1
#define PO_XTMA 1
constexpr int NCH = PO_NCH, CHB = WB / NCH, EMAX = (HDR - 272) / 8;
#ifdef PO_XTMA
constexpr int XTMA_M = 8;  // (m from which x comes by the tensor map)
#else
constexpr int XTMA_M = 1 << 30;
#endif
typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// x [m, 1024] BF16 as [16 k-blocks][m tokens][64 k], box [16][NP][64], SWIZZLE_128B (rows past m read as zeros)
inline int encode_x(CUtensorMap* map, const void* x, int m, int np) {
  static EncodeTiled enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q);
    if (!enc) return 1;
  }
  const cuuint64_t dims[3] = {64, (cuuint64_t)m, 16}, strides[2] = {2048, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)np, 16}, es[3] = {1, 1, 1};
  return enc(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS;
}
#ifdef PO_PROD
constexpr int NT = 160;  // warps 0-3 the consumer warpgroup, warp 4 the producer
#else
constexpr int NT = 128;
#endif
#ifdef PO_NOWAIT
#define MBW(b) ((void)0)
#else
#define MBW(b) mb_wait((b), 0)
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar),
               "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
// lm's dec12: eight 12-bit values -> their BF16 A fragment
__device__ __forceinline__ void dec12(uint32_t la, uint32_t lb, uint32_t h, uint32_t (&a)[4]) {
  const uint32_t ha = (h & 0x87878787u) | 0x38383838u;
  const uint32_t hb = (__funnelshift_r(h, h, 4) & 0x87878787u) | 0x38383838u;
  a[0] = prmt(la, ha, 0x5140);
  a[1] = prmt(la, ha, 0x7362);
  a[2] = prmt(lb, hb, 0x5140);
  a[3] = prmt(lb, hb, 0x7362);
}
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
#ifdef PO_PROF
__device__ unsigned long long g_prof[256 * 8];
#define STAMP(i) \
  if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); g_prof[blockIdx.x * 8 + (i)] = t_; }
#else
#define STAMP(i)
#endif
@WGMMA@
template <int NP> struct Mma;
template <> struct Mma<8> { static __device__ __forceinline__ void run(float (&d)[4], const uint32_t (&a)[4], uint64_t b, int c) { wgmma_rs_n8(d, a, b, c); } };
template <> struct Mma<16> { static __device__ __forceinline__ void run(float (&d)[8], const uint32_t (&a)[4], uint64_t b, int c) { wgmma_rs_n16(d, a, b, c); } };
template <> struct Mma<32> { static __device__ __forceinline__ void run(float (&d)[16], const uint32_t (&a)[4], uint64_t b, int c) { wgmma_rs_n32(d, a, b, c); } };

template <int NP>
constexpr int smem_bytes() { return OFF_X + NP * KB * 128 + (NCH + 2) * 8 + 1024; }

template <int NP, bool XTM>
__global__ void __launch_bounds__(NT, 1) o12_kernel(const uint8_t* __restrict__ blob, const uint4* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                    int m, int N, const __grid_constant__ CUtensorMap xmap) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = smem_u32(smem), bar = sb + OFF_X + NP * KB * 128;
  const int tid = threadIdx.x;
  STAMP(0)
  // x first (it would queue behind the W stream otherwise): token t's 16-byte chunk kc -> registers
  uint4 v[NP];
  if (tid < 128 && !XTM) {
#pragma unroll
    for (int i = 0; i < NP; ++i) {
      const int c = tid + 128 * i, t = c >> 7;
      v[i] = t < m ? x[t * 128 + (c & 127)] : make_uint4(0, 0, 0, 0);
    }
  }
#ifdef PO_PROD
  if (tid == 128) {
#pragma unroll
    for (int h = 0; h <= NCH + (XTM ? 1 : 0); ++h) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar + 8 * h) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid >= 128) {
    if (tid > 128) return;
#else
  if (tid == 0) {
#pragma unroll
    for (int h = 0; h <= NCH + (XTM ? 1 : 0); ++h) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar + 8 * h) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    const uint8_t* src = blob + static_cast<size_t>(blockIdx.x) * BLOB;
    if constexpr (XTM) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar + 8 * (NCH + 1)), "r"(NP * KB * 128) : "memory");
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
                 ::"r"(sb + OFF_X), "l"(&xmap), "r"(0), "r"(0), "r"(0), "r"(bar + 8 * (NCH + 1)) : "memory");
    }
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar + 8 * NCH), "r"(HDR) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(sb + WB), "l"(src), "r"(HDR), "r"(bar + 8 * NCH) : "memory");
#pragma unroll
    for (int h = 0; h < NCH; ++h) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar + 8 * h), "r"(CHB) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(sb + h * CHB), "l"(src + HDR + h * CHB), "r"(CHB), "r"(bar + 8 * h) : "memory");
    }
#ifdef PO_PROD
#ifdef PO_PROF
    { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); g_prof[blockIdx.x * 8 + 7] = t_; }
#endif
    return;
#endif
  }
  STAMP(1)
  if constexpr (!XTM) {
#pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int c = tid + 128 * i, t = c >> 7, kc = c & 127;
    *reinterpret_cast<uint4*>(smem + OFF_X + (kc >> 3) * NP * 128 + t * 128 + (((kc & 7) ^ (t & 7)) << 4)) = v[i];
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
#ifdef PO_PROD
  asm volatile("bar.sync 1, 128;\n" ::: "memory");
#else
  __syncthreads();
#endif
  STAMP(2)
  const int warp = tid >> 5, lane = tid & 31;
  float acc[NP / 2];
#pragma unroll
  for (int i = 0; i < NP / 2; ++i) acc[i] = 0.f;
  // the header (first copy) lands early: the exceptions' corrections x[tok, k] * d go into the accumulators
  // before the main loop (hidden under the stream), the row scales into registers
  if constexpr (XTM) mb_wait(bar + 8 * (NCH + 1), 0);  // (x)
  mb_wait(bar + 8 * NCH, 0);
  const float* hdr = reinterpret_cast<const float*>(smem + WB);
  const int g = lane >> 2, q = lane & 3, r0 = 16 * warp + g;
  const int ne = reinterpret_cast<const int*>(hdr)[64];
  const int2* ent = reinterpret_cast<const int2*>(smem + WB + 272);
#pragma unroll 1
  for (int e = 0; e < ne; ++e) {  // exceptions: acc += x[tok, k] * d (before the row scale)
    const int2 en = ent[e];
    const int r = en.x >> 16, k = en.x & 0xFFFF;
    if (r == r0 || r == r0 + 8) {
      const bool h1 = r != r0;
      const float d = __int_as_float(en.y);
      const uint8_t* xb = smem + OFF_X + (k >> 6) * NP * 128 + (k & 7) * 2;
#pragma unroll
      for (int j = 0; j < NP / 8; ++j) {
#pragma unroll
        for (int eo = 0; eo < 2; ++eo) {
          const int t = 8 * j + 2 * q + eo;
          const float xd = d * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xb + t * 128 + ((((k & 63) >> 3) ^ (t & 7)) << 4)));
          acc[4 * j + eo] = fmaf(1.f, h1 ? 0.f : xd, acc[4 * j + eo]);  // (static indices: acc stays in registers)
          acc[4 * j + 2 + eo] = fmaf(1.f, h1 ? xd : 0.f, acc[4 * j + 2 + eo]);
        }
      }
    }
  }
  const float s0 = hdr[r0], s1 = hdr[r0 + 8];
  fence_regs(acc);
#ifdef PO_PIPE
  // warp w's 16-row tile of k-block kb: low bytes [hh][lane][16 B], then high words [hh][lane][8 B]
  auto lda = [&](int kb, uint32_t (&Ad)[4][4]) {
    const uint32_t p = sb + kb * WKB + warp * 1536;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint4 lo = lds128(p + hh * 512 + lane * 16);
      const uint2 hi = lds64(p + 1024 + hh * 256 + lane * 8);
      dec12(lo.x, lo.y, hi.x, Ad[2 * hh]);
      dec12(lo.z, lo.w, hi.y, Ad[2 * hh + 1]);
    }
  };
  uint32_t A[2][4][4];
  MBW(bar);
  lda(0, A[0]);
#ifdef PO_PROF
  STAMP(3)
#endif
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) Mma<NP>::run(acc, A[kb & 1][kk], desc_sw128(sb + OFF_X + kb * NP * 128 + 32 * kk), 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (kb + 1 < KB) {
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");  // (k-block kb - 1 done: its A is free)
      if ((kb + 1) % (KB / NCH) == 0) MBW(bar + 8 * ((kb + 1) / (KB / NCH)));
      lda(kb + 1, A[(kb + 1) & 1]);
    }
#ifdef PO_PROF
    if (kb == 14) STAMP(5)
#endif
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fence_regs(acc);
#else
#pragma unroll 1
  for (int kb = 0; kb < KB; ++kb) {
    if (kb % (KB / NCH) == 0) MBW(bar + 8 * (kb / (KB / NCH)));
#ifdef PO_PROF
    if (kb == 0) STAMP(3)
    if (kb == 15) STAMP(5)
#endif
    // warp w's 16-row tile of this k-block: low bytes [hh][lane][16 B], then high words [hh][lane][8 B]
    const uint32_t p = sb + kb * WKB + warp * 1536;
    uint32_t A[4][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint4 lo = lds128(p + hh * 512 + lane * 16);
      const uint2 hi = lds64(p + 1024 + hh * 256 + lane * 8);
      dec12(lo.x, lo.y, hi.x, A[2 * hh]);
      dec12(lo.z, lo.w, hi.y, A[2 * hh + 1]);
    }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) Mma<NP>::run(acc, A[kk], desc_sw128(sb + OFF_X + kb * NP * 128 + 32 * kk), 1);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fence_regs(acc);
  }
#endif
#ifdef PO_NOWAIT
  for (int h = 0; h < NCH; ++h) mb_wait(bar + 8 * h, 0);
#endif
  STAMP(4)
  __nv_bfloat16* so = reinterpret_cast<__nv_bfloat16*>(smem);  // (W k-block 0: consumed)
#pragma unroll
  for (int j = 0; j < NP / 8; ++j) {
    const int t = 8 * j + 2 * q;
    so[t * 64 + r0] = __float2bfloat16_rn(acc[4 * j] * s0);
    so[(t + 1) * 64 + r0] = __float2bfloat16_rn(acc[4 * j + 1] * s0);
    so[t * 64 + r0 + 8] = __float2bfloat16_rn(acc[4 * j + 2] * s1);
    so[(t + 1) * 64 + r0 + 8] = __float2bfloat16_rn(acc[4 * j + 3] * s1);
  }
#ifdef PO_PROD
  asm volatile("bar.sync 1, 128;\n" ::: "memory");
#else
  __syncthreads();
#endif
  const int w0 = blockIdx.x * 64;
  for (int c = tid; c < m * 8; c += 128) {
    const int t = c >> 3, ch = c & 7;
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * N + w0 + ch * 8) = *reinterpret_cast<const uint4*>(so + t * 64 + ch * 8);
  }
  STAMP(6)
}

template <int NP, bool XTM>
static int launch_x(const void* blob, const void* x, void* out, int m, int N, cudaStream_t st) {
  constexpr int SM = smem_bytes<NP>();
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(o12_kernel<NP, XTM>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) return 3;
    attr = true;
  }
  CUtensorMap xm;
  if constexpr (XTM)
    if (encode_x(&xm, x, m, NP)) return 7;
  o12_kernel<NP, XTM><<<N / 64, NT, SM, st>>>(reinterpret_cast<const uint8_t*>(blob), reinterpret_cast<const uint4*>(x),
                                          reinterpret_cast<__nv_bfloat16*>(out), m, N, xm);
  return cudaGetLastError() == cudaSuccess ? 0 : 6;
}
template <int NP>
static int launch(const void* blob, const void* x, void* out, int m, int N, cudaStream_t st) {
  return m >= XTMA_M ? launch_x<NP, true>(blob, x, out, m, N, st) : launch_x<NP, false>(blob, x, out, m, N, st);
}
}  // namespace po12b

int64_t po12b_run(int64_t blob, int64_t x, int64_t out, int64_t m, int64_t N, int64_t stream) {
  auto st = reinterpret_cast<cudaStream_t>(stream);
  const void *pb = reinterpret_cast<const void*>(blob), *px = reinterpret_cast<const void*>(x);
  void* po_ = reinterpret_cast<void*>(out);
  if (m <= 8) return po12b::launch<8>(pb, px, po_, m, N, st);
  if (m <= 16) return po12b::launch<16>(pb, px, po_, m, N, st);
  if (m <= 32) return po12b::launch<32>(pb, px, po_, m, N, st);
  return 1;
}

torch::Tensor po12b_prof() {
#ifdef PO_PROF
  auto t = torch::empty({256 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), po12b::g_prof, sizeof(unsigned long long) * 256 * 8, 0, cudaMemcpyDeviceToDevice);
  return t;
#else
  return torch::empty({0});
#endif
}
""".replace("@WGMMA@", "".join(_po12_wgmma_rs_fn(n) for n in (8, 16, 32)))
PO12_CPP = "int64_t po12b_run(int64_t blob, int64_t x, int64_t out, int64_t m, int64_t N, int64_t stream);\ntorch::Tensor po12b_prof();"
PO12_EMAX = (1024 - 272) // 8


def _po12_ext_build(prof=False, nch=16):
    import os
    from torch.utils.cpp_extension import load_inline
    return load_inline(name=f"pv16_o12pxc{nch}" + ("p" if prof else ""), cpp_sources=PO12_CPP, cuda_sources=PO12_CUDA,
                       functions=["po12b_run", "po12b_prof"],
                       extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", f"-DPO_NCH={nch}"]
                       + (["-DPO_PROF"] if prof else []) + (["-Xptxas", "-v"] if os.environ.get("PG_V") else []),
                       verbose=bool(os.environ.get("PG_V")))


def _po12_pack(w, pack12):
    """[n / 64 CTAs][1 KB header | 96 KB 12-bit planes] from pack12 = _lm_pack12(w, 64), or None (no 12-bit
    form, or a CTA with more than PO12_EMAX exceptions)."""
    if pack12 is None:
        return None
    n, k = w.shape
    c = n // 64
    hdr = torch.zeros(c, 256, dtype=torch.int32, device=w.device)  # 1 KB per CTA as int32 words
    hdr[:, :64] = pack12["rowscale"].view(c, 64).view(torch.int32)
    r, col, d = pack12["exc_r"].long(), pack12["exc_c"].long(), pack12["exc_dn"].float()
    cta, rl = r // 64, r % 64
    cnt = torch.bincount(cta, minlength=c)
    if len(r) and int(cnt.max()) > PO12_EMAX:
        return None
    hdr[:, 64] = cnt.int()
    if len(r):
        order = torch.argsort(cta * 65536 + rl * 1024 + col)
        cta, rl, col, d = cta[order], rl[order], col[order], d[order]
        off = torch.zeros(c + 1, dtype=torch.int64, device=w.device)
        off[1:] = cnt.cumsum(0)
        rank = torch.arange(len(cta), device=w.device) - off[cta]
        hdr[cta, 68 + 2 * rank] = ((rl << 16) | col).int()
        hdr[cta, 69 + 2 * rank] = d.view(torch.int32)
    planes = pack12["w"].view(c, 16 * 4 * 1536)
    return torch.cat([hdr.view(torch.uint8).view(c, 1024), planes], 1).contiguous()


def _po12_run_ext(ext, blob, x, n):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = ext.po12b_run(blob.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, torch.cuda.current_stream().cuda_stream)
    return out if rc == 0 else None



_PO12_EXT = None
PO12_MMAX = 32  # o with m <= this uses the 12-bit kernel, the rest of m <= 32 the BF16 one


def _po12_ext():
    global _PO12_EXT
    if _PO12_EXT is None:
        _PO12_EXT = _po12_ext_build()
    return _PO12_EXT
# ==== end of pv16 o kernel, 12-bit W ================================================================================


# ==== pv16 o kernel (m <= 32): one wave, whole-K 64-row slices, bulk copies, wgmma =========================
def _wgmma_fn(np_):
    na = np_ // 2
    acc = ", ".join(f"%{i}" for i in range(na))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
    return f'''
__device__ __forceinline__ void wgmma_n{np_}(float (&d)[{na}], uint64_t a, uint64_t b, int acc) {{
  asm volatile(
      "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 2}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{np_}k16.f32.bf16.bf16 {{{acc}}}, %{na}, %{na + 1}, p, 1, 1, 0, 0;\\n}}\\n"
      : {outs}
      : "l"(a), "l"(b), "r"(acc));
}}
'''


PO_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace po {
constexpr int KB = 16, WKB = 64 * 128, WOFF_X = KB * WKB;  // 16 k-blocks of 64; 8 KB of W per k-block
#ifndef PO_SPLITW
#define PO_SPLITW 0
#endif
#ifndef PO_W1
#define PO_W1 0
#endif
#ifndef PO_NCH
#define PO_NCH 4
#endif
constexpr int NCH = PO_NCH, CHB = KB * WKB / NCH;  // W arrives in NCH bulk copies

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar),
               "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) | (1ull << 62);
}
#ifdef PO_PROF
__device__ unsigned long long g_prof[256 * 8];
#define STAMP(i) \
  if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); g_prof[blockIdx.x * 8 + (i)] = t_; }
#else
#define STAMP(i)
#endif
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
@WGMMA@
template <int NP> struct Mma;
template <> struct Mma<8> { static __device__ __forceinline__ void run(float (&d)[4], uint64_t a, uint64_t b, int c) { wgmma_n8(d, a, b, c); } };
template <> struct Mma<16> { static __device__ __forceinline__ void run(float (&d)[8], uint64_t a, uint64_t b, int c) { wgmma_n16(d, a, b, c); } };
template <> struct Mma<32> { static __device__ __forceinline__ void run(float (&d)[16], uint64_t a, uint64_t b, int c) { wgmma_n32(d, a, b, c); } };

template <int NP>
constexpr int smem_bytes() { return WOFF_X + NP * KB * 128 + KB * 8 + 1024; }

template <int NP>
__global__ void __launch_bounds__(128, 1) o_kernel(const uint8_t* __restrict__ wp, const uint4* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                  int m, int N) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = smem_u32(smem), bar = sb + WOFF_X + NP * KB * 128;
  const int tid = threadIdx.x;
  STAMP(0)
#if PO_SPLITW
  // warp 0 lane 0 issues the W slice at once (no x code ahead of it); warps 1-3 load x at the same time
  if (tid == 0) {
#else
  // x first (it would queue behind the W stream otherwise): token t's 16-byte chunk kc -> registers
  constexpr int PER = NP;  // NP * 128 chunks over 128 threads
  uint4 v[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int c = tid + 128 * i, t = c >> 7;
    v[i] = t < m ? x[t * 128 + (c & 127)] : make_uint4(0, 0, 0, 0);
  }
  if (tid == 0) {
#endif
#pragma unroll
    for (int h = 0; h < NCH; ++h) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar + 8 * h) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    const uint8_t* src = wp + static_cast<size_t>(blockIdx.x) * KB * WKB;
#pragma unroll
    for (int h = 0; h < NCH; ++h) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar + 8 * h), "r"(CHB) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(sb + h * CHB), "l"(src + h * CHB), "r"(CHB), "r"(bar + 8 * h) : "memory");
    }
  }
  STAMP(1)
  // B tiles: token t's k-block kb at WOFF_X + kb * NP * 128 + t * 128, 16-byte chunk c at (c ^ (t & 7)) * 16
#if PO_SPLITW
  if (tid >= 32) {
    constexpr int PER = (NP * 128 + 95) / 96;
    uint4 v[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      const int c = tid - 32 + 96 * i, t = c >> 7;
      v[i] = c < NP * 128 && t < m ? x[t * 128 + (c & 127)] : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      const int c = tid - 32 + 96 * i, t = c >> 7, kc = c & 127;
      if (c < NP * 128) *reinterpret_cast<uint4*>(smem + WOFF_X + (kc >> 3) * NP * 128 + t * 128 + (((kc & 7) ^ (t & 7)) << 4)) = v[i];
    }
  }
#else
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int c = tid + 128 * i, t = c >> 7, kc = c & 127;
    *reinterpret_cast<uint4*>(smem + WOFF_X + (kc >> 3) * NP * 128 + t * 128 + (((kc & 7) ^ (t & 7)) << 4)) = v[i];
  }
#endif
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  STAMP(2)
  float acc[NP / 2];
#pragma unroll
  for (int i = 0; i < NP / 2; ++i) acc[i] = 0.f;
  fence_regs(acc);
#pragma unroll 1
  for (int kb = 0; kb < KB; ++kb) {
    if (kb % (KB / NCH) == 0) mb_wait(bar + 8 * (kb / (KB / NCH)), 0);
#ifdef PO_PROF
    if (kb == 0) STAMP(3)
    if (kb == 7) STAMP(4)
    if (kb == 15) STAMP(5)
#endif
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      Mma<NP>::run(acc, desc_sw128(sb + kb * WKB + 32 * kk), desc_sw128(sb + WOFF_X + kb * NP * 128 + 32 * kk), kb > 0 || kk > 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#if PO_W1
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
#else
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#endif
    fence_regs(acc);
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fence_regs(acc);
  // acc[4j + e]: W row 16 warp + g (+8 for e >= 2), token 8j + 2q (+1 for odd e) -> sOut[token][row] (in W's k-block 0)
  __nv_bfloat16* so = reinterpret_cast<__nv_bfloat16*>(smem);
  const int warp = tid >> 5, g = (tid & 31) >> 2, q = tid & 3, r0 = 16 * warp + g;
#pragma unroll
  for (int j = 0; j < NP / 8; ++j) {
    const int t = 8 * j + 2 * q;
    so[t * 64 + r0] = __float2bfloat16_rn(acc[4 * j]);
    so[(t + 1) * 64 + r0] = __float2bfloat16_rn(acc[4 * j + 1]);
    so[t * 64 + r0 + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
    so[(t + 1) * 64 + r0 + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
  }
  __syncthreads();
  const int w0 = blockIdx.x * 64;
  for (int c = tid; c < m * 8; c += 128) {
    const int t = c >> 3, ch = c & 7;
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * N + w0 + ch * 8) = *reinterpret_cast<const uint4*>(so + t * 64 + ch * 8);
  }
  STAMP(6)
}

template <int NP>
static int launch(const void* wp, const void* x, void* out, int m, int N, cudaStream_t st) {
  constexpr int SM = smem_bytes<NP>();
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(o_kernel<NP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) return 3;
    attr = true;
  }
  o_kernel<NP><<<N / 64, 128, SM, st>>>(reinterpret_cast<const uint8_t*>(wp), reinterpret_cast<const uint4*>(x),
                                        reinterpret_cast<__nv_bfloat16*>(out), m, N);
  return cudaGetLastError() == cudaSuccess ? 0 : 6;
}
}  // namespace po

int64_t po_run(int64_t wp, int64_t x, int64_t out, int64_t m, int64_t N, int64_t stream) {
  auto st = reinterpret_cast<cudaStream_t>(stream);
  const void *pw = reinterpret_cast<const void*>(wp), *px = reinterpret_cast<const void*>(x);
  void* po_ = reinterpret_cast<void*>(out);
  if (m <= 8) return po::launch<8>(pw, px, po_, m, N, st);
  if (m <= 16) return po::launch<16>(pw, px, po_, m, N, st);
  if (m <= 32) return po::launch<32>(pw, px, po_, m, N, st);
  return 1;
}

torch::Tensor po_prof() {
#ifdef PO_PROF
  auto t = torch::empty({256 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), po::g_prof, sizeof(unsigned long long) * 256 * 8, 0, cudaMemcpyDeviceToDevice);
  return t;
#else
  return torch::empty({0});
#endif
}
""".replace("@WGMMA@", "".join(_wgmma_fn(n) for n in (8, 16, 32)))
PO_CPP = "int64_t po_run(int64_t wp, int64_t x, int64_t out, int64_t m, int64_t N, int64_t stream);\ntorch::Tensor po_prof();"


def _po_ext_build(prof=False, nch=16, splitw=0):
    import os
    from torch.utils.cpp_extension import load_inline
    return load_inline(name=f"pv16_o_v5c{nch}s{splitw}" + ("p" if prof else ""), cpp_sources=PO_CPP, cuda_sources=PO_CUDA, functions=["po_run", "po_prof"],
                       extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DPO_PROF"] if prof else []) + [f"-DPO_NCH={nch}", f"-DPO_SPLITW={splitw}"]
                       + (["-Xptxas", "-v"] if os.environ.get("PG_V") else []), verbose=bool(os.environ.get("PG_V")))


def _po_pack(w):
    """W [n, 1024] -> per 64-row slice, per k-block of 64: the 8 KB SWIZZLE_128B shared-memory image
    (row r's 16-byte chunk c at r * 128 + (c ^ (r & 7)) * 16)."""
    n, k = w.shape
    v = w.reshape(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)  # slice, kb, row, chunk, elem
    r = torch.arange(64, device=w.device).view(64, 1)
    c = torch.arange(8, device=w.device).view(1, 8) ^ (r & 7)
    return v[:, :, r, c, :].contiguous()


def _po_run_ext(ext, wp, x, n):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = ext.po_run(wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, torch.cuda.current_stream().cuda_stream)
    return out if rc == 0 else None



_PO_EXT = None


def _po_ext():
    global _PO_EXT
    if _PO_EXT is None:
        _PO_EXT = _po_ext_build()
    return _PO_EXT


_PO_MMAX = 32  # (v17c: at m = 32 the one-wave o kernel measured 7.33 vs 7.10 us at 1230 against v17a's path)


def _po_try(x, layer, n, st):
    wp = st.get("po")
    if layer != "o" or wp is None or x.shape[0] > _PO_MMAX or x.shape[1] != 1024 or n != wp.shape[0] * 64:
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous().clone()
    b12 = st.get("po12")
    if b12 is not None and x.shape[0] <= PO12_MMAX:  # (12-bit only where it measured ahead at 1230 MHz)
        return _po12_run_ext(_po12_ext(), b12, x, n)
    return _po_run_ext(_po_ext(), wp, x, n)
# ==== end of pv16 o kernel ==========================================================================================


# ==== l8rb: the router at m = 128 / 256, one launch ===================================================
# NCL clusters of 8 CTAs (as many as fit one per SM): cluster c owns a K range of 8 or 9 blocks of 64,
# its CTA r the 32 outputs 32r.. (their 64 W rows, per warp 8 hi rows then the same outputs' 8 lo
# rows, so hi + lo add in registers). Each stage's x tile (all m tokens x 64 k) is loaded 1/8 by each
# CTA and multicast to the 8, so x crosses L2 -> SM once in all; W too. wgmma m64nMk16 (A = W, B = x,
# both K-major with the 128-byte swizzle) into one consumer warpgroup's FP32 accumulators. The NCL K
# parts meet in out by red.global.add, after the output is zeroed in the same call (each CTA a slice,
# counted in; the last CTA to finish resets the counters), as in the rt kernel.
def _l8rb_wgmma(n):
    regs = ", ".join(f"%{i}" for i in range(n // 2))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(n // 2))
    return (f"__device__ __forceinline__ void wgmma_n{n}(float (&d)[{n // 2}], uint64_t a, uint64_t b) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f'               : {outs}\n'
            f'               : "l"(a), "l"(b));\n}}\n')


L8RB_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cstdio>

namespace l8b {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(tx) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n L8BW%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra L8BW%=;\n}"
               ::"r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void mb_arrive_cluster(uint32_t a) { asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(a) : "memory"); }
__device__ __forceinline__ int cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return (int)r; }
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ void tma2d_pf(const CUtensorMap* map, int c0, int c1) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(map), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire(const int* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) | (1ull << 62);
}
@WGMMA@
__device__ unsigned long long l8b_prof[256 * 8];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define L8BP(i) if (dbg & 32) l8b_prof[blockIdx.x * 8 + (i)] = gtime();
constexpr int CS = 8, ROWS = 64, NTH = 192;  // 4 consumer warps (one warpgroup), a producer warp, a zeroing warp

template <int MP>
__global__ void __launch_bounds__(NTH, 1) rb_kernel(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mw,
                                                    float* __restrict__ out, int* __restrict__ cnt, int nkbt, int dbg) {
  constexpr int XB = MP * 128, WB = ROWS * 128, SB = XB + WB, NST0 = (200 * 1024) / SB, NST = NST0 < 9 ? NST0 : 9, XS = MP / CS;
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ __align__(8) uint64_t full[NST], empty[NST];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r = cluster_rank(), c = blockIdx.x / CS, ncl = gridDim.x / CS;
  const int base = nkbt / ncl, extra = nkbt - base * ncl;
  const int nkb = base + (c < extra), kb0 = c * base + (c < extra ? c : extra);
  const uint32_t sb = (su32(sm) + 1023) & ~1023u;
  if (tid == 0) { L8BP(0) }
  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < NST; ++i) {
      mb_init(su32(&full[i]), 1);
      mb_init(su32(&empty[i]), CS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // every CTA's barriers are up before any multicast lands (relaxed: no wait for the prefetches)
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  if (tid == 0) { L8BP(1) }
  if (warp == 4) {
    if (lane == 0) {
#pragma unroll 1
      const int ni = (dbg >> 8) & 15;  // (experiment: at most ni blocks requested beyond the ones landed)
      for (int i = 0, st = 0, ph = 0; i < nkb; ++i) {
        if (ni && i >= ni) {
          const int pi = i - ni;
          mb_wait(su32(&full[pi % NST]), (pi / NST) & 1);
        }
        if (i >= NST) mb_wait(su32(&empty[st]), ph ^ 1);  // (the k-th refill waits for the k-th release)
        mb_expect(su32(&full[st]), SB);
        tma2d_mc(sb + st * SB + r * XS * 128, &mx, (kb0 + i) * 64, r * XS, su32(&full[st]), (uint16_t)0xFF);
        tma2d(sb + st * SB + XB, &mw, (kb0 + i) * 64, r * ROWS, su32(&full[st]));
        if (++st == NST) { st = 0; ph ^= 1; }
        if (i == NST - 1)  // the first stages are on their way: the later blocks toward L2 (the copy engine works in order)
#pragma unroll 1
          for (int q = NST; q < nkb; ++q) {
            tma2d_pf(&mw, (kb0 + q) * 64, r * ROWS);
            tma2d_pf(&mx, (kb0 + q) * 64, r * XS);
          }
      }
    }
  } else if (warp == 5) {  // zero this CTA's slice of out, then count it in (a warp of its own: the
    // fence can take microseconds while the copies stream, and must not hold up the consumers)
    const int tot4 = MP * 256 / 4, per = (tot4 + gridDim.x - 1) / gridDim.x, z0 = blockIdx.x * per;
    const int z1 = z0 + per < tot4 ? z0 + per : tot4;
#pragma unroll 1
    for (int e = z0 + lane; e < z1; e += 32) __stcg(reinterpret_cast<float4*>(out) + e, make_float4(0.f, 0.f, 0.f, 0.f));
    __syncwarp();
    if (lane == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      atomicAdd(cnt, 1);
    }
  } else {
    float acc[MP / 2];
#pragma unroll
    for (int i = 0; i < MP / 2; ++i) acc[i] = 0.f;
    fence_regs(acc);
#pragma unroll 1
    for (int i = 0, st = 0, ph = 0, pst = 0; i < nkb; ++i) {
      mb_wait(su32(&full[st]), ph);
      if (i == 0 && tid == 0) { L8BP(2) }
      const uint32_t d = sb + st * SB;
      const uint64_t dx = desc_sw128(d), dw = desc_sw128(d + XB);
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgmma_n@MP@(acc, dw + (uint64_t)(j * 2), dx + (uint64_t)(j * 2));
      wg_commit();
      wg_wait<1>();  // block i - 1 is done: release its stage in all 8 CTAs (its x went to all of them)
      if (i > 0 && tid == 0 && i - 1 + NST < nkb)
#pragma unroll
        for (int q = 0; q < CS; ++q) mb_arrive_cluster(mapa(su32(&empty[pst]), q));
      pst = st;
      if (++st == NST) { st = 0; ph ^= 1; }
    }
    wg_wait<0>();
    fence_regs(acc);
    if (tid == 0) { L8BP(3) }
    // this CTA makes no more remote arrivals (relaxed: the reds below needn't be performed before it)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    // hi + lo into a [token][32 outputs] tile (rows of 36 floats: conflict-free), over the stages
    const int g = lane >> 2, t4 = lane & 3;
    float* tl = reinterpret_cast<float*>(sm + (sb - su32(sm)));
#pragma unroll
    for (int j = 0; j < MP / 8; ++j) {
      const int tk = 8 * j + 2 * t4, oc = warp * 8 + g;
      tl[tk * 36 + oc] = acc[4 * j] + acc[4 * j + 2];
      tl[(tk + 1) * 36 + oc] = acc[4 * j + 1] + acc[4 * j + 3];
    }
    if (tid == 0) while ((int)ld_acquire(cnt) < (int)gridDim.x) __nanosleep(32);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tid == 0) { L8BP(4) }
    if (!(dbg & 1))
#pragma unroll 4
      for (int e = tid; e < MP * 8; e += 128) {  // e: (token, 4 outputs)
        const int tk = e >> 3, q = e & 7;
        const float4 v = *reinterpret_cast<const float4*>(tl + tk * 36 + 4 * q);
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(out + (size_t)tk * 256 + r * 32 + 4 * q),
                     "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
      }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tid == 0) { L8BP(5) }
    if (tid == 0 && atomicAdd(cnt + 1, 1) == (int)gridDim.x - 1) {  // the last one resets the counters
      cnt[0] = 0;
      cnt[1] = 0;
    }
  }
  if (warp != 0 && warp != 1 && warp != 2 && warp != 3) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // (peers may still arrive on this CTA's barriers until then)
}

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiled g_enc = nullptr;
inline int enc2(CUtensorMap* map, const void* p, int rows, int K, int brows) {
  if (!g_enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&g_enc, 12000, cudaEnableDefault, &q);
    if (!g_enc) return 1;
  }
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)brows}, es[2] = {1, 1};
  return g_enc(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS;
}

template <int MP>
int launch(const void* w, const void* x, float* out, int* cnt, int ncl, cudaStream_t s, int dbg) {
  constexpr int SB = MP * 128 + ROWS * 128, NST0 = (200 * 1024) / SB, NST = NST0 < 9 ? NST0 : 9, smem = NST * SB + 1024;
  auto kf = rb_kernel<MP>;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 2;
    init = true;
  }
  CUtensorMap mx, mw;
  if (enc2(&mx, x, MP, 8192, MP / CS) || enc2(&mw, w, 512, 8192, ROWS)) return 5;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ncl * CS);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  if (dbg & 8) {
    int nc = -1;
    cudaOccupancyMaxActiveClusters(&nc, kf, &cfg);
    printf("l8rb MP%d smem %d: max active clusters %d (ncl %d)\n", MP, smem, nc, ncl);
  }
  return cudaLaunchKernelEx(&cfg, kf, mx, mw, out, cnt, 128, dbg) == cudaSuccess ? 0 : 3;
}

int max_clusters() {
  auto kf = rb_kernel<256>;
  constexpr int smem = 5 * (256 * 128 + ROWS * 128) + 1024;
  cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  int nc = 0;
  if (cudaOccupancyMaxActiveClusters(&nc, kf, &cfg) != cudaSuccess) return 0;
  return nc;
}
}  // namespace l8b

int l8rb_ncl() { return l8b::max_clusters(); }
void l8rb_prof_get(int64_t dst) { cudaMemcpyFromSymbol((void*)dst, l8b::l8b_prof, sizeof(l8b::l8b_prof), 0, cudaMemcpyDeviceToDevice); }
int l8rb_run(int64_t w, int64_t x, int64_t out, int64_t cnt, int64_t m, int64_t ncl, int64_t stream, int64_t dbg) {
  cudaStream_t s = (cudaStream_t)stream;
  if (m == 256) return l8b::launch<256>((const void*)w, (const void*)x, (float*)out, (int*)cnt, (int)ncl, s, (int)dbg);
  if (m == 128) return l8b::launch<128>((const void*)w, (const void*)x, (float*)out, (int*)cnt, (int)ncl, s, (int)dbg);
  return 9;
}
"""
L8RB_SRC = (L8RB_SRC.replace("@WGMMA@", _l8rb_wgmma(256) + _l8rb_wgmma(128))
            .replace("wgmma_n@MP@(acc,", "if constexpr (MP == 256) wgmma_n256(acc,").replace(
                "dx + (uint64_t)(j * 2));\n      wg_commit();", "dx + (uint64_t)(j * 2)); else wgmma_n128(acc, dw + (uint64_t)(j * 2), dx + (uint64_t)(j * 2));\n      wg_commit();"))
L8RB_CPP = "int l8rb_ncl(); void l8rb_prof_get(int64_t dst); int l8rb_run(int64_t w, int64_t x, int64_t out, int64_t cnt, int64_t m, int64_t ncl, int64_t stream, int64_t dbg);"
_L8RB_EXT = None
_L8RB_DBG = 0  # (timing only: 1 no reds; 8 print the clusters that fit; 32 timeline stamps)
_L8RB_M = (256,)  # the m it takes


def _l8rb_ext():
    global _L8RB_EXT
    if _L8RB_EXT is None:
        from torch.utils.cpp_extension import load_inline

        _L8RB_EXT = load_inline(name="muse_l8rb_v17h", cpp_sources=L8RB_CPP, cuda_sources=L8RB_SRC, functions=["l8rb_run", "l8rb_ncl", "l8rb_prof_get"],
                                verbose=False, extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"])
    return _L8RB_EXT


def _l8rb_prepare(st):
    w = st["w"]["router"]
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    n, k = w.shape  # rows: per group of 32 outputs, per 8 of them: their 8 hi rows, then their 8 lo rows
    st["l8rb_w"] = torch.stack([hi.view(n // 8, 8, k), lo.view(n // 8, 8, k)], 1).reshape(2 * n, k).contiguous()
    st["l8rb_cnt"] = torch.zeros(32, dtype=torch.int32, device=w.device)
    ncl = min(16, _l8rb_ext().l8rb_ncl())
    st["l8rb_ncl"] = ncl if ncl >= 8 else 0


def _l8rb_try(x, layer, n, st):
    m = x.shape[0]
    if layer != "router" or m not in _L8RB_M or n != 256 or x.shape[1] != 8192 or not st.get("l8rb_ncl"):
        return None
    if not x.is_contiguous() or x.data_ptr() % 256:
        x = x.contiguous().clone()
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    err = _l8rb_ext().l8rb_run(st["l8rb_w"].data_ptr(), x.data_ptr(), out.data_ptr(), st["l8rb_cnt"].data_ptr(), m, st["l8rb_ncl"],
                               torch.cuda.current_stream().cuda_stream, _L8RB_DBG)
    return out if err == 0 else None
# ==== end of l8rb ===================================================================================


def _build_async(fns):
    """Starts each extension build in its own thread (each load_inline has its own build directory, and the nvcc runs
    overlap each other and prepare's packing); returns a join. A build that fails in its thread is redone, and raises,
    at first use."""
    import threading

    def build(f):
        try:
            f()
        except Exception:
            pass

    ts = [threading.Thread(target=build, args=(f,), daemon=True) for f in fns]
    for t in ts:
        t.start()
    return lambda: [t.join() for t in ts]


# ==== pv16 router, 8 < m <= 32: one wave of 128 CTAs (64 outputs x K / 32 each), wgmma, reds into a zeroed out ====
# pv16: the router (FP32 W [256, 8192] as BF16 hi + lo, FP32 out) at 8 < m <= 32 in one wave on 128 CTAs.
# CTA c = 4 s + g owns outputs [64 g, 64 g + 64) over the K part [256 s, 256 s + 256): its hi and lo rows there
# are one contiguous 64 KB prepare-time image (8 chunks of [64 rows][64 k], SWIZZLE_128B, hi and lo of each
# k-block next to each other), which thread 0 bulk-copies at entry in NCP copies (8 KB each by default: copies
# over ~12 KB make the zeroing warp's fence take microseconds). The 4 consumer warps load the CTA's x part by
# LDG into the swizzled B layout (tokens padded to NP = 16 / 24 / 32 with zeros), then run wgmma m64nNPk16 on
# each chunk as it lands, hi and lo into the same FP32 accumulators (the same x tile for both). The 32 K
# parts meet in out by red.global.add.v4.f32 after a shared-memory transpose. out is zeroed in the same call:
# warp 4 zeroes the CTA's slice (2m floats), fences, counts it in, and waits until every CTA has; the
# consumers wait for that before their reds, and the last CTA to finish resets the counters.
def _pr_wgmma_fn(np_):
    na = np_ // 2
    acc = ", ".join(f"%{i}" for i in range(na))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
    return f'''
__device__ __forceinline__ void wgmma_n{np_}(float (&d)[{na}], uint64_t a, uint64_t b, int acc) {{
  asm volatile(
      "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 2}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{np_}k16.f32.bf16.bf16 {{{acc}}}, %{na}, %{na + 1}, p, 1, 1, 0, 0;\\n}}\\n"
      : {outs}
      : "l"(a), "l"(b), "r"(acc));
}}
'''


PR_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace pr {
constexpr int K = 8192, NO = 256, G = NO / 64, S = 32, KS = K / S, NKB = KS / 64, NCHK = 2 * NKB, CB = 64 * 128, WB = NCHK * CB;
#ifndef PR_NCP
#define PR_NCP 8
#endif
#ifndef PR_DBG
#define PR_DBG 0
#endif
#ifndef PR_BULKRED
#define PR_BULKRED 0  // 1: each token's 64 partials go by one 256-byte cp.reduce.async.bulk .add.f32 instead of v4 reds
#endif
#ifndef PR_EPOCH
#define PR_EPOCH 0  // 1: the count never resets; each call waits for its own 128 (no final atomic)
#endif
constexpr int NCP = PR_NCP, CPB = WB / NCP, CPC = NCHK / NCP;  // NCP bulk copies of CPB bytes, CPC chunks each
constexpr int NTH = 160, SO = 68;                                // 4 consumer warps + the zeroing warp; transpose row stride

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar),
               "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) | (1ull << 62);
}
#ifdef PR_PROF
__device__ unsigned long long g_prof[128 * 8];
#define STAMP(i) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); g_prof[blockIdx.x * 8 + (i)] = t_; }
#else
#define STAMP(i) {}
#endif
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
@WGMMA@
template <int NP> struct Mma;
template <> struct Mma<8> { static __device__ __forceinline__ void run(float (&d)[4], uint64_t a, uint64_t b, int c) { wgmma_n8(d, a, b, c); } };
template <> struct Mma<16> { static __device__ __forceinline__ void run(float (&d)[8], uint64_t a, uint64_t b, int c) { wgmma_n16(d, a, b, c); } };
template <> struct Mma<24> { static __device__ __forceinline__ void run(float (&d)[12], uint64_t a, uint64_t b, int c) { wgmma_n24(d, a, b, c); } };
template <> struct Mma<64> { static __device__ __forceinline__ void run(float (&d)[32], uint64_t a, uint64_t b, int c) { wgmma_n64(d, a, b, c); } };
template <> struct Mma<128> { static __device__ __forceinline__ void run(float (&d)[64], uint64_t a, uint64_t b, int c) { wgmma_n128(d, a, b, c); } };
template <> struct Mma<32> { static __device__ __forceinline__ void run(float (&d)[16], uint64_t a, uint64_t b, int c) { wgmma_n32(d, a, b, c); } };

template <int NP> constexpr int so_off() { return WB + NKB * NP * 128; }
template <int NP> constexpr int bar_off() { return so_off<NP>() + NP * SO * 4; }
template <int NP> constexpr int smem_bytes() { return bar_off<NP>() + 8 * (NCP + 1) + 1024; }

// CL = 2 (NP > 32): the CTAs of a cluster are K parts 2j and 2j + 1 of one row group; each sums half the
// tokens' partials of both (the other's through distributed shared memory), so the global reds halve.
template <int NP, int CL>
__global__ void __launch_bounds__(NTH, 1) r_kernel(const uint8_t* __restrict__ wp, const uint4* __restrict__ x, float* __restrict__ out,
                                                  int* __restrict__ cnt, int m) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = smem_u32(smem), xs = sb + WB, bar = sb + bar_off<NP>(), zbar = bar + 8 * NCP;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x;
  const int s = CL == 1 ? cta / G : 2 * ((cta >> 1) / G) + (cta & 1), g = CL == 1 ? cta % G : (cta >> 1) % G;
  if (warp < 4) {
    if (tid == 0) STAMP(0)
    // x first (it would queue behind the W copies otherwise): token t's 16-byte chunk kc of this K part -> registers
    // (NP > 32: by cp.async straight into the B tiles, zero-filled past m)
    constexpr int PER = NP / 4;  // NP * 32 chunks over 128 threads
    uint4 v[NP <= 32 ? PER : 1];
    if constexpr (NP <= 32) {
#pragma unroll
      for (int i = 0; i < PER; ++i) {
        const int c = tid + 128 * i, t = c >> 5;
        v[i] = t < m ? x[t * (K / 8) + s * (KS / 8) + (c & 31)] : make_uint4(0, 0, 0, 0);
      }
    } else {
#pragma unroll 8
      for (int i = 0; i < PER; ++i) {
        const int c = tid + 128 * i, t = c >> 5, kc = c & 31;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     ::"r"(xs + (kc >> 3) * NP * 128 + t * 128 + (((kc & 7) ^ (t & 7)) << 4)), "l"(x + (t < m ? t : 0) * (K / 8) + s * (KS / 8) + kc),
                     "r"(t < m ? 16 : 0) : "memory");
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    if (tid == 0) {
#pragma unroll
      for (int h = 0; h < NCP; ++h) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar + 8 * h) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      const uint8_t* src = wp + static_cast<size_t>(s * G + g) * WB;
#pragma unroll
      for (int h = 0; h < NCP; ++h) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar + 8 * h), "r"(CPB) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(sb + h * CPB), "l"(src + h * CPB), "r"(CPB), "r"(bar + 8 * h) : "memory");
      }
    }
    // B tiles: token t's k-block kb at WB + kb * NP * 128 + t * 128, 16-byte chunk c at (c ^ (t & 7)) * 16
    if constexpr (NP <= 32) {
#pragma unroll
      for (int i = 0; i < PER; ++i) {
        const int c = tid + 128 * i, t = c >> 5, kc = c & 31;
        *reinterpret_cast<uint4*>(smem + WB + (kc >> 3) * NP * 128 + t * 128 + (((kc & 7) ^ (t & 7)) << 4)) = v[i];
      }
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync 1, 160;\n" ::: "memory");
    if (tid == 0) STAMP(1)
    float acc[NP / 2];
#pragma unroll
    for (int i = 0; i < NP / 2; ++i) acc[i] = 0.f;
    fence_regs(acc);
#pragma unroll 1
    for (int c = 0; c < NCHK; ++c) {
      if (c % CPC == 0) mb_wait(bar + 8 * (c / CPC), 0);
      if (c == 0 && tid == 0) STAMP(2)
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        Mma<NP>::run(acc, desc_sw128(sb + c * CB + 32 * kk), desc_sw128(xs + (c >> 1) * NP * 128 + 32 * kk), c > 0 || kk > 0);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");  // (one wait after the loop: bf16-lab H200 m=128 -0.35 us)
    fence_regs(acc);
    if (tid == 0) STAMP(3)
    // acc[4j + e]: output 16 warp + gq (+8 for e >= 2), token 8j + 2q (+1 for odd e) -> so[token][output]
    float* so = reinterpret_cast<float*>(smem + so_off<NP>());
    const int gq = lane >> 2, q = lane & 3, r0 = 16 * warp + gq;
#pragma unroll
    for (int j = 0; j < NP / 8; ++j) {
      const int t = 8 * j + 2 * q;
      so[t * SO + r0] = acc[4 * j];
      so[(t + 1) * SO + r0] = acc[4 * j + 1];
      so[t * SO + r0 + 8] = acc[4 * j + 2];
      so[(t + 1) * SO + r0 + 8] = acc[4 * j + 3];
    }
#if PR_BULKRED
    asm volatile("fence.proxy.async;\n" ::: "memory");  // so (generic writes) -> the bulk reduce's reads
#endif
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
    if constexpr (CL == 2) asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;\n" ::: "memory");
    mb_wait(zbar, 0);
    if (tid == 0) STAMP(4)
#if PR_BULKRED && !(PR_DBG & 1)
    if (tid < m) {
      asm volatile("fence.proxy.async;\n" ::: "memory");  // the zeroing (seen through the acquire) before the async-proxy reduce
      asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 256;\n"
                   ::"l"(out + static_cast<size_t>(tid) * NO + 64 * g), "r"(smem_u32(so + tid * SO)) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
#elif !(PR_DBG & 1)
    if constexpr (CL == 2) {
      const int rk = cta & 1, h = (m + 1) >> 1, t0 = rk * h, nt = rk ? m - h : h;
      uint32_t ro;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ro) : "r"(smem_u32(so)), "r"(rk ^ 1));
      for (int c = tid; c < nt * 16; c += 128) {
        const int t = t0 + (c >> 4), o4 = c & 15;
        float4 r = *reinterpret_cast<const float4*>(so + t * SO + 4 * o4), u;
        asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(ro + 4 * (t * SO + 4 * o4)));
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(out + static_cast<size_t>(t) * NO + 64 * g + 4 * o4),
                     "f"(r.x + u.x), "f"(r.y + u.y), "f"(r.z + u.z), "f"(r.w + u.w) : "memory");
      }
    } else
    for (int c = tid; c < m * 16; c += 128) {
      const int t = c >> 4, o4 = c & 15;
      const float4 r = *reinterpret_cast<const float4*>(so + t * SO + 4 * o4);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(out + static_cast<size_t>(t) * NO + 64 * g + 4 * o4),
                   "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w) : "memory");
    }
#endif
    if (tid == 0) {
      if (!PR_EPOCH && !(PR_DBG & 4) && atomicAdd(cnt + 1, 1) == (int)gridDim.x - 1) {  // every CTA is past its wait: reset for the next call
        cnt[0] = 0;
        cnt[1] = 0;
      }
      STAMP(5)
    }
    if constexpr (CL == 2) asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;\n" ::: "memory");  // (the partner reads our so)
  } else {
    // warp 4: zero this CTA's 2m floats of out, count them in, then wait for every CTA's (a warp of its own:
    // the fence can take a while under the stream, and must not hold up the consumers)
    if (lane == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(zbar) : "memory");
    asm volatile("bar.arrive 1, 160;\n" ::: "memory");
    if (lane == 0 && (PR_DBG & 2)) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(zbar) : "memory");
    if (NP > 32 && !(PR_DBG & 2)) {  // (many floats: every lane stores and fences its share)
      float2* z = reinterpret_cast<float2*>(out) + static_cast<size_t>(cta) * m;
      for (int i = lane; i < m; i += 32) z[i] = make_float2(0.f, 0.f);
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      __syncwarp();
    }
    if (lane == 0 && !(PR_DBG & 2)) {
      if constexpr (NP <= 32) {
        float2* z = reinterpret_cast<float2*>(out) + static_cast<size_t>(cta) * m;
        for (int i = 0; i < m; ++i) z[i] = make_float2(0.f, 0.f);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
      }
      // PR_EPOCH: this call's CTAs take counts [128 e, 128 e + 128) (calls run in stream order), so wait for 128 (e + 1)
      const unsigned old = atomicAdd(reinterpret_cast<unsigned*>(cnt), 1u), target = PR_EPOCH ? (old & ~127u) + 128u : gridDim.x;
      STAMP(6)
      unsigned n;
      while (true) {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(n) : "l"(cnt) : "memory");
        if ((int)(n - target) >= 0) break;
        __nanosleep(32);
      }
      STAMP(7)
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(zbar) : "memory");
    }
    if constexpr (CL == 2)  // the cluster barriers count every thread: this warp's two arrivals
      asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;\nbarrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;\n" ::: "memory");
  }
}

#ifndef PR_CL64
#define PR_CL64 1  // cluster size for NP > 32 (2: slower, +2 us at m = 128 standalone)
#endif
template <int NP>
static int launch(const void* wp, const void* x, float* out, int* cnt, int m, cudaStream_t st) {
  constexpr int SM = smem_bytes<NP>(), CL = NP > 32 ? PR_CL64 : 1;
  auto kf = r_kernel<NP, CL>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) return 3;
    attr = true;
  }
  if constexpr (CL == 1) {
    kf<<<G * S, NTH, SM, st>>>(reinterpret_cast<const uint8_t*>(wp), reinterpret_cast<const uint4*>(x), out, cnt, m);
    return cudaGetLastError() == cudaSuccess ? 0 : 6;
  } else {
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute at[1];
    cfg.gridDim = dim3(G * S);
    cfg.blockDim = dim3(NTH);
    cfg.dynamicSmemBytes = SM;
    cfg.stream = st;
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kf, reinterpret_cast<const uint8_t*>(wp), reinterpret_cast<const uint4*>(x), out, cnt, m) == cudaSuccess ? 0 : 6;
  }
}
}  // namespace pr

int64_t pr_run(int64_t wp, int64_t x, int64_t out, int64_t cnt, int64_t m, int64_t stream) {
  auto st = reinterpret_cast<cudaStream_t>(stream);
  const void *pw = reinterpret_cast<const void*>(wp), *px = reinterpret_cast<const void*>(x);
  float* po = reinterpret_cast<float*>(out);
  int* pc = reinterpret_cast<int*>(cnt);
  if (m < 1) return 1;
  if (m <= 8) return pr::launch<8>(pw, px, po, pc, m, st);
  if (m <= 16) return pr::launch<16>(pw, px, po, pc, m, st);
  if (m <= 24) return pr::launch<24>(pw, px, po, pc, m, st);
  if (m <= 32) return pr::launch<32>(pw, px, po, pc, m, st);
  if (m <= 64) return pr::launch<64>(pw, px, po, pc, m, st);
  if (m <= 128) return pr::launch<128>(pw, px, po, pc, m, st);
  return 1;
}

void pr_prof(int64_t dst) {
#ifdef PR_PROF
  cudaMemcpyFromSymbol(reinterpret_cast<void*>(dst), pr::g_prof, sizeof(unsigned long long) * 128 * 8, 0, cudaMemcpyDeviceToDevice);
#endif
}
""".replace("@WGMMA@", "".join(_pr_wgmma_fn(n) for n in (8, 16, 24, 32, 64, 128)))
PR_CPP = "int64_t pr_run(int64_t wp, int64_t x, int64_t out, int64_t cnt, int64_t m, int64_t stream);\nvoid pr_prof(int64_t dst);"


def _pr_pack(w):
    """FP32 W [256, 8192] -> BF16 hi + lo, per CTA 4 s + g (K part s of 256, outputs 64 g..) its 8 chunks
    (k-block kb, hi / lo) of [64 rows][64 k], each the SWIZZLE_128B image (row r's 16-byte chunk c at
    r * 128 + (c ^ (r & 7)) * 16)."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    v = torch.stack([hi, lo]).view(2, 4, 64, 32, 4, 8, 8).permute(3, 1, 4, 0, 2, 5, 6)  # s, g, kb, part, row, chunk, elem
    r = torch.arange(64, device=w.device).view(64, 1)
    c = torch.arange(8, device=w.device).view(1, 8) ^ (r & 7)
    return v[:, :, :, :, r, c, :].contiguous()


def _pr_run(ext, wp, x, cnt):
    m = x.shape[0]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    rc = ext.pr_run(wp.data_ptr(), x.data_ptr(), out.data_ptr(), cnt.data_ptr(), m, torch.cuda.current_stream().cuda_stream)
    return out if rc == 0 else None


_PR_EXT = None
_PR_M = (1, 128)  # router m range of this kernel


def _pr_ext():
    global _PR_EXT
    if _PR_EXT is None:
        from torch.utils.cpp_extension import load_inline

        _PR_EXT = load_inline(name="muse_pr_v7nw", cpp_sources=PR_CPP, cuda_sources=PR_CUDA, functions=["pr_run", "pr_prof"], verbose=False,
                              extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-DPR_NCP=8", "-DPR_EPOCH=1"])
    return _PR_EXT


def _pr_prepare(st):
    w = st["w"].get("router")
    if w is None or tuple(w.shape) != (256, 8192):
        return
    st["pr_w"] = _pr_pack(w)
    st["pr_cnt"] = torch.zeros(32, dtype=torch.int32, device=w.device)
    _pr_ext()


def _pr_try(x, layer, n, st):
    m = x.shape[0]
    if (layer != "router" or not _PR_M[0] <= m <= _PR_M[1] or "pr_w" not in st or n != 256 or x.shape[1] != 8192
            or x.dtype != torch.bfloat16):
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous().clone()
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    rc = _pr_ext().pr_run(st["pr_w"].data_ptr(), x.data_ptr(), out.data_ptr(), st["pr_cnt"].data_ptr(), m,
                          torch.cuda.current_stream().cuda_stream)
    return out if rc == 0 else None
# ==== end of pv16 router ====


def prepare(weights):
    import time
    t_start = time.time()  # (the lt search's budget counts from here, builds included)
    join = _build_async((_ext, _lm_ext, _po_ext, _po12_ext, _lt_ext, _l8rb_ext, _pr_ext))  # (cold: 206 s in series)
    st = {"w": {name: w.contiguous() for name, w in weights.items()}, "pk": {}}
    for name, w in st["w"].items():
        if name == "router":
            st["pk"][name] = _pack_router(w, _NT[name])
            hi = w.to(torch.bfloat16)
            st["router_hi_t"] = hi.t().contiguous()
            st["router_lo_t"] = (w - hi.float()).to(torch.bfloat16).t().contiguous()
            st["router_hilo_t"] = torch.cat([st["router_hi_t"], st["router_lo_t"]], 1).contiguous()
        else:
            st["pk"][name] = _pack_bf16(w, _NT[name])
    st["pk"]["unpooler_s"] = _pack_bf16(st["w"]["unpooler"][:UNPOOL_SLICE].contiguous(), _NT["unpooler_s"])
    st["rk"] = {}
    for key in _SKR:
        src, rw = _rows_src(st, key)
        for sk in {_SKR[key], *_SK_VARIANTS.get(key, ())}:
            for lay in {_LAYOUT, *_SK_VARIANTS.get("layouts", ())}:
                st["rk"][(key, sk, lay)] = (_pack_rows(src, rw, sk, lay), rw)
        del src
    st["ck"] = {}
    for key, cfg in [*_CT.items(), *_CT16.items()]:
        if (key, cfg) not in st["ck"]:
            w = (_router_rows(st["w"][key], cfg) if key == "router" else
                 st["w"]["unpooler"][:UNPOOL_SLICE].contiguous() if key == "unpooler_s" else st["w"][key])
            ck = st["ck"][(key, cfg)] = _pack_comp(w, *cfg, _LAYOUT)
            for nc in (8, 16):
                wt = _WT.get((*cfg, nc, int(key == "router")))
                if ck is not None and wt is not None:
                    ck[("exq", nc)] = _exq(ck, cfg[0], cfg[1], nc, wt)
    for key in _X128:
        cfg, ck = _CT16.get(key), st["ck"].get((key, _CT16.get(key)))
        if ck is not None:
            kd = _pack_comp(st["w"][key], *cfg, _LAYOUT, kstd=True)
            if kd is not None:
                st["ck"][(key, cfg, "kstd")] = kd["pk"]
    dev = weights["router"].device
    st["ws"] = torch.zeros(WS_FLOATS, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(1024, dtype=torch.int32, device=dev)
    join()
    _ext()
    _lm_prepare(st)
    wo = st["w"].get("o")
    if wo is not None and wo.shape[1] == 1024 and wo.shape[0] % 64 == 0:  # (built before the lt search: its budget absorbs the compile)
        st["po"] = _po_pack(wo)
        _po_ext()
        st["po12"] = _po12_pack(wo, _lm_pack12(wo, 64))
        if st["po12"] is not None:
            _po12_ext()
    _lt_prepare(st, lambda x, layer, n, st: _kernel_cur(x, x.shape[0], n, layer, st), t_start)
    _l8rb_prepare(st)
    # (_l8_prepare(st): the pv16 router covers its shapes)
    _pr_prepare(st)
    return st


# ==== wd: warp-direct small-m GEMV (bf16-lab, Oct 24 night) =========================================================
# Every warp streams its own short run of 16-row x 64-k weight units straight into registers (ld.global.nc, all of a
# warp's units in flight from its first instructions: no shared-memory ring, no producer, no mbarriers), decodes them
# to mma.sync A fragments and multiplies by x. K is split across the CTA's WK warps (shared-memory sum) and across the
# S CTAs of a cluster (the sums meet over DSMEM). Weights: BF16 as is, or lossless 12-bit codes (low byte + 3-bit index
# into one 8-entry high-byte table for the whole matrix + sign), values outside the table patched from a per-warp
# escape list. Idea credit: the design of Nathen Fernandes's muse-bf16-proj (MIT) small-m GEMV; this code is ours,
# except wd_dec below, adapted from it:
#   MIT License, Copyright (c) 2026 Nathen Fernandes. Permission is hereby granted, free of charge, to any person
#   obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software
#   without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute,
#   sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
#   subject to the following conditions: The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
#   KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
#   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
#   CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
#   CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
WD_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cooperative_groups.h>
#include <type_traits>
namespace wdk {
#define WDD __device__ __forceinline__
WDD int4 ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
WDD uint4 ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
WDD uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
WDD void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// (adapted from muse-bf16-proj, MIT, Copyright (c) 2026 Nathen Fernandes; notice above)
// One k16 step's 8 values: low bytes L0 (values 0-3), L1 (4-7); C: value i's table index in nibble i (bits 0-2) and
// its sign at bit (3, 19, 7, 23, 11, 27, 15, 31)[i]; T0/T1 the 8 high bytes.
WDD void wd_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t (&a)[4]) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = prmt(T0, T1, cm), hhi = prmt(T0, T1, cm >> 16);
  a[0] = prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
WDD void cvt_st(float* p, float v) { *p = v; }
WDD void cvt_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
WDD void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

// FMT 3 decode: one byte per value pair j (0-3): bits 0-2 / 7 the table index / sign of value j, bits 4-6 the index
// of value 4 + j and bit 3 the sign of value 4 + (j + 3) % 4; T0 = the base high byte in all 4 bytes (base + 7 < 128).
// (the byte-add layout follows the "decode diet" idea of muse-bf16-proj, MIT, Copyright (c) 2026 Nathen Fernandes)
WDD void wd_dec3(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t (&a)[4]) {
  uint32_t r;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(C));
  const uint32_t hl = (C & 0x87878787u) + T0, hh = (r & 0x87878787u) + T0;
  a[0] = prmt(L0, hl, 0x5140u);
  a[1] = prmt(L0, hl, 0x7362u);
  a[2] = prmt(L1, hh, 0x5140u);
  a[3] = prmt(L1, hh, 0x7362u);
}
WDD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// FMT 0: BF16 units (4 lines of 512 B); 1 / 3: 12-bit units (3 lines; two code layouts); 2: BF16 hi + lo (8 lines,
// FP32 out). MT n8 token tiles. ST units in flight per warp in registers (ST >= KU: all at entry), or with CP > 0 a
// CP-deep per-warp cp.async ring in shared memory instead. WR warps across 16-row tiles, WK across K; S CTAs of a
// cluster across K, their sums pushed to rank 0 over DSMEM (st.async + an mbarrier's transaction count).
template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int CP>
__global__ void __launch_bounds__(WR * WK * 32) wd_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                           void* __restrict__ outv, const uint32_t* __restrict__ esc,
                                                           int m, int N, int K, uint32_t T0, uint32_t T1) {
  constexpr int NL = (FMT == 1 || FMT == 3) ? 3 : FMT == 2 ? 8 : 4, NW = WR * WK, NT = NW * 32;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  using OT = typename std::conditional<FMT == 2, float, __nv_bfloat16>::type;
  OT* out = reinterpret_cast<OT*>(outv);
  constexpr int SS = CP ? 1 : (ST < KU ? ST : KU);
  constexpr int NI = WR * MT * 32;
  constexpr int RINGB = CP * NW * NL * 512;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp % WR, wk = warp / WR;
  const int GX = gridDim.x, G = GX * S * NW;
  const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  const int g = lane >> 2, t = lane & 3;
  uint32_t rank = 0;
  if (S > 1) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    if (rank == 0 && tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(&s_bar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(&s_bar)), "r"((S - 1) * NI * 16) : "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  // stream order: unit s of every warp together (s-major), lane-interleaved lines
  const int4* wq = wp + (size_t)gw * (NL * 32) + lane;
  const size_t sstr = (size_t)G * (NL * 32);
  int4 w[SS][NL];
  const uint32_t ring = smem_u32(smem) + (warp * NL * 32 + lane) * 16;  // + slot * NW * NL * 512 + l * 512
  if (CP) {
#pragma unroll
    for (int s = 0; s < CP; ++s) {
      if (s < KU) {
#pragma unroll
        for (int l = 0; l < NL; ++l)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(ring + s * NW * NL * 512 + l * 512), "l"(wq + s * sstr + l * 32) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  } else {
#pragma unroll
    for (int s = 0; s < SS; ++s)
#pragma unroll
      for (int l = 0; l < NL; ++l) w[s][l] = ldw(wq + s * sstr + l * 32);
  }
  uint32_t my_e = 0xFFFFFFFFu;
  if (C12) my_e = __ldg(esc + (size_t)gw * 32 + lane);
  const __nv_bfloat16* xb = x + (size_t)c0 * 64 + t * 16;
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
  int ep = 0;
  uint32_t nxt = C12 ? __shfl_sync(0xffffffffu, my_e, 0) : 0xFFFFFFFFu;
#pragma unroll
  for (int s = 0; s < KU; ++s) {
    const int sl = CP ? 0 : s % SS;
    uint32_t b[MT][8];
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = xb + (size_t)min(n * 8 + g, m - 1) * K + s * 64;
      const uint4 v0 = ldx(xp), v1 = ldx(xp + 8);
      b[n][0] = v0.x; b[n][1] = v0.y; b[n][2] = v0.z; b[n][3] = v0.w;
      b[n][4] = v1.x; b[n][5] = v1.y; b[n][6] = v1.z; b[n][7] = v1.w;
    }
    if (CP) {
      asm volatile("cp.async.wait_group %0;" ::"n"(CP - 1) : "memory");
#pragma unroll
      for (int l = 0; l < NL; ++l) {
        int4& v = w[0][l];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(ring + (s % CP) * NW * NL * 512 + l * 512) : "memory");
      }
      if (s + CP < KU) {
#pragma unroll
        for (int l = 0; l < NL; ++l)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(ring + (s % CP) * NW * NL * 512 + l * 512), "l"(wq + (s + CP) * sstr + l * 32) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    uint32_t A[4][4], Bl[4][4];
    if (FMT == 2) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        A[q][0] = (uint32_t)w[sl][q].x; A[q][1] = (uint32_t)w[sl][q].y; A[q][2] = (uint32_t)w[sl][q].z; A[q][3] = (uint32_t)w[sl][q].w;
        Bl[q][0] = (uint32_t)w[sl][4 + q].x; Bl[q][1] = (uint32_t)w[sl][4 + q].y; Bl[q][2] = (uint32_t)w[sl][4 + q].z; Bl[q][3] = (uint32_t)w[sl][4 + q].w;
      }
    } else if (FMT == 0) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        A[q][0] = (uint32_t)w[sl][q].x; A[q][1] = (uint32_t)w[sl][q].y; A[q][2] = (uint32_t)w[sl][q].z; A[q][3] = (uint32_t)w[sl][q].w;
      }
    } else {
      if (FMT == 1) {
        wd_dec(w[sl][0].x, w[sl][0].y, w[sl][2].x, T0, T1, A[0]);
        wd_dec(w[sl][0].z, w[sl][0].w, w[sl][2].y, T0, T1, A[1]);
        wd_dec(w[sl][1].x, w[sl][1].y, w[sl][2].z, T0, T1, A[2]);
        wd_dec(w[sl][1].z, w[sl][1].w, w[sl][2].w, T0, T1, A[3]);
      } else {
        wd_dec3(w[sl][0].x, w[sl][0].y, w[sl][2].x, T0, A[0]);
        wd_dec3(w[sl][0].z, w[sl][0].w, w[sl][2].y, T0, A[1]);
        wd_dec3(w[sl][1].x, w[sl][1].y, w[sl][2].z, T0, A[2]);
        wd_dec3(w[sl][1].z, w[sl][1].w, w[sl][2].w, T0, A[3]);
      }
      while ((nxt >> 20) == (uint32_t)s) {  // escapes of unit s: lane, register, half, 7-bit XOR of the high byte
        if (lane == (int)((nxt >> 15) & 31u)) {
          const uint32_t r = (nxt >> 11) & 15u, xr = (nxt & 0x7Fu) << (8 + 16 * ((nxt >> 10) & 1u));
#pragma unroll
          for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int j = 0; j < 4; ++j)
              if (r == (uint32_t)(4 * q + j)) A[q][j] ^= xr;
        }
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
      }
    }
    if (!CP && SS < KU && s + SS < KU) {
#pragma unroll
      for (int l = 0; l < NL; ++l) w[sl][l] = ldw(wq + (s + SS) * sstr + l * 32);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        mma(acc[n], A[q][0], A[q][1], A[q][2], A[q][3], b[n][2 * q], b[n][2 * q + 1]);
        if (FMT == 2) mma(acc[n], Bl[q][0], Bl[q][1], Bl[q][2], Bl[q][3], b[n][2 * q], b[n][2 * q + 1]);
      }
  }
  // acc[n]: (row g, token 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1) of the warp's tile, tokens n * 8 + ..
  float4* part = reinterpret_cast<float4*>(smem + RINGB);
  auto emit = [&](int idx, float4 v) {
    const int ln = idx & 31, n = (idx >> 5) % MT, tl = blockIdx.x * WR + idx / (32 * MT);
    const int tk = n * 8 + 2 * (ln & 3), row = tl * 16 + (ln >> 2);
    if (tk < m) { cvt_st(out + (size_t)tk * N + row, v.x); cvt_st(out + (size_t)tk * N + row + 8, v.z); }
    if (tk + 1 < m) { cvt_st(out + (size_t)(tk + 1) * N + row, v.y); cvt_st(out + (size_t)(tk + 1) * N + row + 8, v.w); }
  };
  if (WK == 1 && S == 1) {
#pragma unroll
    for (int n = 0; n < MT; ++n) emit((wr * MT + n) * 32 + lane, make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]));
    return;
  }
  if (CP) asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
  for (int n = 0; n < MT; ++n) part[(wk * WR * MT + wr * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  __syncthreads();
  if (S == 1) {
    for (int idx = tid; idx < NI; idx += NT) {
      float4 v = part[idx];
#pragma unroll
      for (int p = 1; p < WK; ++p) add4(v, part[p * NI + idx]);
      emit(idx, v);
    }
    return;
  }
  // cluster: rank r > 0 pushes its CTA sum into rank 0's recv[r - 1]; rank 0 adds them to its own
  float4* recv = part + WK * NI;
  if (rank != 0) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // (rank 0's barrier is initialized)
  const uint32_t rbar = [&] { uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(d) : "r"(smem_u32(&s_bar))); return d; }();
  for (int idx = tid; idx < NI; idx += NT) {
    float4 v = part[idx];
#pragma unroll
    for (int p = 1; p < WK; ++p) add4(v, part[p * NI + idx]);
    if (rank != 0) {
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(smem_u32(recv + (rank - 1) * NI + idx)));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
    } else {
      part[idx] = v;
    }
  }
  if (rank != 0) return;
  {
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                   : "=r"(ok) : "r"(smem_u32(&s_bar)) : "memory");
  }
  __syncthreads();  // (part[idx] of the other threads)
  for (int idx = tid; idx < NI; idx += NT) {
    float4 v = part[idx];
#pragma unroll
    for (int q = 0; q < S - 1; ++q) add4(v, recv[q * NI + idx]);
    emit(idx, v);
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // (pairs rank 0's arrive; the others never wait twice)
}

template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int CP>
int wd_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int64_t t01, int64_t stream) {
  auto kern = wd_kernel<FMT, MT, ST, WR, WK, KU, S, CP>;
  constexpr int NW = WR * WK, NI = WR * MT * 32, NL = (FMT == 1 || FMT == 3) ? 3 : FMT == 2 ? 8 : 4;
  if (N % (WR * 16) || (int64_t)S * WK * KU * 64 != K || m < 1 || m > MT * 8) return -1;
  const size_t sm = (size_t)CP * NW * NL * 512 + (size_t)(WK * NI + (S > 1 ? (S - 1) * NI : 0)) * 16;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
    if (S > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / (WR * 16), S, 1);
  lc.blockDim = dim3(NW * 32, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (S > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = S; at[0].val.clusterDim.z = 1;
    lc.attrs = at; lc.numAttrs = 1;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
}  // namespace wdk
int wd_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int64_t t01, int64_t stream) {
  switch (inst) {
// @WDCASES@
    default: return -99;
  }
}
"""
WD_CPP = "int wd_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int64_t t01, int64_t stream);"

# configs: name -> (layer, m bucket, (FMT, MT, ST, WR, WK, KU, S))
WD_CFGS = {}
_WD_EXT = None
_WD_INST = []
_WD_SIGN = (3, 19, 7, 23, 11, 27, 15, 31)


def _wd_ext():
    global _WD_EXT
    if _WD_EXT is None:
        from torch.utils.cpp_extension import load_inline
        insts = sorted({c for (_, _, c) in WD_CFGS.values()})
        _WD_INST[:] = insts
        cases = "".join(f"    case {i}: return wdk::wd_launch_t<{', '.join(map(str, c))}>(wp, x, out, esc, m, N, K, t01, stream);\n"
                        for i, c in enumerate(insts))
        _WD_EXT = load_inline(name="lab_wd_" + str(abs(hash(tuple(insts))) % 10**8), cpp_sources=WD_CPP,
                              cuda_sources=WD_CUDA.replace("// @WDCASES@\n", cases), functions=["wd_launch"],
                              extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _WD_EXT


def _wd_units(w):
    """BF16 [n, k] -> int64 [n/16 tiles, k/64 units, 32 lanes, 4 steps q, 8 values] of 16-bit patterns: lane (g, t),
    step q, value i = 2 r + h: row g + 8 (r & 1), k 16 t + 4 q + 2 (r >> 1) + h."""
    n, k = w.shape
    b = w.contiguous().view(torch.int16).long() & 0xFFFF
    # [tile, rr(2), g(8), unit, t(4), q(4), kr(2), h(2)] -> [tile, unit, g, t, q, kr, rr, h]
    v = b.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 4, 8)


def _wd_pack(w, cfg):
    """Stream-ordered units for one config (+ escape lists and the decode table), or None."""
    fmt, mt, st, wr, wk, ku, s = cfg[:7]
    n, k = w.shape
    if n % (16 * wr) or k != s * wk * ku * 64:
        return None
    u = _wd_units(w) if fmt != 2 else None  # [R, C, 32, 4, 8]
    R, C = n // 16, k // 64
    dev = w.device
    esc = None
    t01 = 0
    if fmt == 2:
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        parts = []
        for v in (_wd_units(hi), _wd_units(lo)):
            d = v.permute(0, 1, 3, 2, 4).contiguous()
            parts.append(torch.where(d >= 32768, d - 65536, d).to(torch.int16).view(torch.uint8).view(R, C, 4 * 512))
        data = torch.cat(parts, 2).contiguous()
    elif fmt == 0:
        # line q = step q's 4 registers (8 values) per lane: [R, C, 4 lines, 32 lanes, 8 values]
        data = u.permute(0, 1, 3, 2, 4).contiguous()
        data = torch.where(data >= 32768, data - 65536, data).to(torch.int16).view(torch.uint8).view(R, C, 4 * 512)
    else:
        lo, sg, eh = u & 0xFF, u >> 15, (u >> 8) & 0x7F
        hist = torch.bincount(eh.flatten(), minlength=128).cpu()
        base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
        d = eh - base
        inw = (d >= 0) & (d < 8)
        d = torch.where(inw, d, torch.zeros_like(d))
        sh_d = (torch.arange(8, device=dev) * 4).long()
        sh_s = torch.tensor(_WD_SIGN, device=dev).long()
        if fmt == 3:
            if base > 120:
                return None
            j4 = torch.arange(4, device=dev).long()
            code = ((d[..., :4] << (8 * j4)) | (sg[..., :4] << (8 * j4 + 7)) | (d[..., 4:] << (8 * j4 + 4))
                    | (sg[..., 4:] << (8 * ((j4 + 1) % 4) + 3))).sum(-1)
        else:
            code = ((d << sh_d) | (sg << sh_s)).sum(-1)  # [R, C, 32, 4]
        code = torch.where(code >= 2**31, code - 2**32, code).to(torch.int32)
        lob = lo.to(torch.uint8)  # [R, C, 32, 4 q, 8]
        line0 = lob[:, :, :, 0:2].reshape(R, C, 32, 16)  # steps 0, 1
        line1 = lob[:, :, :, 2:4].reshape(R, C, 32, 16)
        line2 = code.contiguous().view(torch.uint8).view(R, C, 32, 16)
        data = torch.stack([line0, line1, line2], 2).reshape(R, C, 1536).contiguous()
        # exactness: decode back
        hb = torch.where(inw, base + d, torch.full_like(d, base))
        dec = (sg << 15) | (hb << 8) | lo
        er, ec, el, eq, ei = (~inw).nonzero().unbind(1)
        xor7 = eh[er, ec, el, eq, ei] ^ base
        dec[er, ec, el, eq, ei] ^= xor7 << 8
        if not torch.equal(dec, u):
            return None
        t0 = sum((base + i) << (8 * i) for i in range(4)) if fmt == 1 else base * 0x01010101
        t1 = sum((base + 4 + i) << (8 * i) for i in range(4)) if fmt == 1 else 0
        t01 = t0 | (t1 << 32)
        if t01 >= 2**63:
            t01 -= 2**64
        esc = (er, ec, el, eq, ei, xor7)
    # warps: gw = (by * GX + bx) * NW + warp; warp = wkk * WR + wrr; tile = bx * WR + wrr; unit c = (by * WK + wkk) * KU + s
    GX = R // wr
    NW = wr * wk
    G = GX * s * NW
    gw = torch.arange(G, device=dev)
    cta, warp = gw // NW, gw % NW
    by, bx = cta // GX, cta % GX
    wrr, wkk = warp % wr, warp // wr
    tl = bx * wr + wrr
    ss = torch.arange(ku, device=dev).view(ku, 1)
    cc = (by * wk + wkk).view(1, G) * ku + ss  # [ku, G]
    idx = (tl.view(1, G) * C + cc).reshape(-1)
    B = data.shape[-1]
    wpk = data.view(R * C, B)[idx].contiguous()  # [ku, G, B]: s-major
    escl = torch.full((G, 32), -1, dtype=torch.int32, device=dev)
    if esc is not None and esc[0].numel():
        er, ec, el, eq, ei, xor7 = esc
        e_bx, e_wr = er // wr, er % wr
        e_by, rem = ec // (wk * ku), ec % (wk * ku)
        e_wk, e_s = rem // ku, rem % ku
        e_gw = (e_by * GX + e_bx) * NW + e_wk * wr + e_wr
        reg = eq * 4 + (ei >> 1)
        ent = (e_s << 20) | (el << 15) | (reg << 11) | ((ei & 1) << 10) | xor7
        order = torch.argsort(e_gw * (1 << 32) + ent)
        e_gw, ent = e_gw[order], ent[order]
        cnt = torch.bincount(e_gw, minlength=G)
        if int(cnt.max()) > 31:
            return None
        off = torch.zeros(G + 1, dtype=torch.long, device=dev)
        off[1:] = cnt.cumsum(0)
        rank = torch.arange(len(e_gw), device=dev) - off[e_gw]
        escl[e_gw, rank] = ent.int()
    return dict(wp=wpk, esc=escl, t01=t01, cfg=cfg, n=n, k=k)


def _wd_run(pk, x, n):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.float32 if pk["cfg"][0] == 2 else torch.bfloat16, device=x.device)
    rc = _wd_ext().wd_launch(_WD_INST.index(pk["cfg"]), pk["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), pk["esc"].data_ptr(),
                             m, n, x.shape[1], pk["t01"], torch.cuda.current_stream().cuda_stream)
    return out if rc == 0 else None
# ==== end of wd ======================================================================================================

WD_CFGS_L = [('o', 1, (3, 1, 2, 1, 8, 2, 1, 0)), ('o', 8, (1, 1, 2, 1, 8, 2, 1, 0)), ('o', 16, (3, 2, 2, 2, 4, 4, 1, 0)), ('pooler', 1, (3, 1, 1, 1, 16, 8, 1, 0)), ('pooler', 8, (3, 1, 2, 1, 16, 8, 1, 0)), ('unpooler', 1, (1, 1, 2, 1, 8, 2, 4, 0)), ('unpooler', 8, (3, 1, 2, 1, 16, 2, 2, 0))]
WD_CFGS = {i: c for i, c in enumerate(WD_CFGS_L)}
_WDSEL = {'o1': 0, 'o8': 1, 'o16': 2, 'pooler1': 3, 'pooler8': 4, 'unpooler1': 5, 'unpooler8': 6}


def _wd_prepare(weights, st):
    import time
    t0 = time.time()
    st["wd"] = {}
    for i, (layer, m, cfg) in WD_CFGS.items():
        w = weights[layer]
        if layer == "unpooler" and m <= 8:
            w = w[:1024]
        try:
            pk = _wd_pack(w, cfg)
        except Exception as ex:
            print(f"WD pack {layer} {m} {cfg} failed: {ex}", flush=True)
            pk = None
        if pk is not None:
            st["wd"][i] = pk
    _wd_ext()
    print(f"WD prepared {len(st['wd'])}/{len(WD_CFGS)} configs in {time.time() - t0:.0f}s", flush=True)


def _wd_try(x, layer, n, st):
    m = x.shape[0]
    i = _WDSEL.get(layer + str(m), -1)
    if i < 0 or "wd" not in st or i not in st["wd"]:
        return None
    pk = st["wd"][i]
    if pk["n"] != n or pk["k"] != x.shape[1] or m > 8 * pk["cfg"][1]:
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous().clone()
    return _wd_run(pk, x, n)


def kernel_fn(data, st):
    _o = _wd_try(data["x"], data["config"]["layer"], data["config"]["n"], st)
    if _o is not None:
        return _o
    x, cfg = data["x"], data["config"]
    out = _pr_try(x, cfg["layer"], cfg["n"], st)
    if out is not None:
        return out
    out = _l8_try(x, cfg["layer"], cfg["n"], st)
    if out is not None:
        return out
    out = _l8rb_try(x, cfg["layer"], cfg["n"], st)
    if out is not None:
        return out
    out = _po_try(x, cfg["layer"], cfg["n"], st)
    if out is not None:
        return out
    out = _lt_try(x, cfg["layer"], cfg["n"], st)
    if out is not None:
        return out
    return _kernel_cur(x, cfg["m"], cfg["n"], cfg["layer"], st)


def _kernel_cur(x, m, n, layer, st):
    if 1 <= m <= MAX_M:
        key = "unpooler_s" if layer == "unpooler" and n == UNPOOL_SLICE else layer
        if not x.is_contiguous() or x.data_ptr() % 16:
            x = x.contiguous().clone()
        router = layer == "router"
        out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16, device=x.device)
        bucket = 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32
        mode = {1: _MODE1, 8: _MODE, 16: _MODE16, 32: _MODE32}[bucket][key]
        if mode == 2:
            pk, rw = st["rk"][(key, _SKR[key], _LAYOUT)]
            _ext().rows(pk.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, x.shape[1], rw, n // RCTAS, _SKR[key],
                        _LAYOUT, int(router) | (_PFK.get((bucket, key), _PF) << 1), RCTAS,
                        0 if _PROF is None else _PROF.data_ptr(),
                        torch.cuda.current_stream().cuda_stream)
            return out
        cfg = (_CT if mode == 3 else _CT16 if mode == 4 else {}).get(key)
        ck = st["ck"].get((key, cfg))
        if ck is not None and (m * (16 * cfg[0] + cfg[1]) // (4 if router else 2)) % cfg[3] == 0:
            t, ex, sk, cs = cfg
            rows = 2 * n if router else n  # (the router's hi and lo rows)
            nc = _NC.get((key, cfg), 16)
            eq = ck.get(("exq", nc))
            if eq is None:  # (packs made outside prepare, e.g. by tests)
                eq = ck[("exq", nc)] = _exq(ck, t, ex, nc, _WT[(*cfg, nc, int(router))])
            xt = key in _XT.get(bucket, ())
            pkx = st["ck"].get((key, cfg, "kstd")) if xt and key in _X128 else None
            _ext().comp((ck["pk"] if pkx is None else pkx).data_ptr(), x.data_ptr(), out.data_ptr(), ck["rowscale"].data_ptr(),
                        eq["exq"].data_ptr(), eq["off"].data_ptr(), eq["rk"].data_ptr(), eq["a"].data_ptr(), m, n,
                        x.shape[1], t, ex, sk, cs, nc, (_NSX or _ST[bucket].get(key, 0)) | (_PFK.get((bucket, key), _PF) << 9) | ((_DBG | (8 + 32 * (key in _EARLY) + 1024 * (pkx is not None) if xt else 0)
                                                                                                                         | (64 if (bucket, key) in _FE and (t, ex, sk, cs, nc) in _FC and eq["n_rest"] == 0 else 0)
                                                                                                                         | (16 if _TPON and key in _TPE.get(bucket, ()) else 0)) << 13),
                        int(router), _LAYOUT,
                        rows // (16 * t + ex) * cs,
                        (0 if _PROF is None else _PROF.data_ptr()) | _FLAGS, torch.cuda.current_stream().cuda_stream)
            return out
        if mode == 0 or mode >= 3:
            return _cublas(x, layer, n, st)
        _ext().run(st["pk"][key].data_ptr(), x.data_ptr(), out.data_ptr(), st["ws"].data_ptr(), st["cnt"].data_ptr(),
                   m, n, x.shape[1], _NT[key], int(router), _SU[key], int(_SU[key] * (16 if router else 32) * 2 >= _XBULK), _FLAGS,
                   0 if _PROF is None else _PROF.data_ptr(), torch.cuda.current_stream().cuda_stream)
        return out
    return _large_cur(x, layer, n, st)


def _large_cur(x, layer, n, st):
    out = _lm_try(x, layer, n, st)
    if out is not None:
        return out
    return _cublas(x, layer, n, st)


def _cublas(x, layer, n, st):
    if layer != "router":
        return x @ st["w"][layer][:n].T
    # one GEMM against [hi | lo] (N = 512, FP32 out), then hi + lo
    r = torch.mm(x, st["router_hilo_t"], out_dtype=torch.float32)
    return torch.add(r[:, :256], r[:, 256:])


_wd_base_prepare = prepare


def prepare(weights):
    st = _wd_base_prepare(weights)
    _wd_prepare(weights, st)
    return st


# ==== wd2 (wd v3): warp-direct small-m GEMV (bf16-lab, Oct 24 night) =========================================================
# Every warp streams its own short run of 16-row x 64-k weight units straight into registers (ld.global.nc, all of a
# warp's units in flight from its first instructions: no shared-memory ring, no producer, no mbarriers), decodes them
# to mma.sync A fragments and multiplies by x. K is split across the CTA's WK warps (shared-memory sum) and across the
# S CTAs of a cluster (the sums meet over DSMEM). Weights: BF16 as is, or lossless 12-bit codes (low byte + 3-bit index
# into one 8-entry high-byte table for the whole matrix + sign), values outside the table patched from a per-warp
# escape list. Idea credit: the design of Nathen Fernandes's muse-bf16-proj (MIT) small-m GEMV; this code is ours,
# except wd_dec below, adapted from it:
#   MIT License, Copyright (c) 2026 Nathen Fernandes. Permission is hereby granted, free of charge, to any person
#   obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software
#   without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute,
#   sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
#   subject to the following conditions: The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
#   KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
#   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
#   CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
#   CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
WD2_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cooperative_groups.h>
#include <type_traits>
namespace wdk2 {
#define WDD __device__ __forceinline__
WDD int4 ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
WDD uint4 ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
WDD uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
WDD void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// (adapted from muse-bf16-proj, MIT, Copyright (c) 2026 Nathen Fernandes; notice above)
// One k16 step's 8 values: low bytes L0 (values 0-3), L1 (4-7); C: value i's table index in nibble i (bits 0-2) and
// its sign at bit (3, 19, 7, 23, 11, 27, 15, 31)[i]; T0/T1 the 8 high bytes.
WDD void wd_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t (&a)[4]) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = prmt(T0, T1, cm), hhi = prmt(T0, T1, cm >> 16);
  a[0] = prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
WDD void cvt_st(float* p, float v) { *p = v; }
WDD void cvt_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
WDD void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

// FMT 3 decode: one byte per value pair j (0-3): bits 0-2 / 7 the table index / sign of value j, bits 4-6 the index
// of value 4 + j and bit 3 the sign of value 4 + (j + 3) % 4; T0 = the base high byte in all 4 bytes (base + 7 < 128).
// (the byte-add layout follows the "decode diet" idea of muse-bf16-proj, MIT, Copyright (c) 2026 Nathen Fernandes)
WDD void wd_dec3(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t (&a)[4]) {
  uint32_t r;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(C));
  const uint32_t hl = (C & 0x87878787u) + T0, hh = (r & 0x87878787u) + T0;
  a[0] = prmt(L0, hl, 0x5140u);
  a[1] = prmt(L0, hl, 0x7362u);
  a[2] = prmt(L1, hh, 0x5140u);
  a[3] = prmt(L1, hh, 0x7362u);
}
#ifndef WD_XD
#define WD_XD 2
#endif
WDD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// FMT 0: BF16 units (4 lines of 512 B); 1 / 3: 12-bit units (3 lines; two code layouts); 2: BF16 hi + lo (8 lines,
// FP32 out). MT n8 token tiles. ST units in flight per warp in registers (ST >= KU: all at entry), or with CP > 0 a
// CP-deep per-warp cp.async ring in shared memory instead. WR warps across 16-row tiles, WK across K; S CTAs of a
// cluster across K, their sums pushed to rank 0 over DSMEM (st.async + an mbarrier's transaction count).
template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int CP, int XP>
__global__ void __launch_bounds__(WR * WK * 32, (XP >= 0 && WR * WK <= 8 ? 2 : 1)) wd2_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                           void* __restrict__ outv, const uint32_t* __restrict__ esc,
                                                           int m, int N, int K, uint32_t T0, uint32_t T1) {
  constexpr int NL = (FMT == 1 || FMT == 3) ? 3 : FMT == 2 ? 8 : 4, NW = WR * WK, NT = NW * 32;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  using OT = typename std::conditional<FMT == 2, float, __nv_bfloat16>::type;
  OT* out = reinterpret_cast<OT*>(outv);
  constexpr int SS = CP ? 1 : (ST < KU ? ST : KU);
  constexpr int NI = WR * MT * 32;
  constexpr int RINGB = CP * NW * NL * 512;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp % WR, wk = warp / WR;
  const int GX = gridDim.x, G = GX * S * NW;
  const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  const int g = lane >> 2, t = lane & 3;
  uint32_t rank = 0;
  if (S > 1) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    if (rank == 0 && tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(&s_bar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(&s_bar)), "r"((S - 1) * NI * 16) : "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  // stream order: unit s of every warp together (s-major), lane-interleaved lines
  const int4* wq = wp + (size_t)gw * (NL * 32) + lane;
  const size_t sstr = (size_t)G * (NL * 32);
  int4 w[SS][NL];
  const uint32_t ring = smem_u32(smem) + (warp * NL * 32 + lane) * 16;  // + slot * NW * NL * 512 + l * 512
  if (CP) {
#pragma unroll
    for (int s = 0; s < CP; ++s) {
      if (s < KU) {
#pragma unroll
        for (int l = 0; l < NL; ++l)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(ring + s * NW * NL * 512 + l * 512), "l"(wq + s * sstr + l * 32) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  } else {
#pragma unroll
    for (int s = 0; s < SS; ++s)
#pragma unroll
      for (int l = 0; l < NL; ++l) w[s][l] = ldw(wq + s * sstr + l * 32);
  }
  uint32_t my_e = 0xFFFFFFFFu;
  if (C12) my_e = __ldg(esc + (size_t)gw * 32 + lane);
  const __nv_bfloat16* xb = x + (size_t)c0 * 64 + t * 16;
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
  int ep = 0;
  uint32_t nxt = C12 ? __shfl_sync(0xffffffffu, my_e, 0) : 0xFFFFFFFFu;
  // x: XD units ahead in registers (an L2 round trip per unit otherwise)
  constexpr int XD0 = XP > 0 ? XP : XP < 0 ? 1 : WD_XD, XD = KU < XD0 ? KU : XD0;  // (XP < 0: no prefetch)
  uint4 xv[XD][MT][2];
  auto ldxu = [&](int slot, int s) {
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = xb + (size_t)min(n * 8 + g, m - 1) * K + s * 64;
      xv[slot][n][0] = ldx(xp); xv[slot][n][1] = ldx(xp + 8);
    }
  };
  if (XP >= 0) {
#pragma unroll
    for (int s = 0; s < XD; ++s) ldxu(s, s);
  }
#pragma unroll
  for (int s = 0; s < KU; ++s) {
    const int sl = CP ? 0 : s % SS;
    uint32_t b[MT][8];
    if (XP < 0) ldxu(0, s);
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const uint4 v0 = xv[s % XD][n][0], v1 = xv[s % XD][n][1];
      b[n][0] = v0.x; b[n][1] = v0.y; b[n][2] = v0.z; b[n][3] = v0.w;
      b[n][4] = v1.x; b[n][5] = v1.y; b[n][6] = v1.z; b[n][7] = v1.w;
    }
    if (XP >= 0 && s + XD < KU) ldxu(s % XD, s + XD);
    if (CP) {
      asm volatile("cp.async.wait_group %0;" ::"n"(CP - 1) : "memory");
#pragma unroll
      for (int l = 0; l < NL; ++l) {
        int4& v = w[0][l];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(ring + (s % CP) * NW * NL * 512 + l * 512) : "memory");
      }
      if (s + CP < KU) {
#pragma unroll
        for (int l = 0; l < NL; ++l)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(ring + (s % CP) * NW * NL * 512 + l * 512), "l"(wq + (s + CP) * sstr + l * 32) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    uint32_t A[4][4], Bl[4][4];
    if (FMT == 2) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        A[q][0] = (uint32_t)w[sl][q].x; A[q][1] = (uint32_t)w[sl][q].y; A[q][2] = (uint32_t)w[sl][q].z; A[q][3] = (uint32_t)w[sl][q].w;
        Bl[q][0] = (uint32_t)w[sl][4 + q].x; Bl[q][1] = (uint32_t)w[sl][4 + q].y; Bl[q][2] = (uint32_t)w[sl][4 + q].z; Bl[q][3] = (uint32_t)w[sl][4 + q].w;
      }
    } else if (FMT == 0) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        A[q][0] = (uint32_t)w[sl][q].x; A[q][1] = (uint32_t)w[sl][q].y; A[q][2] = (uint32_t)w[sl][q].z; A[q][3] = (uint32_t)w[sl][q].w;
      }
    } else {
      if (FMT == 1) {
        wd_dec(w[sl][0].x, w[sl][0].y, w[sl][2].x, T0, T1, A[0]);
        wd_dec(w[sl][0].z, w[sl][0].w, w[sl][2].y, T0, T1, A[1]);
        wd_dec(w[sl][1].x, w[sl][1].y, w[sl][2].z, T0, T1, A[2]);
        wd_dec(w[sl][1].z, w[sl][1].w, w[sl][2].w, T0, T1, A[3]);
      } else {
        wd_dec3(w[sl][0].x, w[sl][0].y, w[sl][2].x, T0, A[0]);
        wd_dec3(w[sl][0].z, w[sl][0].w, w[sl][2].y, T0, A[1]);
        wd_dec3(w[sl][1].x, w[sl][1].y, w[sl][2].z, T0, A[2]);
        wd_dec3(w[sl][1].z, w[sl][1].w, w[sl][2].w, T0, A[3]);
      }
      while ((nxt >> 20) == (uint32_t)s) {  // escapes of unit s: lane, register, half, 7-bit XOR of the high byte
        if (lane == (int)((nxt >> 15) & 31u)) {
          const uint32_t r = (nxt >> 11) & 15u, xr = (nxt & 0x7Fu) << (8 + 16 * ((nxt >> 10) & 1u));
#pragma unroll
          for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int j = 0; j < 4; ++j)
              if (r == (uint32_t)(4 * q + j)) A[q][j] ^= xr;
        }
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
      }
    }
    if (!CP && SS < KU && s + SS < KU) {
#pragma unroll
      for (int l = 0; l < NL; ++l) w[sl][l] = ldw(wq + (s + SS) * sstr + l * 32);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        mma(acc[n], A[q][0], A[q][1], A[q][2], A[q][3], b[n][2 * q], b[n][2 * q + 1]);
        if (FMT == 2) mma(acc[n], Bl[q][0], Bl[q][1], Bl[q][2], Bl[q][3], b[n][2 * q], b[n][2 * q + 1]);
      }
  }
  // acc[n]: (row g, token 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1) of the warp's tile, tokens n * 8 + ..
  float4* part = reinterpret_cast<float4*>(smem + RINGB);
  auto emit = [&](int idx, float4 v) {
    const int ln = idx & 31, n = (idx >> 5) % MT, tl = blockIdx.x * WR + idx / (32 * MT);
    const int tk = n * 8 + 2 * (ln & 3), row = tl * 16 + (ln >> 2);
    if (tk < m) { cvt_st(out + (size_t)tk * N + row, v.x); cvt_st(out + (size_t)tk * N + row + 8, v.z); }
    if (tk + 1 < m) { cvt_st(out + (size_t)(tk + 1) * N + row, v.y); cvt_st(out + (size_t)(tk + 1) * N + row + 8, v.w); }
  };
  if (WK == 1 && S == 1) {
#pragma unroll
    for (int n = 0; n < MT; ++n) emit((wr * MT + n) * 32 + lane, make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]));
    return;
  }
  if (CP) asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
  for (int n = 0; n < MT; ++n) part[(wk * WR * MT + wr * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  __syncthreads();
  if (S == 1) {
    for (int idx = tid; idx < NI; idx += NT) {
      float4 v = part[idx];
#pragma unroll
      for (int p = 1; p < WK; ++p) add4(v, part[p * NI + idx]);
      emit(idx, v);
    }
    return;
  }
  // cluster: rank r > 0 pushes its CTA sum into rank 0's recv[r - 1]; rank 0 adds them to its own
  float4* recv = part + WK * NI;
  if (rank != 0) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // (rank 0's barrier is initialized)
  const uint32_t rbar = [&] { uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(d) : "r"(smem_u32(&s_bar))); return d; }();
  for (int idx = tid; idx < NI; idx += NT) {
    float4 v = part[idx];
#pragma unroll
    for (int p = 1; p < WK; ++p) add4(v, part[p * NI + idx]);
    if (rank != 0) {
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(smem_u32(recv + (rank - 1) * NI + idx)));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
    } else {
      part[idx] = v;
    }
  }
  if (rank != 0) return;
  {
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                   : "=r"(ok) : "r"(smem_u32(&s_bar)) : "memory");
  }
  __syncthreads();  // (part[idx] of the other threads)
  for (int idx = tid; idx < NI; idx += NT) {
    float4 v = part[idx];
#pragma unroll
    for (int q = 0; q < S - 1; ++q) add4(v, recv[q * NI + idx]);
    emit(idx, v);
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // (pairs rank 0's arrive; the others never wait twice)
}

template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int CP, int XP>
int wd2_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int64_t t01, int64_t stream) {
  auto kern = wd2_kernel<FMT, MT, ST, WR, WK, KU, S, CP, XP>;
  constexpr int NW = WR * WK, NI = WR * MT * 32, NL = (FMT == 1 || FMT == 3) ? 3 : FMT == 2 ? 8 : 4;
  if (N % (WR * 16) || (int64_t)S * WK * KU * 64 != K || m < 1 || m > MT * 8) return -1;
  const size_t sm = (size_t)CP * NW * NL * 512 + (size_t)(WK * NI + (S > 1 ? (S - 1) * NI : 0)) * 16;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
    if (S > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / (WR * 16), S, 1);
  lc.blockDim = dim3(NW * 32, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (S > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = S; at[0].val.clusterDim.z = 1;
    lc.attrs = at; lc.numAttrs = 1;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
}  // namespace wdk2
int wd2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int64_t t01, int64_t stream) {
  switch (inst) {
// @WDCASES@
    default: return -99;
  }
}
"""
WD2_CPP = "int wd2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int64_t t01, int64_t stream);"

# configs: name -> (layer, m bucket, (FMT, MT, ST, WR, WK, KU, S))
WD2_CFGS = {}
_WD2_EXT = None
_WD2_INST = []
_WD2_SIGN = (3, 19, 7, 23, 11, 27, 15, 31)


def _wd2_ext():
    global _WD2_EXT
    if _WD2_EXT is None:
        from torch.utils.cpp_extension import load_inline
        insts = sorted({c for (_, _, c) in WD2_CFGS.values()})
        _WD2_INST[:] = insts
        cases = "".join(f"    case {i}: return wdk2::wd2_launch_t<{', '.join(map(str, c))}>(wp, x, out, esc, m, N, K, t01, stream);\n"
                        for i, c in enumerate(insts))
        _WD2_EXT = load_inline(name="lab_wd2_" + str(abs(hash(tuple(insts))) % 10**8), cpp_sources=WD2_CPP,
                              cuda_sources=WD2_CUDA.replace("// @WDCASES@\n", cases), functions=["wd2_launch"],
                              extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _WD2_EXT


def _wd2_units(w):
    """BF16 [n, k] -> int64 [n/16 tiles, k/64 units, 32 lanes, 4 steps q, 8 values] of 16-bit patterns: lane (g, t),
    step q, value i = 2 r + h: row g + 8 (r & 1), k 16 t + 4 q + 2 (r >> 1) + h."""
    n, k = w.shape
    b = w.contiguous().view(torch.int16).long() & 0xFFFF
    # [tile, rr(2), g(8), unit, t(4), q(4), kr(2), h(2)] -> [tile, unit, g, t, q, kr, rr, h]
    v = b.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 4, 8)


def _wd2_pack(w, cfg):
    """Stream-ordered units for one config (+ escape lists and the decode table), or None."""
    fmt, mt, st, wr, wk, ku, s = cfg[:7]
    n, k = w.shape
    if n % (16 * wr) or k != s * wk * ku * 64:
        return None
    u = _wd2_units(w) if fmt != 2 else None  # [R, C, 32, 4, 8]
    R, C = n // 16, k // 64
    dev = w.device
    esc = None
    t01 = 0
    if fmt == 2:
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        parts = []
        for v in (_wd2_units(hi), _wd2_units(lo)):
            d = v.permute(0, 1, 3, 2, 4).contiguous()
            parts.append(torch.where(d >= 32768, d - 65536, d).to(torch.int16).view(torch.uint8).view(R, C, 4 * 512))
        data = torch.cat(parts, 2).contiguous()
    elif fmt == 0:
        # line q = step q's 4 registers (8 values) per lane: [R, C, 4 lines, 32 lanes, 8 values]
        data = u.permute(0, 1, 3, 2, 4).contiguous()
        data = torch.where(data >= 32768, data - 65536, data).to(torch.int16).view(torch.uint8).view(R, C, 4 * 512)
    else:
        lo, sg, eh = u & 0xFF, u >> 15, (u >> 8) & 0x7F
        hist = torch.bincount(eh.flatten(), minlength=128).cpu()
        base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
        d = eh - base
        inw = (d >= 0) & (d < 8)
        d = torch.where(inw, d, torch.zeros_like(d))
        sh_d = (torch.arange(8, device=dev) * 4).long()
        sh_s = torch.tensor(_WD2_SIGN, device=dev).long()
        if fmt == 3:
            if base > 120:
                return None
            j4 = torch.arange(4, device=dev).long()
            code = ((d[..., :4] << (8 * j4)) | (sg[..., :4] << (8 * j4 + 7)) | (d[..., 4:] << (8 * j4 + 4))
                    | (sg[..., 4:] << (8 * ((j4 + 1) % 4) + 3))).sum(-1)
        else:
            code = ((d << sh_d) | (sg << sh_s)).sum(-1)  # [R, C, 32, 4]
        code = torch.where(code >= 2**31, code - 2**32, code).to(torch.int32)
        lob = lo.to(torch.uint8)  # [R, C, 32, 4 q, 8]
        line0 = lob[:, :, :, 0:2].reshape(R, C, 32, 16)  # steps 0, 1
        line1 = lob[:, :, :, 2:4].reshape(R, C, 32, 16)
        line2 = code.contiguous().view(torch.uint8).view(R, C, 32, 16)
        data = torch.stack([line0, line1, line2], 2).reshape(R, C, 1536).contiguous()
        # exactness: decode back
        hb = torch.where(inw, base + d, torch.full_like(d, base))
        dec = (sg << 15) | (hb << 8) | lo
        er, ec, el, eq, ei = (~inw).nonzero().unbind(1)
        xor7 = eh[er, ec, el, eq, ei] ^ base
        dec[er, ec, el, eq, ei] ^= xor7 << 8
        if not torch.equal(dec, u):
            return None
        t0 = sum((base + i) << (8 * i) for i in range(4)) if fmt == 1 else base * 0x01010101
        t1 = sum((base + 4 + i) << (8 * i) for i in range(4)) if fmt == 1 else 0
        t01 = t0 | (t1 << 32)
        if t01 >= 2**63:
            t01 -= 2**64
        esc = (er, ec, el, eq, ei, xor7)
    # warps: gw = (by * GX + bx) * NW + warp; warp = wkk * WR + wrr; tile = bx * WR + wrr; unit c = (by * WK + wkk) * KU + s
    GX = R // wr
    NW = wr * wk
    G = GX * s * NW
    gw = torch.arange(G, device=dev)
    cta, warp = gw // NW, gw % NW
    by, bx = cta // GX, cta % GX
    wrr, wkk = warp % wr, warp // wr
    tl = bx * wr + wrr
    ss = torch.arange(ku, device=dev).view(ku, 1)
    cc = (by * wk + wkk).view(1, G) * ku + ss  # [ku, G]
    idx = (tl.view(1, G) * C + cc).reshape(-1)
    B = data.shape[-1]
    wpk = data.view(R * C, B)[idx].contiguous()  # [ku, G, B]: s-major
    escl = torch.full((G, 32), -1, dtype=torch.int32, device=dev)
    if esc is not None and esc[0].numel():
        er, ec, el, eq, ei, xor7 = esc
        e_bx, e_wr = er // wr, er % wr
        e_by, rem = ec // (wk * ku), ec % (wk * ku)
        e_wk, e_s = rem // ku, rem % ku
        e_gw = (e_by * GX + e_bx) * NW + e_wk * wr + e_wr
        reg = eq * 4 + (ei >> 1)
        ent = (e_s << 20) | (el << 15) | (reg << 11) | ((ei & 1) << 10) | xor7
        order = torch.argsort(e_gw * (1 << 32) + ent)
        e_gw, ent = e_gw[order], ent[order]
        cnt = torch.bincount(e_gw, minlength=G)
        if int(cnt.max()) > 31:
            return None
        off = torch.zeros(G + 1, dtype=torch.long, device=dev)
        off[1:] = cnt.cumsum(0)
        rank = torch.arange(len(e_gw), device=dev) - off[e_gw]
        escl[e_gw, rank] = ent.int()
    return dict(wp=wpk, esc=escl, t01=t01, cfg=cfg, n=n, k=k)


def _wd2_run(pk, x, n):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.float32 if pk["cfg"][0] == 2 else torch.bfloat16, device=x.device)
    rc = _wd2_ext().wd2_launch(_WD2_INST.index(pk["cfg"]), pk["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), pk["esc"].data_ptr(),
                             m, n, x.shape[1], pk["t01"], torch.cuda.current_stream().cuda_stream)
    return out if rc == 0 else None
# ==== end of wd2 ======================================================================================================

WD2_CFGS_L = [('unpooler', 16, (3, 2, 2, 2, 4, 16, 1, 2, 2)), ('pooler', 16, (3, 2, 2, 1, 8, 16, 1, 2, 2)), ('qkv_gate', 8, (3, 1, 2, 1, 4, 8, 4, 0, 2)), ('o', 1, (3, 1, 2, 1, 8, 2, 1, 0, 2)), ('unpooler', 16, (3, 2, 2, 2, 4, 16, 1, 3, 2)), ('pooler', 16, (3, 2, 2, 1, 8, 16, 1, 3, 2)), ('unpooler', 16, (3, 2, 2, 2, 4, 16, 1, 2, 4)), ('qkv_gate', 8, (3, 1, 2, 1, 8, 4, 4, 0, 2))]
WD2_CFGS = {i: c for i, c in enumerate(WD2_CFGS_L)}
_WD2SEL = {'unpooler16': 0, 'pooler16': 1, 'qkv_gate8': 2}


def _wd2_prepare(weights, st):
    st["wd2"] = {}
    for i, (layer, m, cfg) in WD2_CFGS.items():
        w = weights[layer]
        if layer == "unpooler" and m <= 8:
            w = w[:1024]
        try:
            pk = _wd2_pack(w, cfg)
        except Exception as ex:
            print(f"WD2 pack {layer} {m} {cfg} failed: {ex}", flush=True)
            pk = None
        if pk is not None:
            st["wd2"][i] = pk
    _wd2_ext()
    print(f"WD2 prepared {len(st['wd2'])}/{len(WD2_CFGS)} configs", flush=True)


def _wd2_try(x, layer, n, st):
    m = x.shape[0]
    i = _WD2SEL.get(layer + str(m), -1)
    if i < 0 or "wd2" not in st or i not in st["wd2"]:
        return None
    pk = st["wd2"][i]
    if pk["n"] != n or pk["k"] != x.shape[1] or m > 8 * pk["cfg"][1]:
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous().clone()
    return _wd2_run(pk, x, n)


_wd2_kernel_prev = kernel_fn


def kernel_fn(data, st):
    _o = _wd2_try(data["x"], data["config"]["layer"], data["config"]["n"], st)
    if _o is not None:
        return _o
    return _wd2_kernel_prev(data, st)


_wd2_prepare_prev = prepare


def prepare(weights):
    st = _wd2_prepare_prev(weights)
    _wd2_prepare(weights, st)
    return st


# ==== xlab (bf16-lab, Oct 25): router m=1 scalar + cuBLASLt operand layouts, in-prepare paired A/B ===================
XRS_CFGS = [(512, 1), (256, 1), (1024, 1), (256, 2), (128, 1), (512, 2)]  # (threads, rows per CTA)
XRS_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace xrs {
__device__ __forceinline__ float4 ldw(const float4* p) {
  float4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
// y[r] = W[r, :] . x (K = 8192, FP32 W, BF16 x): every thread issues all of its loads first, then multiplies.
template <int NT, int R>
__global__ void __launch_bounds__(NT) xrs_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x, float* __restrict__ y) {
  constexpr int IT = 2048 / NT;
  const int t = threadIdx.x, r0 = blockIdx.x * R;
  float4 wv[R][IT];
  uint2 xv[IT];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int i = 0; i < IT; i++) wv[r][i] = ldw(reinterpret_cast<const float4*>(w + (size_t)(r0 + r) * 8192) + t + i * NT);
#pragma unroll
  for (int i = 0; i < IT; i++) xv[i] = reinterpret_cast<const uint2*>(x)[t + i * NT];
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < IT; i++) {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[i].x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[i].y));
      a0 = fmaf(wv[r][i].x, f0.x, a0);
      a1 = fmaf(wv[r][i].y, f0.y, a1);
      a0 = fmaf(wv[r][i].z, f1.x, a0);
      a1 = fmaf(wv[r][i].w, f1.y, a1);
    }
    acc[r] = a0 + a1;
#pragma unroll
    for (int d = 16; d; d >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], d);
  }
  __shared__ float part[R][NT / 32];
  if ((t & 31) == 0)
#pragma unroll
    for (int r = 0; r < R; r++) part[r][t >> 5] = acc[r];
  __syncthreads();
  if (t < 32) {
#pragma unroll
    for (int r = 0; r < R; r++) {
      float v = t < NT / 32 ? part[r][t] : 0.f;
#pragma unroll
      for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
      if (t == 0) y[r0 + r] = v;
    }
  }
}
}  // namespace xrs
int xrs_launch(int i, int64_t w, int64_t x, int64_t y, int64_t stream) {
  const float* W = (const float*)w;
  const __nv_bfloat16* X = (const __nv_bfloat16*)x;
  float* Y = (float*)y;
  cudaStream_t s = (cudaStream_t)stream;
  switch (i) {
@@CASES@@
    default: return -1;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
"""
XRS_CPP = "int xrs_launch(int i, int64_t w, int64_t x, int64_t y, int64_t stream);"
_XRS_EXT = None


def _xrs_ext():
    global _XRS_EXT
    if _XRS_EXT is None:
        from torch.utils.cpp_extension import load_inline
        cases = "\n".join(f"    case {i}: xrs::xrs_kernel<{nt}, {r}><<<256 / {r}, {nt}, 0, s>>>(W, X, Y); break;"
                          for i, (nt, r) in enumerate(XRS_CFGS))
        _XRS_EXT = load_inline(name="lab_xrs_v1", cpp_sources=XRS_CPP, cuda_sources=XRS_CUDA.replace("@@CASES@@", cases),
                               functions=["xrs_launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _XRS_EXT


def _xrs_run(x, w32, i):
    y = torch.empty((1, 256), dtype=torch.float32, device=x.device)
    rc = _xrs_ext().xrs_launch(i, w32.data_ptr(), x.data_ptr(), y.data_ptr(), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"xrs launch {i} failed: {rc}")
    return y


# cuBLASLt with an operand-layout argument (and fixed-descriptor seeds): a renamed copy of LT_CPP_SRC.
def _xlt_src():
    s = LT_CPP_SRC
    rep = [
        ("  decltype(&cublasLtMatmul) mm = nullptr;\n",
         "  decltype(&cublasLtMatmul) mm = nullptr;\n  decltype(&cublasLtMatrixLayoutSetAttribute) lset = nullptr;\n"
         "  decltype(&cublasLtMatmulAlgoInit) ainit = nullptr;\n"),
        ("            sym(lib, \"cublasLtMatmul\", g.mm);",
         "            sym(lib, \"cublasLtMatmul\", g.mm) && sym(lib, \"cublasLtMatrixLayoutSetAttribute\", g.lset) &&\n"
         "            sym(lib, \"cublasLtMatmulAlgoInit\", g.ainit);"),
        ("  std::vector<int64_t> ws;\n};", "  std::vector<int64_t> ws;\n  bool row = false;\n};"),
        ("int64_t lt_plan(int64_t n, int64_t m, int64_t k, int64_t nreq, int64_t wsmax, int64_t split, int64_t wide) {",
         "int64_t lt_plan(int64_t n, int64_t m, int64_t k, int64_t nreq, int64_t wsmax, int64_t split, int64_t wide, int64_t layout) {"),
        ("""  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  if (g.dcreate(&p.d, CUBLAS_COMPUTE_32F, CUDA_R_32F) || g.dset(p.d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) ||
      g.dset(p.d, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) || g.lcreate(&p.a, CUDA_R_16BF, k, n, k) ||
      g.lcreate(&p.b, CUDA_R_16BF, k, m, k) || g.lcreate(&p.c, CUDA_R_16BF, n, m, n))
    return -2;""",
         """  // layout 0: D[n,m] = W^T x (col-major view, BASE); 1: row-major order, A = x, B = W (op T);
  // 2: col-major with W packed as W^T [k, n] (op N); 3: row-major order with W^T [k, n]
  const bool row = layout & 1, pk = layout >= 2;
  p.row = row;
  cublasOperation_t ta = row || pk ? CUBLAS_OP_N : CUBLAS_OP_T, tb = row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N;
  if (g.dcreate(&p.d, CUBLAS_COMPUTE_32F, CUDA_R_32F) || g.dset(p.d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) ||
      g.dset(p.d, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb))
    return -2;
  if (row) {
    if (g.lcreate(&p.a, CUDA_R_16BF, m, k, k) || g.lcreate(&p.b, CUDA_R_16BF, pk ? k : n, pk ? n : k, pk ? n : k) ||
        g.lcreate(&p.c, CUDA_R_16BF, m, n, n))
      return -2;
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    if (g.lset(p.a, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof o) || g.lset(p.b, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof o) ||
        g.lset(p.c, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof o))
      return -2;
  } else if (g.lcreate(&p.a, CUDA_R_16BF, pk ? n : k, pk ? k : n, pk ? n : k) || g.lcreate(&p.b, CUDA_R_16BF, k, m, k) ||
             g.lcreate(&p.c, CUDA_R_16BF, n, m, n)) {
    return -2;
  }"""),
        ("""  return (int64_t)g.mm(h, p.d, &one, (const void*)w, p.a, (const void*)x, p.b,""",
         """  if (p.row) std::swap(w, x);
  return (int64_t)g.mm(h, p.d, &one, (const void*)w, p.a, (const void*)x, p.b,"""),
    ]
    for a, b in rep:
        assert s.count(a) == 1, a[:60]
        s = s.replace(a, b)
    s += r"""
// Appends the algorithm with config c = (id, tile, split-K, reduction, swizzle, custom, stages, inner shape, cluster)
// when cuBLASLt accepts it for this plan; returns its index or < 0.
int64_t lt_seed(int64_t pid, std::vector<int64_t> c, int64_t wsmax) {
  Plan& p = plans[pid];
  cublasLtMatmulAlgo_t a;
  if (c.size() != 9 || g.ainit(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, (int)c[0], &a))
    return -1;
  const cublasLtMatmulAlgoConfigAttributes_t at[8] = {
      CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
      CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CUBLASLT_ALGO_CONFIG_STAGES_ID,
      CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
  for (int i = 0; i < 8; i++) {
    size_t sz = 0;
    g.cget(&a, at[i], nullptr, 0, &sz);
    uint32_t v32 = (uint32_t)c[i + 1];
    uint16_t v16 = (uint16_t)c[i + 1];
    if (g.cset(&a, at[i], sz == 2 ? (const void*)&v16 : (const void*)&v32, sz == 2 ? 2 : 4)) return -2;
  }
  cublasLtMatmulHeuristicResult_t r1;
  if (g.check(h, p.d, p.a, p.b, p.c, p.c, &a, &r1) != CUBLAS_STATUS_SUCCESS || (int64_t)r1.workspaceSize > wsmax) return -3;
  p.algos.push_back(a);
  p.ws.push_back((int64_t)r1.workspaceSize);
  return (int64_t)p.algos.size() - 1;
}
"""
    return s


_XLT_EXT = None


def _xlt_ext():
    global _XLT_EXT
    if _XLT_EXT is None:
        import os
        from torch.utils.cpp_extension import load_inline
        inc = []
        try:
            import nvidia.cu13
            p = os.path.join(list(nvidia.cu13.__path__)[0], "include")
            if os.path.isdir(p):
                inc.append(p)
        except Exception:
            pass
        _XLT_EXT = load_inline(name="lab_xlt_v1", cpp_sources=_xlt_src(), with_cuda=True, extra_include_paths=inc,
                               functions=["lt_init", "lt_plan", "lt_vary", "lt_count", "lt_info", "lt_run", "lt_seed"],
                               extra_cflags=["-O2"])
    return _XLT_EXT


XP_RS = 2
XP_LT = {('pooler', 256): (3, [66, 18, 1, 0, 0, 0, 35, 0, 2]), ('qkv_gate', 256): (0, [66, 124, 1, 0, 1, 0, 35, 0, 2]), ('unpooler', 256): (3, [66, 20, 1, 0, 0, 4, 35, 0, 2])}


def _xp_prepare(st, weights):
    dev = st["w"]["router"].device
    st["xp"] = {}
    if XP_RS >= 0:
        try:
            w32 = weights["router"].contiguous().float()
            x = torch.randn((1, 8192), device=dev).to(torch.bfloat16)
            ref = x.double() @ w32.double().T
            y = _xrs_run(x, w32, XP_RS).double()
            if float((y - ref).norm() / ref.norm()) < 1e-5:
                st["xp"]["rs"] = w32
        except Exception as ex:
            print(f"XP rs failed: {type(ex).__name__} {str(ex)[:120]}", flush=True)
    if XP_LT:
        try:
            ext = _xlt_ext()
            if ext.lt_init() != 0:
                raise RuntimeError("lt_init")
            st["xp_ws"] = torch.empty(LT_WS, dtype=torch.uint8, device=dev)
            for (layer, m), (lay, cfg) in XP_LT.items():
                w = st["w"][layer]
                n, k = w.shape
                wl = w.t().contiguous() if lay >= 2 else w
                pid = ext.lt_plan(n, m, k, 1, LT_WS, 1, 0, lay)
                ai = ext.lt_seed(pid, cfg, LT_WS) if pid >= 0 else -1
                if ai < 0:
                    print(f"XP lt {layer} {m} seed rejected ({pid}, {ai})", flush=True)
                    continue
                x = torch.randn((m, k), device=dev).to(torch.bfloat16)
                ref = x.float() @ w.float().T
                o = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                rc = ext.lt_run(pid, ai, wl.data_ptr(), x.data_ptr(), o.data_ptr(), st["xp_ws"].data_ptr(), LT_WS,
                                torch.cuda.current_stream().cuda_stream)
                torch.cuda.synchronize()
                if rc == 0 and bool(torch.isfinite(o).all()) and (o.float() - ref).abs().max().item() <= 2e-2 * ref.abs().max().item():
                    st["xp"][(layer, m, n)] = (pid, ai, wl)
                else:
                    print(f"XP lt {layer} {m} check failed (rc {rc})", flush=True)
        except Exception as ex:
            print(f"XP lt failed: {type(ex).__name__} {str(ex)[:120]}", flush=True)


def _xp_try(x, layer, n, st):
    xp = st.get("xp")
    if not xp:
        return None
    m = x.shape[0]
    if layer == "router" and m == 1 and "rs" in xp:
        if not x.is_contiguous() or x.data_ptr() % 16:
            x = x.contiguous().clone()
        return _xrs_run(x, xp["rs"], XP_RS)
    e = xp.get((layer, m, n))
    if e is None:
        return None
    if not x.is_contiguous() or x.data_ptr() % 256:
        x = x.contiguous().clone()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = _xlt_ext().lt_run(e[0], e[1], e[2].data_ptr(), x.data_ptr(), out.data_ptr(), st["xp_ws"].data_ptr(), LT_WS,
                           torch.cuda.current_stream().cuda_stream)
    return out if rc == 0 else None


_xp_kernel_prev = kernel_fn


def kernel_fn(data, st):
    _o = _xp_try(data["x"], data["config"]["layer"], data["config"]["n"], st)
    if _o is not None:
        return _o
    return _xp_kernel_prev(data, st)


_xp_prepare_prev = prepare


def prepare(weights):
    st = _xp_prepare_prev(weights)
    _xp_prepare(st, weights)
    return st


# ==== ow (bf16-lab, Oct 25): o layer (n 8192, k 1024) at small m as a direct BF16 SS-wgmma GEMM =========================
# Idea adapted from github.com/NathenFernandes/muse-bf16-proj (MIT License, Copyright (c) Nathen Fernandes): each CTA owns 64 rows of W
# and keeps the whole K range (128 KB of BF16) in flight from kernel entry, W stored pre-swizzled so a stage is one plain bulk
# copy, x by a TMA map, wgmma m64nTk16 with both operands in shared memory. Our own code; W stays BF16 (no lossy repack).
OW_CFGS = [(32, 128, 1), (32, 256, 1), (32, 64, 1), (32, 128, 0), (16, 128, 1), (16, 256, 1), (8, 128, 1), (8, 256, 1)]  # (T tokens, BK, hint)
OW_ROUTE = {32: 0}  # m -> OW_CFGS index


def _ow_src():
    mma = []
    for t in sorted({c[0] for c in OW_CFGS}):
        regs = ", ".join(f"%{i}" for i in range(t // 2))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(t // 2))
        mma.append(f"""template <> __device__ __forceinline__ void mma<{t}>(float* d, uint64_t a, uint64_t b) {{
  asm volatile("wgmma.mma_async.sync.aligned.m64n{t}k16.f32.bf16.bf16 {{{regs}}}, %{t // 2}, %{t // 2 + 1}, 1, 1, 1, 0, 0;"
               : {outs} : "l"(a), "l"(b));
}}""")
    cases = "\n".join(f"    case {i}: return launch_t<{t}, {bk}, {h}>(w, x, out, m, s);" for i, (t, bk, h) in enumerate(OW_CFGS))
    return OW_CUDA.replace("@@MMA@@", "\n".join(mma)).replace("@@CASES@@", cases)


OW_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace ow {
__device__ __forceinline__ uint32_t saddr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// K-major operand, 128-byte swizzle: rows 128 B apart, 8-row groups 1024 B apart
__device__ __forceinline__ uint64_t desc(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62); }
template <int T> __device__ __forceinline__ void mma(float* d, uint64_t a, uint64_t b);
@@MMA@@

// grid (128 row tiles of 64, ceil(m / T)), 128 threads. W packed [tile][k block of 64][64 rows][128 B swizzled].
template <int T, int BK, int HINT>
__global__ void __launch_bounds__(128) ow_kernel(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ w,
                                                 __nv_bfloat16* __restrict__ out, int m) {
  constexpr int NS = 1024 / BK, WB = 64 * BK * 2, SB = WB + T * BK * 2;
  extern __shared__ uint8_t sm_raw[];
  const uint32_t base = (saddr(sm_raw) + 1023) & ~1023u, bar = base + NS * SB;
  const int tid = threadIdx.x, nt = blockIdx.x, mt = blockIdx.y;
  if (tid == 0) {
    uint64_t pw, px;
    if (HINT) {
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
    } else {
      asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
      px = pw;
    }
#pragma unroll
    for (int s = 0; s < NS; s++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar + 8 * s) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
    for (int s = 0; s < NS; s++) {
      const uint32_t b = bar + 8 * s, d = base + s * SB;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(SB) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(d), "l"(w + ((size_t)nt * NS + s) * WB), "r"(WB), "r"(b), "l"(pw) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {0, %2, %3}], [%4], %5;"
                   ::"r"(d + WB), "l"(&tx), "r"(mt * T), "r"(s * (BK / 64)), "r"(b), "l"(px) : "memory");
    }
  }
  __syncthreads();
  float acc[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int s = 0; s < NS; s++) {
    asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W; }" ::"r"(bar + 8 * s) : "memory");
#pragma unroll
    for (int i = 0; i < T / 2; i++) asm volatile("" : "+f"(acc[i])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a0 = base + s * SB, b0 = a0 + WB;
#pragma unroll
    for (int kk = 0; kk < BK / 16; kk++)
      mma<T>(acc, desc(a0 + (kk >> 2) * 8192 + (kk & 3) * 32), desc(b0 + (kk >> 2) * T * 128 + (kk & 3) * 32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int i = 0; i < T / 2; i++) asm volatile("" : "+f"(acc[i])::"memory");
  const int row = nt * 64 + (tid >> 5) * 16 + ((tid & 31) >> 2), tok0 = mt * T + 2 * (tid & 3);
#pragma unroll
  for (int i = 0; i < T / 2; i++) {
    const int tok = tok0 + 8 * (i >> 2) + (i & 1), r = row + 8 * ((i >> 1) & 1);
    if (tok < m) out[(size_t)tok * 8192 + r] = __float2bfloat16_rn(acc[i]);
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_enc = nullptr;

template <int T, int BK, int HINT>
int launch_t(int64_t w, int64_t x, int64_t out, int m, cudaStream_t s) {
  constexpr int NS = 1024 / BK, SMEM = NS * (64 * BK * 2 + T * BK * 2) + NS * 8 + 1024;
  static bool cfg = false;
  if (!cfg) {
    if (cudaFuncSetAttribute(ow_kernel<T, BK, HINT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return -3;
    cfg = true;
  }
  if (!g_enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&g_enc), 12000, cudaEnableDefault, &q) != cudaSuccess || !g_enc) return -4;
  }
  CUtensorMap tx;
  cuuint64_t dims[3] = {64, (cuuint64_t)m, 16}, strides[2] = {2048, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)T, BK / 64}, es[3] = {1, 1, 1};
  if (g_enc(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)x, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return -5;
  ow_kernel<T, BK, HINT><<<dim3(128, (m + T - 1) / T), 128, SMEM, s>>>(tx, (const uint8_t*)w, (__nv_bfloat16*)out, m);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
}  // namespace ow

int ow_launch(int i, int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  using namespace ow;
  cudaStream_t s = (cudaStream_t)stream;
  switch (i) {
@@CASES@@
  }
  return -1;
}
"""
OW_CPP = "int ow_launch(int i, int64_t w, int64_t x, int64_t out, int m, int64_t stream);"
_OW_EXT = None


def _ow_ext():
    global _OW_EXT
    if _OW_EXT is None:
        from torch.utils.cpp_extension import load_inline
        src = _ow_src()
        _OW_EXT = load_inline(name="lab_ow_" + str(abs(hash(src)) % 10**8), cpp_sources=OW_CPP, cuda_sources=src,
                              functions=["ow_launch"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _OW_EXT


def _ow_pack(w):
    """BF16 [8192, 1024] -> [128 tiles][16 k blocks][64 rows][8 chunks of 16 B, chunk c at c ^ (row & 7)][8]: the
    128-byte-swizzled shared-memory image of each (tile, k block), so a stage is one contiguous bulk copy."""
    v = w.contiguous().view(128, 64, 16, 8, 8).permute(0, 2, 1, 3, 4)  # [tile, kb, row, chunk, e]
    r = torch.arange(64, device=w.device)
    idx = (torch.arange(8, device=w.device)[None, :] ^ (r[:, None] & 7))  # new chunk j holds old chunk j ^ (row & 7)
    v = v.gather(3, idx[None, None, :, :, None].expand(128, 16, 64, 8, 8))
    return v.contiguous()


def _ow_run(wp, x, i):
    m = x.shape[0]
    out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
    rc = _ow_ext().ow_launch(i, wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"ow launch {i} failed: {rc}")
    return out


def _ow_prepare(weights, st):
    w = weights.get("o")
    if w is None or tuple(w.shape) != (8192, 1024) or w.dtype != torch.bfloat16:
        return
    try:
        _ow_ext()
        st["ow"] = _ow_pack(w)
    except Exception as ex:
        print(f"OW prepare failed: {type(ex).__name__} {str(ex)[:160]}", flush=True)


def _ow_try(x, layer, n, st, i=None):
    if layer != "o" or n != 8192 or "ow" not in st or x.shape[1] != 1024:
        return None
    if i is None:
        i = OW_ROUTE.get(x.shape[0])
        if i is None:
            return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous().clone()
    return _ow_run(st["ow"], x, i)


_ow_kernel_prev = kernel_fn


def kernel_fn(data, st):
    _o = _ow_try(data["x"], data["config"]["layer"], data["config"]["n"], st)
    if _o is not None:
        return _o
    return _ow_kernel_prev(data, st)


_ow_prepare_prev = prepare


def prepare(weights):
    st = _ow_prepare_prev(weights)
    _ow_prepare(weights, st)
    return st
